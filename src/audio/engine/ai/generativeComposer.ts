import { computeCamelotCompatibility } from '../mir/harmony';
import type {
  ChoreographyAlternativeSummary,
  ChoreographyHandoffMode,
  ChoreographySimulationAudit,
  DspAutomationPoint,
  EntryFilterKind,
  ExitFilterKind,
  ExitPitchMod,
  ExitRhythmMod,
  FullMirProfile,
  LoopWindow,
  TransitionChoreography,
  TransitionType,
} from '../types';
import { scoreTransitionCandidateWithModel } from './mlPredictor';
import type { AlignedPairCandidate } from './transitionCandidates';
import { computeOctaveFoldedMatch, scoreTransition } from './transitionScorer';

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return Math.max(min, Math.min(max, v));
}

function smoothStep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

/** PRNG déterministe rapide (mulberry32). */
function mulberry32(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick<T>(arr: readonly T[], rng: () => number): T {
  return arr[Math.floor(rng() * arr.length) % arr.length]!;
}

function sampleVocalProbAt(mir: FullMirProfile, timeSec: number): number {
  for (const seg of mir.vocals.segments) {
    if (timeSec >= seg.startSec && timeSec <= seg.endSec) {
      return seg.vocalProb;
    }
  }
  return mir.vocals.overallVocalRatio * 0.6;
}

function sampleEnergyAt(mir: FullMirProfile, timeSec: number): number {
  if (mir.energyCurve.length === 0) return mir.emotionalEnergy;
  const barSec = mir.barSec > 0.4 ? mir.barSec : 2;
  const idx = clamp(
    Math.floor((timeSec - mir.firstBeatSec) / barSec),
    0,
    mir.energyCurve.length - 1
  );
  return mir.energyCurve[idx] ?? mir.emotionalEnergy;
}

function sampleSectionAt(
  mir: FullMirProfile,
  timeSec: number
): FullMirProfile['sections'][number] | undefined {
  return mir.sections.find(
    (section) => timeSec >= section.startSec && timeSec <= section.endSec
  );
}

function normalizedVectorDistance(
  left: readonly number[],
  right: readonly number[],
  scale: number
): number {
  const length = Math.min(left.length, right.length);
  if (length === 0 || scale <= 0) return 0;
  let sum = 0;
  for (let i = 0; i < length; i++) {
    sum += Math.abs((left[i] ?? 0) - (right[i] ?? 0));
  }
  return clamp(sum / length / scale, 0, 1);
}

function countOnsetsInWindow(
  mir: FullMirProfile,
  startSec: number,
  durationSec: number
): number {
  const endSec = startSec + Math.max(0, durationSec);
  return mir.onsetsSec.filter((onset) => onset >= startSec && onset <= endSec).length;
}

function dbToLinear(db: number): number {
  return Math.pow(10, db / 20);
}

function hpfVocalAttenuation(hpfHz: number): number {
  if (hpfHz <= 350) return 1;
  if (hpfHz >= 2200) return 0.18;
  return clamp(1 - ((hpfHz - 350) / 1850) * 0.82, 0.18, 1);
}

function lpfVocalAttenuation(lpfHz: number): number {
  if (lpfHz >= 4500) return 1;
  if (lpfHz <= 450) return 0.25;
  return clamp(0.25 + ((lpfHz - 450) / 4050) * 0.75, 0.25, 1);
}

interface ChoreographyBlueprint {
  readonly label: string;
  readonly closestLegacyStrategy: TransitionType;
  readonly handoff: TransitionChoreography['handoff'];
  readonly exitDeckA: TransitionChoreography['exitDeckA'];
  readonly entryDeckB: TransitionChoreography['entryDeckB'];
}

interface LiveCompositionContext {
  readonly spectralDelta: number;
  readonly timbreDistance: number;
  readonly harmonicDistance: number;
  readonly onsetDensity: number;
  readonly vocalDensity: number;
  readonly phraseStrength: number;
  readonly featureConfidence: number;
  readonly acousticAvg: number;
  readonly dynamicAvg: number;
  readonly keyConfidence: number;
  readonly bpmConfidence: number;
  readonly fromEndEnergy: number;
  readonly toStartEnergy: number;
  readonly hasSilencePocket: boolean;
  readonly sectionContrast: number;
}

function buildFingerprint(bp: ChoreographyBlueprint): readonly number[] {
  const modeIdx: Record<ChoreographyHandoffMode, number> = {
    beatmatched_sculpt: 0,
    tempo_bridge_morph: 0.25,
    space_handoff: 0.5,
    air_pocket_drop: 0.75,
    clean_phrase_handover: 1,
  };
  const exFilterIdx: Record<ExitFilterKind, number> = {
    none: 0,
    hpf_rise: 0.33,
    lpf_dive: 0.67,
    bandpass_thin: 1,
  };
  const enFilterIdx: Record<EntryFilterKind, number> = {
    open: 0,
    lpf_bloom: 0.33,
    hpf_settle: 0.67,
    radio_unveil: 1,
  };
  const rhythmIdx: Record<ExitRhythmMod, number> = {
    none: 0,
    clean_loop: 0.33,
    pulse_gate: 0.67,
    stutter_roll: 1,
  };
  const pitchIdx: Record<ExitPitchMod, number> = {
    locked: 0,
    tempo_bridge: 0.5,
    soft_brake: 1,
  };
  return [
    modeIdx[bp.handoff.mode],
    exFilterIdx[bp.exitDeckA.filterKind],
    enFilterIdx[bp.entryDeckB.filterKind],
    rhythmIdx[bp.exitDeckA.rhythmMod],
    pitchIdx[bp.exitDeckA.pitchMod],
    Number(bp.exitDeckA.echoPeakSend.toFixed(2)),
    Number(bp.exitDeckA.reverbPeakSend.toFixed(2)),
    bp.handoff.airPocketWidth > 0 ? 1 : 0,
    bp.entryDeckB.riserIntensity > 0 ? 1 : 0,
  ];
}

function computeMinFingerprintDistance(
  fp: readonly number[],
  recent: readonly (readonly number[])[]
): number {
  if (recent.length === 0) return 1;
  let minDist = Infinity;
  const check = recent.slice(0, 6);
  for (let r = 0; r < check.length; r++) {
    const prev = check[r]!;
    let sumSq = 0;
    const len = Math.min(fp.length, prev.length);
    for (let i = 0; i < len; i++) {
      const d = (fp[i] ?? 0) - (prev[i] ?? 0);
      sumSq += d * d;
    }
    const normDist = Math.sqrt(sumSq / Math.max(1, len));
    // Pondérer plus fortement la distance aux 2 dernières transitions
    const recencyWeight = r === 0 ? 1 : r === 1 ? 1.15 : 1.3;
    minDist = Math.min(minDist, normDist * recencyWeight);
  }
  return clamp(minDist, 0, 1);
}

/**
 * Évalue en temps réel les paramètres DSP complets d'une chorégraphie générative
 * à la progression `rawProgress ∈ [0, 1]` sans aucun preset figé.
 */
export function evaluateChoreographyDsp(
  rawProgress: number,
  choreography: TransitionChoreography,
  vocalCollisionProb = 0
): DspAutomationPoint {
  const p = clamp(rawProgress, 0, 1);
  const { handoff, exitDeckA, entryDeckB } = choreography;
  const swap = clamp(handoff.swapPoint, 0.25, 0.78);
  const inStart = clamp(handoff.inStartProgress, 0, swap);
  const halfCross = clamp(handoff.crossWidth * 0.5, 0.03, 0.35);
  const airHalf = clamp(handoff.airPocketWidth * 0.5, 0, 0.045);

  let outGain = 1;
  let inGain = 0;

  if (
    handoff.mode === 'space_handoff' ||
    handoff.mode === 'air_pocket_drop' ||
    handoff.mode === 'clean_phrase_handover'
  ) {
    // Séparation rythmique sans trou : B joue déjà silencieusement sous A,
    // puis ouvre son groove avant que A ne disparaisse. L'ancienne version
    // attendait le swap pour ouvrir B, ce qui sonnait comme un arrêt suivi
    // d'une montée de volume, pas comme un mix.
    const outFadeStart = Math.max(0.08, swap - halfCross * 1.4 - airHalf);
    const outFadeEnd = Math.max(outFadeStart + 0.04, swap - airHalf);
    if (p < outFadeStart) {
      outGain = 1;
    } else if (p < outFadeEnd) {
      outGain = 1 - smoothStep((p - outFadeStart) / (outFadeEnd - outFadeStart));
    } else {
      outGain = 0;
    }

    const overlapOpenStart = Math.max(
      0.05,
      swap - halfCross * 1.15 - airHalf * 0.4
    );
    const inOpenStart = Math.min(
      inStart,
      overlapOpenStart
    );
    const inOpenEnd = Math.min(
      0.92,
      Math.max(inOpenStart + 0.08, swap + halfCross * 0.45)
    );
    if (p < inOpenStart) {
      inGain = 0;
    } else if (p < inOpenEnd) {
      inGain = smoothStep((p - inOpenStart) / (inOpenEnd - inOpenStart));
    } else {
      inGain = 1;
    }

    if (airHalf > 0 && p >= swap - airHalf && p <= swap + airHalf) {
      outGain = 0;
      inGain = 0;
    }
  } else {
    // Beatmatched / tempo-bridge : entrée filtrée de B puis bascule centrée sur `swap`
    const sStart = Math.max(inStart + 0.05, swap - halfCross);
    const sEnd = Math.min(0.88, swap + halfCross);
    if (p < sStart) {
      const introSpan = Math.max(0.08, sStart - inStart);
      inGain =
        p <= inStart ? 0 : 0.68 * smoothStep((p - inStart) / introSpan);
      outGain = 1;
    } else if (p <= sEnd) {
      const t = smoothStep((p - sStart) / Math.max(0.05, sEnd - sStart));
      outGain = 1 - 0.44 * t;
      inGain = 0.68 + 0.32 * t;
    } else {
      const t = smoothStep((p - sEnd) / Math.max(0.06, 0.96 - sEnd));
      outGain = 0.56 * (1 - t);
      inGain = 1;
    }
  }

  // Filtre de sortie A
  let outHpfHz = 20;
  let outLpfHz = 20000;
  let outFilterQ = 0.707;
  const exitProgress = smoothStep(
    clamp(p / Math.min(0.95, swap + halfCross * 1.4), 0, 1)
  );
  if (exitDeckA.filterKind === 'hpf_rise') {
    outHpfHz = 20 + Math.pow(exitProgress, 1.25) * (exitDeckA.filterPeakHz - 20);
    outFilterQ = 0.707 + (exitDeckA.filterQ - 0.707) * Math.sin(exitProgress * Math.PI);
  } else if (exitDeckA.filterKind === 'lpf_dive') {
    outLpfHz = 20000 - Math.pow(exitProgress, 0.8) * (20000 - exitDeckA.filterPeakHz);
    outFilterQ = 0.707 + (exitDeckA.filterQ - 0.707) * Math.sin(exitProgress * Math.PI);
  } else if (exitDeckA.filterKind === 'bandpass_thin') {
    outHpfHz = 20 + exitProgress * 760;
    outLpfHz = 20000 - Math.pow(exitProgress, 0.75) * (20000 - exitDeckA.filterPeakHz);
    outFilterQ = 0.707 + (exitDeckA.filterQ - 0.707) * Math.sin(exitProgress * Math.PI);
  }

  // EQ de sortie A & d'entrée B (bass-swap sans jamais superposer deux basses ni deux voix)
  const swapEase = smoothStep(
    clamp((p - (swap - 0.1)) / Math.max(0.08, 0.2), 0, 1)
  );
  const outLowDb = clamp(exitDeckA.lowCutDb * swapEase, -18, 0);
  const outMidDbBase = clamp(exitDeckA.midCarveDb * swapEase, -16, 0);
  const outHighDb = clamp(exitDeckA.highRollDb * exitProgress, -12, 0);

  let inLowDb = clamp(entryDeckB.lowIntroDb * (1 - swapEase), -18, 0);
  let inMidDbBase = clamp(entryDeckB.midIntroDb * (1 - swapEase), -16, 0);
  if (handoff.mode === 'beatmatched_sculpt' || handoff.mode === 'tempo_bridge_morph') {
    // Protéger contre tout recouvrement médium épais quand les deux gains sont élevés
    if (outGain > 0.75 && inGain > 0.6 && outMidDbBase > -5 && inMidDbBase > -5) {
      inMidDbBase = Math.min(inMidDbBase, -6);
    }
  } else {
    inLowDb = p < swap ? clamp(entryDeckB.lowIntroDb * (1 - swapEase), -14, 0) : 0;
  }

  // Voice ducking adaptatif sur les zones de transition active
  const vocalRisk = clamp(vocalCollisionProb, 0, 1);
  const extraDuckDb =
    vocalRisk > 0.18 ? -9 * clamp((vocalRisk - 0.18) / 0.48, 0, 1) : 0;
  const outMidDb = clamp(outMidDbBase + extraDuckDb * swapEase, -16, 0);
  const inMidDb = clamp(inMidDbBase + extraDuckDb * (1 - swapEase), -16, 0);

  // Filtre d'entrée B
  let inHpfHz = 20;
  let inLpfHz = 20000;
  let inFilterQ = 0.707;
  const entrySpan = Math.max(0.12, swap + 0.16 - inStart);
  const entryEase = smoothStep(clamp((p - inStart) / entrySpan, 0, 1));
  if (entryDeckB.filterKind === 'lpf_bloom') {
    inLpfHz = entryDeckB.filterStartHz + entryEase * (20000 - entryDeckB.filterStartHz);
    inFilterQ = 0.707 + (entryDeckB.filterQ - 0.707) * (1 - entryEase);
  } else if (entryDeckB.filterKind === 'hpf_settle') {
    inHpfHz = entryDeckB.filterStartHz - entryEase * (entryDeckB.filterStartHz - 20);
    inFilterQ = 0.707 + (entryDeckB.filterQ - 0.707) * (1 - entryEase);
  } else if (entryDeckB.filterKind === 'radio_unveil') {
    const unveil = smoothStep(clamp((p - (swap - 0.08)) / 0.22, 0, 1));
    inLpfHz = 2400 + unveil * 17600;
    inHpfHz = 260 - unveil * 240;
  }

  // Espace A (Echo + Reverb) en cloche avant/pendant la bascule + extinction propre [0.84..0.96]
  const spacePeakP = clamp(swap - 0.05, 0.22, 0.68);
  const spaceBell =
    p <= spacePeakP
      ? smoothStep(clamp(p / spacePeakP, 0, 1))
      : 1 - smoothStep(clamp((p - spacePeakP) / Math.max(0.12, 0.9 - spacePeakP), 0, 1));
  const tailFade =
    p >= 0.96 ? 0 : p > 0.84 ? 1 - smoothStep((p - 0.84) / 0.12) : 1;

  const outEchoSend = clamp(exitDeckA.echoPeakSend * spaceBell * tailFade, 0, 0.82);
  const outEchoFeedback = clamp(exitDeckA.echoFeedback * tailFade, 0, 0.74);
  const outReverbSend = clamp(exitDeckA.reverbPeakSend * spaceBell * tailFade, 0, 0.82);
  const inReverbSend = clamp(
    entryDeckB.reverbBloomSend * (1 - entryEase) * tailFade,
    0,
    0.55
  );

  // Modulation rythmique A (pulse_gate doux, stutter_roll ou clean_loop)
  let loopActive = false;
  let stutterDivision: 0 | 1 | 2 | 4 = 0;
  if (exitDeckA.rhythmMod === 'clean_loop') {
    loopActive = p < Math.min(0.84, swap + 0.18);
  } else if (exitDeckA.rhythmMod === 'stutter_roll' && p < swap - airHalf) {
    loopActive = true;
    const preRatio = p / Math.max(0.15, swap - airHalf);
    stutterDivision = preRatio < 0.45 ? 1 : preRatio < 0.78 ? 2 : 4;
  } else if (
    exitDeckA.rhythmMod === 'pulse_gate' &&
    p >= Math.max(0.1, swap - 0.36) &&
    p < swap - airHalf
  ) {
    const cycles = exitDeckA.gateBeats === 0.25 ? 16 : 8;
    const phase = (p * cycles) % 1;
    // Gate musical (min gain 0.18 pour garder le groove sans clics agressifs)
    const gateEnv = phase < 0.58 ? 1 : 0.18;
    outGain *= gateEnv;
  }

  // Modulation pitch/vitesse A (soft_brake protégé >= 0.55x anti-mute Chromium)
  let outRateMultiplier = 1;
  let outPreservesPitch = true;
  if (
    exitDeckA.pitchMod === 'soft_brake' &&
    p >= Math.max(0.18, swap - 0.24) &&
    p <= swap + 0.04
  ) {
    const bt = smoothStep(
      clamp((p - Math.max(0.18, swap - 0.24)) / 0.24, 0, 1)
    );
    outRateMultiplier = 1 - bt * 0.44; // min 0.56 >= 0.55
    outPreservesPitch = false;
  }

  // Riser et Sub-Impact à la bascule
  let riserGain = 0;
  let riserFreqHz = 400;
  if (entryDeckB.riserIntensity > 0 && p >= 0.12 && p < swap) {
    const r = smoothStep(clamp((p - 0.12) / Math.max(0.1, swap - 0.12), 0, 1));
    riserGain = clamp(0.32 * entryDeckB.riserIntensity * r, 0, 0.34);
    riserFreqHz = 380 + r * 5200;
  }
  const subImpactTrigger =
    entryDeckB.subImpactOnSwap && p >= swap - 0.02 && p <= swap + 0.04;

  // Garde-fou final anti-boue (jamais deux pistes plein volume sans creux médium)
  if (outGain > 0.8 && inGain > 0.8 && outMidDb > -4 && inMidDb > -4) {
    outGain = 0.78;
  }

  return {
    outGain: Number(clamp(outGain, 0, 1).toFixed(4)),
    inGain: Number(clamp(inGain, 0, 1).toFixed(4)),
    outHpfHz: Number(clamp(outHpfHz, 20, 18000).toFixed(1)),
    inHpfHz: Number(clamp(inHpfHz, 20, 18000).toFixed(1)),
    outLpfHz: Number(clamp(outLpfHz, 240, 20000).toFixed(1)),
    inLpfHz: Number(clamp(inLpfHz, 240, 20000).toFixed(1)),
    outFilterQ: Number(clamp(outFilterQ, 0.707, 4.2).toFixed(2)),
    inFilterQ: Number(clamp(inFilterQ, 0.707, 4.2).toFixed(2)),
    outLowDb: Number(clamp(outLowDb, -18, 6).toFixed(2)),
    inLowDb: Number(clamp(inLowDb, -18, 6).toFixed(2)),
    outMidDb: Number(clamp(outMidDb, -18, 6).toFixed(2)),
    inMidDb: Number(clamp(inMidDb, -18, 6).toFixed(2)),
    outHighDb: Number(clamp(outHighDb, -18, 6).toFixed(2)),
    inHighDb: 0,
    outEchoSend: Number(outEchoSend.toFixed(3)),
    inEchoSend: 0,
    outEchoFeedback: Number(outEchoFeedback.toFixed(3)),
    outReverbSend: Number(outReverbSend.toFixed(3)),
    inReverbSend: Number(inReverbSend.toFixed(3)),
    outRateMultiplier: Number(clamp(outRateMultiplier, 0.55, 1.85).toFixed(4)),
    outPreservesPitch,
    loopActive,
    stutterDivision,
    riserGain: Number(riserGain.toFixed(4)),
    riserFreqHz: Number(riserFreqHz.toFixed(1)),
    subImpactTrigger,
  };
}

export interface AuditChoreographyParams {
  readonly blueprint: ChoreographyBlueprint;
  readonly fromMir: FullMirProfile;
  readonly toMir: FullMirProfile;
  readonly pair: AlignedPairCandidate;
  readonly fromDurationSec: number;
  readonly hasGrooveCandidate: boolean;
  readonly diffRatio: number;
  readonly camelotCompat: number;
  readonly energyDelta: number;
  readonly danceAvg: number;
  readonly acousticAvg: number;
  readonly recentChoreographies: readonly (readonly number[])[];
  readonly seed: number;
}

/**
 * Simule la chorégraphie sur 16 tranches temporelles contre les données MIR réelles de A & B
 * et attribue un audit multi-critères complet sur 100 points.
 */
export function auditChoreographyCandidate(params: AuditChoreographyParams): {
  readonly fingerprint: readonly number[];
  readonly audit: ChoreographySimulationAudit;
} {
  const {
    blueprint,
    fromMir,
    toMir,
    pair,
    fromDurationSec,
    hasGrooveCandidate,
    diffRatio,
    camelotCompat,
    energyDelta,
    danceAvg,
    acousticAvg,
    recentChoreographies,
    seed,
  } = params;

  const tempChoreography: TransitionChoreography = {
    id: 'sim',
    label: blueprint.label,
    closestLegacyStrategy: blueprint.closestLegacyStrategy,
    handoff: blueprint.handoff,
    exitDeckA: blueprint.exitDeckA,
    entryDeckB: blueprint.entryDeckB,
    fingerprint: [],
    candidatesEvaluated: 0,
    audit: {
      beatClashScore: 100,
      vocalClearanceScore: 100,
      bassCleanScore: 100,
      harmonicCleanScore: 100,
      energyFlowScore: 100,
      windowRealismScore: 100,
      creativityScore: 100,
      noveltyScore: 100,
      empiricalScore: 50,
      totalScore: 0,
    },
    topAlternatives: [],
  };

  const slices = 16;
  const sliceSec = pair.durationSec / slices;
  let beatOverlapSec = 0;
  let vocalClashAccum = 0;
  let bassMudAccum = 0;
  let harmonicOverlapAccum = 0;
  let silentDropSec = 0;

  for (let i = 0; i < slices; i++) {
    const p = (i + 0.5) / slices;
    const pt = evaluateChoreographyDsp(p, tempChoreography, 0.25);

    const tA = pair.outgoingStartSec + p * pair.durationSec;
    const tB =
      pair.incomingStartSec +
      Math.max(0, p - blueprint.handoff.inStartProgress) *
        pair.durationSec *
        pair.targetPlaybackRate;

    const vocA = sampleVocalProbAt(fromMir, tA);
    const vocB = sampleVocalProbAt(toMir, tB);

    const aMidPres =
      pt.outGain *
      dbToLinear(pt.outMidDb) *
      hpfVocalAttenuation(pt.outHpfHz) *
      lpfVocalAttenuation(pt.outLpfHz);
    const bMidPres =
      pt.inGain *
      dbToLinear(pt.inMidDb) *
      hpfVocalAttenuation(pt.inHpfHz) *
      lpfVocalAttenuation(pt.inLpfHz);

    if (vocA > 0.3 && vocB > 0.3 && aMidPres > 0.22 && bMidPres > 0.22) {
      vocalClashAccum += vocA * vocB * aMidPres * bMidPres * sliceSec;
    }

    const aBeatPres = pt.outGain * (pt.outHpfHz < 700 ? 1 : 0.45);
    const bBeatPres = pt.inGain * (pt.inHpfHz < 700 ? 1 : 0.45);
    if (aBeatPres > 0.24 && bBeatPres > 0.24) {
      beatOverlapSec += sliceSec;
    }

    const aLowPres = pt.outGain * dbToLinear(pt.outLowDb) * (pt.outHpfHz < 160 ? 1 : 0.15);
    const bLowPres = pt.inGain * dbToLinear(pt.inLowDb) * (pt.inHpfHz < 160 ? 1 : 0.15);
    if (aLowPres > 0.42 && bLowPres > 0.42) {
      bassMudAccum += aLowPres * bLowPres * sliceSec;
    }

    if (pt.outGain > 0.28 && pt.inGain > 0.28) {
      harmonicOverlapAccum += pt.outGain * pt.inGain * sliceSec;
    }

    const totalEnergy =
      pt.outGain * sampleEnergyAt(fromMir, tA) +
      pt.inGain * sampleEnergyAt(toMir, tB) +
      pt.outEchoSend * 0.25 +
      pt.riserGain * 0.4;
    if (totalEnergy < 0.08) {
      silentDropSec += sliceSec;
    }
  }

  // 1. Beat-Clash Physics
  let beatClashScore = 100;
  if (diffRatio > 0.06 && blueprint.exitDeckA.pitchMod !== 'tempo_bridge') {
    if (beatOverlapSec > 1.2) {
      beatClashScore = clamp(100 - (beatOverlapSec - 1.0) * 28, 0, 100);
    }
  } else if (blueprint.handoff.mode === 'beatmatched_sculpt' && beatOverlapSec < 2.0) {
    beatClashScore = 82;
  }
  if (Math.min(fromMir.bpmConfidence, toMir.bpmConfidence) < 0.45 && beatOverlapSec > 2) {
    beatClashScore -= 18;
  }
  beatClashScore = clamp(beatClashScore, 0, 100);

  // 2. Real Vocal Clearance
  const vocalClearanceScore = clamp(100 - vocalClashAccum * 65, 5, 100);

  // 3. Bass Mud Cleanliness
  const bassCleanScore = clamp(100 - bassMudAccum * 42, 10, 100);

  // 4. Harmonic Cleanliness
  let harmonicCleanScore = 100;
  if (camelotCompat < 0.65) {
    harmonicCleanScore = clamp(100 - harmonicOverlapAccum * (1 - camelotCompat) * 22, 15, 100);
  }
  if (Math.min(fromMir.keyConfidence, toMir.keyConfidence) < 0.45 && harmonicOverlapAccum > 1) {
    harmonicCleanScore -= 14;
  }
  harmonicCleanScore = clamp(harmonicCleanScore, 0, 100);

  // 5. Energy & Mood Coherence
  let energyFlowScore = 92;
  if (silentDropSec > 0.75) {
    energyFlowScore -= (silentDropSec - 0.75) * 35;
  }
  if (
    (blueprint.entryDeckB.riserIntensity > 0.1 ||
      blueprint.exitDeckA.rhythmMod === 'stutter_roll') &&
    energyDelta < 0.08
  ) {
    energyFlowScore -= 28;
  }
  if (blueprint.exitDeckA.filterKind === 'lpf_dive' && energyDelta > 0.16) {
    energyFlowScore -= 14;
  }
  if (blueprint.exitDeckA.filterKind === 'lpf_dive' && energyDelta <= -0.1) {
    energyFlowScore += 6;
  }
  if (
    (blueprint.exitDeckA.rhythmMod === 'stutter_roll' ||
      blueprint.exitDeckA.rhythmMod === 'pulse_gate') &&
    danceAvg < 0.52
  ) {
    energyFlowScore -= 22;
  }
  if (acousticAvg >= 0.58 && blueprint.entryDeckB.riserIntensity > 0) {
    energyFlowScore -= 26;
  }
  energyFlowScore = clamp(energyFlowScore, 10, 100);

  // 6. Window & Cue Realism
  const basePairScore = scoreTransition(
    fromMir,
    toMir,
    pair.outgoingStartSec,
    pair.incomingStartSec,
    Math.min(pair.durationSec, Math.max(2, beatOverlapSec || 6))
  ).totalScore;
  let windowRealismScore = basePairScore;
  if (fromDurationSec >= 45 && pair.durationSec < 6.0) {
    windowRealismScore -= (6.0 - pair.durationSec) * 18;
  } else if (pair.durationSec > 13.8 && pair.bars < 16) {
    windowRealismScore -= (pair.durationSec - 13.8) * 6;
  }
  if (
    hasGrooveCandidate &&
    pair.incomingKind === 'post_silence' &&
    pair.incomingStartSec <= (toMir.cues.introStartSec || 0) + 1.5
  ) {
    windowRealismScore -= 16;
  }
  if (fromDurationSec >= 90 && pair.outgoingStartSec / fromDurationSec < 0.73) {
    windowRealismScore -= 25;
  }
  const phraseFit = clamp(
    (fromMir.endingQuality + toMir.beginningQuality) / 2,
    0,
    1
  );
  windowRealismScore += (phraseFit - 0.5) * 20;
  if (
    pair.incomingKind !== 'post_silence' &&
    pair.incomingStartSec > (toMir.cues.introStartSec || 0) + 1.5
  ) {
    windowRealismScore += 5;
  }
  windowRealismScore = clamp(windowRealismScore, 5, 100);

  // 7. True Novelty via 9D fingerprint Euclidean distance
  const fp = buildFingerprint(blueprint);
  const dist = computeMinFingerprintDistance(fp, recentChoreographies);
  const noveltyScore = clamp(30 + dist * 70, 20, 100);

  // 8. Creativity is rewarded for a good fit, not for stacking effects.
  const avgVoc =
    (sampleVocalProbAt(fromMir, pair.outgoingStartSec) +
      sampleVocalProbAt(toMir, pair.incomingStartSec)) /
    2;
  const effectDensity = [
    blueprint.exitDeckA.filterKind !== 'none',
    blueprint.exitDeckA.echoPeakSend > 0.22,
    blueprint.exitDeckA.reverbPeakSend > 0.14 || blueprint.entryDeckB.reverbBloomSend > 0.1,
    blueprint.exitDeckA.rhythmMod !== 'none',
    blueprint.entryDeckB.filterKind !== 'open',
    blueprint.handoff.airPocketWidth > 0,
    blueprint.entryDeckB.riserIntensity > 0,
    blueprint.entryDeckB.subImpactOnSwap,
  ].filter(Boolean).length;
  const isOverproduced = effectDensity >= 5;
  const vocalEffectPenalty = avgVoc > 0.45 && effectDensity >= 3 ? 16 : 0;
  const organicEffectPenalty = acousticAvg >= 0.58 && effectDensity >= 3 ? 18 : 0;
  const reverbAmount =
    blueprint.exitDeckA.reverbPeakSend + blueprint.entryDeckB.reverbBloomSend * 0.65;
  const reverbAbusePenalty =
    reverbAmount * 34 +
    (reverbAmount > 0.16 ? (reverbAmount - 0.16) * 80 : 0);
  const stackedSpacePenalty =
    blueprint.exitDeckA.echoPeakSend > 0.2 && reverbAmount > 0.1 ? 12 : 0;
  const creativityScore = clamp(
    68 + noveltyScore * 0.16 + phraseFit * 8 - vocalEffectPenalty - organicEffectPenalty -
      (isOverproduced ? (effectDensity - 4) * 16 : 0) -
      reverbAbusePenalty -
      stackedSpacePenalty,
    20,
    95
  );

  // 9. Soft empirical prior from Stage 12 dataset
  const empirical = scoreTransitionCandidateWithModel({
    strategy: blueprint.closestLegacyStrategy,
    diffRatio,
    camelotCompat,
    vocalCollisionProb: clamp(avgVoc, 0, 1),
    energyDelta,
    durationSec: pair.durationSec,
    hasLoop:
      blueprint.exitDeckA.rhythmMod === 'clean_loop' ||
      blueprint.exitDeckA.rhythmMod === 'stutter_roll',
  });
  const empiricalScore = clamp(empirical.probability * 100, 10, 95);

  // Déterministe tiny tie-break from seed + label
  const seedNudge = ((Math.abs(Math.round(seed)) + blueprint.label.length * 7) % 11) * 0.04;

  const totalScore = clamp(
    beatClashScore * 0.24 +
      vocalClearanceScore * 0.22 +
      bassCleanScore * 0.1 +
      harmonicCleanScore * 0.12 +
      energyFlowScore * 0.1 +
      windowRealismScore * 0.12 +
      creativityScore * 0.04 +
      noveltyScore * 0.04 +
      empiricalScore * 0.02 +
      // Les espaces sont une ponctuation rare : le reverb ne doit jamais
      // gagner uniquement parce qu'il colore artificiellement la sortie.
      -reverbAbusePenalty * 0.2 -
      stackedSpacePenalty * 0.16 +
      seedNudge,
    0,
    100
  );

  return {
    fingerprint: fp,
    audit: {
      beatClashScore: Number(beatClashScore.toFixed(1)),
      vocalClearanceScore: Number(vocalClearanceScore.toFixed(1)),
      bassCleanScore: Number(bassCleanScore.toFixed(1)),
      harmonicCleanScore: Number(harmonicCleanScore.toFixed(1)),
      energyFlowScore: Number(energyFlowScore.toFixed(1)),
      windowRealismScore: Number(windowRealismScore.toFixed(1)),
      creativityScore: Number(creativityScore.toFixed(1)),
      noveltyScore: Number(noveltyScore.toFixed(1)),
      empiricalScore: Number(empiricalScore.toFixed(1)),
      totalScore: Number(totalScore.toFixed(2)),
    },
  };
}

export interface ComposeAndAuditionParams {
  readonly fromMir: FullMirProfile;
  readonly toMir: FullMirProfile;
  readonly pairs: readonly AlignedPairCandidate[];
  readonly fromDurationSec: number;
  readonly toDurationSec: number;
  readonly cleanLoop?: LoopWindow;
  readonly recentChoreographies?: readonly (readonly number[])[];
  readonly seed?: number;
}

export interface ComposedTransitionResult {
  readonly pair: AlignedPairCandidate;
  readonly choreography: TransitionChoreography;
  readonly loopWindow?: LoopWindow;
  readonly targetPlaybackRate: number;
}

function buildDynamicBlueprint(params: {
  readonly mode: ChoreographyHandoffMode;
  readonly rng: () => number;
  readonly canLoop: boolean;
  readonly canStutter: boolean;
  readonly isClub: boolean;
  readonly danceAvg: number;
  readonly energyDelta: number;
  readonly camelotCompat: number;
  readonly diffRatio: number;
  readonly vocalBias: number;
  readonly context: LiveCompositionContext;
}): ChoreographyBlueprint {
  const {
    mode,
    rng,
    canLoop,
    canStutter,
    isClub,
    danceAvg,
    energyDelta,
    camelotCompat,
    diffRatio,
    vocalBias,
    context,
  } = params;

  const {
    spectralDelta,
    timbreDistance,
    harmonicDistance,
    onsetDensity,
    vocalDensity,
    phraseStrength,
    featureConfidence,
    acousticAvg,
    dynamicAvg,
    keyConfidence,
    bpmConfidence,
    fromEndEnergy,
    toStartEnergy,
    hasSilencePocket,
    sectionContrast,
  } = context;

  // Les paramètres partent de la paire réelle, puis sont mutés autour de ce point
  // d'équilibre. Le hasard ne choisit plus un preset : il explore une variante locale.
  const phraseBias = (1 - phraseStrength) * 0.06;
  const energyBias = (toStartEnergy - fromEndEnergy) * 0.08;
  const swapBase =
    mode === 'beatmatched_sculpt' || mode === 'tempo_bridge_morph'
      ? 0.48
      : 0.44 + sectionContrast * 0.03;
  const swapPoint = Number(
    clamp(swapBase + phraseBias + energyBias + (rng() - 0.5) * 0.1, 0.34, 0.66).toFixed(2)
  );
  const inStartProgress =
    mode === 'beatmatched_sculpt' || mode === 'tempo_bridge_morph'
      ? 0
      : Number(clamp(swapPoint - 0.04, 0.34, 0.56).toFixed(2));
  const crossWidth = Number(
    clamp(
      0.1 + phraseStrength * 0.16 + clamp(dynamicAvg / 16, 0, 1) * 0.06 +
        sectionContrast * 0.04 + (rng() - 0.5) * 0.08,
      mode === 'beatmatched_sculpt' || mode === 'tempo_bridge_morph' ? 0.16 : 0.1,
      mode === 'beatmatched_sculpt' || mode === 'tempo_bridge_morph' ? 0.36 : 0.24
    ).toFixed(2)
  );
  const airPocketWidth: 0 | 0.05 | 0.07 =
    mode === 'air_pocket_drop' && (hasSilencePocket || phraseStrength < 0.42)
      ? rng() > 0.55
        ? 0.07
        : 0.05
      : 0;

  const filterChoices: readonly ExitFilterKind[] =
    energyDelta <= -0.08 || fromEndEnergy > toStartEnergy + 0.12
      ? ['lpf_dive', 'hpf_rise', 'none', 'bandpass_thin']
      : vocalBias >= 0.48
        ? ['hpf_rise', 'bandpass_thin', 'none']
        : spectralDelta > 0.45 || timbreDistance > 0.42
          ? ['bandpass_thin', 'hpf_rise', 'lpf_dive', 'none']
          : ['hpf_rise', 'none', 'lpf_dive', 'bandpass_thin'];
  const filterKind = pick(filterChoices, rng);
  const filterPeakHz =
    filterKind === 'hpf_rise'
      ? Math.round(950 + rng() * 1450)
      : filterKind === 'lpf_dive'
        ? Math.round(420 + rng() * 780)
        : filterKind === 'bandpass_thin'
          ? Math.round(2200 + rng() * 1500)
          : 20000;
  const filterQ = Number(
    (0.707 + (filterKind === 'none' ? 0 : 0.9 + featureConfidence * 1.4 + rng() * 0.8)).toFixed(2)
  );

  const echoDivisions: readonly (0.25 | 0.375 | 0.5 | 0.75)[] = [
    0.25, 0.375, 0.5, 0.75,
  ];
  const echoDivision = pick(echoDivisions, rng);
  const needsSpace =
    mode === 'space_handoff' ||
    mode === 'air_pocket_drop' ||
    camelotCompat < 0.65 ||
    spectralDelta > 0.5 ||
    harmonicDistance > 0.36 ||
    sectionContrast > 0.34;
  const spaceAmount = clamp(
    (needsSpace ? 0.08 : 0.015) +
      (1 - phraseStrength) * 0.08 +
      (1 - keyConfidence) * 0.06 +
      timbreDistance * 0.05,
    0.01,
    needsSpace ? 0.26 : 0.1
  );
  const echoPeakSend = Number(
    clamp(spaceAmount + rng() * 0.08, 0.01, needsSpace ? 0.28 : 0.1).toFixed(2)
  );
  const echoFeedback = Number(
    clamp(0.24 + featureConfidence * 0.14 + rng() * 0.1, 0.2, 0.48).toFixed(2)
  );
  const reverbNeeded =
    (hasSilencePocket || mode === 'space_handoff') &&
    (harmonicDistance > 0.32 || sectionContrast > 0.42 || acousticAvg > 0.58) &&
    vocalBias < 0.42;
  const reverbPeakSend = Number(
    reverbNeeded
      ? clamp(
          0.03 +
            (1 - clamp(dynamicAvg / 16, 0, 1)) * 0.08 +
            (1 - phraseStrength) * 0.05 +
            rng() * 0.06,
          0.02,
          0.22
        )
      : 0
  );

  let rhythmMod: ExitRhythmMod = 'none';
  if (
    canLoop &&
    vocalBias < 0.28 &&
    phraseStrength < 0.62 &&
    onsetDensity < 0.62 &&
    rng() > 0.68
  ) {
    rhythmMod = 'clean_loop';
  } else if (
    canStutter &&
    energyDelta >= 0.16 &&
    vocalBias < 0.28 &&
    danceAvg >= 0.68 &&
    onsetDensity >= 0.28 &&
    rng() > 0.78
  ) {
    rhythmMod = 'stutter_roll';
  } else if (
    isClub &&
    energyDelta >= 0.08 &&
    vocalBias < 0.3 &&
    vocalDensity < 0.3 &&
    featureConfidence >= 0.65 &&
    rng() > 0.9
  ) {
    rhythmMod = 'pulse_gate';
  }

  let pitchMod: ExitPitchMod = 'locked';
  if (mode === 'tempo_bridge_morph') {
    pitchMod = 'tempo_bridge';
  } else if (
    diffRatio > 0.12 &&
    isClub &&
    energyDelta <= -0.08 &&
    vocalBias < 0.28 &&
    bpmConfidence >= 0.65 &&
    rng() > 0.9
  ) {
    pitchMod = 'soft_brake';
  }

  const entryChoices: readonly EntryFilterKind[] =
    camelotCompat < 0.65 ||
    energyDelta <= -0.08 ||
    vocalBias >= 0.48 ||
    vocalDensity >= 0.52
      ? ['lpf_bloom', 'hpf_settle', 'open']
      : ['lpf_bloom', 'hpf_settle', 'open', 'radio_unveil'];
  const entryFilterKind = pick(entryChoices, rng);
  const filterStartHz =
    entryFilterKind === 'lpf_bloom'
      ? Math.round(900 + rng() * 1400)
      : entryFilterKind === 'hpf_settle'
        ? Math.round(220 + rng() * 320)
        : 2400;

  const riserIntensity =
    energyDelta >= 0.18 &&
    isClub &&
    mode === 'air_pocket_drop' &&
    vocalBias < 0.25 &&
    featureConfidence >= 0.62 &&
    rng() > 0.78
      ? Number((0.18 + rng() * 0.18).toFixed(2))
      : 0;
  const subImpactOnSwap =
    isClub && airPocketWidth > 0 && energyDelta >= 0.18 && vocalBias < 0.25 && rng() > 0.72;

  const closestLegacyStrategy: TransitionType =
    mode === 'tempo_bridge_morph'
      ? 'tempo_bridge'
      : rhythmMod === 'clean_loop'
        ? 'loop_transition'
        : rhythmMod === 'stutter_roll'
          ? 'stutter_drop'
          : mode === 'beatmatched_sculpt'
            ? filterKind === 'hpf_rise' && echoPeakSend < 0.32
              ? 'filter_sweep'
              : 'beatmatch_blend'
            : filterKind === 'lpf_dive' && energyDelta <= -0.1
              ? 'energy_drop'
              : reverbNeeded && reverbPeakSend >= 0.16 && echoPeakSend < 0.22
                ? 'reverb_tail'
                : 'echo_out';

  const filterLabel =
    filterKind === 'hpf_rise'
      ? `HPF ${Math.round(filterPeakHz / 100) / 10}kHz`
      : filterKind === 'lpf_dive'
        ? `LPF ${filterPeakHz}Hz`
        : filterKind === 'bandpass_thin'
          ? 'Bandpass sculpté'
          : 'Sans filtre';
  const divLabel =
    echoDivision === 0.25
      ? '1/4'
      : echoDivision === 0.375
        ? '3/8'
        : echoDivision === 0.5
          ? '1/2'
          : '3/4';
  const spaceLabel =
    echoPeakSend >= 0.22
      ? `Écho ${divLabel}`
      : reverbPeakSend >= 0.16
        ? 'Reverb Velours'
        : 'Espace sec';
  const rhythmLabel =
    rhythmMod === 'clean_loop'
      ? ' + Boucle'
      : rhythmMod === 'stutter_roll'
        ? ' + Stutter'
        : rhythmMod === 'pulse_gate'
          ? ' + Gate'
          : '';
  const swapLabel =
    airPocketWidth > 0
      ? 'Poche d’air'
      : mode === 'tempo_bridge_morph'
        ? 'Pont Tempo'
        : mode === 'beatmatched_sculpt'
          ? 'Calé BPM'
          : 'Espace';
  const entryLabel =
    entryFilterKind === 'lpf_bloom'
      ? 'LPF Bloom B'
      : entryFilterKind === 'hpf_settle'
        ? 'HPF Settle B'
        : entryFilterKind === 'radio_unveil'
          ? 'Radio Unveil B'
          : 'Groove Direct B';

  return {
    label: `${filterLabel} + ${spaceLabel}${rhythmLabel} → ${swapLabel} → ${entryLabel}`,
    closestLegacyStrategy,
    handoff: {
      mode,
      swapPoint,
      inStartProgress,
      crossWidth,
      airPocketWidth,
    },
    exitDeckA: {
      filterKind,
      filterPeakHz,
      filterQ,
      lowCutDb: mode === 'beatmatched_sculpt' ? -13 : -10,
      midCarveDb: vocalBias > 0.4 ? -10 : -7,
      highRollDb: -5,
      echoPeakSend,
      echoFeedback,
      echoDivision,
      reverbPeakSend,
      rhythmMod,
      gateBeats: rng() > 0.5 ? 0.25 : 0.5,
      pitchMod,
    },
    entryDeckB: {
      filterKind: entryFilterKind,
      filterStartHz,
      filterQ: Number((0.9 + rng() * 1.4).toFixed(2)),
      lowIntroDb: mode === 'beatmatched_sculpt' || mode === 'tempo_bridge_morph' ? -13 : -6,
      midIntroDb: vocalBias > 0.4 ? -9 : -6,
      reverbBloomSend: reverbNeeded
        ? Number(clamp(0.03 + reverbPeakSend * 0.45 + rng() * 0.05, 0.02, 0.16).toFixed(2))
        : 0,
      riserIntensity,
      subImpactOnSwap,
    },
  };
}

function buildLiveCompositionContext(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  pair: AlignedPairCandidate
): LiveCompositionContext {
  const fromCentroid = Math.max(40, fromMir.spectralCentroidHz);
  const toCentroid = Math.max(40, toMir.spectralCentroidHz);
  const spectralDelta = clamp(
    Math.abs(Math.log((toCentroid + 1) / (fromCentroid + 1))) / Math.log(3),
    0,
    1
  );
  const fromEndEnergy = sampleEnergyAt(fromMir, pair.outgoingStartSec);
  const toStartEnergy = sampleEnergyAt(toMir, pair.incomingStartSec);
  const fromSection = sampleSectionAt(fromMir, pair.outgoingStartSec);
  const toSection = sampleSectionAt(toMir, pair.incomingStartSec);
  const sectionContrast = clamp(
    Math.abs(
      (fromSection?.avgEnergy ?? fromEndEnergy) -
        (toSection?.avgEnergy ?? toStartEnergy)
    ) + (fromSection?.label === toSection?.label ? 0 : 0.1),
    0,
    1
  );
  const fromVocal = sampleVocalProbAt(fromMir, pair.outgoingStartSec);
  const toVocal = sampleVocalProbAt(toMir, pair.incomingStartSec);
  const vocalDensity = clamp(
    (fromVocal + toVocal +
      fromMir.vocals.overallVocalRatio +
      toMir.vocals.overallVocalRatio +
      (fromSection?.vocalDensity ?? fromVocal) +
      (toSection?.vocalDensity ?? toVocal)) /
      6,
    0,
    1
  );
  const durationSec = Math.max(1, pair.durationSec);
  const onsetDensity = clamp(
    (countOnsetsInWindow(fromMir, pair.outgoingStartSec, durationSec) +
      countOnsetsInWindow(toMir, pair.incomingStartSec, durationSec)) /
      durationSec /
      3,
    0,
    1
  );
  const hasSilencePocket =
    fromMir.silenceRegions.some(
      (region) =>
        region.endSec >= pair.outgoingStartSec - 0.75 &&
        region.startSec <= pair.outgoingStartSec + pair.durationSec
    ) ||
    toMir.silenceRegions.some(
      (region) =>
        region.endSec >= pair.incomingStartSec - 0.75 &&
        region.startSec <= pair.incomingStartSec + pair.durationSec
    );

  return {
    spectralDelta,
    timbreDistance: normalizedVectorDistance(fromMir.mfccMean, toMir.mfccMean, 28),
    harmonicDistance: normalizedVectorDistance(fromMir.chromaMean, toMir.chromaMean, 0.45),
    onsetDensity,
    vocalDensity,
    phraseStrength: clamp(
      (fromMir.endingQuality + toMir.beginningQuality) / 2,
      0,
      1
    ),
    featureConfidence: clamp(
      (fromMir.bpmConfidence + toMir.bpmConfidence + fromMir.keyConfidence + toMir.keyConfidence) /
        4,
      0,
      1
    ),
    acousticAvg: (fromMir.acousticness + toMir.acousticness) / 2,
    dynamicAvg:
      (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2,
    keyConfidence: clamp((fromMir.keyConfidence + toMir.keyConfidence) / 2, 0, 1),
    bpmConfidence: clamp((fromMir.bpmConfidence + toMir.bpmConfidence) / 2, 0, 1),
    fromEndEnergy,
    toStartEnergy,
    hasSilencePocket,
    sectionContrast,
  };
}

/**
 * Invente 28 à 36 chorégraphies sur-mesure à partir des paramètres réels de A & B,
 * les simule toutes sur la timeline, élimine tout clash et retient la meilleure création.
 */
export function composeAndAuditionTransition(
  params: ComposeAndAuditionParams
): ComposedTransitionResult {
  const {
    fromMir,
    toMir,
    pairs,
    fromDurationSec,
    toDurationSec,
    cleanLoop,
    recentChoreographies = [],
    seed = 1,
  } = params;

  const { diffRatio } = computeOctaveFoldedMatch(fromMir.bpm, toMir.bpm);
  const camelotCompat = computeCamelotCompatibility(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const energyDelta = toMir.emotionalEnergy - fromMir.emotionalEnergy;
  const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const isClub = danceAvg >= 0.54 && acousticAvg < 0.48;
  const bpmBeatmatchCompatible =
    diffRatio <= 0.06 && fromMir.bpmConfidence >= 0.18 && toMir.bpmConfidence >= 0.18;
  const tempoBridgeEligible =
    diffRatio > 0.06 &&
    diffRatio <= 0.12 &&
    fromMir.bpmConfidence >= 0.18 &&
    toMir.bpmConfidence >= 0.18 &&
    acousticAvg < 0.52 &&
    danceAvg >= 0.45 &&
    camelotCompat >= 0.65;

  const toIntro = clamp(toMir.cues.introStartSec, 0, Math.max(0, toDurationSec - 4));
  const hasGrooveCandidate = pairs.some(
    (p) => p.incomingKind !== 'post_silence' && p.incomingStartSec > toIntro + 1.5
  );

  // Filtrer d'abord les paires à fenêtre réaliste (>= 6 s et <= 14 s sauf vrai 16 bars instrumental)
  const healthyPairs = pairs.filter((p) => {
    if (fromDurationSec >= 45 && p.durationSec < 8.0) return false;
    if (p.bars >= 16) return bpmBeatmatchCompatible && p.durationSec <= 40;
    return p.durationSec <= 14.5;
  });
  const groovePairs = healthyPairs.filter(
    (p) => p.incomingKind !== 'post_silence' && p.incomingStartSec > toIntro + 1.5
  );
  const pairPool = (
    groovePairs.length > 0 ? groovePairs : healthyPairs.length > 0 ? healthyPairs : pairs
  ).slice(0, 12);

  const modes: ChoreographyHandoffMode[] = [];
  if (bpmBeatmatchCompatible) {
    modes.push('beatmatched_sculpt', 'clean_phrase_handover', 'space_handoff');
  } else if (tempoBridgeEligible) {
    modes.push('tempo_bridge_morph', 'space_handoff', 'air_pocket_drop');
  } else {
    modes.push('space_handoff', 'air_pocket_drop', 'clean_phrase_handover');
  }

  const rng = mulberry32(seed || 17);
  const candidateCount = 32;

  interface EvaluatedCandidate {
    readonly pair: AlignedPairCandidate;
    readonly blueprint: ChoreographyBlueprint;
    readonly fingerprint: readonly number[];
    readonly audit: ChoreographySimulationAudit;
  }

  const evaluated: EvaluatedCandidate[] = [];

  for (let i = 0; i < candidateCount; i++) {
    const pair = pairPool[
      (i * 7 + Math.floor(rng() * pairPool.length)) % pairPool.length
    ]!;
    const mode = modes[(i + Math.floor(rng() * modes.length)) % modes.length]!;
    const avgVoc =
      (sampleVocalProbAt(fromMir, pair.outgoingStartSec) +
        sampleVocalProbAt(toMir, pair.incomingStartSec)) /
      2;
    const context = buildLiveCompositionContext(fromMir, toMir, pair);

    const blueprint = buildDynamicBlueprint({
      mode,
      rng,
      canLoop: Boolean(cleanLoop) && bpmBeatmatchCompatible,
      canStutter: isClub && energyDelta >= 0.1,
      isClub,
      danceAvg,
      energyDelta,
      camelotCompat,
      diffRatio,
      vocalBias: avgVoc,
      context,
    });

    const { fingerprint, audit } = auditChoreographyCandidate({
      blueprint,
      fromMir,
      toMir,
      pair,
      fromDurationSec,
      hasGrooveCandidate,
      diffRatio,
      camelotCompat,
      energyDelta,
      danceAvg,
      acousticAvg,
      recentChoreographies,
      seed: seed + i * 31,
    });

    evaluated.push({ pair, blueprint, fingerprint, audit });
  }

  evaluated.sort((a, b) => b.audit.totalScore - a.audit.totalScore);

  // Le choix final est strictement le meilleur résultat de l'audition. La
  // diversité vient des variantes explorées, jamais d'un tirage qui pourrait
  // remplacer le meilleur mix par un candidat moins bon.
  const winner = evaluated[0]!;

  const topAlternatives: ChoreographyAlternativeSummary[] = [];
  const seenLabels = new Set<string>([winner.blueprint.label]);
  for (const item of evaluated) {
    if (seenLabels.has(item.blueprint.label)) continue;
    seenLabels.add(item.blueprint.label);
    topAlternatives.push({
      label: item.blueprint.label,
      totalScore: item.audit.totalScore,
      durationSec: item.pair.durationSec,
      mode: item.blueprint.handoff.mode,
    });
    if (topAlternatives.length >= 3) break;
  }

  const choreography: TransitionChoreography = {
    id: `chor_${(seed >>> 0).toString(16)}_${Math.round(winner.audit.totalScore * 10)}`,
    label: winner.blueprint.label,
    closestLegacyStrategy: winner.blueprint.closestLegacyStrategy,
    handoff: winner.blueprint.handoff,
    exitDeckA: winner.blueprint.exitDeckA,
    entryDeckB: winner.blueprint.entryDeckB,
    fingerprint: winner.fingerprint,
    candidatesEvaluated: evaluated.length,
    audit: winner.audit,
    topAlternatives,
  };

  const usesLoop =
    winner.blueprint.exitDeckA.rhythmMod === 'clean_loop' ||
    winner.blueprint.exitDeckA.rhythmMod === 'stutter_roll';
  const loopWindow: LoopWindow | undefined = usesLoop
    ? cleanLoop ??
      (winner.blueprint.exitDeckA.rhythmMod === 'stutter_roll'
        ? {
            startSec: winner.pair.outgoingStartSec,
            endSec: Number(
              (winner.pair.outgoingStartSec + Math.max(1.2, Math.min(3.2, fromMir.barSec || 2))).toFixed(2)
            ),
          }
        : undefined)
    : undefined;

  const targetPlaybackRate =
    choreography.closestLegacyStrategy === 'tempo_bridge'
      ? Number(clamp(Math.sqrt(winner.pair.targetPlaybackRate), 0.944, 1.058).toFixed(4))
      : bpmBeatmatchCompatible
        ? winner.pair.targetPlaybackRate
        : 1;

  return {
    pair: winner.pair,
    choreography,
    loopWindow,
    targetPlaybackRate,
  };
}
