import {
  computeCamelotCompatibility,
  computeRequiredSemitoneShift,
} from '../mir/harmony';
import {
  analyzeVocalCollision,
  estimateVocalCollisionProbability,
} from '../mir/vocalDetector';
import { summarizePlanEffects } from '../djCommands';
import type {
  AutoMixDecision,
  CreativeRecipe,
  DeckId,
  FullMirProfile,
  LoopWindow,
  TransitionPlan,
  TransitionType,
} from '../types';
import { predictBestTransition } from './mlPredictor';
import { getEligibleStrategies, getStrategySpec } from './strategyRegistry';
import { generateAlignedPairCandidates } from './transitionCandidates';
import { computeOctaveFoldedMatch, scoreTransition } from './transitionScorer';

export interface DecideAutoMixOptions {
  readonly fromTrackId?: string;
  readonly toTrackId?: string;
  readonly fromDeck?: DeckId;
  readonly toDeck?: DeckId;
  readonly seed?: number;
  readonly forceSafe?: boolean;
  readonly lockedStrategy?: TransitionType | null;
}

function getDeferredProgressForPlan(strategy: TransitionType): number {
  if (strategy === 'echo_out') return 0.38;
  if (strategy === 'wash_out' || strategy === 'echo_freeze_throw') return 0.48;
  if (strategy === 'instant_cut') return 0.5;
  if (strategy === 'vinyl_brake') return 0.52;
  if (strategy === 'riser_drop' || strategy === 'rhythmic_gate') return 0.54;
  if (strategy === 'backspin_cut') return 0.56;
  if (strategy === 'half_time_drop') return 0.58;
  if (strategy === 'stutter_drop') return 0.66;
  return 0;
}

/** Limite stricte de variation de tempo sans artefact audible (±6 %) */
export const MAX_BEATMATCH_RATIO = 0.06;
/** Écart max pour activer un pont de tempo dual-deck sans dépasser ±6 % par platine */
export const TEMPO_BRIDGE_MAX_RATIO = 0.14;

function isImpactStrategy(type: TransitionType): boolean {
  return (
    type === 'wash_out' ||
    type === 'vinyl_brake' ||
    type === 'stutter_drop' ||
    type === 'riser_drop' ||
    type === 'rhythmic_gate' ||
    type === 'half_time_drop' ||
    type === 'backspin_cut' ||
    type === 'echo_freeze_throw'
  );
}

/**
 * Sélectionne une stratégie sans jamais réutiliser celles présentes dans `recentStrategies` (10 coups).
 * Si tout le répertoire a été consommé, applique une rotation LRU (la plus ancienne en premier).
 */
function pickCreativeAlternative(
  candidates: readonly TransitionType[],
  recentStrategies: readonly TransitionType[],
  rotateOffset = 0
): TransitionType {
  if (candidates.length === 0) return 'riser_drop';
  const fresh = candidates.filter((c) => !recentStrategies.includes(c));
  if (fresh.length > 0) {
    return fresh[Math.abs(rotateOffset) % fresh.length] ?? fresh[0]!;
  }
  let oldestCand = candidates[0]!;
  let oldestRank = -1;
  for (const cand of candidates) {
    const idx = recentStrategies.indexOf(cand);
    if (idx > oldestRank) {
      oldestRank = idx;
      oldestCand = cand;
    }
  }
  return oldestCand;
}

function findStutterAnchor(
  fromMir: FullMirProfile,
  anchorSec: number,
  fromBarSec: number,
  outroEndSec: number
): LoopWindow {
  const cleanInst = findBestInstrumentalLoopWindow(
    fromMir,
    anchorSec,
    fromBarSec,
    outroEndSec
  );
  if (cleanInst) return cleanInst;
  const safeBar = Math.max(1.2, Math.min(3.5, fromBarSec));
  const k = Math.max(
    0,
    Math.round((anchorSec - fromMir.firstBeatSec) / safeBar)
  );
  const maxStart = Math.max(fromMir.firstBeatSec, outroEndSec - safeBar - 0.5);
  const startSec = Number(
    clamp(fromMir.firstBeatSec + k * safeBar, 0, maxStart).toFixed(2)
  );
  return {
    startSec,
    endSec: Number((startSec + safeBar).toFixed(2)),
  };
}

function pickImpactEntryPoint(
  toMir: FullMirProfile,
  toDurationSec: number,
  maxSkipSec = 22
): number {
  const maxSafe = Math.max(0, toDurationSec - 4);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxSafe);
  const maxSkip = Math.max(toIntro, Math.min(maxSafe, maxSkipSec));

  if (toMir.cues.mixInSec > toIntro + 0.5 && toMir.cues.mixInSec <= maxSkip) {
    return Number(toMir.cues.mixInSec.toFixed(2));
  }
  if (toMir.cues.dropSec > toIntro + 1.5 && toMir.cues.dropSec <= Math.min(24, maxSkip + 2)) {
    return Number(Math.min(maxSkip, toMir.cues.dropSec).toFixed(2));
  }

  const curve = toMir.energyCurve;
  if (curve.length >= 4 && toMir.barSec > 0.4) {
    let bodySum = 0;
    const bodyLo = Math.floor(curve.length * 0.2);
    const bodyHi = Math.max(bodyLo + 1, Math.floor(curve.length * 0.75));
    for (let i = bodyLo; i < bodyHi; i++) bodySum += curve[i] ?? 0.5;
    const bodyAvg = bodySum / Math.max(1, bodyHi - bodyLo);
    const bar0Energy = curve[0] ?? bodyAvg;
    if (bar0Energy < bodyAvg * 0.85) {
      for (let i = 1; i < curve.length; i++) {
        const sec = toMir.firstBeatSec + i * toMir.barSec;
        if (sec > maxSkip) break;
        if (sec >= toIntro + 3 && (curve[i] ?? 0) >= bodyAvg * 0.82) {
          return Number(sec.toFixed(2));
        }
      }
    }
  }
  return toIntro;
}

const SIGNATURE_NAMES: Readonly<Record<TransitionType, string>> = {
  beatmatch_blend: 'Beatmatch Blend',
  eq_transition: '3-Band EQ Sculpt',
  filter_sweep: 'Resonant Filter Sweep',
  echo_out: 'Echo-Out Tail',
  reverb_tail: 'Velvet Reverb Tail',
  loop_transition: 'Loop Filter Lock',
  wash_out: 'Wash-Out Dub',
  vinyl_brake: 'Vinyl Brake Slam',
  stutter_drop: 'Stutter Beat-Roll',
  tempo_bridge: 'Dual Tempo Bridge',
  riser_drop: 'Riser + Sub Boom',
  rhythmic_gate: 'Beat Chopper Gate',
  half_time_drop: 'Half-Time Dive',
  backspin_cut: 'Backspin Pitch-Whip',
  sub_swap_sculpt: 'Radio Teaser Sculpt',
  echo_freeze_throw: 'Dub Freeze 3/8',
  crossfade: 'Equal-Power Blend',
  energy_lift: 'Energy Lift Drop',
  energy_drop: 'Deep Filter Drop',
  instant_cut: 'Snap Cut',
  intro_skip: 'Intro Skip Lock',
  outro_shorten: 'Tight Outro Cut',
  silence_removal: 'Gap Trim',
  no_transition: 'Natural Segue',
};

function composeCreativeRecipe(
  strategy: TransitionType,
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  recentCount: number
): CreativeRecipe {
  const rawHash = Math.abs(
    Math.round(
      fromMir.bpm * 17 +
        toMir.bpm * 31 +
        fromMir.emotionalEnergy * 101 +
        toMir.emotionalEnergy * 137 +
        recentCount * 43
    )
  );
  const filterStyles: readonly CreativeRecipe['filterStyle'][] = [
    'hpf_sweep',
    'lpf_dive',
    'bandpass_radio',
    'dual_scissor',
  ];
  const echoDivisions: readonly CreativeRecipe['echoDivision'][] = [
    0.25, 0.375, 0.5, 0.75,
  ];
  const entryFlavors: readonly CreativeRecipe['entryFlavor'][] = [
    'groove_slam',
    'radio_tease',
    'filter_bloom',
    'sub_impact',
  ];

  const filterStyle =
    strategy === 'half_time_drop' || strategy === 'vinyl_brake'
      ? 'lpf_dive'
      : strategy === 'sub_swap_sculpt'
        ? 'bandpass_radio'
        : (filterStyles[rawHash % filterStyles.length] ?? 'hpf_sweep');
  const echoDivision: CreativeRecipe['echoDivision'] =
    strategy === 'echo_freeze_throw'
      ? 0.375
      : strategy === 'backspin_cut'
        ? 0.25
        : (echoDivisions[(rawHash >> 2) % echoDivisions.length] ?? 0.5);
  const resonanceIntensity = Number((0.72 + ((rawHash % 28) / 100)).toFixed(2));
  const airPocketWidth: CreativeRecipe['airPocketWidth'] =
    strategy === 'riser_drop' ||
    strategy === 'half_time_drop' ||
    strategy === 'echo_freeze_throw'
      ? 0.08
      : strategy === 'wash_out' && rawHash % 2 === 0
        ? 0.05
        : 0;
  const riserIntensity =
    strategy === 'riser_drop'
      ? 0.65
      : strategy === 'wash_out' || strategy === 'stutter_drop' || strategy === 'energy_lift'
        ? Number((0.25 + ((rawHash % 3) * 0.12)).toFixed(2))
        : 0;
  const gateBeats: CreativeRecipe['gateBeats'] = rawHash % 2 === 0 ? 0.25 : 0.5;
  const entryFlavor =
    strategy === 'sub_swap_sculpt'
      ? 'radio_tease'
      : (entryFlavors[(rawHash >> 3) % entryFlavors.length] ?? 'groove_slam');

  const suffix =
    strategy === 'rhythmic_gate'
      ? gateBeats === 0.25
        ? ' 1/16'
        : ' 1/8'
      : airPocketWidth > 0 && strategy === 'wash_out'
        ? ' Air'
        : entryFlavor === 'radio_tease' && strategy !== 'sub_swap_sculpt'
          ? ' + Radio'
          : '';

  return {
    filterStyle,
    echoDivision,
    resonanceIntensity,
    airPocketWidth,
    riserIntensity,
    gateBeats,
    entryFlavor,
    signatureLabel: `${SIGNATURE_NAMES[strategy]}${suffix}`,
  };
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function pickMusicalBars(
  barSec: number,
  targetMinSec: number,
  targetMaxSec: number,
  allowedBars: readonly number[]
): number {
  const safeBar = Math.max(0.5, barSec);
  const targetMid = (targetMinSec + targetMaxSec) / 2;
  let bestBars = allowedBars[0] ?? 4;
  let bestDist = Infinity;

  for (const b of allowedBars) {
    const dur = b * safeBar;
    if (dur >= targetMinSec && dur <= targetMaxSec) {
      return b;
    }
    const dist = Math.abs(dur - targetMid);
    if (dist < bestDist) {
      bestDist = dist;
      bestBars = b;
    }
  }
  return bestBars;
}

function getSectionEnergyAt(mir: FullMirProfile, sec: number): number {
  for (const s of mir.sections) {
    if (sec >= s.startSec && sec <= s.endSec) return s.avgEnergy;
  }
  return mir.emotionalEnergy;
}

function findBestInstrumentalEntryWindow(
  mir: FullMirProfile,
  toDurationSec: number,
  maxSkipSec = 16
): number | null {
  const maxAllowed = Math.min(maxSkipSec, Math.max(0, toDurationSec - 8));
  for (const seg of mir.vocals.segments) {
    if (seg.startSec > maxAllowed) break;
    if (seg.vocalProb < 0.34 && seg.endSec > mir.cues.introStartSec) {
      const candidate = Math.max(seg.startSec, mir.cues.introStartSec);
      if (candidate > maxAllowed) continue;
      const checkEnd = candidate + 6;
      const hitsImmediateVocal = mir.vocals.segments.some(
        (s) => s.endSec > candidate && s.startSec < checkEnd && s.vocalProb >= 0.36
      );
      if (!hitsImmediateVocal) {
        return Number(candidate.toFixed(2));
      }
    }
  }
  return null;
}

/**
 * Cherche la meilleure boucle instrumentale (1 mesure alignée sur la grille)
 * autour de `anchorSec` sur Deck A, en évitant strictement les segments chantés.
 */
export function findBestInstrumentalLoopWindow(
  fromMir: FullMirProfile,
  anchorSec: number,
  fromBarSec: number,
  outroEndSec: number
): LoopWindow | undefined {
  const safeBar = Math.max(1.2, Math.min(3.5, fromBarSec));
  const minStart = Math.max(fromMir.firstBeatSec, anchorSec - 4 * safeBar);
  const maxEnd = Math.min(outroEndSec - 0.5, anchorSec + 4 * safeBar);

  for (const seg of fromMir.vocals.segments) {
    if (seg.vocalProb >= 0.38) continue;
    const overlapStart = Math.max(seg.startSec, minStart);
    const overlapEnd = Math.min(seg.endSec, maxEnd);
    if (overlapEnd - overlapStart < safeBar * 0.92) continue;

    // Aligner la boucle sur la grille de mesures de Deck A
    const k = Math.ceil((overlapStart - fromMir.firstBeatSec) / safeBar);
    const startSec = fromMir.firstBeatSec + k * safeBar;
    const endSec = startSec + safeBar;
    if (endSec <= overlapEnd + 0.15 && endSec <= outroEndSec - 0.3) {
      return {
        startSec: Number(Math.max(0, startSec).toFixed(2)),
        endSec: Number(endSec.toFixed(2)),
      };
    }
  }
  return undefined;
}

/**
 * Évalue plusieurs points d'entrée musicaux sur Deck B (début réel, entrée groove,
 * pré-drop, fenêtre instrumentale) dans une borne stricte `maxSkipSec`
 * pour éviter tout saut profond dans le chant de B.
 */
function pickOptimalEntryPoint(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  mixOutSec: number,
  toDurationSec: number,
  bars: number,
  toBarSec: number,
  overlapSec: number,
  preferDropLead: boolean,
  maxSkipSec: number,
  entryStyle: 'blend' | 'impact' = 'blend'
): { readonly entrySec: number; readonly vocalCollisionProb: number } {
  const maxSafe = Math.max(0, toDurationSec - 4);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxSafe);
  const maxCand = Math.max(toIntro, Math.min(maxSafe, maxSkipSec));
  const toDrop = toMir.cues.dropSec;
  const dropLeadTarget =
    preferDropLead && toDrop > toIntro + 1.5 && toDrop <= 44
      ? clamp(Math.max(toIntro, toDrop - (bars / 2) * toBarSec), toIntro, maxCand)
      : null;

  const candidates = new Set<number>([toIntro]);
  if (toMir.cues.mixInSec >= toIntro && toMir.cues.mixInSec <= maxCand) {
    candidates.add(Number(toMir.cues.mixInSec.toFixed(2)));
  }
  if (dropLeadTarget !== null) {
    candidates.add(Number(dropLeadTarget.toFixed(2)));
  }
  if (entryStyle === 'impact' && toDrop > toIntro + 1.5 && toDrop <= 24 && toDrop <= maxCand) {
    candidates.add(Number(toDrop.toFixed(2)));
  }
  const instEntry = findBestInstrumentalEntryWindow(toMir, toDurationSec, maxCand);
  if (instEntry !== null && instEntry >= toIntro && instEntry <= maxCand) {
    candidates.add(instEntry);
  }

  const evalOverlap = entryStyle === 'impact' ? 2 : overlapSec;
  let bestEntry = toIntro;
  let bestRisk = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    mixOutSec,
    toIntro,
    evalOverlap
  );
  let bestRank = -Infinity;

  for (const cand of candidates) {
    const risk = estimateVocalCollisionProbability(
      fromMir,
      toMir,
      mixOutSec,
      cand,
      evalOverlap
    );
    const score = scoreTransition(fromMir, toMir, mixOutSec, cand, evalOverlap).totalScore;
    const isDropLead =
      dropLeadTarget !== null && Math.abs(cand - dropLeadTarget) < 1.5 && risk < 0.25;
    const isImpactPunch =
      entryStyle === 'impact' &&
      cand > toIntro + 0.5 &&
      risk < 0.35 &&
      ((toMir.cues.mixInSec > toIntro + 0.5 && Math.abs(cand - toMir.cues.mixInSec) < 1.2) ||
        (toDrop > toIntro + 1.5 && toDrop <= 24 && Math.abs(cand - toDrop) < 2));
    const dropBonus = isDropLead ? 11 : isImpactPunch ? 10 : 0;
    const skipPenalty =
      Math.max(0, cand - toIntro) * (entryStyle === 'impact' ? 0.15 : 0.3);
    const rank = score - risk * 50 + dropBonus - skipPenalty;
    if (rank > bestRank) {
      bestRank = rank;
      bestEntry = cand;
      bestRisk = risk;
    }
  }

  return { entrySec: bestEntry, vocalCollisionProb: bestRisk };
}

function resolveBarsForStrategy(
  strategy: TransitionType,
  fromBarSec: number,
  fromDurationSec: number,
  fallbackBars: number
): number {
  const fit = (bars: number): number => {
    if (bars * fromBarSec <= fromDurationSec * 0.42) return bars;
    return Math.max(2, Math.floor((fromDurationSec * 0.42) / Math.max(0.5, fromBarSec)));
  };
  switch (strategy) {
    case 'vinyl_brake':
      return fit(pickMusicalBars(fromBarSec, 4.5, 6.5, [2, 3, 4]));
    case 'backspin_cut':
      return fit(pickMusicalBars(fromBarSec, 5.0, 7.0, [2, 3, 4]));
    case 'echo_freeze_throw':
      return fit(pickMusicalBars(fromBarSec, 6.5, 9.0, [3, 4, 6]));
    case 'stutter_drop':
      return fit(pickMusicalBars(fromBarSec, 7.0, 10.0, [4, 6]));
    case 'rhythmic_gate':
      return fit(pickMusicalBars(fromBarSec, 7.0, 10.0, [4, 6]));
    case 'riser_drop':
      return fit(pickMusicalBars(fromBarSec, 7.5, 10.5, [4, 6]));
    case 'half_time_drop':
      return fit(pickMusicalBars(fromBarSec, 7.5, 10.5, [4, 6]));
    case 'wash_out':
      return fit(pickMusicalBars(fromBarSec, 7.5, 10.0, [4, 6]));
    case 'sub_swap_sculpt':
      return fit(pickMusicalBars(fromBarSec, 10.5, 14.0, [4, 6, 8]));
    case 'tempo_bridge':
      return fit(pickMusicalBars(fromBarSec, 12.5, 17.5, [6, 8, 12]));
    default:
      return fallbackBars;
  }
}

export function decideAutoMixTransition(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  fromDurationSec: number,
  toDurationSec: number,
  recentStrategies: readonly TransitionType[] = [],
  options: DecideAutoMixOptions = {}
): AutoMixDecision {
  const safeFromDuration = Math.max(6, fromDurationSec);
  const safeToDuration = Math.max(6, toDurationSec);
  const fromBarSec =
    fromMir.barSec > 0.4
      ? fromMir.barSec
      : (60 / clamp(fromMir.bpm, 60, 175)) * 4;
  const toBarSec =
    toMir.barSec > 0.4 ? toMir.barSec : (60 / clamp(toMir.bpm, 60, 175)) * 4;

  const { ratio: rawRatio, diffRatio, octaveScale } = computeOctaveFoldedMatch(
    fromMir.bpm,
    toMir.bpm
  );
  const minBpmConf = diffRatio <= 0.025 ? 0.18 : 0.32;
  const bpmBeatmatchCompatible =
    diffRatio <= MAX_BEATMATCH_RATIO &&
    fromMir.bpmConfidence >= minBpmConf &&
    toMir.bpmConfidence >= minBpmConf;

  const camelotCompat = computeCamelotCompatibility(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const rawShift = computeRequiredSemitoneShift(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const semitoneShift: -1 | 0 | 1 = rawShift ?? 0;

  const ml = predictBestTransition(
    fromMir,
    toMir,
    safeFromDuration,
    safeToDuration
  );

  const outroEnd = Math.min(safeFromDuration, fromMir.cues.outroEndSec || safeFromDuration);
  const toIntro = toMir.cues.introStartSec;
  const toDrop = toMir.cues.dropSec;
  const toDropLeadBars = (toDrop - toIntro) / Math.max(0.5, toBarSec);

  const globalEnergyDelta = toMir.emotionalEnergy - fromMir.emotionalEnergy;
  const localEnergyDelta =
    getSectionEnergyAt(toMir, ml.bestMixInSec) -
    getSectionEnergyAt(fromMir, ml.bestMixOutSec);
  const effectiveEnergyDelta = globalEnergyDelta * 0.7 + localEnergyDelta * 0.3;
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const dynamicAvg =
    (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2;

  const candidateOverlapSec = Math.min(16, Math.max(4, 4 * fromBarSec));
  let vocalCollisionProb = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    ml.bestMixOutSec,
    ml.bestMixInSec,
    candidateOverlapSec
  );

  let transitionType: TransitionType = ml.preferredType;
  let bars = 8;
  let entrySec = ml.bestMixInSec;
  let reason = 'Transition adaptative AutoMix';
  let loopWindow: LoopWindow | undefined;
  const explanation: string[] = [];

  // 1. Classique / acoustique très dynamique : respecter les respirations sans fondu forcé
  if (acousticAvg >= 0.72 && dynamicAvg >= 12 && !bpmBeatmatchCompatible) {
    if (toIntro >= 1.2) {
      transitionType = 'silence_removal';
      bars = 1;
      entrySec = toIntro;
      reason = 'Suppression de silence entre œuvres acoustiques';
    } else {
      transitionType = 'no_transition';
      bars = 1;
      entrySec = toIntro;
      reason = 'Enchaînement naturel sans superposition (dynamique classique)';
    }
  } else if (toIntro >= 4.0 && !bpmBeatmatchCompatible && diffRatio > 0.1) {
    transitionType = 'silence_removal';
    bars = 2;
    entrySec = toIntro;
    reason = 'Coupe d’un long silence d’intro (> 4 s)';
  } else if (bpmBeatmatchCompatible) {
    // 2. Cas rythmique beatmatchable (écart <= ±6 %)
    const maxBeatmatchSkip = Math.min(20, safeToDuration * 0.14);
    const probe16Entry =
      toDrop > toIntro + 1.5 && toDrop <= 44
        ? clamp(Math.max(toIntro, toDrop - 8 * toBarSec), toIntro, maxBeatmatchSkip)
        : toIntro;
    const probe16Risk = estimateVocalCollisionProbability(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      probe16Entry,
      16 * fromBarSec
    );
    const can16Bars =
      safeFromDuration >= 90 &&
      16 * fromBarSec <= safeFromDuration * 0.42 &&
      toDropLeadBars >= 6.5 &&
      toDrop <= 44 &&
      probe16Risk <= 0.18;
    const adaptiveBars = pickMusicalBars(fromBarSec, 13.5, 20, [4, 6, 8, 12]);
    bars = can16Bars
      ? 16
      : adaptiveBars * fromBarSec <= safeFromDuration * 0.42
        ? adaptiveBars
        : 4;

    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bars,
      toBarSec,
      bars * fromBarSec,
      true,
      maxBeatmatchSkip
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (vocalCollisionProb > 0.34) {
      // Collision vocale détectée : rotation créative sans répétition
      const cleanLoop = findBestInstrumentalLoopWindow(
        fromMir,
        ml.bestMixOutSec,
        fromBarSec,
        outroEnd
      );
      const rotate = Math.round(fromMir.bpm + toMir.bpm) + recentStrategies.length;
      const vocalPool: TransitionType[] = [
        ...(cleanLoop ? (['loop_transition'] as const) : []),
        'riser_drop',
        'sub_swap_sculpt',
        'echo_freeze_throw',
        'rhythmic_gate',
        'stutter_drop',
        'wash_out',
        'backspin_cut',
      ];
      transitionType = pickCreativeAlternative(vocalPool, recentStrategies, rotate);
      if (transitionType === 'loop_transition' && cleanLoop) {
        bars = pickMusicalBars(fromBarSec, 10.5, 14, [4, 6, 8]);
        loopWindow = cleanLoop;
        reason = 'Boucle instrumentale filtrée anti-collision vocale';
      } else {
        bars = resolveBarsForStrategy(transitionType, fromBarSec, safeFromDuration, bars);
        if (transitionType === 'stutter_drop') {
          loopWindow = findStutterAnchor(fromMir, ml.bestMixOutSec, fromBarSec, outroEnd);
        }
        if (isImpactStrategy(transitionType)) {
          entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxBeatmatchSkip);
        }
        reason = `${SIGNATURE_NAMES[transitionType]} anti-collision vocale`;
      }
    } else if (effectiveEnergyDelta >= 0.24 && globalEnergyDelta >= 0.18) {
      transitionType = 'energy_lift';
      bars = Math.min(bars, 8);
      reason = 'Montée progressive vers morceau plus énergique';
    } else if (effectiveEnergyDelta <= -0.24 && globalEnergyDelta <= -0.18) {
      transitionType = 'energy_drop';
      bars = Math.min(bars, 8);
      reason = 'Transition filtrée vers ambiance plus calme';
    } else if (
      diffRatio <= 0.05 &&
      camelotCompat >= 0.65 &&
      vocalCollisionProb <= 0.34
    ) {
      if (
        recentStrategies[0] === 'beatmatch_blend' &&
        recentStrategies[1] === 'beatmatch_blend'
      ) {
        transitionType = pickCreativeAlternative(
          ['sub_swap_sculpt', 'filter_sweep', 'loop_transition', 'rhythmic_gate'],
          recentStrategies
        );
        bars = resolveBarsForStrategy(
          transitionType,
          fromBarSec,
          safeFromDuration,
          pickMusicalBars(fromBarSec, 11, 15, [4, 6, 8])
        );
        reason = `Variation DJ créative : ${SIGNATURE_NAMES[transitionType]}`;
      } else {
        transitionType = 'beatmatch_blend';
        reason = can16Bars
          ? 'Mix 16 mesures calé sur le Drop'
          : 'Mix harmonique calé au tempo (±5 %)';
      }
    } else if (fromMir.endingQuality < 0.45) {
      transitionType = 'outro_shorten';
      bars = pickMusicalBars(fromBarSec, 10.5, 14, [4, 6, 8]);
      reason = 'Raccourcissement d’outro mou + bascule rythmique';
    } else if (entrySec > toIntro + 3 && entrySec <= 18 && camelotCompat >= 0.5) {
      transitionType = 'intro_skip';
      bars = Math.min(bars, 8);
      reason = 'Saut d’intro + entrée instrumentale calée au tempo';
    } else {
      bars = pickMusicalBars(fromBarSec, 11.5, 16, [4, 6, 8]);
      transitionType = pickCreativeAlternative(
        [
          'filter_sweep',
          'sub_swap_sculpt',
          'riser_drop',
          'rhythmic_gate',
          'wash_out',
          'echo_freeze_throw',
          'eq_transition',
        ],
        recentStrategies
      );
      bars = resolveBarsForStrategy(transitionType, fromBarSec, safeFromDuration, bars);
      if (isImpactStrategy(transitionType)) {
        entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxBeatmatchSkip);
      }
      reason = `${SIGNATURE_NAMES[transitionType]} harmonique en phase`;
    }
  } else if (
    diffRatio > MAX_BEATMATCH_RATIO &&
    diffRatio <= TEMPO_BRIDGE_MAX_RATIO &&
    fromMir.bpmConfidence >= 0.15 &&
    toMir.bpmConfidence >= 0.15 &&
    acousticAvg < 0.55
  ) {
    // 3. Pont de tempo créatif dual-deck (6 % < écart <= 14 %) façon Apple Music AutoMix
    const maxBridgeSkip = Math.min(20, safeToDuration * 0.16);
    const bridgeBars = resolveBarsForStrategy('tempo_bridge', fromBarSec, safeFromDuration, 8);
    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bridgeBars,
      toBarSec,
      bridgeBars * fromBarSec,
      false,
      maxBridgeSkip
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    const bridgePool: TransitionType[] =
      vocalCollisionProb <= 0.38
        ? [
            'tempo_bridge',
            'sub_swap_sculpt',
            'riser_drop',
            'rhythmic_gate',
            'stutter_drop',
            'half_time_drop',
            'wash_out',
            'backspin_cut',
          ]
        : [
            'riser_drop',
            'sub_swap_sculpt',
            'rhythmic_gate',
            'echo_freeze_throw',
            'stutter_drop',
            'half_time_drop',
            'wash_out',
            'backspin_cut',
          ];

    transitionType = pickCreativeAlternative(bridgePool, recentStrategies);
    bars = resolveBarsForStrategy(transitionType, fromBarSec, safeFromDuration, bridgeBars);
    if (transitionType === 'stutter_drop') {
      loopWindow = findStutterAnchor(fromMir, ml.bestMixOutSec, fromBarSec, outroEnd);
    }
    if (isImpactStrategy(transitionType)) {
      entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxBridgeSkip);
    }
    reason = `${SIGNATURE_NAMES[transitionType]} sur écart tempo ${(diffRatio * 100).toFixed(1)} %`;
  } else {
    // 4. Tempos éloignés (> 14 %) : innovation DJ à chaque transition + vraie entrée groove sur B
    const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
    const baseBars =
      safeFromDuration >= 90
        ? pickMusicalBars(fromBarSec, 9.5, 13, [4, 6, 8])
        : 4;
    const maxImpactSkip = Math.min(22, safeToDuration * 0.18);
    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      baseBars,
      toBarSec,
      Math.max(8, baseBars * fromBarSec),
      false,
      Math.min(toIntro + 10, 12)
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (acousticAvg >= 0.5 || (dynamicAvg >= 12 && danceAvg < 0.5)) {
      transitionType = 'reverb_tail';
      bars = baseBars;
      reason = 'Fondu égal-puissance avec réverbération chaleureuse (tempos indépendants)';
    } else if (effectiveEnergyDelta <= -0.24 && globalEnergyDelta <= -0.18) {
      transitionType = pickCreativeAlternative(
        ['energy_drop', 'half_time_drop', 'echo_freeze_throw', 'wash_out'],
        recentStrategies
      );
      bars = resolveBarsForStrategy(transitionType, fromBarSec, safeFromDuration, baseBars);
      if (isImpactStrategy(transitionType)) {
        entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxImpactSkip);
      }
      reason = `${SIGNATURE_NAMES[transitionType]} vers ambiance plus calme`;
    } else {
      const rotate =
        Math.round(fromMir.bpm * 3 + toMir.bpm * 5) + recentStrategies.length;
      const shockPool: TransitionType[] =
        vocalCollisionProb > 0.42
          ? [
              'riser_drop',
              'echo_freeze_throw',
              'rhythmic_gate',
              'half_time_drop',
              'backspin_cut',
              'stutter_drop',
              'wash_out',
              'vinyl_brake',
            ]
          : effectiveEnergyDelta >= 0.14
            ? [
                'stutter_drop',
                'riser_drop',
                'rhythmic_gate',
                'backspin_cut',
                'vinyl_brake',
                'half_time_drop',
                'echo_freeze_throw',
                'wash_out',
              ]
            : [
                'riser_drop',
                'rhythmic_gate',
                'half_time_drop',
                'backspin_cut',
                'stutter_drop',
                'echo_freeze_throw',
                'wash_out',
                'vinyl_brake',
              ];

      transitionType = pickCreativeAlternative(shockPool, recentStrategies, rotate);
      bars = resolveBarsForStrategy(transitionType, fromBarSec, safeFromDuration, baseBars);
      if (transitionType === 'stutter_drop') {
        loopWindow = findStutterAnchor(fromMir, ml.bestMixOutSec, fromBarSec, outroEnd);
      }
      if (isImpactStrategy(transitionType)) {
        entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxImpactSkip);
      }
      reason = `${SIGNATURE_NAMES[transitionType]} sans superposition de voix`;
    }
  }

  const locked = options.lockedStrategy ?? null;
  if (options.forceSafe) {
    transitionType = bpmBeatmatchCompatible ? 'eq_transition' : 'crossfade';
    bars = pickMusicalBars(fromBarSec, 10, 14, [4, 6, 8]);
    const safeOptimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bars,
      toBarSec,
      bars * fromBarSec,
      false,
      Math.min(16, safeToDuration * 0.14)
    );
    entrySec = safeOptimal.entrySec;
    loopWindow = undefined;
    reason = 'Transition sûre demandée (EQ / fondu anti-collision)';
  } else if (locked !== null) {
    transitionType = locked;
    bars = resolveBarsForStrategy(locked, fromBarSec, safeFromDuration, bars);
    if (locked === 'loop_transition' || locked === 'stutter_drop') {
      loopWindow = findStutterAnchor(fromMir, ml.bestMixOutSec, fromBarSec, outroEnd);
    } else {
      loopWindow = undefined;
    }
    if (isImpactStrategy(locked)) {
      entrySec = pickImpactEntryPoint(toMir, safeToDuration, Math.min(20, safeToDuration * 0.16));
    }
    reason = `Stratégie verrouillée : ${SIGNATURE_NAMES[locked]}`;
  }

  const recipe = composeCreativeRecipe(
    transitionType,
    fromMir,
    toMir,
    recentStrategies.length + Math.abs(Math.round(options.seed ?? 0))
  );

  // Durée en secondes bornée par stratégie et avant outroEnd
  const maxAllowedSec = Math.max(1.2, safeFromDuration * 0.45);
  const rawDuration =
    transitionType === 'no_transition'
      ? 0.4
      : transitionType === 'silence_removal'
        ? 2.2
        : bars * fromBarSec;
  const minMusicalSec =
    transitionType === 'no_transition' || transitionType === 'silence_removal'
      ? 0.4
      : transitionType === 'vinyl_brake' || transitionType === 'backspin_cut'
        ? safeFromDuration >= 60
          ? 4.5
          : 3.5
        : isImpactStrategy(transitionType)
          ? safeFromDuration >= 60
            ? 6.5
            : 3.5
          : safeFromDuration >= 90
            ? 10
            : safeFromDuration >= 60
              ? 7
              : 3.5;
  const durationSec = Number(
    clamp(rawDuration, minMusicalSec, maxAllowedSec).toFixed(2)
  );

  const latestSafeTrigger = Math.max(1, outroEnd - durationSec - 0.35);
  const maxTrigger =
    outroEnd >= 90
      ? Math.min(latestSafeTrigger, outroEnd * 0.82)
      : outroEnd >= 60
        ? Math.min(latestSafeTrigger, outroEnd * 0.84)
        : latestSafeTrigger;
  const minTrigger =
    outroEnd >= 90
      ? Math.min(maxTrigger, outroEnd * 0.6)
      : outroEnd >= 60
        ? Math.min(maxTrigger, outroEnd * 0.55)
        : Math.min(maxTrigger, Math.max(1, safeFromDuration * 0.2));
  const rawTrigger = clamp(ml.bestMixOutSec, minTrigger, maxTrigger);

  // Aligner triggerAtSec sur la grille rythmique de Deck A
  const beatSec = 60 / clamp(fromMir.bpm, 60, 175);
  const k = Math.round((rawTrigger - fromMir.firstBeatSec) / beatSec);
  let alignedTrigger = fromMir.firstBeatSec + k * beatSec;
  if (alignedTrigger > maxTrigger) {
    alignedTrigger -= beatSec;
  }
  const triggerAtSec = Number(
    clamp(alignedTrigger, minTrigger, maxTrigger).toFixed(2)
  );

  const isBeatmatchedType =
    transitionType === 'beatmatch_blend' ||
    transitionType === 'eq_transition' ||
    transitionType === 'filter_sweep' ||
    transitionType === 'intro_skip' ||
    transitionType === 'outro_shorten' ||
    transitionType === 'energy_lift' ||
    transitionType === 'loop_transition' ||
    transitionType === 'sub_swap_sculpt' ||
    transitionType === 'tempo_bridge';

  const targetPlaybackRate =
    transitionType === 'tempo_bridge'
      ? Number(clamp(Math.sqrt(rawRatio), 0.944, 1.058).toFixed(4))
      : isBeatmatchedType
        ? Number(
            clamp(rawRatio, 1 - MAX_BEATMATCH_RATIO, 1 + MAX_BEATMATCH_RATIO).toFixed(4)
          )
        : 1;

  const echoDelaySec = Number(
    clamp((60 / clamp(fromMir.bpm, 64, 172)) * recipe.echoDivision, 0.12, 0.85).toFixed(4)
  );

  const clampedEntrySec = Number(
    clamp(entrySec, 0, Math.max(0, safeToDuration - 3)).toFixed(3)
  );
  const isCleanCutImpact = isImpactStrategy(transitionType);
  const overlapEvalSec = isCleanCutImpact ? 2 : durationSec;
  const vocalReport = analyzeVocalCollision(
    fromMir,
    toMir,
    triggerAtSec,
    clampedEntrySec,
    durationSec,
    isCleanCutImpact
  );
  vocalCollisionProb = vocalReport.probability;

  const noveltyIdx = recentStrategies.indexOf(transitionType);
  const noveltyScore =
    noveltyIdx === -1 ? 100 : Math.max(0, 100 - (recentStrategies.length - noveltyIdx) * 12);

  const finalScore = scoreTransition(
    fromMir,
    toMir,
    triggerAtSec,
    clampedEntrySec,
    overlapEvalSec,
    noveltyScore
  );

  explanation.push(
    `Score AutoMix ${finalScore.totalScore}/100 (Tempo ${finalScore.tempoCompatibility}, Clé ${fromMir.camelotKey}→${toMir.camelotKey} ${finalScore.keyCompatibility}, Vocal ${finalScore.vocalOverlapScore}).`,
    `Risque de collision vocale estimé à ${Math.round(vocalCollisionProb * 100)} % (${fromMir.vocals.dominantVocalClass} → ${toMir.vocals.dominantVocalClass}).`,
    ...(vocalReport.verdict !== 'safe' ? [vocalReport.explanation] : []),
    transitionType === 'tempo_bridge'
      ? `Pont de tempo dual-deck ±6 % (taux entrant ×${targetPlaybackRate}, sans artefact).`
      : bpmBeatmatchCompatible
        ? `Beatmatch calé à ×${targetPlaybackRate} (échelle ${octaveScale}×, variation max ±6 %).`
        : `Signature DJ créative (${recipe.signatureLabel}, écart ${(diffRatio * 100).toFixed(1)} %).`,
    `Stratégie retenue : ${transitionType} [${recipe.signatureLabel}] à ${triggerAtSec}s sur ${durationSec}s, entrée B à ${clampedEntrySec.toFixed(1)}s.`,
    ...(safeFromDuration >= 90 && triggerAtSec <= safeFromDuration * 0.66
      ? [
          `Sortie anticipée au ~${Math.round((triggerAtSec / safeFromDuration) * 100)} % (~3/5) : 2ᵉ partie répétitive détectée.`,
        ]
      : [])
  );

  const fromDeck = options.fromDeck ?? 'A';
  const toDeck = options.toDeck ?? 'B';
  const actions = getStrategySpec(transitionType).buildActions({
    fromDeck,
    toDeck,
    startAtSec: triggerAtSec,
    durationSec,
    targetPlaybackRate,
    echoDelaySec,
    vocalCollisionProb,
    deferredStartProgress: getDeferredProgressForPlan(transitionType),
    loopWindow,
    recipe,
  });
  const effects = summarizePlanEffects(transitionType, vocalCollisionProb, recipe);
  const plan: TransitionPlan = {
    fromTrackId: options.fromTrackId ?? 'track-a',
    toTrackId: options.toTrackId ?? 'track-b',
    outgoingStartSec: triggerAtSec,
    outgoingEndSec: Number(Math.min(outroEnd, triggerAtSec + durationSec).toFixed(2)),
    incomingStartSec: clampedEntrySec,
    incomingEndSec: Number(
      Math.min(safeToDuration, clampedEntrySec + durationSec).toFixed(2)
    ),
    startAtSec: triggerAtSec,
    bars,
    durationSec,
    strategy: transitionType,
    targetPlaybackRate,
    pitchLock: transitionType !== 'vinyl_brake' && transitionType !== 'backspin_cut',
    score: finalScore,
    vocalCollisionProbability: vocalCollisionProb,
    vocalReport,
    effects,
    confidence: ml.confidence,
    reason,
    explanation,
    actions,
  };

  return {
    transitionType,
    bars,
    durationSec,
    triggerAtSec,
    entrySec: clampedEntrySec,
    targetPlaybackRate,
    octaveScale,
    semitoneShift,
    echoDelaySec,
    loopWindow,
    recipe,
    plan,
    score: finalScore,
    vocalCollisionProb,
    confidence: ml.confidence,
    reason,
    explanation,
  };
}

/**
 * Sélectionne de manière déterministe un `TransitionPlan` complet à partir des candidats A/B,
 * du détecteur vocal, du registre de stratégies et du score composite sur 100 points.
 */
export function selectBestTransitionPlan(params: {
  readonly fromMir: FullMirProfile;
  readonly toMir: FullMirProfile;
  readonly fromDurationSec: number;
  readonly toDurationSec: number;
  readonly recentStrategies?: readonly TransitionType[];
  readonly options?: DecideAutoMixOptions;
}): TransitionPlan {
  const {
    fromMir,
    toMir,
    fromDurationSec,
    toDurationSec,
    recentStrategies = [],
    options = {},
  } = params;

  const baseDecision = decideAutoMixTransition(
    fromMir,
    toMir,
    fromDurationSec,
    toDurationSec,
    recentStrategies,
    options
  );
  if (options.forceSafe || options.lockedStrategy) {
    return baseDecision.plan!;
  }

  const pairs = generateAlignedPairCandidates(
    fromMir,
    toMir,
    fromDurationSec,
    toDurationSec,
    [4, 8, 16, 32]
  ).slice(0, 10);

  if (pairs.length === 0) {
    return baseDecision.plan!;
  }

  const { diffRatio } = computeOctaveFoldedMatch(fromMir.bpm, toMir.bpm);
  const camelotCompat = computeCamelotCompatibility(fromMir.camelotKey, toMir.camelotKey);
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
  const dynamicAvg =
    (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2;
  const energyDelta = toMir.emotionalEnergy - fromMir.emotionalEnergy;

  interface RankedPlan {
    readonly total: number;
    readonly plan: TransitionPlan;
  }
  const ranked: RankedPlan[] = [];
  const baseSpec = getStrategySpec(baseDecision.transitionType);

  for (const pair of pairs) {
    const vocalReport = analyzeVocalCollision(
      fromMir,
      toMir,
      pair.outgoingStartSec,
      pair.incomingStartSec,
      pair.durationSec,
      baseSpec.isCleanCut
    );
    const eligible = getEligibleStrategies({
      diffRatio,
      vocalRisk: vocalReport.probability,
      energyDelta,
      acousticAvg,
      danceAvg,
      dynamicAvg,
      camelotCompat,
      fromDurationSec,
      hasCleanLoop: Boolean(baseDecision.loopWindow),
    });
    const strategy = eligible.some((s) => s.name === baseDecision.transitionType)
      ? baseDecision.transitionType
      : pickCreativeAlternative(
          eligible.map((s) => s.name),
          recentStrategies
        );
    const spec = getStrategySpec(strategy);
    if (!spec.isCleanCut && vocalReport.verdict === 'rejected') continue;

    const noveltyIdx = recentStrategies.indexOf(strategy);
    const noveltyScore =
      noveltyIdx === -1 ? 100 : Math.max(0, 100 - (recentStrategies.length - noveltyIdx) * 12);
    const breakdown = scoreTransition(
      fromMir,
      toMir,
      pair.outgoingStartSec,
      pair.incomingStartSec,
      pair.durationSec,
      noveltyScore
    );
    const recipe = composeCreativeRecipe(strategy, fromMir, toMir, recentStrategies.length);
    const echoDelaySec = Number(
      clamp((60 / clamp(fromMir.bpm, 64, 172)) * recipe.echoDivision, 0.12, 0.85).toFixed(4)
    );
    const actions = spec.buildActions({
      fromDeck: options.fromDeck ?? 'A',
      toDeck: options.toDeck ?? 'B',
      startAtSec: pair.outgoingStartSec,
      durationSec: pair.durationSec,
      targetPlaybackRate: pair.targetPlaybackRate,
      echoDelaySec,
      vocalCollisionProb: vocalReport.probability,
      deferredStartProgress: getDeferredProgressForPlan(strategy),
      loopWindow: baseDecision.loopWindow,
      recipe,
    });
    const effects = summarizePlanEffects(strategy, vocalReport.probability, recipe);
    const plan: TransitionPlan = {
      fromTrackId: options.fromTrackId ?? 'track-a',
      toTrackId: options.toTrackId ?? 'track-b',
      outgoingStartSec: pair.outgoingStartSec,
      outgoingEndSec: pair.outgoingEndSec,
      incomingStartSec: pair.incomingStartSec,
      incomingEndSec: pair.incomingEndSec,
      startAtSec: pair.outgoingStartSec,
      bars: pair.bars,
      durationSec: pair.durationSec,
      strategy,
      targetPlaybackRate: pair.targetPlaybackRate,
      pitchLock: strategy !== 'vinyl_brake' && strategy !== 'backspin_cut',
      score: breakdown,
      vocalCollisionProbability: vocalReport.probability,
      vocalReport,
      effects,
      confidence: baseDecision.confidence,
      reason: baseDecision.reason,
      explanation: [...baseDecision.explanation, vocalReport.explanation],
      actions,
    };
    ranked.push({ total: breakdown.totalScore, plan });
  }

  if (ranked.length === 0) {
    return baseDecision.plan!;
  }

  ranked.sort((a, b) => b.total - a.total);
  const topScore = ranked[0]!.total;
  const nearTop = ranked.filter((r) => topScore - r.total <= 2.5).slice(0, 3);
  const seedIdx = Math.abs(Math.round(options.seed ?? recentStrategies.length)) % nearTop.length;
  return (nearTop[seedIdx] ?? ranked[0]!).plan;
}
