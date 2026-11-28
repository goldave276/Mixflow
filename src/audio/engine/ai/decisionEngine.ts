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
import {
  predictBestTransition,
  scoreTransitionCandidateWithModel,
} from './mlPredictor';
import {
  getEligibleStrategies,
  getStrategySpec,
  type StrategyPreconditionContext,
} from './strategyRegistry';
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

function canStrategyFollowTempo(strategy: TransitionType): boolean {
  return (
    strategy !== 'vinyl_brake' &&
    strategy !== 'backspin_cut' &&
    strategy !== 'half_time_drop' &&
    strategy !== 'no_transition' &&
    strategy !== 'silence_removal'
  );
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

interface ModelStrategySelectionInput {
  readonly candidates: readonly TransitionType[];
  readonly precondCtx: StrategyPreconditionContext;
  readonly recentStrategies: readonly TransitionType[];
  readonly fromBarSec: number;
  readonly safeFromDuration: number;
  readonly defaultBars: number;
  readonly diffRatio: number;
  readonly camelotCompat: number;
  readonly vocalCollisionProb: number;
  readonly energyDelta: number;
  readonly danceAvg: number;
  readonly hasCleanLoop: boolean;
  readonly endingQuality: number;
  readonly entrySec: number;
  readonly toIntro: number;
  readonly seed?: number;
}

/**
 * Sélectionne la meilleure stratégie éligible selon le modèle Stage 12 (152 retours réels),
 * une pénalité anti-répétition douce (LRU 3 coups) et des bonus de cohérence musicale.
 */
function selectBestStrategyWithModel(
  input: ModelStrategySelectionInput
): TransitionType {
  const {
    candidates,
    precondCtx,
    recentStrategies,
    fromBarSec,
    safeFromDuration,
    defaultBars,
    diffRatio,
    camelotCompat,
    vocalCollisionProb,
    energyDelta,
    danceAvg,
    hasCleanLoop,
    endingQuality,
    entrySec,
    toIntro,
    seed = 0,
  } = input;

  const uniqueCandidates = [...new Set(candidates)];
  const eligible = uniqueCandidates.filter((s) =>
    getStrategySpec(s).preconditions(precondCtx)
  );
  const basePool: readonly TransitionType[] =
    eligible.length > 0 ? eligible : ['echo_out', 'instant_cut'];
  const nonImmediateRepeat = basePool.filter((s) => s !== recentStrategies[0]);
  const pool: readonly TransitionType[] =
    nonImmediateRepeat.length > 0 ? nonImmediateRepeat : basePool;

  let bestType: TransitionType = pool[0] ?? 'echo_out';
  let bestScore = -Infinity;

  for (let i = 0; i < pool.length; i++) {
    const s = pool[i]!;
    const expectedBars = resolveBarsForStrategy(
      s,
      fromBarSec,
      safeFromDuration,
      defaultBars,
      diffRatio
    );
    const expectedDur = Math.max(2.5, expectedBars * fromBarSec);
    const hasLoop = s === 'loop_transition' || s === 'stutter_drop';

    const modelRes = scoreTransitionCandidateWithModel({
      strategy: s,
      diffRatio,
      camelotCompat,
      vocalCollisionProb,
      energyDelta,
      durationSec: expectedDur,
      hasLoop,
    });

    const recentPenalty =
      recentStrategies[0] === s
        ? 0.28
        : recentStrategies[1] === s
          ? 0.16
          : recentStrategies[2] === s
            ? 0.08
            : 0;

    let musicalBonus = 0;
    if (s === 'loop_transition' && hasCleanLoop && diffRatio <= 0.06 && vocalCollisionProb > 0.34) {
      musicalBonus += 0.1;
    } else if (
      s === 'outro_shorten' &&
      diffRatio <= 0.06 &&
      (endingQuality < 0.55 || energyDelta <= -0.15 || vocalCollisionProb > 0.42)
    ) {
      musicalBonus += 0.08;
    } else if (
      s === 'intro_skip' &&
      diffRatio <= 0.06 &&
      entrySec > toIntro + 3 &&
      camelotCompat >= 0.5
    ) {
      musicalBonus += 0.06;
    } else if (s === 'energy_drop' && energyDelta <= -0.14 && camelotCompat >= 0.5) {
      musicalBonus += 0.08;
    } else if (
      s === 'stutter_drop' &&
      energyDelta >= 0.15 &&
      danceAvg >= 0.58 &&
      vocalCollisionProb <= 0.5
    ) {
      musicalBonus += 0.1;
    } else if (s === 'instant_cut') {
      if (diffRatio > 0.12 && vocalCollisionProb >= 0.55 && camelotCompat >= 0.72) {
        musicalBonus += 0.07;
      } else if (vocalCollisionProb < 0.5) {
        // Hors forte collision vocale, privilégier une vraie sortie musicale (echo_out / filter_sweep)
        musicalBonus -= 0.16;
      } else {
        musicalBonus -= 0.06;
      }
    } else if (s === 'echo_out' && diffRatio > 0.06) {
      musicalBonus += 0.06;
    } else if (
      s === 'beatmatch_blend' &&
      diffRatio <= 0.05 &&
      camelotCompat >= 0.65 &&
      vocalCollisionProb <= 0.34
    ) {
      musicalBonus += 0.07;
    } else if (
      s === 'filter_sweep' &&
      vocalCollisionProb <= 0.38 &&
      camelotCompat >= 0.5 &&
      (diffRatio <= 0.06 || expectedDur <= 8.5)
    ) {
      musicalBonus += 0.05;
    }

    const deterministicTieBreak =
      (((Math.abs(Math.round(seed)) + i * 7 + s.length * 3) % 13) / 12) * 0.012;

    const total = modelRes.probability + musicalBonus - recentPenalty + deterministicTieBreak;
    if (total > bestScore) {
      bestScore = total;
      bestType = s;
    }
  }

  return bestType;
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
  maxSkipSec = 32
): number {
  const maxSafe = Math.max(0, toDurationSec - 4);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxSafe);
  const maxSkip = Math.max(toIntro, Math.min(maxSafe, maxSkipSec));

  if (toMir.cues.mixInSec > toIntro + 0.5 && toMir.cues.mixInSec <= maxSkip) {
    return Number(toMir.cues.mixInSec.toFixed(2));
  }
  if (toMir.cues.dropSec > toIntro + 1.5 && toMir.cues.dropSec <= Math.min(34, maxSkip + 2)) {
    return Number(Math.min(maxSkip, toMir.cues.dropSec).toFixed(2));
  }

  const curve = toMir.energyCurve;
  let bodyAvg = toMir.emotionalEnergy;
  if (curve.length >= 4) {
    let bodySum = 0;
    const bodyLo = Math.floor(curve.length * 0.2);
    const bodyHi = Math.max(bodyLo + 1, Math.floor(curve.length * 0.75));
    for (let i = bodyLo; i < bodyHi; i++) bodySum += curve[i] ?? 0.5;
    bodyAvg = bodySum / Math.max(1, bodyHi - bodyLo);
  }

  const introSec = toMir.sections[0];
  if (
    introSec &&
    introSec.label === 'intro' &&
    introSec.endSec >= toIntro + 3 &&
    introSec.endSec <= maxSkip &&
    introSec.avgEnergy < bodyAvg * 0.85
  ) {
    return Number(introSec.endSec.toFixed(2));
  }

  if (curve.length >= 4 && toMir.barSec > 0.4) {
    const startAvg = ((curve[0] ?? bodyAvg) + (curve[1] ?? bodyAvg)) / 2;
    if (startAvg < bodyAvg * 0.88) {
      for (let i = 1; i < curve.length; i++) {
        const sec = toMir.firstBeatSec + i * toMir.barSec;
        if (sec > maxSkip) break;
        if (sec >= toIntro + 2 && (curve[i] ?? 0) >= bodyAvg * 0.78) {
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
  const maxCand = Math.max(toIntro, Math.min(maxSafe, Math.max(maxSkipSec, 32)));
  const toDrop = toMir.cues.dropSec;
  const dropLeadTarget =
    preferDropLead && toDrop > toIntro + 1.5 && toDrop <= 48
      ? clamp(Math.max(toIntro, toDrop - (bars / 2) * toBarSec), toIntro, maxCand)
      : null;

  const candidates = new Set<number>([toIntro]);
  if (toMir.cues.mixInSec >= toIntro && toMir.cues.mixInSec <= maxCand) {
    candidates.add(Number(toMir.cues.mixInSec.toFixed(2)));
  }
  const grooveHint = pickImpactEntryPoint(toMir, toDurationSec, maxCand);
  if (grooveHint > toIntro + 0.5 && grooveHint <= maxCand) {
    candidates.add(grooveHint);
  }
  if (dropLeadTarget !== null) {
    candidates.add(Number(dropLeadTarget.toFixed(2)));
  }
  if (entryStyle === 'impact' && toDrop > toIntro + 1.5 && toDrop <= 34 && toDrop <= maxCand) {
    candidates.add(Number(toDrop.toFixed(2)));
  }
  const instEntry = findBestInstrumentalEntryWindow(toMir, toDurationSec, maxCand);
  if (instEntry !== null && instEntry >= toIntro && instEntry <= maxCand) {
    candidates.add(instEntry);
  }

  let hasGrooveEntry = [...candidates].some((c) => c > toIntro + 1.5);
  let introIsSoft = false;
  if (toMir.energyCurve.length >= 4) {
    const lo = Math.floor(toMir.energyCurve.length * 0.2);
    const hi = Math.max(lo + 1, Math.floor(toMir.energyCurve.length * 0.75));
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += toMir.energyCurve[i] ?? 0.5;
    const bodyAvg = sum / Math.max(1, hi - lo);
    const startAvg =
      ((toMir.energyCurve[0] ?? bodyAvg) + (toMir.energyCurve[1] ?? bodyAvg)) / 2;
    introIsSoft = startAvg < bodyAvg * 0.8;
    hasGrooveEntry = hasGrooveEntry || introIsSoft;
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
      risk < 0.38 &&
      ((toMir.cues.mixInSec > toIntro + 0.5 && Math.abs(cand - toMir.cues.mixInSec) < 1.2) ||
        (grooveHint > toIntro + 0.5 && Math.abs(cand - grooveHint) < 1.2) ||
        (toDrop > toIntro + 1.5 && toDrop <= 34 && Math.abs(cand - toDrop) < 2));
    const dropBonus = isDropLead ? 11 : isImpactPunch ? 12 : 0;
    const softStartPenalty =
      hasGrooveEntry && cand <= toIntro + 0.5 ? (introIsSoft ? 16 : 14) : 0;
    const skipPenalty = Math.max(0, cand - toIntro) * 0.08;
    const rank = score - risk * 50 + dropBonus - softStartPenalty - skipPenalty;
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
  fallbackBars: number,
  diffRatio = 0
): number {
  const fit = (bars: number): number => {
    if (bars * fromBarSec <= fromDurationSec * 0.42) return bars;
    return Math.max(2, Math.floor((fromDurationSec * 0.42) / Math.max(0.5, fromBarSec)));
  };
  switch (strategy) {
    case 'instant_cut':
      return Math.max(1, pickMusicalBars(fromBarSec, 3.0, 5.5, [1, 2]));
    case 'vinyl_brake':
    case 'backspin_cut':
      return fit(pickMusicalBars(fromBarSec, 5.5, 7.5, [3, 4]));
    case 'reverb_tail':
      return fit(pickMusicalBars(fromBarSec, 5.5, 8.5, [3, 4]));
    case 'filter_sweep':
      return diffRatio > 0.06
        ? fit(pickMusicalBars(fromBarSec, 8.0, 9.8, [3, 4, 6]))
        : fit(pickMusicalBars(fromBarSec, 8.0, 12.0, [4, 6]));
    case 'echo_out':
    case 'energy_drop':
    case 'outro_shorten':
    case 'intro_skip':
    case 'loop_transition':
      return fit(pickMusicalBars(fromBarSec, 7.5, 11.5, [4, 6]));
    case 'beatmatch_blend':
      return fit(pickMusicalBars(fromBarSec, 10.0, 14.0, [4, 6, 8]));
    case 'echo_freeze_throw':
    case 'wash_out':
    case 'riser_drop':
      return fit(pickMusicalBars(fromBarSec, 8.2, 12.0, [4, 6]));
    case 'stutter_drop':
    case 'rhythmic_gate':
    case 'half_time_drop':
      return fit(pickMusicalBars(fromBarSec, 8.0, 11.5, [4, 6]));
    case 'sub_swap_sculpt':
    case 'eq_transition':
      return fit(pickMusicalBars(fromBarSec, 9.0, 13.0, [4, 6, 8]));
    case 'tempo_bridge':
      return fit(pickMusicalBars(fromBarSec, 9.5, 13.5, [4, 6]));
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

  const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
  const shouldPickGrooveEntry = (t: TransitionType): boolean =>
    isImpactStrategy(t) ||
    t === 'echo_out' ||
    t === 'reverb_tail' ||
    t === 'wash_out' ||
    t === 'instant_cut' ||
    (t === 'energy_drop' && diffRatio > MAX_BEATMATCH_RATIO);

  const selectionSeed = Math.abs(Math.round(options.seed ?? 0)) + recentStrategies.length;
  const buildContext = (
    vocRisk: number,
    hasCleanLoop: boolean
  ): StrategyPreconditionContext => ({
    diffRatio,
    vocalRisk: vocRisk,
    energyDelta: effectiveEnergyDelta,
    acousticAvg,
    danceAvg,
    dynamicAvg,
    camelotCompat,
    fromDurationSec: safeFromDuration,
    hasCleanLoop,
  });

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
    const maxBeatmatchSkip = Math.min(32, safeToDuration * 0.2);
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
    const adaptiveBars = pickMusicalBars(fromBarSec, 10.0, 14.0, [4, 6, 8]);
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

    const cleanLoop = findBestInstrumentalLoopWindow(
      fromMir,
      ml.bestMixOutSec,
      fromBarSec,
      outroEnd
    );
    const ctx = buildContext(vocalCollisionProb, Boolean(cleanLoop));

    if (vocalCollisionProb > 0.34) {
      // Collision vocale détectée : choix piloté par le modèle Stage 12 (zéro gimmick 0%-win)
      const vocalPool: TransitionType[] = [
        ...(cleanLoop ? (['loop_transition'] as const) : []),
        'outro_shorten',
        'echo_out',
        'intro_skip',
        'filter_sweep',
        'energy_drop',
      ];
      transitionType = selectBestStrategyWithModel({
        candidates: vocalPool,
        precondCtx: ctx,
        recentStrategies,
        fromBarSec,
        safeFromDuration,
        defaultBars: bars,
        diffRatio,
        camelotCompat,
        vocalCollisionProb,
        energyDelta: effectiveEnergyDelta,
        danceAvg,
        hasCleanLoop: Boolean(cleanLoop),
        endingQuality: fromMir.endingQuality,
        entrySec,
        toIntro,
        seed: selectionSeed,
      });
      if (transitionType === 'loop_transition' && cleanLoop) {
        bars = resolveBarsForStrategy(
          'loop_transition',
          fromBarSec,
          safeFromDuration,
          bars,
          diffRatio
        );
        loopWindow = cleanLoop;
        reason = 'Boucle instrumentale filtrée anti-collision vocale';
      } else {
        bars = resolveBarsForStrategy(
          transitionType,
          fromBarSec,
          safeFromDuration,
          bars,
          diffRatio
        );
        if (shouldPickGrooveEntry(transitionType)) {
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
      if (can16Bars && recentStrategies[0] !== 'beatmatch_blend') {
        transitionType = 'beatmatch_blend';
        reason = 'Mix 16 mesures calé sur le Drop';
      } else if (recentStrategies[0] === 'beatmatch_blend') {
        const blendAltPool: TransitionType[] = [
          'filter_sweep',
          'outro_shorten',
          'intro_skip',
          'echo_out',
          ...(cleanLoop ? (['loop_transition'] as const) : []),
          'energy_drop',
        ];
        transitionType = selectBestStrategyWithModel({
          candidates: blendAltPool,
          precondCtx: ctx,
          recentStrategies,
          fromBarSec,
          safeFromDuration,
          defaultBars: pickMusicalBars(fromBarSec, 8.5, 13.0, [4, 6, 8]),
          diffRatio,
          camelotCompat,
          vocalCollisionProb,
          energyDelta: effectiveEnergyDelta,
          danceAvg,
          hasCleanLoop: Boolean(cleanLoop),
          endingQuality: fromMir.endingQuality,
          entrySec,
          toIntro,
          seed: selectionSeed,
        });
        bars = resolveBarsForStrategy(
          transitionType,
          fromBarSec,
          safeFromDuration,
          bars,
          diffRatio
        );
        if (transitionType === 'loop_transition' && cleanLoop) {
          loopWindow = cleanLoop;
        }
        if (shouldPickGrooveEntry(transitionType)) {
          entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxBeatmatchSkip);
        }
        reason = `Variation DJ musicale : ${SIGNATURE_NAMES[transitionType]}`;
      } else {
        transitionType = 'beatmatch_blend';
        bars = resolveBarsForStrategy(
          'beatmatch_blend',
          fromBarSec,
          safeFromDuration,
          bars,
          diffRatio
        );
        reason = 'Mix harmonique calé au tempo (±5 %)';
      }
    } else if (fromMir.endingQuality < 0.45) {
      transitionType = 'outro_shorten';
      bars = resolveBarsForStrategy(
        'outro_shorten',
        fromBarSec,
        safeFromDuration,
        bars,
        diffRatio
      );
      reason = 'Raccourcissement d’outro mou + bascule rythmique';
    } else if (entrySec > toIntro + 3 && entrySec <= 28 && camelotCompat >= 0.5) {
      transitionType = 'intro_skip';
      bars = Math.min(bars, 8);
      reason = 'Saut d’intro + entrée instrumentale calée au tempo';
    } else {
      const harmonicPhasePool: TransitionType[] = [
        'filter_sweep',
        'echo_out',
        'eq_transition',
        ...(fromMir.endingQuality < 0.55 || vocalCollisionProb > 0.3
          ? (['outro_shorten'] as const)
          : []),
        ...(entrySec > toIntro + 3 ? (['intro_skip'] as const) : []),
      ];
      transitionType = selectBestStrategyWithModel({
        candidates: harmonicPhasePool,
        precondCtx: ctx,
        recentStrategies,
        fromBarSec,
        safeFromDuration,
        defaultBars: pickMusicalBars(fromBarSec, 8.5, 12.5, [4, 6, 8]),
        diffRatio,
        camelotCompat,
        vocalCollisionProb,
        energyDelta: effectiveEnergyDelta,
        danceAvg,
        hasCleanLoop: Boolean(cleanLoop),
        endingQuality: fromMir.endingQuality,
        entrySec,
        toIntro,
        seed: selectionSeed,
      });
      bars = resolveBarsForStrategy(
        transitionType,
        fromBarSec,
        safeFromDuration,
        bars,
        diffRatio
      );
      if (shouldPickGrooveEntry(transitionType)) {
        entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxBeatmatchSkip);
      }
      reason = `${SIGNATURE_NAMES[transitionType]} harmonique en phase`;
    }
  } else if (
    diffRatio > MAX_BEATMATCH_RATIO &&
    diffRatio <= 0.12 &&
    fromMir.bpmConfidence >= 0.15 &&
    toMir.bpmConfidence >= 0.15 &&
    acousticAvg < 0.52 &&
    danceAvg >= 0.45
  ) {
    // 3. Pont de tempo dual-deck (6 % < écart <= 12 %) uniquement si conditions harmoniques/vocales réunies
    const maxBridgeSkip = Math.min(32, safeToDuration * 0.22);
    const bridgeBars = resolveBarsForStrategy(
      'tempo_bridge',
      fromBarSec,
      safeFromDuration,
      4,
      diffRatio
    );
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

    if (
      vocalCollisionProb <= 0.3 &&
      camelotCompat >= 0.7 &&
      recentStrategies[0] !== 'tempo_bridge'
    ) {
      transitionType = 'tempo_bridge';
      bars = bridgeBars;
    } else {
      const ctx = buildContext(vocalCollisionProb, false);
      transitionType = selectBestStrategyWithModel({
        candidates: [
          'echo_out',
          'filter_sweep',
          'energy_drop',
          'reverb_tail',
          'instant_cut',
        ],
        precondCtx: ctx,
        recentStrategies,
        fromBarSec,
        safeFromDuration,
        defaultBars: 4,
        diffRatio,
        camelotCompat,
        vocalCollisionProb,
        energyDelta: effectiveEnergyDelta,
        danceAvg,
        hasCleanLoop: false,
        endingQuality: fromMir.endingQuality,
        entrySec,
        toIntro,
        seed: selectionSeed,
      });
      bars = resolveBarsForStrategy(
        transitionType,
        fromBarSec,
        safeFromDuration,
        bridgeBars,
        diffRatio
      );
      if (shouldPickGrooveEntry(transitionType)) {
        entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxBridgeSkip);
      }
    }
    reason = `${SIGNATURE_NAMES[transitionType]} sur écart tempo ${(diffRatio * 100).toFixed(1)} %`;
  } else {
    // 4. Tempos éloignés : stratégies musicales prouvées + vraie entrée groove sur B
    const baseBars =
      safeFromDuration >= 90
        ? pickMusicalBars(fromBarSec, 6.0, 9.0, [3, 4])
        : 3;
    const maxImpactSkip = Math.min(32, safeToDuration * 0.22);
    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      baseBars,
      toBarSec,
      Math.max(6, baseBars * fromBarSec),
      false,
      maxImpactSkip,
      'impact'
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (acousticAvg >= 0.5 || (dynamicAvg >= 12 && danceAvg < 0.5)) {
      transitionType = 'reverb_tail';
      bars = resolveBarsForStrategy(
        'reverb_tail',
        fromBarSec,
        safeFromDuration,
        baseBars,
        diffRatio
      );
      entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxImpactSkip);
      reason = 'Fondu égal-puissance avec réverbération chaleureuse (tempos indépendants)';
    } else {
      const ctx = buildContext(vocalCollisionProb, false);
      const wideCandidates: readonly TransitionType[] = [
        'echo_out',
        'energy_drop',
        'filter_sweep',
        'instant_cut',
        'stutter_drop',
        'reverb_tail',
      ];
      transitionType = selectBestStrategyWithModel({
        candidates: wideCandidates,
        precondCtx: ctx,
        recentStrategies,
        fromBarSec,
        safeFromDuration,
        defaultBars: baseBars,
        diffRatio,
        camelotCompat,
        vocalCollisionProb,
        energyDelta: effectiveEnergyDelta,
        danceAvg,
        hasCleanLoop: false,
        endingQuality: fromMir.endingQuality,
        entrySec,
        toIntro,
        seed: selectionSeed,
      });
      bars = resolveBarsForStrategy(
        transitionType,
        fromBarSec,
        safeFromDuration,
        baseBars,
        diffRatio
      );
      if (transitionType === 'stutter_drop') {
        loopWindow = findStutterAnchor(fromMir, ml.bestMixOutSec, fromBarSec, outroEnd);
      }
      if (shouldPickGrooveEntry(transitionType)) {
        entrySec = pickImpactEntryPoint(toMir, safeToDuration, maxImpactSkip);
      }
      reason = `${SIGNATURE_NAMES[transitionType]} musical sans collision vocale`;
    }
  }

  if (transitionType !== 'loop_transition' && transitionType !== 'stutter_drop') {
    loopWindow = undefined;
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
    bars = resolveBarsForStrategy(locked, fromBarSec, safeFromDuration, bars, diffRatio);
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
      : transitionType === 'instant_cut'
        ? 2.5
        : transitionType === 'reverb_tail'
          ? safeFromDuration >= 60
            ? 4.5
            : 3.5
          : transitionType === 'filter_sweep' && diffRatio > MAX_BEATMATCH_RATIO
            ? safeFromDuration >= 60
              ? 8.0
              : 4.5
            : transitionType === 'vinyl_brake' || transitionType === 'backspin_cut'
              ? safeFromDuration >= 60
                ? 5.2
                : 3.5
              : isImpactStrategy(transitionType) || transitionType === 'echo_out'
                ? safeFromDuration >= 60
                  ? 8.0
                  : 4.5
                : safeFromDuration >= 90
                  ? 8.5
                  : safeFromDuration >= 60
                    ? 7.5
                    : 4.0;
  const maxStrategySec =
    transitionType === 'instant_cut'
      ? Math.min(maxAllowedSec, 5.8)
      : transitionType === 'filter_sweep' && diffRatio > MAX_BEATMATCH_RATIO
        ? Math.min(maxAllowedSec, 9.5)
        : maxAllowedSec;
  const durationSec = Number(
    clamp(rawDuration, Math.min(minMusicalSec, maxStrategySec), maxStrategySec).toFixed(2)
  );

  const latestSafeTrigger = Math.max(1, outroEnd - durationSec - 0.35);
  const maxTrigger =
    outroEnd >= 90
      ? Math.min(latestSafeTrigger, outroEnd * 0.88, Math.max(1, outroEnd - 12))
      : outroEnd >= 60
        ? Math.min(latestSafeTrigger, outroEnd * 0.9)
        : latestSafeTrigger;
  const minTrigger =
    outroEnd >= 90
      ? Math.min(
          maxTrigger,
          Math.max(outroEnd * 0.74, outroEnd - Math.max(56, outroEnd * 0.18))
        )
      : outroEnd >= 60
        ? Math.min(maxTrigger, outroEnd * 0.65)
        : Math.min(maxTrigger, Math.max(1, safeFromDuration * 0.25));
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

  const targetPlaybackRate =
    transitionType === 'tempo_bridge'
      ? Number(clamp(Math.sqrt(rawRatio), 0.944, 1.058).toFixed(4))
      : diffRatio <= MAX_BEATMATCH_RATIO && canStrategyFollowTempo(transitionType)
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

  const baseModelScore = scoreTransitionCandidateWithModel({
    strategy: transitionType,
    diffRatio,
    camelotCompat,
    vocalCollisionProb,
    energyDelta: effectiveEnergyDelta,
    durationSec,
    hasLoop: Boolean(loopWindow),
  });

  explanation.push(
    `Score AutoMix ${finalScore.totalScore}/100 (Tempo ${finalScore.tempoCompatibility}, Clé ${fromMir.camelotKey}→${toMir.camelotKey} ${finalScore.keyCompatibility}, Vocal ${finalScore.vocalOverlapScore}).`,
    `Modèle IA v13 (152 retours) : confiance estimée ${Math.round(baseModelScore.probability * 100)} %.`,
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

  const { diffRatio } = computeOctaveFoldedMatch(fromMir.bpm, toMir.bpm);
  const baseSpec = getStrategySpec(baseDecision.transitionType);
  const fromBarSec =
    fromMir.barSec > 0.4 ? fromMir.barSec : (60 / clamp(fromMir.bpm, 60, 175)) * 4;
  const barFilterSet = fromBarSec > 2.5 ? [2, 3, 4, 6, 8, 16] : [3, 4, 6, 8, 16];
  const candidateBars = [...new Set(barFilterSet)].filter(
    (b) => (b >= baseSpec.minBars || fromBarSec > 2.5) && b <= baseSpec.maxBars
  );
  const allPairs = generateAlignedPairCandidates(
    fromMir,
    toMir,
    fromDurationSec,
    toDurationSec,
    candidateBars.length > 0 ? candidateBars : [baseDecision.bars]
  );

  const isVinylOrWhip =
    baseDecision.transitionType === 'vinyl_brake' ||
    baseDecision.transitionType === 'backspin_cut';
  const isInstantCut = baseDecision.transitionType === 'instant_cut';
  const isUnbeatmatchedFilter =
    baseDecision.transitionType === 'filter_sweep' && diffRatio > MAX_BEATMATCH_RATIO;
  const isReverbTail = baseDecision.transitionType === 'reverb_tail';
  const isImpactOrShortCut = baseSpec.isCleanCut;
  const minPairSec =
    fromDurationSec >= 45
      ? isInstantCut
        ? 2.5
        : isReverbTail
          ? 6.0
          : isUnbeatmatchedFilter
            ? 8.0
            : isVinylOrWhip
              ? 5.2
              : isImpactOrShortCut || baseDecision.transitionType === 'echo_out'
                ? 8.0
                : baseDecision.transitionType === 'tempo_bridge'
                  ? 9.5
                  : 8.5
      : 2.0;
  const maxPairSec =
    fromDurationSec >= 45
      ? isInstantCut
        ? 6.0
        : isUnbeatmatchedFilter
          ? 9.8
          : isReverbTail
            ? 9.8
            : isVinylOrWhip
              ? 8.0
              : isImpactOrShortCut
                ? 12.5
                : baseDecision.transitionType === 'tempo_bridge'
                  ? 14.0
                  : 17.5
      : fromDurationSec * 0.45;
  const durationFilteredPairs = allPairs.filter(
    (p) => p.durationSec >= minPairSec && p.durationSec <= maxPairSec
  );
  const midPairSec = (minPairSec + maxPairSec) / 2;
  const closestPairs = [...allPairs].sort(
    (a, b) => Math.abs(a.durationSec - midPairSec) - Math.abs(b.durationSec - midPairSec)
  );
  const pairs = (
    durationFilteredPairs.length > 0 ? durationFilteredPairs : closestPairs
  ).slice(0, 18);

  if (pairs.length === 0) {
    return baseDecision.plan!;
  }

  const toIntro = clamp(toMir.cues.introStartSec, 0, Math.max(0, toDurationSec - 4));
  const hasGrooveCandidate = pairs.some(
    (p) => p.incomingKind !== 'post_silence' && p.incomingStartSec > toIntro + 1.5
  );

  const camelotCompat = computeCamelotCompatibility(fromMir.camelotKey, toMir.camelotKey);
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
  const dynamicAvg =
    (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2;
  const energyDelta = toMir.emotionalEnergy - fromMir.emotionalEnergy;

  const zeroWinQuarantine = new Set<TransitionType>([
    'echo_freeze_throw',
    'wash_out',
    'riser_drop',
    'vinyl_brake',
    'backspin_cut',
    'sub_swap_sculpt',
    'rhythmic_gate',
    'half_time_drop',
    'eq_transition',
    'energy_lift',
    'tempo_bridge',
  ]);

  interface RankedPlan {
    readonly total: number;
    readonly plan: TransitionPlan;
  }
  const ranked: RankedPlan[] = [];

  for (const pair of pairs) {
    const vocalReport = analyzeVocalCollision(
      fromMir,
      toMir,
      pair.outgoingStartSec,
      pair.incomingStartSec,
      pair.durationSec,
      baseSpec.isCleanCut
    );
    const precondCtx: StrategyPreconditionContext = {
      diffRatio,
      vocalRisk: vocalReport.probability,
      energyDelta,
      acousticAvg,
      danceAvg,
      dynamicAvg,
      camelotCompat,
      fromDurationSec,
      hasCleanLoop: Boolean(baseDecision.loopWindow),
    };
    const eligible = getEligibleStrategies(precondCtx);
    const nonCrossfadeEligible = eligible.filter(
      (s) =>
        s.name !== 'crossfade' &&
        s.name !== 'silence_removal' &&
        s.name !== 'no_transition'
    );
    const provenEligible = nonCrossfadeEligible.filter(
      (s) => !zeroWinQuarantine.has(s.name)
    );
    const fallbackPool =
      provenEligible.length > 0
        ? provenEligible
        : nonCrossfadeEligible.length > 0
          ? nonCrossfadeEligible
          : eligible;

    const strategy = eligible.some(
      (s) => s.name === baseDecision.transitionType && s.name !== 'crossfade'
    )
      ? baseDecision.transitionType
      : selectBestStrategyWithModel({
          candidates: fallbackPool.map((s) => s.name),
          precondCtx,
          recentStrategies,
          fromBarSec,
          safeFromDuration: fromDurationSec,
          defaultBars: pair.bars,
          diffRatio,
          camelotCompat,
          vocalCollisionProb: vocalReport.probability,
          energyDelta,
          danceAvg,
          hasCleanLoop: Boolean(baseDecision.loopWindow),
          endingQuality: fromMir.endingQuality,
          entrySec: pair.incomingStartSec,
          toIntro,
          seed: Math.abs(Math.round(options.seed ?? 0)) + recentStrategies.length,
        });

    const spec = getStrategySpec(strategy);
    if (!spec.isCleanCut && vocalReport.verdict === 'rejected') continue;

    // Empêcher instant_cut ou filter_sweep hors-beatmatch d'hériter d'une fenêtre trop longue
    let effectiveBars = pair.bars;
    let effectiveDurationSec = pair.durationSec;
    if (strategy === 'instant_cut' && effectiveDurationSec > 6.0) {
      effectiveBars = Math.max(1, pickMusicalBars(fromBarSec, 3.0, 5.5, [1, 2]));
      effectiveDurationSec = Number(clamp(effectiveBars * fromBarSec, 2.5, 5.8).toFixed(2));
    } else if (
      strategy === 'filter_sweep' &&
      diffRatio > MAX_BEATMATCH_RATIO &&
      effectiveDurationSec > 9.8
    ) {
      effectiveBars = Math.max(3, pickMusicalBars(fromBarSec, 8.0, 9.8, [3, 4, 6]));
      effectiveDurationSec = Number(clamp(effectiveBars * fromBarSec, 8.0, 9.8).toFixed(2));
    }

    const effectiveLoopWindow =
      strategy === 'loop_transition' || strategy === 'stutter_drop'
        ? baseDecision.loopWindow
        : undefined;

    const planTargetPlaybackRate =
      strategy === 'tempo_bridge' ||
      (diffRatio <= MAX_BEATMATCH_RATIO && canStrategyFollowTempo(strategy))
        ? pair.targetPlaybackRate
        : 1;

    const noveltyIdx = recentStrategies.indexOf(strategy);
    const noveltyScore =
      noveltyIdx === -1 ? 100 : Math.max(0, 100 - (recentStrategies.length - noveltyIdx) * 12);
    const breakdown = scoreTransition(
      fromMir,
      toMir,
      pair.outgoingStartSec,
      pair.incomingStartSec,
      effectiveDurationSec,
      noveltyScore
    );
    const modelScore = scoreTransitionCandidateWithModel({
      strategy,
      diffRatio,
      camelotCompat,
      vocalCollisionProb: vocalReport.probability,
      energyDelta,
      durationSec: effectiveDurationSec,
      hasLoop: Boolean(effectiveLoopWindow),
    });

    const recipe = composeCreativeRecipe(
      strategy,
      fromMir,
      toMir,
      recentStrategies.length + Math.abs(Math.round(options.seed ?? 0))
    );
    const echoDelaySec = Number(
      clamp((60 / clamp(fromMir.bpm, 64, 172)) * recipe.echoDivision, 0.12, 0.85).toFixed(4)
    );
    const actions = spec.buildActions({
      fromDeck: options.fromDeck ?? 'A',
      toDeck: options.toDeck ?? 'B',
      startAtSec: pair.outgoingStartSec,
      durationSec: effectiveDurationSec,
      targetPlaybackRate: planTargetPlaybackRate,
      echoDelaySec,
      vocalCollisionProb: vocalReport.probability,
      deferredStartProgress: getDeferredProgressForPlan(strategy),
      loopWindow: effectiveLoopWindow,
      recipe,
    });
    const effects = summarizePlanEffects(strategy, vocalReport.probability, recipe);
    const outroEndLimit = Math.min(fromDurationSec, fromMir.cues.outroEndSec || fromDurationSec);
    const plan: TransitionPlan = {
      fromTrackId: options.fromTrackId ?? 'track-a',
      toTrackId: options.toTrackId ?? 'track-b',
      outgoingStartSec: pair.outgoingStartSec,
      outgoingEndSec: Number(Math.min(outroEndLimit, pair.outgoingStartSec + effectiveDurationSec).toFixed(2)),
      incomingStartSec: pair.incomingStartSec,
      incomingEndSec: Number(Math.min(toDurationSec, pair.incomingStartSec + effectiveDurationSec).toFixed(2)),
      startAtSec: pair.outgoingStartSec,
      bars: effectiveBars,
      durationSec: effectiveDurationSec,
      strategy,
      targetPlaybackRate: planTargetPlaybackRate,
      pitchLock: strategy !== 'vinyl_brake' && strategy !== 'backspin_cut',
      score: breakdown,
      vocalCollisionProbability: vocalReport.probability,
      vocalReport,
      effects,
      confidence: Number(clamp(baseDecision.confidence * 0.6 + modelScore.probability * 0.4, 0.2, 0.98).toFixed(3)),
      reason: baseDecision.reason,
      explanation: [
        ...baseDecision.explanation,
        `Score modèle Stage 12 (${strategy}) : ${Math.round(modelScore.probability * 100)} %.`,
        vocalReport.explanation,
      ],
      actions,
    };
    const postSilencePenalty =
      hasGrooveCandidate &&
      pair.incomingKind === 'post_silence' &&
      pair.incomingStartSec <= toIntro + 1.5
        ? 12
        : 0;
    ranked.push({
      total: breakdown.totalScore + modelScore.probability * 20 - postSilencePenalty,
      plan,
    });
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
