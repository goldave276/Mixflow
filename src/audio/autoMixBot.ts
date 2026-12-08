import type {
  AutoMixConfig,
  AutoStrategy,
  BotTransitionPlan,
  DeckId,
  TrackAnalysis,
} from '../types/music';
import {
  decideAutoMixTransition,
  MAX_BEATMATCH_RATIO,
  selectBestTransitionPlan,
} from './engine/ai/decisionEngine';
import { computeDspAutomation } from './engine/ai/transitionCurves';
import { evaluateChoreographyDsp } from './engine/ai/generativeComposer';
import { computeOctaveFoldedMatch } from './engine/ai/transitionScorer';
import {
  computeCamelotCompatibility,
  computeSmartOrderAverageScore,
  parseCamelotKey,
  scorePairCompatibility,
  sortTracksHarmonically,
  type TrackOrderInfo,
} from './engine/mir/harmony';
import type {
  CreativeRecipe,
  DspAutomationPoint,
  FullMirProfile,
  TransitionChoreography,
} from './engine/types';

export type TransitionCurvePoint = DspAutomationPoint;

export interface BuildTransitionPlanParams {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly config: AutoMixConfig;
  readonly fromDurationSec: number;
  readonly toDurationSec?: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
  readonly recentStrategies?: readonly AutoStrategy[];
  readonly fromTrackId?: string;
  readonly toTrackId?: string;
  readonly forceSafe?: boolean;
  readonly lockedStrategy?: AutoStrategy | null;
  readonly seed?: number;
  readonly recentChoreographies?: readonly (readonly number[])[];
}

export interface BeatAlignedEntryParams {
  readonly deckACurrentTime: number;
  readonly toDurationSec: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
  readonly strategy: AutoStrategy;
  readonly transitionBars: number;
  readonly preferredEntrySec?: number;
}

export {
  computeCamelotCompatibility,
  computeOctaveFoldedMatch,
  computeSmartOrderAverageScore,
  parseCamelotKey,
  scorePairCompatibility,
  sortTracksHarmonically,
  type TrackOrderInfo,
};

export const computeHarmonicCompatibility = computeCamelotCompatibility;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function isFallbackAnalysis(analysis: TrackAnalysis | undefined): boolean {
  return analysis?.analysisKind === 'fallback';
}

function buildFallbackMir(
  analysis: TrackAnalysis | undefined,
  durationSec: number
): FullMirProfile {
  const safeDuration = Math.max(6, durationSec);
  const bpm = analysis?.bpm ?? 120;
  const barSec = analysis?.barSec ?? (60 / clamp(bpm, 60, 175)) * 4;
  const firstBeatSec = analysis?.firstBeatSec ?? 0;
  const cues = analysis?.cues ?? {
    introStartSec: 0,
    mixInSec: 0,
    dropSec: 0,
    mixOutSec: Math.max(2, safeDuration - 16),
    outroEndSec: safeDuration,
  };

  const phrasesSec: number[] = [];
  for (let t = firstBeatSec; t < safeDuration; t += barSec * 4) {
    phrasesSec.push(Number(t.toFixed(2)));
  }

  return {
    bpm,
    bpmConfidence:
      analysis?.analysisKind === 'fallback' ? 0.25 : (analysis?.confidence ?? 0.5),
    firstBeatSec,
    barSec,
    beatGridSec: [firstBeatSec],
    downbeatsSec: [firstBeatSec],
    barsSec: [firstBeatSec],
    phrasesSec,
    sections: [
      {
        label: 'verse',
        startSec: cues.introStartSec,
        endSec: cues.outroEndSec,
        avgEnergy: 0.65,
        vocalDensity: 0.45,
      },
    ],
    vocals: {
      segments: [],
      overallVocalRatio: 0.4,
      dominantVocalClass: 'instrumental',
    },
    loudness: {
      integratedLufs: -14,
      rmsDb: -15,
      peakDb: -1,
      dynamicRangeDb: 7,
      recommendedTrimGain: 1,
    },
    key: analysis?.musicalKey ?? 'A minor',
    camelotKey: analysis?.camelotKey ?? '8A',
    keyConfidence: 0.65,
    spectralCentroidHz: 1800,
    mfccMean: new Array<number>(13).fill(0),
    chromaMean: new Array<number>(12).fill(1 / 12),
    onsetsSec: [],
    silenceRegions: [],
    energyCurve: [0.65, 0.65, 0.65, 0.65],
    emotionalEnergy: 0.65,
    danceability: 0.72,
    acousticness: 0.25,
    endingQuality: 0.65,
    beginningQuality: 0.65,
    cues,
  };
}

export function computeTargetPlaybackRate(
  fromBpm: number | undefined,
  toBpm: number | undefined,
  beatmatchEnabled: boolean,
  maxShiftRatio = MAX_BEATMATCH_RATIO
): number {
  if (
    !beatmatchEnabled ||
    fromBpm === undefined ||
    toBpm === undefined ||
    fromBpm <= 0 ||
    toBpm <= 0
  ) {
    return 1;
  }

  const { ratio } = computeOctaveFoldedMatch(fromBpm, toBpm);
  const boundedShift = clamp(maxShiftRatio, 0, MAX_BEATMATCH_RATIO);
  return Number(clamp(ratio, 1 - boundedShift, 1 + boundedShift).toFixed(4));
}

/**
 * Progression à partir de laquelle Deck B doit réellement lancer sa lecture.
 * Pour les transitions d'impact (wash_out, vinyl_brake, stutter_drop, echo_out, instant_cut),
 * Deck B reste calé à son point d'entrée jusqu'au point de bascule pour zéro temps mort.
 */
export function getDeferredIncomingStartProgress(
  strategy: AutoStrategy,
  choreography?: TransitionChoreography
): number {
  if (choreography) {
    // Le deck B doit être lancé à gain nul avant le geste de bascule. Le DSP
    // décide quand il devient audible ; attendre ici provoquait un faux cut
    // dès que A arrivait à zéro, surtout pour `space_handoff`.
    return 0;
  }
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

/**
 * Pont de tempo dual-deck (façon Apple Music AutoMix) :
 * A glisse vers le tempo médian (0..35 %), plateau synchronisé (35..62 %),
 * puis B revient progressivement vers 1.0 (62..100 %), sans jamais dépasser ±6 % par platine.
 */
export function computeTempoBridgeRates(
  progress: number,
  toMidRate: number
): { readonly fromRate: number; readonly toRate: number } {
  const safeToMid = clamp(toMidRate, 0.944, 1.058);
  const fromMid = clamp(1 / safeToMid, 0.942, 1.06);
  const easeInOut = (u: number): number => {
    const t = clamp(u, 0, 1);
    return t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t);
  };

  if (progress < 0.35) {
    const e = easeInOut(progress / 0.35);
    return {
      fromRate: Number((1 + (fromMid - 1) * e).toFixed(4)),
      toRate: Number(safeToMid.toFixed(4)),
    };
  }
  if (progress <= 0.62) {
    return {
      fromRate: Number(fromMid.toFixed(4)),
      toRate: Number(safeToMid.toFixed(4)),
    };
  }
  const e = easeInOut((progress - 0.62) / 0.38);
  return {
    fromRate: Number(fromMid.toFixed(4)),
    toRate: Number((safeToMid + (1 - safeToMid) * e).toFixed(4)),
  };
}

export function computeEchoDelaySec(
  bpm: number | undefined,
  division: 0.5 | 0.75 = 0.5
): number {
  const safeBpm = clamp(bpm ?? 120, 64, 172);
  const rawDelay = (60 / safeBpm) * division;
  return Number(clamp(rawDelay, 0.15, 0.75).toFixed(4));
}

export function computePhaseLockRate(
  baseRate: number,
  deckATime: number,
  deckBTime: number,
  fromAnalysis?: TrackAnalysis,
  toAnalysis?: TrackAnalysis
): number {
  if (!fromAnalysis || !toAnalysis) {
    return Number(clamp(baseRate, 0.9, 1.1).toFixed(4));
  }

  const { octaveScale } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  const beatSecA = 60 / clamp(fromAnalysis.bpm * octaveScale, 60, 220);
  const beatSecB = 60 / clamp(toAnalysis.bpm, 60, 220);

  const relA = deckATime - fromAnalysis.firstBeatSec;
  const relB = deckBTime - toAnalysis.firstBeatSec;

  const phaseA = (((relA % beatSecA) + beatSecA) % beatSecA) / beatSecA;
  const phaseB = (((relB % beatSecB) + beatSecB) % beatSecB) / beatSecB;

  let err = phaseA - phaseB;
  if (err > 0.5) err -= 1;
  if (err < -0.5) err += 1;

  if (Math.abs(err) < 0.018) {
    return Number(clamp(baseRate, 0.9, 1.1).toFixed(4));
  }

  const nudge = clamp(err * 0.22, -0.04, 0.04);
  return Number(clamp(baseRate * (1 + nudge), 0.9, 1.1).toFixed(4));
}

/**
 * Calcule le glissement progressif des vitesses après le bass-swap (51.5 % → 100 %)
 * avec une courbe ease-in-out quadratique (dérivée nulle aux bornes).
 */
export function computeTempoRampRates(
  progress: number,
  targetRate: number
): { readonly fromRate: number; readonly toRate: number } {
  const safeTarget = clamp(targetRate, 0.9, 1.1);
  if (safeTarget === 1 || progress <= 0.515) {
    return { fromRate: 1, toRate: Number(safeTarget.toFixed(4)) };
  }
  const t = clamp((progress - 0.515) / 0.485, 0, 1);
  const eased = t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t);
  const toRate = safeTarget + (1 - safeTarget) * eased;
  const fromEndRate = 1 / safeTarget;
  const fromRate = 1 + (fromEndRate - 1) * eased;
  return {
    fromRate: Number(fromRate.toFixed(4)),
    toRate: Number(toRate.toFixed(4)),
  };
}

export function computeBeatAlignedEntrySec(params: BeatAlignedEntryParams): number {
  const {
    deckACurrentTime,
    toDurationSec,
    fromAnalysis,
    toAnalysis,
    strategy,
    transitionBars,
    preferredEntrySec,
  } = params;

  const toIntro = toAnalysis?.cues.introStartSec ?? 0;
  const maxSafeEntry = Math.max(0, toDurationSec - 3);

  const toBarSec =
    toAnalysis?.barSec ?? (60 / clamp(toAnalysis?.bpm ?? 120, 64, 172)) * 4;
  const requestedEntry = clamp(preferredEntrySec ?? toIntro, 0, maxSafeEntry);
  const grooveEntry =
    requestedEntry > toIntro + 0.5
      ? requestedEntry
      : (toAnalysis?.cues.mixInSec ?? 0) > toIntro + 0.5
        ? toAnalysis!.cues.mixInSec
        : (toAnalysis?.cues.dropSec ?? 0) > toIntro + 1.5
          ? Math.max(toIntro, (toAnalysis?.cues.dropSec ?? toIntro) - (transitionBars / 2) * toBarSec)
          : requestedEntry;
  const gridIndex = Math.max(
    0,
    Math.round((grooveEntry - (toAnalysis?.firstBeatSec ?? 0)) / Math.max(0.5, toBarSec))
  );
  const phraseAlignedEntry = clamp(
    (toAnalysis?.firstBeatSec ?? 0) + gridIndex * toBarSec,
    toIntro,
    maxSafeEntry
  );

  if (
    strategy === 'echo_out' ||
    strategy === 'wash_out' ||
    strategy === 'vinyl_brake' ||
    strategy === 'stutter_drop' ||
    strategy === 'riser_drop' ||
    strategy === 'rhythmic_gate' ||
    strategy === 'half_time_drop' ||
    strategy === 'backspin_cut' ||
    strategy === 'echo_freeze_throw' ||
    strategy === 'reverb_tail' ||
    strategy === 'crossfade' ||
    strategy === 'instant_cut' ||
    strategy === 'silence_removal' ||
    strategy === 'no_transition' ||
    strategy === 'energy_drop'
  ) {
    return Number(phraseAlignedEntry.toFixed(3));
  }

  const toDrop = toAnalysis?.cues.dropSec ?? toIntro;
  const halfBars = transitionBars / 2;

  const baseEntry =
    preferredEntrySec !== undefined && preferredEntrySec > toIntro + 0.5
      ? preferredEntrySec
      : toDrop > toIntro + 1.5
        ? Math.max(toIntro, toDrop - halfBars * toBarSec)
        : (toAnalysis?.cues.mixInSec ?? toIntro);

  if (!fromAnalysis || !toAnalysis) {
    return Number(clamp(baseEntry, 0, maxSafeEntry).toFixed(3));
  }

  const { octaveScale } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  const beatSecA = 60 / clamp(fromAnalysis.bpm * octaveScale, 60, 220);
  const beatSecB = 60 / clamp(toAnalysis.bpm, 60, 220);

  const relA = Math.max(0, deckACurrentTime - fromAnalysis.firstBeatSec);
  const phaseA = (relA % beatSecA) / beatSecA;

  const k = Math.round((baseEntry - toAnalysis.firstBeatSec) / beatSecB);
  const aligned = toAnalysis.firstBeatSec + (k + phaseA) * beatSecB;
  const safeAligned = aligned < 0 ? aligned + beatSecB : aligned;

  return Number(clamp(safeAligned, 0, maxSafeEntry).toFixed(3));
}

export function buildTransitionPlan(
  params: BuildTransitionPlanParams
): BotTransitionPlan {
  const {
    fromDeck,
    toDeck,
    config,
    fromDurationSec,
    toDurationSec = 180,
    fromAnalysis,
    toAnalysis,
    recentStrategies = [],
    fromTrackId,
    toTrackId,
    forceSafe,
    lockedStrategy,
    seed,
    recentChoreographies,
  } = params;

  const fromMir = fromAnalysis?.mir ?? buildFallbackMir(fromAnalysis, fromDurationSec);
  const toMir = toAnalysis?.mir ?? buildFallbackMir(toAnalysis, toDurationSec);
  const fallbackAnalysis =
    isFallbackAnalysis(fromAnalysis) || isFallbackAnalysis(toAnalysis);

  const decisionOptions = {
    fromTrackId,
    toTrackId,
    fromDeck,
    toDeck,
    // Une analyse de confiance faible ne doit pas convertir toute la
    // chorégraphie en simple crossfade. On conserve la génération de phrase
    // et les gestes DSP, mais on neutralise le pitch-rate plus bas pour éviter
    // d'inventer un beatmatch avec un BPM estimé.
    forceSafe,
    lockedStrategy,
    seed,
    recentChoreographies,
  } as const;

  const decision = decideAutoMixTransition(
    fromMir,
    toMir,
    fromDurationSec,
    toDurationSec,
    recentStrategies,
    decisionOptions
  );

  const selectedPlan =
    forceSafe || lockedStrategy
      ? decision.plan!
      : selectBestTransitionPlan({
          fromMir,
          toMir,
          fromDurationSec,
          toDurationSec,
          recentStrategies,
          options: decisionOptions,
        });

  const resolvedEchoDelaySec =
    selectedPlan.actions.find((a) => a.type === 'set-echo')?.delaySec ??
    decision.echoDelaySec;
  const loopAct = selectedPlan.actions.find((a) => a.type === 'start-loop');
  const resolvedLoopWindow =
    loopAct && loopAct.type === 'start-loop'
      ? { startSec: loopAct.startSec, endSec: loopAct.endSec }
      : forceSafe || lockedStrategy
        ? decision.loopWindow
        : undefined;

  return {
    fromDeck,
    toDeck,
    strategy: selectedPlan.strategy,
    bars: selectedPlan.bars,
    durationSec: selectedPlan.durationSec,
    triggerAtSec: selectedPlan.outgoingStartSec,
    entrySec: selectedPlan.incomingStartSec,
    targetPlaybackRate:
      config.enabled && !fallbackAnalysis ? selectedPlan.targetPlaybackRate : 1,
    echoDelaySec: resolvedEchoDelaySec,
    loopWindow: resolvedLoopWindow,
    recipe: selectedPlan.choreography ? undefined : decision.recipe,
    choreography: selectedPlan.choreography,
    plan: selectedPlan,
    score: selectedPlan.score,
    confidence: selectedPlan.confidence,
    vocalCollisionProb: selectedPlan.vocalCollisionProbability,
    explanation: selectedPlan.explanation,
    isActive: false,
    progress: 0,
    reason: fallbackAnalysis
      ? `Analyse audio partielle : ${selectedPlan.reason} (pitch lock désactivé).`
      : selectedPlan.reason,
  };
}

export function computeTransitionCurves(
  rawProgress: number,
  strategy: AutoStrategy,
  vocalCollisionProb = 0,
  recipe?: CreativeRecipe,
  choreography?: TransitionChoreography
): TransitionCurvePoint {
  if (choreography) {
    return evaluateChoreographyDsp(rawProgress, choreography, vocalCollisionProb);
  }
  return computeDspAutomation(rawProgress, strategy, vocalCollisionProb, recipe);
}
