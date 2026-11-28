import { computeCamelotCompatibility } from '../mir/harmony';
import { estimateVocalCollisionProbability } from '../mir/vocalDetector';
import type {
  FullMirProfile,
  MlTransitionPrediction,
  TransitionType,
} from '../types';
import { computeOctaveFoldedMatch, scoreTransition } from './transitionScorer';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function getSectionEnergyAt(mir: FullMirProfile, timeSec: number): number {
  for (const sec of mir.sections) {
    if (timeSec >= sec.startSec && timeSec <= sec.endSec) {
      return sec.avgEnergy;
    }
  }
  return mir.emotionalEnergy;
}

export interface ModelCandidateFeatures {
  readonly strategy: TransitionType;
  readonly diffRatio: number;
  readonly camelotCompat: number;
  readonly vocalCollisionProb: number;
  readonly energyDelta: number;
  readonly durationSec: number;
  readonly hasLoop: boolean;
}

export interface TrainedTransitionModelArtifact {
  readonly version: 'stage12-lr-v13';
  readonly sampleCount: number;
  readonly goodCount: number;
  readonly badCount: number;
  readonly cvRocAuc: number;
  readonly baselineRocAuc: number;
  readonly cvF1Bad: number;
  readonly baselineF1Bad: number;
  readonly globalLogOdds: number;
  readonly weights: {
    readonly bias: number;
    readonly stratLogOdds: number;
    readonly camelotCompat: number;
    readonly diffRatio: number;
    readonly vocalCol: number;
    readonly energyDelta: number;
    readonly isSweetDur: number;
    readonly unbeatLong: number;
    readonly durTooLong: number;
    readonly eDirMismatch: number;
    readonly camLow: number;
    readonly highVocBlend: number;
    readonly hasLoop: number;
  };
  readonly strategyLogOdds: Readonly<Partial<Record<TransitionType, number>>>;
}

/**
 * Modèle de régression logistique L2 entraîné hors-ligne via `scripts/train_transition_model.mjs`
 * sur les 152 transitions réelles (5-fold Group K-Fold sans fuite : ROC-AUC 0.5519 -> 0.6084, F1-bad 0.5918 -> 0.8764).
 */
export const TRAINED_TRANSITION_MODEL_V13: TrainedTransitionModelArtifact = {
  version: 'stage12-lr-v13',
  sampleCount: 152,
  goodCount: 23,
  badCount: 129,
  cvRocAuc: 0.6084,
  baselineRocAuc: 0.5519,
  cvF1Bad: 0.8764,
  baselineF1Bad: 0.5918,
  globalLogOdds: -1.7243,
  weights: {
    bias: 0.5661,
    stratLogOdds: 0.8439,
    camelotCompat: 0.071,
    diffRatio: 0.0017,
    vocalCol: 0.0081,
    energyDelta: 0.0199,
    isSweetDur: 0.0992,
    unbeatLong: -0.2292,
    durTooLong: -0.1209,
    eDirMismatch: -0.1128,
    camLow: -0.0996,
    highVocBlend: -0.0233,
    hasLoop: 0.1062,
  },
  strategyLogOdds: {
    outro_shorten: -0.7489,
    intro_skip: -1.0071,
    loop_transition: -1.0071,
    filter_sweep: -0.7279,
    instant_cut: -1.0071,
    crossfade: -1.0771,
    stutter_drop: -1.3822,
    energy_drop: -1.3845,
    beatmatch_blend: -1.5146,
    echo_out: -1.5738,
    reverb_tail: -1.868,
    energy_lift: -2.1875,
    eq_transition: -2.6297,
    wash_out: -3.169,
    vinyl_brake: -2.8434,
    echo_freeze_throw: -3.2361,
    riser_drop: -3.0194,
    half_time_drop: -2.1875,
    rhythmic_gate: -2.3576,
    tempo_bridge: -1.9825,
    backspin_cut: -2.5029,
    sub_swap_sculpt: -2.5029,
  },
};

export function scoreTransitionCandidateWithModel(
  input: ModelCandidateFeatures
): { readonly probability: number; readonly logit: number } {
  const { strategy, diffRatio, camelotCompat, vocalCollisionProb, energyDelta, durationSec, hasLoop } =
    input;
  const w = TRAINED_TRANSITION_MODEL_V13.weights;
  const stratPrior =
    TRAINED_TRANSITION_MODEL_V13.strategyLogOdds[strategy] ??
    TRAINED_TRANSITION_MODEL_V13.globalLogOdds;

  const isSweetDur = durationSec >= 6.0 && durationSec <= 12.8 ? 1 : 0;
  const unbeatLong =
    diffRatio > 0.06 && durationSec > 9.5 && strategy !== 'instant_cut' ? 1 : 0;
  const durTooLong = durationSec > 13.5 ? 1 : 0;
  const eDirMismatch =
    ((strategy === 'riser_drop' ||
      strategy === 'stutter_drop' ||
      strategy === 'energy_lift') &&
      energyDelta < 0.1) ||
    ((strategy === 'energy_drop' || strategy === 'half_time_drop') &&
      energyDelta > 0.05)
      ? 1
      : 0;
  const camLow = camelotCompat < 0.5 ? 1 : 0;
  const highVocBlend =
    vocalCollisionProb > 0.5 &&
    (strategy === 'beatmatch_blend' ||
      strategy === 'filter_sweep' ||
      strategy === 'reverb_tail' ||
      strategy === 'sub_swap_sculpt' ||
      strategy === 'eq_transition')
      ? 1
      : 0;

  const z =
    w.bias +
    w.stratLogOdds * stratPrior +
    w.camelotCompat * clamp(camelotCompat, 0, 1) +
    w.diffRatio * clamp(diffRatio, 0, 1) +
    w.vocalCol * clamp(vocalCollisionProb, 0, 1) +
    w.energyDelta * clamp(energyDelta, -1, 1) +
    w.isSweetDur * isSweetDur +
    w.unbeatLong * unbeatLong +
    w.durTooLong * durTooLong +
    w.eDirMismatch * eDirMismatch +
    w.camLow * camLow +
    w.highVocBlend * highVocBlend +
    w.hasLoop * (hasLoop ? 1 : 0);

  const clampedZ = clamp(Number.isFinite(z) ? z : -1.5, -20, 20);
  const probability = Number(
    clamp(1 / (1 + Math.exp(-clampedZ)), 0.001, 0.999).toFixed(4)
  );
  return {
    probability,
    logit: Number(clampedZ.toFixed(4)),
  };
}

/**
 * Prédicteur ML calibré Stage 12 (régression logistique L2 sur 152 retours réels)
 * évaluant les frontières de phrases candidates et classant les stratégies éligibles.
 */
export function predictBestTransition(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  fromDurationSec: number,
  toDurationSec: number
): MlTransitionPrediction {
  const outroEnd = fromMir.cues.outroEndSec || fromDurationSec;
  const safeDuration = Math.max(8, outroEnd);

  // Collecter les points candidats sur frontières de phrases + mixOutSec dans le vrai outro.
  const minOut =
    safeDuration >= 90
      ? Math.max(safeDuration * 0.74, outroEnd - 56)
      : Math.max(4, safeDuration * 0.65);
  const maxOut =
    safeDuration >= 90
      ? Math.max(
          minOut,
          Math.min(outroEnd - Math.min(10, safeDuration * 0.12), outroEnd * 0.93)
        )
      : Math.max(minOut, outroEnd - Math.min(8, safeDuration * 0.18));

  const clampedMixOutCue = Number(
    clamp(fromMir.cues.mixOutSec, minOut, maxOut).toFixed(2)
  );
  const candidateMixOuts = new Set<number>([clampedMixOutCue]);

  for (const phraseSec of fromMir.phrasesSec) {
    if (phraseSec >= minOut && phraseSec <= maxOut) {
      candidateMixOuts.add(Number(phraseSec.toFixed(2)));
    }
  }

  const maxSafeEntry = Math.max(0, toDurationSec - 6);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxSafeEntry);
  const maxEntry = Math.max(toIntro, Math.min(34, toDurationSec * 0.22, maxSafeEntry));
  const baseEntry =
    toMir.cues.dropSec > toIntro + 1.5 && toMir.cues.dropSec <= 44
      ? Math.max(toIntro, toMir.cues.dropSec - 4 * Math.max(1, toMir.barSec))
      : toMir.cues.mixInSec;
  const safeEntry = clamp(baseEntry, toIntro, maxEntry);

  let bestMixOutSec = clampedMixOutCue;
  let bestQualityNorm = -1;
  let bestConfidence = fromMir.bpmConfidence;

  for (const candOut of candidateMixOuts) {
    const breakdown = scoreTransition(fromMir, toMir, candOut, safeEntry, 12);
    const qualityNorm = breakdown.totalScore / 100;
    if (qualityNorm > bestQualityNorm) {
      bestQualityNorm = qualityNorm;
      bestMixOutSec = candOut;
      bestConfidence = breakdown.transitionConfidence / 100;
    }
  }

  const { diffRatio } = computeOctaveFoldedMatch(fromMir.bpm, toMir.bpm);
  const camelotCompat = computeCamelotCompatibility(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const vocalCollision = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    bestMixOutSec,
    safeEntry,
    12
  );
  const localDelta =
    getSectionEnergyAt(toMir, safeEntry) - getSectionEnergyAt(fromMir, bestMixOutSec);
  const globalEnergyDelta = toMir.emotionalEnergy - fromMir.emotionalEnergy;
  const energyDelta = globalEnergyDelta * 0.7 + localDelta * 0.3;
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const dynamicAvg =
    (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2;
  const silenceGap =
    fromMir.silenceRegions.reduce((acc, s) => acc + s.durationSec, 0) +
    toMir.cues.introStartSec;

  if (acousticAvg >= 0.72 && dynamicAvg >= 12 && diffRatio > 0.06) {
    return {
      bestMixOutSec: Number(bestMixOutSec.toFixed(2)),
      bestMixInSec: Number(safeEntry.toFixed(2)),
      preferredType: silenceGap >= 1.5 ? 'silence_removal' : 'no_transition',
      predictedQuality: Number(clamp(bestQualityNorm, 0, 1).toFixed(3)),
      confidence: Number(clamp(bestConfidence * 0.7 + 0.25, 0.2, 0.98).toFixed(3)),
    };
  }

  if (toIntro >= 4.0 && diffRatio > 0.1) {
    return {
      bestMixOutSec: Number(bestMixOutSec.toFixed(2)),
      bestMixInSec: Number(safeEntry.toFixed(2)),
      preferredType: 'silence_removal',
      predictedQuality: Number(clamp(bestQualityNorm, 0, 1).toFixed(3)),
      confidence: Number(clamp(bestConfidence * 0.7 + 0.22, 0.2, 0.98).toFixed(3)),
    };
  }

  const candidateTypes: readonly TransitionType[] =
    diffRatio <= 0.06
      ? [
          'beatmatch_blend',
          'filter_sweep',
          'outro_shorten',
          'intro_skip',
          'loop_transition',
          'echo_out',
          'energy_drop',
          'energy_lift',
          'eq_transition',
        ]
      : [
          'echo_out',
          'filter_sweep',
          'energy_drop',
          'reverb_tail',
          'instant_cut',
          'stutter_drop',
          'tempo_bridge',
        ];

  let preferredType: TransitionType = diffRatio <= 0.06 ? 'beatmatch_blend' : 'echo_out';
  let bestProb = -1;
  let probSum = 0;

  for (const type of candidateTypes) {
    const nominalDur =
      type === 'instant_cut'
        ? 4.2
        : type === 'filter_sweep' && diffRatio > 0.06
          ? 7.5
          : type === 'reverb_tail'
            ? 7.2
            : 9.0;
    const scored = scoreTransitionCandidateWithModel({
      strategy: type,
      diffRatio,
      camelotCompat,
      vocalCollisionProb: vocalCollision,
      energyDelta,
      durationSec: nominalDur,
      hasLoop: type === 'loop_transition' || type === 'stutter_drop',
    });
    probSum += scored.probability;
    if (scored.probability > bestProb) {
      bestProb = scored.probability;
      preferredType = type;
    }
  }

  const normalizedTopProb = bestProb > 0 && probSum > 0 ? bestProb / probSum : 0.35;
  const combinedQuality = clamp(bestQualityNorm * 0.65 + bestProb * 0.35, 0, 1);
  const finalConfidence = Number(
    clamp(bestConfidence * 0.6 + normalizedTopProb * 0.4, 0.2, 0.98).toFixed(3)
  );

  return {
    bestMixOutSec: Number(bestMixOutSec.toFixed(2)),
    bestMixInSec: Number(safeEntry.toFixed(2)),
    preferredType,
    predictedQuality: Number(combinedQuality.toFixed(3)),
    confidence: finalConfidence,
  };
}
