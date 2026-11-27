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

/**
 * Prédicteur ML léger à poids calibrés (régression multi-critères + softmax sur types de transition)
 * évaluant les frontières de phrases candidates pour sélectionner le meilleur point et le meilleur style.
 */
export function predictBestTransition(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  fromDurationSec: number,
  toDurationSec: number
): MlTransitionPrediction {
  const outroEnd = fromMir.cues.outroEndSec || fromDurationSec;
  const safeDuration = Math.max(8, outroEnd);

  // Collecter les points candidats sur frontières de phrases + mixOutSec.
  // Si structure.ts a détecté une sortie anticipée (~3/5 pour 2e partie répétitive),
  // rester dans le voisinage de mixOutSec pour ne pas repousser la sortie en fin de piste.
  const candidateMixOuts = new Set<number>([fromMir.cues.mixOutSec]);
  const earlyExitDetected =
    safeDuration >= 90 &&
    fromMir.cues.mixOutSec >= safeDuration * 0.54 &&
    fromMir.cues.mixOutSec <= safeDuration * 0.67;
  const minOut = earlyExitDetected
    ? Math.max(safeDuration * 0.54, fromMir.cues.mixOutSec - 12)
    : Math.max(4, safeDuration * 0.55);
  const maxOut = earlyExitDetected
    ? Math.min(outroEnd - 8, fromMir.cues.mixOutSec + 14)
    : Math.max(minOut, outroEnd - Math.min(10, safeDuration * 0.2));

  for (const phraseSec of fromMir.phrasesSec) {
    if (phraseSec >= minOut && phraseSec <= maxOut) {
      candidateMixOuts.add(Number(phraseSec.toFixed(2)));
    }
  }

  const baseEntry =
    toMir.cues.dropSec > toMir.cues.introStartSec + 1.5
      ? Math.max(
          toMir.cues.introStartSec,
          toMir.cues.dropSec - 4 * Math.max(1, toMir.barSec)
        )
      : toMir.cues.mixInSec;
  const safeEntry = clamp(baseEntry, 0, Math.max(0, toDurationSec - 6));

  let bestMixOutSec = fromMir.cues.mixOutSec;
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

  // Vecteur de features normalisées pour inférence softmax du type optimal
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
  const energyDelta =
    getSectionEnergyAt(toMir, safeEntry) - getSectionEnergyAt(fromMir, bestMixOutSec);
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
  const dynamicAvg =
    (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2;
  const silenceGap =
    (fromMir.silenceRegions.reduce((acc, s) => acc + s.durationSec, 0) +
      toMir.cues.introStartSec) /
    10;

  const logits: readonly { readonly type: TransitionType; readonly score: number }[] =
    [
      {
        type: 'beatmatch_blend',
        score:
          (diffRatio <= 0.06 ? 2.4 : -3.0) +
          camelotCompat * 1.1 +
          danceAvg * 1.6 -
          vocalCollision * 1.4 -
          acousticAvg * 1.2,
      },
      {
        type: 'eq_transition',
        score:
          (diffRatio <= 0.06 ? 2.0 : -2.2) +
          danceAvg * 1.4 +
          (1 - camelotCompat) * 0.9 -
          vocalCollision * 0.8,
      },
      {
        type: 'filter_sweep',
        score:
          (diffRatio <= 0.06 ? 1.4 : 0.4) +
          Math.abs(energyDelta) * 1.1 -
          acousticAvg * 0.9,
      },
      {
        type: 'echo_out',
        score:
          (diffRatio > 0.06 ? 2.2 : 0.6) +
          vocalCollision * 1.8 -
          acousticAvg * 0.5,
      },
      {
        type: 'reverb_tail',
        score:
          acousticAvg * 2.1 +
          vocalCollision * 0.9 +
          (dynamicAvg >= 10 ? 0.8 : 0) -
          danceAvg * 0.8,
      },
      {
        type: 'loop_transition',
        score:
          (diffRatio <= 0.06 ? 1.1 : -1.5) +
          vocalCollision * 1.5 +
          (fromMir.vocals.dominantVocalClass === 'rap' ? 1.1 : 0),
      },
      {
        type: 'crossfade',
        score: 0.7 + acousticAvg * 0.8 + (1 - vocalCollision) * 0.7,
      },
      {
        type: 'energy_lift',
        score: energyDelta > 0.22 ? 2.4 + energyDelta : -2.0,
      },
      {
        type: 'energy_drop',
        score: energyDelta < -0.24 ? 2.3 + Math.abs(energyDelta) : -2.0,
      },
      {
        type: 'instant_cut',
        score:
          (diffRatio > 0.14 ? 1.6 : -1.2) +
          (Math.min(fromMir.bpmConfidence, toMir.bpmConfidence) < 0.35 ? 1.2 : 0),
      },
      {
        type: 'silence_removal',
        score: silenceGap > 0.2 ? 1.5 + silenceGap : -2.5,
      },
      {
        type: 'no_transition',
        score:
          acousticAvg >= 0.72 && dynamicAvg >= 12
            ? 2.8 + acousticAvg
            : -3.5,
      },
    ];

  let maxLogit = -Infinity;
  let preferredType: TransitionType = 'crossfade';
  for (const entry of logits) {
    if (entry.score > maxLogit) {
      maxLogit = entry.score;
      preferredType = entry.type;
    }
  }

  let expSum = 0;
  for (const entry of logits) {
    expSum += Math.exp(entry.score - maxLogit);
  }
  const topProb = 1 / Math.max(1, expSum);
  const finalConfidence = Number(
    clamp(bestConfidence * 0.6 + topProb * 0.4, 0.2, 0.98).toFixed(3)
  );

  return {
    bestMixOutSec: Number(bestMixOutSec.toFixed(2)),
    bestMixInSec: Number(safeEntry.toFixed(2)),
    preferredType,
    predictedQuality: Number(clamp(bestQualityNorm, 0, 1).toFixed(3)),
    confidence: finalConfidence,
  };
}
