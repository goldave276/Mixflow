import { computeCamelotCompatibility, computeRequiredSemitoneShift } from '../mir/harmony';
import { estimateVocalCollisionProbability } from '../mir/vocalDetector';
import type { FullMirProfile, TransitionScoreBreakdown } from '../types';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function computeOctaveFoldedMatch(
  fromBpm: number | undefined,
  toBpm: number | undefined
): {
  readonly ratio: number;
  readonly diffRatio: number;
  readonly octaveScale: 0.5 | 1 | 2;
} {
  if (
    fromBpm === undefined ||
    toBpm === undefined ||
    fromBpm <= 0 ||
    toBpm <= 0
  ) {
    return { ratio: 1, diffRatio: 0, octaveScale: 1 };
  }

  const scales: readonly (0.5 | 1 | 2)[] = [0.5, 1, 2];
  let bestScale: 0.5 | 1 | 2 = 1;
  let bestRatio = fromBpm / toBpm;
  let bestDiff = Math.abs(bestRatio - 1);

  for (const scale of scales) {
    const candidateRatio = (fromBpm * scale) / toBpm;
    const diff = Math.abs(candidateRatio - 1);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestRatio = candidateRatio;
      bestScale = scale;
    }
  }

  return {
    ratio: Number(bestRatio.toFixed(4)),
    diffRatio: Number(bestDiff.toFixed(4)),
    octaveScale: bestScale,
  };
}

function getEnergyNearTime(mir: FullMirProfile, timeSec: number): number {
  if (mir.energyCurve.length === 0) return mir.emotionalEnergy;
  const idx = Math.max(
    0,
    Math.min(
      mir.energyCurve.length - 1,
      Math.floor((timeSec - mir.firstBeatSec) / Math.max(0.5, mir.barSec))
    )
  );
  return mir.energyCurve[idx] ?? mir.emotionalEnergy;
}

export function scoreTransition(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  candidateMixOutSec: number,
  candidateEntrySec: number,
  overlapSec = 12,
  noveltyScore = 100
): TransitionScoreBreakdown {
  // 1. Tempo compatibility (0..100), pénalisant au-delà de ±6%
  const { diffRatio } = computeOctaveFoldedMatch(fromMir.bpm, toMir.bpm);
  let tempoCompatibility = 100;
  if (diffRatio <= 0.06) {
    tempoCompatibility = 100 - (diffRatio / 0.06) * 28;
  } else if (diffRatio <= 0.14) {
    tempoCompatibility = 72 - ((diffRatio - 0.06) / 0.08) * 52;
  } else {
    tempoCompatibility = Math.max(5, 20 - (diffRatio - 0.14) * 50);
  }

  // 2. Key compatibility (0..100) avec bonus léger si 1 demi-ton résout le conflit
  const directKey = computeCamelotCompatibility(fromMir.camelotKey, toMir.camelotKey);
  const shiftNeeded = computeRequiredSemitoneShift(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const effectiveKey =
    directKey >= 0.7 ? directKey : shiftNeeded !== null ? 0.8 : directKey;
  const keyCompatibility = effectiveKey * 100;

  // 3. Phrase compatibility (distance à une frontière de 4 mesures)
  let minPhraseDist = fromMir.barSec * 2;
  for (const pSec of fromMir.phrasesSec) {
    const d = Math.abs(candidateMixOutSec - pSec);
    if (d < minPhraseDist) minPhraseDist = d;
  }
  const phraseCompatibility = clamp(
    100 - (minPhraseDist / Math.max(0.5, fromMir.barSec * 2)) * 45,
    35,
    100
  );

  // 4. Vocal overlap score (100 = zéro collision vocale)
  const collisionProb = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    candidateMixOutSec,
    candidateEntrySec,
    overlapSec
  );
  const vocalOverlapScore = (1 - collisionProb) * 100;

  // 5. Energy evolution (maintien du flux sans chute brutale non maîtrisée)
  const eOut = getEnergyNearTime(fromMir, candidateMixOutSec);
  const eIn = getEnergyNearTime(toMir, candidateEntrySec);
  const delta = eIn - eOut;
  const absDelta = Math.abs(delta);
  const energyEvolution = clamp(
    delta >= -0.08 ? 96 - absDelta * 55 : 88 - absDelta * 95,
    25,
    100
  );

  // 6 & 7. Qualité de fin / début
  const endingQuality = fromMir.endingQuality * 100;
  const beginningQuality = toMir.beginningQuality * 100;

  // 8. Confiance globale MIR
  const transitionConfidence = clamp(
    (fromMir.bpmConfidence * 0.42 +
      toMir.bpmConfidence * 0.42 +
      Math.min(fromMir.keyConfidence, toMir.keyConfidence) * 0.16) *
      100,
    20,
    99
  );

  const safeNovelty = clamp(noveltyScore, 0, 100);

  // Barème normalisé 100 pts (PLAN §9) : la nouveauté (4 %) ne domine jamais les contraintes musicales.
  const totalScore = clamp(
    tempoCompatibility * 0.2 +
      keyCompatibility * 0.15 +
      phraseCompatibility * 0.15 +
      vocalOverlapScore * 0.2 +
      energyEvolution * 0.1 +
      endingQuality * 0.08 +
      beginningQuality * 0.08 +
      safeNovelty * 0.04,
    0,
    100
  );

  return {
    tempoCompatibility: Number(tempoCompatibility.toFixed(1)),
    keyCompatibility: Number(keyCompatibility.toFixed(1)),
    phraseCompatibility: Number(phraseCompatibility.toFixed(1)),
    vocalOverlapScore: Number(vocalOverlapScore.toFixed(1)),
    energyEvolution: Number(energyEvolution.toFixed(1)),
    endingQuality: Number(endingQuality.toFixed(1)),
    beginningQuality: Number(beginningQuality.toFixed(1)),
    transitionConfidence: Number(transitionConfidence.toFixed(1)),
    noveltyScore: Number(safeNovelty.toFixed(1)),
    totalScore: Number(totalScore.toFixed(1)),
  };
}
