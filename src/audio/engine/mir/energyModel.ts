import type { LoudnessMetrics, TrackVocalsSummary } from '../types';
import type { BarAcousticFeature } from './vocalDetector';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function computeEnergyMetrics(
  barFeatures: readonly BarAcousticFeature[],
  loudness: LoudnessMetrics,
  danceability: number,
  vocals: TrackVocalsSummary
): {
  readonly energyCurve: readonly number[];
  readonly emotionalEnergy: number;
  readonly acousticness: number;
  readonly endingQuality: number;
  readonly beginningQuality: number;
} {
  if (barFeatures.length === 0) {
    return {
      energyCurve: [0.5],
      emotionalEnergy: 0.5,
      acousticness: 0.3,
      endingQuality: 0.6,
      beginningQuality: 0.6,
    };
  }

  let maxRms = 1e-5;
  let flatnessSum = 0;
  let bassRatioSum = 0;

  for (const bar of barFeatures) {
    if (bar.totalRms > maxRms) maxRms = bar.totalRms;
    flatnessSum += bar.flatness;
    bassRatioSum += bar.bassRms / Math.max(1e-5, bar.totalRms);
  }

  const energyCurve: number[] = [];
  let energySum = 0;
  for (const bar of barFeatures) {
    const norm = Number(
      clamp(
        (bar.totalRms / maxRms) * 0.72 + (bar.bassRms / maxRms) * 0.28,
        0.04,
        1
      ).toFixed(3)
    );
    energyCurve.push(norm);
    energySum += norm;
  }

  const meanEnergy = energySum / energyCurve.length;
  const meanFlatness = flatnessSum / barFeatures.length;
  const meanBassRatio = bassRatioSum / barFeatures.length;

  // Acousticness : forte dynamique + faible flatness bruitée + faible densité sub électronique
  const dynamicFactor = clamp((loudness.dynamicRangeDb - 3) / 14, 0, 1);
  const harmonicPureFactor = clamp(1 - meanFlatness * 1.4, 0, 1);
  const nonSubFactor = clamp(1 - meanBassRatio * 1.15, 0, 1);
  const acousticness = Number(
    clamp(
      dynamicFactor * 0.4 + harmonicPureFactor * 0.35 + nonSubFactor * 0.25,
      0.02,
      0.99
    ).toFixed(3)
  );

  // Énergie émotionnelle : combinaison intensité moyenne, danceability, densité LUFS et présence vocale
  const lufsNorm = clamp((loudness.integratedLufs + 26) / 18, 0, 1);
  const emotionalEnergy = Number(
    clamp(
      meanEnergy * 0.38 +
        danceability * 0.32 +
        lufsNorm * 0.18 +
        vocals.overallVocalRatio * 0.12,
      0.05,
      0.99
    ).toFixed(3)
  );

  // Qualité de début (intro stable ou montée progressive) et de fin (groove tenu vs fade brutal)
  const headCount = Math.min(4, energyCurve.length);
  let headEnergy = 0;
  for (let i = 0; i < headCount; i++) headEnergy += energyCurve[i] ?? 0.5;
  headEnergy /= Math.max(1, headCount);

  const tailCount = Math.min(4, energyCurve.length);
  let tailEnergy = 0;
  for (let i = energyCurve.length - tailCount; i < energyCurve.length; i++) {
    tailEnergy += energyCurve[i] ?? 0.5;
  }
  tailEnergy /= Math.max(1, tailCount);

  const beginningQuality = Number(
    clamp(0.45 + (1 - Math.abs(headEnergy - 0.55)) * 0.45, 0.2, 0.98).toFixed(3)
  );
  const endingQuality = Number(
    clamp(0.35 + tailEnergy * 0.55 + danceability * 0.1, 0.2, 0.98).toFixed(3)
  );

  return {
    energyCurve,
    emotionalEnergy,
    acousticness,
    endingQuality,
    beginningQuality,
  };
}
