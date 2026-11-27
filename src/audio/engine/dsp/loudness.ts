import type { LoudnessMetrics } from '../types';

interface BiquadCoeffs {
  readonly b0: number;
  readonly b1: number;
  readonly b2: number;
  readonly a1: number;
  readonly a2: number;
}

function createHighShelfBiquad(
  sampleRate: number,
  freqHz: number,
  gainDb: number,
  q: number
): BiquadCoeffs {
  const A = Math.pow(10, gainDb / 40);
  const w0 = (2 * Math.PI * freqHz) / Math.max(8000, sampleRate);
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);
  const twoSqrtAAlpha = 2 * Math.sqrt(A) * alpha;

  const a0 = A + 1 - (A - 1) * cosW0 + twoSqrtAAlpha;
  return {
    b0: (A * (A + 1 + (A - 1) * cosW0 + twoSqrtAAlpha)) / a0,
    b1: (-2 * A * (A - 1 + (A + 1) * cosW0)) / a0,
    b2: (A * (A + 1 + (A - 1) * cosW0 - twoSqrtAAlpha)) / a0,
    a1: (2 * (A - 1 - (A + 1) * cosW0)) / a0,
    a2: (A + 1 - (A - 1) * cosW0 - twoSqrtAAlpha) / a0,
  };
}

function createHighPassBiquad(
  sampleRate: number,
  freqHz: number,
  q: number
): BiquadCoeffs {
  const w0 = (2 * Math.PI * freqHz) / Math.max(8000, sampleRate);
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);

  const a0 = 1 + alpha;
  return {
    b0: (1 + cosW0) / 2 / a0,
    b1: -(1 + cosW0) / a0,
    b2: (1 + cosW0) / 2 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

/**
 * Mesure ITU-R BS.1770-4 K-weighted LUFS, RMS, Peak, Plage Dynamique (DR) et gain de trim cible (-14 LUFS).
 */
export function computeLoudnessMetrics(
  samples: Float32Array,
  sampleRate: number
): LoudnessMetrics {
  if (samples.length === 0 || sampleRate <= 0) {
    return {
      integratedLufs: -23,
      rmsDb: -23,
      peakDb: -1,
      dynamicRangeDb: 8,
      recommendedTrimGain: 1,
    };
  }

  // Cascade K-weighting ITU-R BS.1770-4
  const shelf = createHighShelfBiquad(sampleRate, 1681.974, 3.9998, 0.707175);
  const rlb = createHighPassBiquad(sampleRate, 38.13547, 0.500327);

  let sX1 = 0;
  let sX2 = 0;
  let sY1 = 0;
  let sY2 = 0;

  let rX1 = 0;
  let rX2 = 0;
  let rY1 = 0;
  let rY2 = 0;

  let totalRawSq = 0;
  let peakAbs = 1e-6;

  // Fenêtres 400 ms à pas de 100 ms (sous-échantillonnées en moyenne quadratique par pas de 100 ms)
  const hopSamples = Math.max(64, Math.floor(sampleRate * 0.1));
  const numHops = Math.max(1, Math.floor(samples.length / hopSamples));
  const hopKMeanSq = new Float32Array(numHops);

  for (let h = 0; h < numHops; h++) {
    const start = h * hopSamples;
    const end = Math.min(samples.length, start + hopSamples);
    let kSumSq = 0;
    const count = end - start;

    for (let i = start; i < end; i++) {
      const x = samples[i] ?? 0;
      const absX = Math.abs(x);
      if (absX > peakAbs) peakAbs = absX;
      totalRawSq += x * x;

      // Étage 1 : pre-filter shelf
      const y1 =
        shelf.b0 * x +
        shelf.b1 * sX1 +
        shelf.b2 * sX2 -
        shelf.a1 * sY1 -
        shelf.a2 * sY2;
      sX2 = sX1;
      sX1 = x;
      sY2 = sY1;
      sY1 = y1;

      // Étage 2 : RLB high-pass
      const y2 =
        rlb.b0 * y1 +
        rlb.b1 * rX1 +
        rlb.b2 * rX2 -
        rlb.a1 * rY1 -
        rlb.a2 * rY2;
      rX2 = rX1;
      rX1 = y1;
      rY2 = rY1;
      rY1 = y2;

      kSumSq += y2 * y2;
    }

    hopKMeanSq[h] = count > 0 ? kSumSq / count : 0;
  }

  // Blocs 400 ms (4 hops contigus)
  const blockMeanSq: number[] = [];
  const blockLufs: number[] = [];
  const blockStep = numHops >= 4 ? numHops - 3 : 1;

  for (let h = 0; h < blockStep; h++) {
    let meanSq = 0;
    if (numHops >= 4) {
      meanSq =
        ((hopKMeanSq[h] ?? 0) +
          (hopKMeanSq[h + 1] ?? 0) +
          (hopKMeanSq[h + 2] ?? 0) +
          (hopKMeanSq[h + 3] ?? 0)) /
        4;
    } else {
      let s = 0;
      for (let k = 0; k < numHops; k++) s += hopKMeanSq[k] ?? 0;
      meanSq = s / numHops;
    }
    const lufs = -0.691 + 10 * Math.log10(Math.max(1e-10, meanSq));
    if (lufs > -70) {
      blockMeanSq.push(meanSq);
      blockLufs.push(lufs);
    }
  }

  let integratedLufs = -23;
  let dynamicRangeDb = 6;

  if (blockMeanSq.length > 0) {
    let ungatedSum = 0;
    for (const v of blockMeanSq) ungatedSum += v;
    const ungatedLufs =
      -0.691 + 10 * Math.log10(Math.max(1e-10, ungatedSum / blockMeanSq.length));
    const relativeThreshold = ungatedLufs - 10;

    let gatedSum = 0;
    let gatedCount = 0;
    const activeLufs: number[] = [];
    for (let i = 0; i < blockLufs.length; i++) {
      const l = blockLufs[i] ?? -70;
      if (l > relativeThreshold) {
        gatedSum += blockMeanSq[i] ?? 0;
        gatedCount++;
        activeLufs.push(l);
      }
    }

    if (gatedCount > 0) {
      integratedLufs =
        -0.691 + 10 * Math.log10(Math.max(1e-10, gatedSum / gatedCount));
    } else {
      integratedLufs = ungatedLufs;
    }

    const sorted = (activeLufs.length >= 4 ? activeLufs : blockLufs)
      .slice()
      .sort((a, b) => a - b);
    if (sorted.length >= 2) {
      const p10 = sorted[Math.floor((sorted.length - 1) * 0.1)] ?? integratedLufs;
      const p95 = sorted[Math.floor((sorted.length - 1) * 0.95)] ?? integratedLufs;
      dynamicRangeDb = Math.max(1, p95 - p10);
    }
  }

  const rawRms = Math.sqrt(totalRawSq / samples.length);
  const rmsDb = 20 * Math.log10(Math.max(1e-6, rawRms));
  const peakDb = 20 * Math.log10(Math.max(1e-6, peakAbs));

  // Normaliser à -14 LUFS tout en gardant un plafond strict <= -1.0 dBFS peak
  const targetDb = -14 - integratedLufs;
  const maxHeadroomDb = -1.0 - peakDb;
  const boundedDb = Math.max(-9, Math.min(6, Math.min(targetDb, maxHeadroomDb)));
  const recommendedTrimGain = Number(Math.pow(10, boundedDb / 20).toFixed(4));

  return {
    integratedLufs: Number(integratedLufs.toFixed(2)),
    rmsDb: Number(rmsDb.toFixed(2)),
    peakDb: Number(peakDb.toFixed(2)),
    dynamicRangeDb: Number(dynamicRangeDb.toFixed(2)),
    recommendedTrimGain,
  };
}
