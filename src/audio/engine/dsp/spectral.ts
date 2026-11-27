function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

export function computeSpectralCentroid(
  mag: Float32Array,
  sampleRate: number,
  fftSize: number
): number {
  let weightedSum = 0;
  let totalMag = 0;
  const binHz = sampleRate / Math.max(1, fftSize);

  for (let k = 1; k < mag.length; k++) {
    const m = mag[k] ?? 0;
    weightedSum += k * binHz * m;
    totalMag += m;
  }

  if (totalMag <= 1e-8) return 0;
  return weightedSum / totalMag;
}

export function computeSpectralFlatness(mag: Float32Array): number {
  let logSum = 0;
  let linearSum = 0;
  let count = 0;

  for (let k = 1; k < mag.length; k++) {
    const v = Math.max(1e-10, mag[k] ?? 0);
    logSum += Math.log(v);
    linearSum += v;
    count++;
  }

  if (count === 0 || linearSum <= 1e-9) return 0;
  const geomMean = Math.exp(logSum / count);
  const arithMean = linearSum / count;
  return Math.max(0, Math.min(1, geomMean / arithMean));
}

export function buildMelFilterbank(
  sampleRate: number,
  fftSize: number,
  numFilters = 26,
  minHz = 80,
  maxHz = 8000
): readonly Float32Array[] {
  const numBins = (fftSize >> 1) + 1;
  const clampedMax = Math.min(maxHz, sampleRate * 0.48);
  const melMin = hzToMel(minHz);
  const melMax = hzToMel(Math.max(minHz + 100, clampedMax));

  const binPoints = new Int32Array(numFilters + 2);
  for (let m = 0; m < numFilters + 2; m++) {
    const mel = melMin + (m / (numFilters + 1)) * (melMax - melMin);
    const hz = melToHz(mel);
    binPoints[m] = Math.max(
      0,
      Math.min(numBins - 1, Math.floor(((fftSize + 1) * hz) / sampleRate))
    );
  }

  const filters: Float32Array[] = [];
  for (let m = 1; m <= numFilters; m++) {
    const weights = new Float32Array(numBins);
    const left = binPoints[m - 1] ?? 0;
    const center = binPoints[m] ?? left + 1;
    const right = binPoints[m + 1] ?? center + 1;

    for (let k = left; k < center; k++) {
      const denom = Math.max(1, center - left);
      weights[k] = (k - left) / denom;
    }
    for (let k = center; k <= right; k++) {
      const denom = Math.max(1, right - center);
      weights[k] = (right - k) / denom;
    }
    filters.push(weights);
  }

  return filters;
}

export function computeMfcc(
  mag: Float32Array,
  sampleRate: number,
  fftSize: number,
  numCoeffs = 13,
  filterbank?: readonly Float32Array[]
): Float32Array {
  const bank = filterbank ?? buildMelFilterbank(sampleRate, fftSize, 26);
  const numFilters = bank.length;
  const logMel = new Float32Array(numFilters);

  for (let m = 0; m < numFilters; m++) {
    const weights = bank[m];
    if (!weights) continue;
    let energy = 0;
    const len = Math.min(mag.length, weights.length);
    for (let k = 0; k < len; k++) {
      const val = mag[k] ?? 0;
      energy += val * val * (weights[k] ?? 0);
    }
    logMel[m] = Math.log(Math.max(1e-10, energy));
  }

  // DCT-II
  const mfcc = new Float32Array(numCoeffs);
  const scale = Math.sqrt(2 / Math.max(1, numFilters));
  for (let c = 0; c < numCoeffs; c++) {
    let sum = 0;
    for (let m = 0; m < numFilters; m++) {
      sum +=
        (logMel[m] ?? 0) *
        Math.cos((Math.PI * c * (m + 0.5)) / Math.max(1, numFilters));
    }
    mfcc[c] = sum * (c === 0 ? Math.sqrt(1 / Math.max(1, numFilters)) : scale);
  }

  return mfcc;
}

export function computeChroma(
  mag: Float32Array,
  sampleRate: number,
  fftSize: number
): Float32Array {
  const chroma = new Float32Array(12);
  const binHz = sampleRate / Math.max(1, fftSize);
  const minK = Math.max(1, Math.ceil(65 / binHz));
  const maxK = Math.min(mag.length - 1, Math.floor(2093 / binHz));

  for (let k = minK; k <= maxK; k++) {
    const freq = k * binHz;
    const m = mag[k] ?? 0;
    if (m <= 1e-7) continue;

    // MIDI 69 = A4 = 440 Hz ; C = pitchClass 0
    const midiFloat = 69 + 12 * Math.log2(freq / 440);
    const pitchClass = ((Math.round(midiFloat) % 12) + 12) % 12;
    chroma[pitchClass] = (chroma[pitchClass] ?? 0) + m * m;
  }

  let sum = 0;
  for (let i = 0; i < 12; i++) sum += chroma[i] ?? 0;
  if (sum > 1e-9) {
    for (let i = 0; i < 12; i++) {
      chroma[i] = (chroma[i] ?? 0) / sum;
    }
  }

  return chroma;
}
