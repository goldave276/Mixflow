/**
 * FFT Radix-2 Cooley-Tukey in-place et fenêtrage de Hann pour l'analyse spectrale temps réel.
 */

export function createHannWindow(size: number): Float32Array {
  const safeSize = Math.max(2, size);
  const window = new Float32Array(safeSize);
  const denom = safeSize - 1;
  for (let i = 0; i < safeSize; i++) {
    window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / denom));
  }
  return window;
}

export function fftInPlace(real: Float32Array, imag: Float32Array): void {
  const n = real.length;
  if (n <= 1 || (n & (n - 1)) !== 0 || imag.length !== n) {
    return;
  }

  // Permutation bit-reversed
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while ((j & bit) !== 0) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;

    if (i < j) {
      const tmpR = real[i] ?? 0;
      const tmpI = imag[i] ?? 0;
      real[i] = real[j] ?? 0;
      imag[i] = imag[j] ?? 0;
      real[j] = tmpR;
      imag[j] = tmpI;
    }
  }

  // Papillons Cooley-Tukey
  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const angle = (-2 * Math.PI) / len;
    const wLenR = Math.cos(angle);
    const wLenI = Math.sin(angle);

    for (let i = 0; i < n; i += len) {
      let wR = 1;
      let wI = 0;
      for (let k = 0; k < halfLen; k++) {
        const idxEven = i + k;
        const idxOdd = idxEven + halfLen;
        const evenR = real[idxEven] ?? 0;
        const evenI = imag[idxEven] ?? 0;
        const oddR = real[idxOdd] ?? 0;
        const oddI = imag[idxOdd] ?? 0;

        const tR = oddR * wR - oddI * wI;
        const tI = oddR * wI + oddI * wR;

        real[idxEven] = evenR + tR;
        imag[idxEven] = evenI + tI;
        real[idxOdd] = evenR - tR;
        imag[idxOdd] = evenI - tI;

        const nextWR = wR * wLenR - wI * wLenI;
        wI = wR * wLenI + wI * wLenR;
        wR = nextWR;
      }
    }
  }
}

export function computeMagnitudeSpectrum(
  samples: Float32Array,
  offset: number,
  fftSize: number,
  hannWindow: Float32Array,
  realScratch?: Float32Array,
  imagScratch?: Float32Array
): Float32Array {
  const real =
    realScratch && realScratch.length === fftSize
      ? realScratch
      : new Float32Array(fftSize);
  const imag =
    imagScratch && imagScratch.length === fftSize
      ? imagScratch
      : new Float32Array(fftSize);

  imag.fill(0);
  const len = samples.length;
  for (let i = 0; i < fftSize; i++) {
    const sampleIdx = offset + i;
    const s = sampleIdx >= 0 && sampleIdx < len ? (samples[sampleIdx] ?? 0) : 0;
    real[i] = s * (hannWindow[i] ?? 1);
  }

  fftInPlace(real, imag);

  const halfBins = (fftSize >> 1) + 1;
  const mag = new Float32Array(halfBins);
  const scale = 2 / fftSize;

  for (let k = 0; k < halfBins; k++) {
    const r = real[k] ?? 0;
    const im = imag[k] ?? 0;
    mag[k] = Math.hypot(r, im) * (k === 0 || k === fftSize >> 1 ? 1 / fftSize : scale);
  }

  return mag;
}
