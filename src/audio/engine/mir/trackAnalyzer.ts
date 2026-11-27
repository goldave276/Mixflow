import { computeMagnitudeSpectrum, createHannWindow } from '../dsp/fft';
import { computeLoudnessMetrics } from '../dsp/loudness';
import {
  buildMelFilterbank,
  computeChroma,
  computeMfcc,
  computeSpectralCentroid,
  computeSpectralFlatness,
} from '../dsp/spectral';
import type { FullMirProfile } from '../types';
import { computeEnergyMetrics } from './energyModel';
import { estimateHarmonyFromChroma } from './harmony';
import { extractRhythmFeatures } from './rhythm';
import { analyzeTrackStructure } from './structure';
import { type BarAcousticFeature, detectTrackVocals } from './vocalDetector';

const PEAK_BARS = 64;

function computeDualBandWaveforms(
  samples: Float32Array,
  sampleRate: number
): {
  readonly waveformPeaks: readonly number[];
  readonly lowPeaks: readonly number[];
  readonly highPeaks: readonly number[];
} {
  if (samples.length === 0) {
    const fallback = new Array<number>(PEAK_BARS).fill(0.35);
    return { waveformPeaks: fallback, lowPeaks: fallback, highPeaks: fallback };
  }

  const step = Math.max(1, Math.floor(samples.length / PEAK_BARS));
  const rawTotal = new Float32Array(PEAK_BARS);
  const rawLow = new Float32Array(PEAK_BARS);
  const rawHigh = new Float32Array(PEAK_BARS);

  const dt = 1 / Math.max(8000, sampleRate);
  const rc = 1 / (2 * Math.PI * 250);
  const alpha = dt / (rc + dt);
  let lp = 0;

  let maxTotal = 0.001;
  let maxLow = 0.001;
  let maxHigh = 0.001;

  for (let bar = 0; bar < PEAK_BARS; bar++) {
    const start = bar * step;
    const end = Math.min(samples.length, start + step);
    const subStep = Math.max(1, Math.floor((end - start) / 140));
    let sumSqTotal = 0;
    let sumSqLow = 0;
    let sumSqHigh = 0;
    let count = 0;

    for (let i = start; i < end; i += subStep) {
      const val = samples[i] ?? 0;
      lp += alpha * (val - lp);
      const low = lp;
      const high = val - low;

      sumSqTotal += val * val;
      sumSqLow += low * low;
      sumSqHigh += high * high;
      count++;
    }

    const total = count > 0 ? Math.sqrt(sumSqTotal / count) : 0;
    const low = count > 0 ? Math.sqrt(sumSqLow / count) : 0;
    const high = count > 0 ? Math.sqrt(sumSqHigh / count) : 0;

    rawTotal[bar] = total;
    rawLow[bar] = low;
    rawHigh[bar] = high;

    if (total > maxTotal) maxTotal = total;
    if (low > maxLow) maxLow = low;
    if (high > maxHigh) maxHigh = high;
  }

  const waveformPeaks: number[] = [];
  const lowPeaks: number[] = [];
  const highPeaks: number[] = [];

  for (let bar = 0; bar < PEAK_BARS; bar++) {
    waveformPeaks.push(
      Number(Math.max(0.05, Math.min(1, (rawTotal[bar] ?? 0) / maxTotal)).toFixed(3))
    );
    lowPeaks.push(
      Number(Math.max(0.04, Math.min(1, (rawLow[bar] ?? 0) / maxLow)).toFixed(3))
    );
    highPeaks.push(
      Number(Math.max(0.04, Math.min(1, (rawHigh[bar] ?? 0) / maxHigh)).toFixed(3))
    );
  }

  return { waveformPeaks, lowPeaks, highPeaks };
}

/**
 * Pipeline MIR & DSP complet sur signal PCM mono décodé.
 */
export function analyzeTrackPcm(
  samples: Float32Array,
  sampleRate: number,
  durationSec: number
): {
  readonly mir: FullMirProfile;
  readonly waveformPeaks: readonly number[];
  readonly lowPeaks: readonly number[];
  readonly highPeaks: readonly number[];
} {
  const safeDuration = Math.max(1, durationSec);
  const { waveformPeaks, lowPeaks, highPeaks } = computeDualBandWaveforms(
    samples,
    sampleRate
  );
  const loudness = computeLoudnessMetrics(samples, sampleRate);
  const rhythm = extractRhythmFeatures(samples, sampleRate, safeDuration);

  // Analyse spectrale FFT (MFCC 13, Chroma 12, Centroïde, Flatness) sur trames espacées
  const fftSize = 1024;
  const hann = createHannWindow(fftSize);
  const realScratch = new Float32Array(fftSize);
  const imagScratch = new Float32Array(fftSize);
  const melBank = buildMelFilterbank(sampleRate, fftSize, 26);

  const mfccAcc = new Float64Array(13);
  const chromaAcc = new Float64Array(12);
  let centroidAcc = 0;
  let flatnessAcc = 0;
  let frameCount = 0;

  const maxSpectralFrames = 140;
  const frameStep = Math.max(
    fftSize,
    Math.floor(Math.max(1, samples.length - fftSize) / maxSpectralFrames)
  );

  for (
    let offset = 0;
    offset + fftSize <= samples.length && frameCount < maxSpectralFrames;
    offset += frameStep
  ) {
    const mag = computeMagnitudeSpectrum(
      samples,
      offset,
      fftSize,
      hann,
      realScratch,
      imagScratch
    );
    const mfcc = computeMfcc(mag, sampleRate, fftSize, 13, melBank);
    const chroma = computeChroma(mag, sampleRate, fftSize);
    centroidAcc += computeSpectralCentroid(mag, sampleRate, fftSize);
    flatnessAcc += computeSpectralFlatness(mag);

    for (let c = 0; c < 13; c++) mfccAcc[c] = (mfccAcc[c] ?? 0) + (mfcc[c] ?? 0);
    for (let k = 0; k < 12; k++) chromaAcc[k] = (chromaAcc[k] ?? 0) + (chroma[k] ?? 0);
    frameCount++;
  }

  const denom = Math.max(1, frameCount);
  const mfccMean: number[] = [];
  for (let c = 0; c < 13; c++) {
    mfccMean.push(Number(((mfccAcc[c] ?? 0) / denom).toFixed(3)));
  }
  const chromaMean: number[] = [];
  for (let k = 0; k < 12; k++) {
    chromaMean.push(Number(((chromaAcc[k] ?? 0) / denom).toFixed(4)));
  }
  const spectralCentroidHz = Number((centroidAcc / denom).toFixed(1));
  const avgFlatness = flatnessAcc / denom;

  const harmony = estimateHarmonyFromChroma(chromaMean);

  // Extraction des caractéristiques acoustiques bar-par-bar (en une passe légère)
  const safeBarSec = rhythm.barSec > 0.4 ? rhythm.barSec : 2;
  const numBars = Math.max(
    1,
    Math.floor((safeDuration - rhythm.firstBeatSec) / safeBarSec)
  );

  const stride = sampleRate >= 40000 ? 2 : 1;
  const effRate = sampleRate / stride;
  const dt = 1 / Math.max(8000, effRate);
  const alpha100 = dt / (1 / (2 * Math.PI * 100) + dt);
  const alpha160 = dt / (1 / (2 * Math.PI * 160) + dt);
  const alpha300 = dt / (1 / (2 * Math.PI * 300) + dt);
  const alpha1100 = dt / (1 / (2 * Math.PI * 1100) + dt);
  const alpha3400 = dt / (1 / (2 * Math.PI * 3400) + dt);
  const alpha4000 = dt / (1 / (2 * Math.PI * 4000) + dt);

  let lp100 = 0;
  let lp160 = 0;
  let lp300 = 0;
  let lp1100 = 0;
  let lp3400 = 0;
  let lp4000 = 0;

  const barFeatures: BarAcousticFeature[] = [];
  const subSlicesPerBar = 8;
  const subVocRms = new Float32Array(subSlicesPerBar);

  for (let b = 0; b < numBars; b++) {
    const startSec = rhythm.firstBeatSec + b * safeBarSec;
    const endSec = Math.min(safeDuration, startSec + safeBarSec);
    const startSample = Math.max(0, Math.floor(startSec * sampleRate));
    const endSample = Math.min(samples.length, Math.floor(endSec * sampleRate));

    let sumTotal = 0;
    let sumBass = 0;
    let sumChest = 0;
    let sumFormLow = 0;
    let sumVocPres = 0;
    let sumSib = 0;
    let count = 0;

    const sliceLen = Math.max(1, Math.floor((endSample - startSample) / subSlicesPerBar));
    subVocRms.fill(0);
    let currentSubIdx = 0;
    let currentSubSum = 0;
    let currentSubCount = 0;

    for (let i = startSample; i < endSample; i += stride) {
      const s = samples[i] ?? 0;
      lp100 += alpha100 * (s - lp100);
      lp160 += alpha160 * (s - lp160);
      lp300 += alpha300 * (s - lp300);
      lp1100 += alpha1100 * (s - lp1100);
      lp3400 += alpha3400 * (s - lp3400);
      lp4000 += alpha4000 * (s - lp4000);

      const chest = lp300 - lp100;
      const formLow = lp1100 - lp300;
      const vocPres = lp3400 - lp1100;
      const sib = s - lp4000;

      sumTotal += s * s;
      sumBass += lp160 * lp160;
      sumChest += chest * chest;
      sumFormLow += formLow * formLow;
      sumVocPres += vocPres * vocPres;
      sumSib += sib * sib;
      count++;

      currentSubSum += vocPres * vocPres + formLow * formLow;
      currentSubCount++;
      const targetIdx = Math.min(
        subSlicesPerBar - 1,
        Math.floor((i - startSample) / sliceLen)
      );
      if (targetIdx > currentSubIdx) {
        subVocRms[currentSubIdx] =
          currentSubCount > 0 ? Math.sqrt(currentSubSum / currentSubCount) : 0;
        currentSubIdx = targetIdx;
        currentSubSum = 0;
        currentSubCount = 0;
      }
    }
    if (currentSubCount > 0) {
      subVocRms[currentSubIdx] = Math.sqrt(currentSubSum / currentSubCount);
    }

    // Flux syllabique intra-mesure normalisé
    let diffSum = 0;
    let meanVocSub = 0;
    for (let s = 0; s < subSlicesPerBar; s++) meanVocSub += subVocRms[s] ?? 0;
    meanVocSub /= subSlicesPerBar;
    for (let s = 1; s < subSlicesPerBar; s++) {
      diffSum += Math.abs((subVocRms[s] ?? 0) - (subVocRms[s - 1] ?? 0));
    }
    const syllabicFlux =
      meanVocSub > 1e-5
        ? Math.min(1, diffSum / ((subSlicesPerBar - 1) * meanVocSub * 1.4))
        : 0;

    const totalRms = count > 0 ? Math.sqrt(sumTotal / count) : 0;
    const bassRms = count > 0 ? Math.sqrt(sumBass / count) : 0;
    const chestRms = count > 0 ? Math.sqrt(sumChest / count) : 0;
    const formantLowRms = count > 0 ? Math.sqrt(sumFormLow / count) : 0;
    const vocalPresenceRms = count > 0 ? Math.sqrt(sumVocPres / count) : 0;
    const sibilanceRms = count > 0 ? Math.sqrt(sumSib / count) : 0;

    const barBrightnessHz =
      totalRms > 1e-5
        ? 400 +
          Math.min(3500, ((vocalPresenceRms + sibilanceRms * 1.8) / totalRms) * 2600)
        : spectralCentroidHz;

    barFeatures.push({
      barIndex: b,
      startSec,
      endSec,
      totalRms,
      bassRms,
      chestRms,
      formantLowRms,
      vocalPresenceRms,
      sibilanceRms,
      syllabicFlux,
      centroidHz: barBrightnessHz,
      flatness: avgFlatness,
    });
  }

  const vocals = detectTrackVocals(barFeatures);

  // Calcul initial énergie + métriques globales
  const dummyLoudnessMetrics = loudness;
  const energyMetrics = computeEnergyMetrics(
    barFeatures,
    dummyLoudnessMetrics,
    rhythm.danceability,
    vocals
  );

  const structure = analyzeTrackStructure(
    samples,
    sampleRate,
    safeDuration,
    rhythm.firstBeatSec,
    safeBarSec,
    barFeatures,
    energyMetrics.energyCurve
  );

  const mir: FullMirProfile = {
    bpm: rhythm.bpm,
    bpmConfidence: rhythm.bpmConfidence,
    firstBeatSec: rhythm.firstBeatSec,
    barSec: rhythm.barSec,
    beatGridSec: rhythm.beatGridSec,
    downbeatsSec: rhythm.downbeatsSec,
    barsSec: rhythm.barsSec,
    phrasesSec: rhythm.phrasesSec,
    sections: structure.sections,
    vocals,
    loudness,
    key: harmony.key,
    camelotKey: harmony.camelotKey,
    keyConfidence: harmony.keyConfidence,
    spectralCentroidHz,
    mfccMean,
    chromaMean,
    onsetsSec: rhythm.onsetsSec,
    silenceRegions: structure.silenceRegions,
    energyCurve: energyMetrics.energyCurve,
    emotionalEnergy: energyMetrics.emotionalEnergy,
    danceability: rhythm.danceability,
    acousticness: energyMetrics.acousticness,
    endingQuality: energyMetrics.endingQuality,
    beginningQuality: energyMetrics.beginningQuality,
    cues: structure.cues,
  };

  return {
    mir,
    waveformPeaks,
    lowPeaks,
    highPeaks,
  };
}
