import type { AudioCuePoints, TrackAnalysis } from '../types/music';

export interface AnalyzerWorkerRequest {
  readonly id: string;
  readonly samples: Float32Array;
  readonly sampleRate: number;
  readonly durationSec: number;
}

export interface AnalyzerWorkerResponse {
  readonly id: string;
  readonly analysis: TrackAnalysis;
}

const PEAK_BARS = 64;
const SILENCE_RMS_THRESHOLD = 0.02; // ~ -34 dB

function computeWaveformPeaks(samples: Float32Array): readonly number[] {
  const len = samples.length;
  if (len === 0) {
    return new Array<number>(PEAK_BARS).fill(0.1);
  }

  const blockSize = Math.max(1, Math.floor(len / PEAK_BARS));
  const rawPeaks = new Float32Array(PEAK_BARS);
  let maxPeak = 0.0001;

  for (let bar = 0; bar < PEAK_BARS; bar++) {
    const start = bar * blockSize;
    const end = bar === PEAK_BARS - 1 ? len : Math.min(len, start + blockSize);
    let sumSq = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      const v = samples[i] ?? 0;
      sumSq += v * v;
      count++;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    rawPeaks[bar] = rms;
    if (rms > maxPeak) {
      maxPeak = rms;
    }
  }

  const normalized: number[] = [];
  for (let bar = 0; bar < PEAK_BARS; bar++) {
    const val = (rawPeaks[bar] ?? 0) / maxPeak;
    normalized.push(Number(Math.max(0.05, Math.min(1, val)).toFixed(3)));
  }
  return normalized;
}

function computeCuePoints(
  samples: Float32Array,
  sampleRate: number,
  durationSec: number
): AudioCuePoints {
  if (samples.length === 0 || sampleRate <= 0 || durationSec <= 0) {
    return { introStartSec: 0, mixOutSec: 0, outroEndSec: 0 };
  }

  const windowSize = Math.max(128, Math.floor(sampleRate * 0.1));
  const totalWindows = Math.floor(samples.length / windowSize);

  let introWindow = 0;
  const maxIntroScan = Math.min(totalWindows, Math.floor(15 / 0.1));
  for (let w = 0; w < maxIntroScan; w++) {
    const start = w * windowSize;
    let sumSq = 0;
    for (let i = 0; i < windowSize; i++) {
      const s = samples[start + i] ?? 0;
      sumSq += s * s;
    }
    if (Math.sqrt(sumSq / windowSize) > SILENCE_RMS_THRESHOLD) {
      introWindow = w;
      break;
    }
  }

  let outroWindow = Math.max(1, totalWindows);
  const minOutroScan = Math.max(0, totalWindows - Math.floor(20 / 0.1));
  for (let w = totalWindows - 1; w >= minOutroScan; w--) {
    const start = w * windowSize;
    let sumSq = 0;
    for (let i = 0; i < windowSize; i++) {
      const s = samples[start + i] ?? 0;
      sumSq += s * s;
    }
    if (Math.sqrt(sumSq / windowSize) > SILENCE_RMS_THRESHOLD) {
      outroWindow = w + 1;
      break;
    }
  }

  const introStartSec = Number(
    Math.min(durationSec * 0.25, introWindow * 0.1).toFixed(2)
  );
  const outroEndSec = Number(
    Math.max(introStartSec + 2, Math.min(durationSec, outroWindow * 0.1)).toFixed(2)
  );

  const idealLeadOut = Math.min(14, Math.max(8, durationSec * 0.35));
  const mixOutSec = Number(
    Math.max(introStartSec + 4, outroEndSec - idealLeadOut).toFixed(2)
  );

  return {
    introStartSec,
    mixOutSec: Math.min(mixOutSec, Math.max(0, outroEndSec - 2)),
    outroEndSec,
  };
}

function estimateBpm(
  samples: Float32Array,
  sampleRate: number
): { readonly bpm: number; readonly confidence: number } {
  if (samples.length < sampleRate * 4) {
    return { bpm: 120, confidence: 0.2 };
  }

  // Analyser au maximum 30s centrales pour économiser CPU/RAM sur mobile
  const maxSectionSamples = Math.floor(sampleRate * 30);
  const startOffset =
    samples.length > maxSectionSamples
      ? Math.floor((samples.length - maxSectionSamples) / 2)
      : 0;
  const sliceLen = Math.min(samples.length - startOffset, maxSectionSamples);

  // Enveloppe d'énergie par trames de ~23ms
  const hop = Math.max(64, Math.floor(sampleRate * 0.023));
  const numFrames = Math.floor(sliceLen / hop);
  if (numFrames < 60) {
    return { bpm: 120, confidence: 0.25 };
  }

  const onset = new Float32Array(numFrames);
  let prevEnergy = 0;
  let meanOnset = 0;

  for (let f = 0; f < numFrames; f++) {
    const base = startOffset + f * hop;
    let energy = 0;
    for (let i = 0; i < hop; i++) {
      const s = samples[base + i] ?? 0;
      energy += s * s;
    }
    energy = Math.sqrt(energy / hop);
    const diff = Math.max(0, energy - prevEnergy);
    onset[f] = diff;
    meanOnset += diff;
    prevEnergy = energy;
  }

  meanOnset /= numFrames;
  for (let f = 0; f < numFrames; f++) {
    onset[f] = Math.max(0, (onset[f] ?? 0) - meanOnset * 0.65);
  }

  const frameRate = sampleRate / hop;
  const minLag = Math.max(4, Math.floor((60 / 162) * frameRate));
  const maxLag = Math.min(Math.floor(numFrames / 2), Math.ceil((60 / 78) * frameRate));

  let bestLag = Math.round((60 / 120) * frameRate);
  let bestScore = -1;
  let totalScore = 0;
  let lagCount = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let corr = 0;
    const limit = numFrames - lag;
    for (let i = 0; i < limit; i++) {
      corr += (onset[i] ?? 0) * (onset[i + lag] ?? 0);
    }
    corr /= Math.max(1, limit);
    totalScore += corr;
    lagCount++;

    if (corr > bestScore) {
      bestScore = corr;
      bestLag = lag;
    }
  }

  let rawBpm = (60 * frameRate) / Math.max(1, bestLag);
  while (rawBpm < 78) rawBpm *= 2;
  while (rawBpm > 162) rawBpm /= 2;

  const avgScore = lagCount > 0 ? totalScore / lagCount : 0;
  const ratio = avgScore > 0 ? bestScore / avgScore : 1;
  const confidence = Number(Math.max(0.2, Math.min(0.98, (ratio - 1) / 2.2)).toFixed(2));

  return {
    bpm: Math.round(rawBpm),
    confidence,
  };
}

self.onmessage = (event: MessageEvent<AnalyzerWorkerRequest>) => {
  const { id, samples, sampleRate, durationSec } = event.data;
  const waveformPeaks = computeWaveformPeaks(samples);
  const cues = computeCuePoints(samples, sampleRate, durationSec);
  const { bpm, confidence } = estimateBpm(samples, sampleRate);

  const response: AnalyzerWorkerResponse = {
    id,
    analysis: {
      bpm,
      confidence,
      cues,
      waveformPeaks,
    },
  };

  self.postMessage(response);
};
