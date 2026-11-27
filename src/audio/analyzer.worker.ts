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

function computeDualBandWaveforms(
  samples: Float32Array,
  sampleRate: number
): {
  readonly waveformPeaks: readonly number[];
  readonly lowPeaks: readonly number[];
  readonly highPeaks: readonly number[];
} {
  const len = samples.length;
  if (len === 0 || sampleRate <= 0) {
    return {
      waveformPeaks: new Array<number>(PEAK_BARS).fill(0.1),
      lowPeaks: new Array<number>(PEAK_BARS).fill(0.1),
      highPeaks: new Array<number>(PEAK_BARS).fill(0.1),
    };
  }

  const dt = 1 / sampleRate;
  const rc = 1 / (2 * Math.PI * 250);
  const alpha = dt / (rc + dt);

  const blockSize = Math.max(1, Math.floor(len / PEAK_BARS));
  const rawTotal = new Float32Array(PEAK_BARS);
  const rawLow = new Float32Array(PEAK_BARS);
  const rawHigh = new Float32Array(PEAK_BARS);

  let maxTotal = 0.0001;
  let maxLow = 0.0001;
  let maxHigh = 0.0001;
  let lpf = 0;

  for (let bar = 0; bar < PEAK_BARS; bar++) {
    const start = bar * blockSize;
    const end = bar === PEAK_BARS - 1 ? len : Math.min(len, start + blockSize);
    let sumTotal = 0;
    let sumLow = 0;
    let sumHigh = 0;
    let count = 0;

    for (let i = start; i < end; i++) {
      const v = samples[i] ?? 0;
      lpf += alpha * (v - lpf);
      const low = lpf;
      const high = v - low;
      sumTotal += v * v;
      sumLow += low * low;
      sumHigh += high * high;
      count++;
    }

    const rmsTotal = count > 0 ? Math.sqrt(sumTotal / count) : 0;
    const rmsLow = count > 0 ? Math.sqrt(sumLow / count) : 0;
    const rmsHigh = count > 0 ? Math.sqrt(sumHigh / count) : 0;

    rawTotal[bar] = rmsTotal;
    rawLow[bar] = rmsLow;
    rawHigh[bar] = rmsHigh;

    if (rmsTotal > maxTotal) maxTotal = rmsTotal;
    if (rmsLow > maxLow) maxLow = rmsLow;
    if (rmsHigh > maxHigh) maxHigh = rmsHigh;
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

function computeCuePoints(
  samples: Float32Array,
  sampleRate: number,
  durationSec: number
): AudioCuePoints {
  if (samples.length === 0 || sampleRate <= 0 || durationSec <= 0) {
    return { introStartSec: 0, dropEntrySec: 0, mixOutSec: 0, outroEndSec: 0 };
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

  // Détecter le premier saut d'énergie / Drop dans les 35 premières secondes
  const blockSizeHalfSec = Math.max(256, Math.floor(sampleRate * 0.5));
  const maxDropScanBlocks = Math.min(
    Math.floor(samples.length / blockSizeHalfSec),
    70
  );
  const blockRms: number[] = [];
  let maxBlockRms = 0.0001;

  for (let b = 0; b < maxDropScanBlocks; b++) {
    const start = b * blockSizeHalfSec;
    let sumSq = 0;
    for (let i = 0; i < blockSizeHalfSec; i++) {
      const s = samples[start + i] ?? 0;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / blockSizeHalfSec);
    blockRms.push(rms);
    if (rms > maxBlockRms) maxBlockRms = rms;
  }

  const introRefBlocks = Math.min(8, blockRms.length);
  let introAvg = 0;
  for (let b = 0; b < introRefBlocks; b++) {
    introAvg += blockRms[b] ?? 0;
  }
  introAvg = introRefBlocks > 0 ? introAvg / introRefBlocks : 0;

  let dropEntrySec = introStartSec;
  if (durationSec >= 45 && blockRms.length > 10) {
    for (let b = 8; b < blockRms.length; b++) {
      const val = blockRms[b] ?? 0;
      if (val > introAvg * 1.45 && val > maxBlockRms * 0.65) {
        dropEntrySec = Number(
          Math.max(introStartSec, Math.min(durationSec * 0.35, b * 0.5)).toFixed(2)
        );
        break;
      }
    }
  }

  // Chercher la chute d'énergie dans le dernier quart pour couper dans le groove
  const totalHalfSec = Math.floor(samples.length / blockSizeHalfSec);
  const tailScanStart = Math.max(introWindow, Math.floor(totalHalfSec * 0.72));
  let energyDropOffSec = outroEndSec;

  if (durationSec >= 45 && totalHalfSec - tailScanStart >= 8) {
    let midEnergySum = 0;
    let midCount = 0;
    const midStart = Math.floor(totalHalfSec * 0.45);
    const midEnd = tailScanStart;
    for (let b = midStart; b < midEnd; b++) {
      const start = b * blockSizeHalfSec;
      let sumSq = 0;
      for (let i = 0; i < blockSizeHalfSec; i++) {
        const s = samples[start + i] ?? 0;
        sumSq += s * s;
      }
      midEnergySum += Math.sqrt(sumSq / blockSizeHalfSec);
      midCount++;
    }
    const midAvg = midCount > 0 ? midEnergySum / midCount : 0;

    for (let b = tailScanStart; b < totalHalfSec; b++) {
      const start = b * blockSizeHalfSec;
      let sumSq = 0;
      for (let i = 0; i < blockSizeHalfSec; i++) {
        const s = samples[start + i] ?? 0;
        sumSq += s * s;
      }
      const rms = Math.sqrt(sumSq / blockSizeHalfSec);
      if (midAvg > 0 && rms < midAvg * 0.42) {
        energyDropOffSec = Number(Math.max(introStartSec + 6, b * 0.5).toFixed(2));
        break;
      }
    }
  }

  const idealLeadOut = Math.min(12, Math.max(6, durationSec * 0.25));
  const rawMixOut = Math.min(outroEndSec - idealLeadOut, energyDropOffSec - 2);
  const mixOutSec = Number(Math.max(introStartSec + 4, rawMixOut).toFixed(2));

  return {
    introStartSec,
    dropEntrySec,
    mixOutSec: Math.min(mixOutSec, Math.max(0, outroEndSec - 2)),
    outroEndSec,
  };
}

function snapToBeatGrid(
  timeSec: number,
  firstBeatSec: number,
  beatSec: number
): number {
  if (beatSec <= 0) return timeSec;
  const k = Math.round((timeSec - firstBeatSec) / beatSec);
  const snapped = firstBeatSec + k * beatSec;
  return Number(Math.max(0, snapped).toFixed(2));
}

function estimateBpmAndBeatgrid(
  samples: Float32Array,
  sampleRate: number
): {
  readonly bpm: number;
  readonly confidence: number;
  readonly firstBeatSec: number;
  readonly barSec: number;
} {
  if (samples.length < sampleRate * 4) {
    return { bpm: 120, confidence: 0.2, firstBeatSec: 0, barSec: 2 };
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
    return { bpm: 120, confidence: 0.25, firstBeatSec: 0, barSec: 2 };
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

  const bpm = Math.round(rawBpm);
  const beatSec = 60 / bpm;
  const barSec = Number((beatSec * 4).toFixed(3));
  const avgScore = lagCount > 0 ? totalScore / lagCount : 0;
  const ratio = avgScore > 0 ? bestScore / avgScore : 1;
  const confidence = Number(Math.max(0.2, Math.min(0.98, (ratio - 1) / 2.2)).toFixed(2));

  // Détection de phase du beatgrid (24 phases candidates dans [0, beatSec))
  const sectionStartSec = startOffset / sampleRate;
  let bestPhaseInSection = 0;
  let bestPhaseEnergy = -1;
  const phaseSteps = 24;

  for (let p = 0; p < phaseSteps; p++) {
    const candidateSec = (p / phaseSteps) * beatSec;
    let score = 0;
    for (let beatT = candidateSec; beatT * frameRate < numFrames; beatT += beatSec) {
      const idx = Math.floor(beatT * frameRate);
      const localPeak = Math.max(
        onset[Math.max(0, idx - 1)] ?? 0,
        onset[idx] ?? 0,
        onset[Math.min(numFrames - 1, idx + 1)] ?? 0
      );
      score += localPeak;
    }
    if (score > bestPhaseEnergy) {
      bestPhaseEnergy = score;
      bestPhaseInSection = candidateSec;
    }
  }

  const absoluteBeatSec = sectionStartSec + bestPhaseInSection;
  const firstBeatSec = Number((absoluteBeatSec % beatSec).toFixed(3));

  return {
    bpm,
    confidence,
    firstBeatSec,
    barSec,
  };
}

const MAJOR_PROFILE = [
  6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
] as const;
const MINOR_PROFILE = [
  6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
] as const;

const PITCH_NAMES = [
  'C',
  'C#',
  'D',
  'Eb',
  'E',
  'F',
  'F#',
  'G',
  'Ab',
  'A',
  'Bb',
  'B',
] as const;

const CAMELOT_MAJOR = [
  '8B',
  '3B',
  '10B',
  '5B',
  '12B',
  '7B',
  '2B',
  '9B',
  '4B',
  '11B',
  '6B',
  '1B',
] as const;

const CAMELOT_MINOR = [
  '5A',
  '12A',
  '7A',
  '2A',
  '9A',
  '4A',
  '11A',
  '6A',
  '1A',
  '8A',
  '3A',
  '10A',
] as const;

function goertzelPower(
  samples: Float32Array,
  start: number,
  windowLen: number,
  sampleRate: number,
  targetFreq: number
): number {
  const omega = (2 * Math.PI * targetFreq) / sampleRate;
  const coeff = 2 * Math.cos(omega);
  let q0 = 0;
  let q1 = 0;
  let q2 = 0;

  for (let i = 0; i < windowLen; i++) {
    q0 = coeff * q1 - q2 + (samples[start + i] ?? 0);
    q2 = q1;
    q1 = q0;
  }

  return Math.max(0, q1 * q1 + q2 * q2 - q1 * q2 * coeff);
}

function estimateMusicalAndCamelotKey(
  samples: Float32Array,
  sampleRate: number
): { readonly camelotKey: string; readonly musicalKey: string } {
  if (samples.length < 4096 || sampleRate <= 0) {
    return { camelotKey: '8A', musicalKey: 'A minor' };
  }

  const windowLen = 2048;
  const maxFrames = 6;
  const chroma = new Float64Array(12);
  const available = Math.max(0, samples.length - windowLen);
  const step = available > maxFrames ? Math.floor(available / maxFrames) : 1;

  for (let frame = 0; frame < maxFrames; frame++) {
    const start = Math.min(available, frame * step);
    for (let pc = 0; pc < 12; pc++) {
      let energy = 0;
      for (let octave = 2; octave <= 5; octave++) {
        const midi = 12 * (octave + 1) + pc;
        const freq = 440 * Math.pow(2, (midi - 69) / 12);
        if (freq < sampleRate * 0.45) {
          energy += goertzelPower(samples, start, windowLen, sampleRate, freq);
        }
      }
      chroma[pc] = (chroma[pc] ?? 0) + Math.sqrt(energy);
    }
  }

  let bestScore = -Infinity;
  let bestPitch = 9;
  let bestIsMinor = true;

  for (let root = 0; root < 12; root++) {
    let majorScore = 0;
    let minorScore = 0;
    for (let i = 0; i < 12; i++) {
      const c = chroma[(root + i) % 12] ?? 0;
      majorScore += c * (MAJOR_PROFILE[i] ?? 0);
      minorScore += c * (MINOR_PROFILE[i] ?? 0);
    }
    if (majorScore > bestScore) {
      bestScore = majorScore;
      bestPitch = root;
      bestIsMinor = false;
    }
    if (minorScore > bestScore) {
      bestScore = minorScore;
      bestPitch = root;
      bestIsMinor = true;
    }
  }

  const pitchName = PITCH_NAMES[bestPitch] ?? 'A';
  const camelotKey = bestIsMinor
    ? (CAMELOT_MINOR[bestPitch] ?? '8A')
    : (CAMELOT_MAJOR[bestPitch] ?? '8B');

  return {
    camelotKey,
    musicalKey: `${pitchName} ${bestIsMinor ? 'minor' : 'major'}`,
  };
}

self.onmessage = (event: MessageEvent<AnalyzerWorkerRequest>) => {
  const { id, samples, sampleRate, durationSec } = event.data;
  const { waveformPeaks, lowPeaks, highPeaks } = computeDualBandWaveforms(
    samples,
    sampleRate
  );
  const rawCues = computeCuePoints(samples, sampleRate, durationSec);
  const { bpm, confidence, firstBeatSec, barSec } = estimateBpmAndBeatgrid(
    samples,
    sampleRate
  );
  const { camelotKey, musicalKey } = estimateMusicalAndCamelotKey(
    samples,
    sampleRate
  );

  const beatSec = 60 / bpm;
  const cues: AudioCuePoints = {
    introStartSec: rawCues.introStartSec,
    dropEntrySec: Math.min(
      Math.max(0, durationSec - 4),
      snapToBeatGrid(rawCues.dropEntrySec, firstBeatSec, beatSec)
    ),
    mixOutSec: Math.min(
      Math.max(0, rawCues.outroEndSec - 2),
      snapToBeatGrid(rawCues.mixOutSec, firstBeatSec, beatSec)
    ),
    outroEndSec: rawCues.outroEndSec,
  };

  const response: AnalyzerWorkerResponse = {
    id,
    analysis: {
      bpm,
      confidence,
      firstBeatSec,
      barSec,
      camelotKey,
      musicalKey,
      cues,
      waveformPeaks,
      lowPeaks,
      highPeaks,
    },
  };

  self.postMessage(response);
};
