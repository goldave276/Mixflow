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
  durationSec: number,
  firstBeatSec: number,
  barSec: number
): AudioCuePoints {
  if (samples.length === 0 || sampleRate <= 0 || durationSec <= 0) {
    return {
      introStartSec: 0,
      mixInSec: 0,
      dropSec: 0,
      mixOutSec: 0,
      outroEndSec: 0,
    };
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

  // Analyse bar-par-bar en une seule passe légère : énergie totale, basse (< 160 Hz) et voix (300–3000 Hz)
  const safeBarSec = barSec > 0.4 ? barSec : 2;
  const numBars = Math.max(
    0,
    Math.floor((outroEndSec - firstBeatSec) / safeBarSec)
  );

  if (numBars < 4) {
    const mixOutFallback = Number(
      Math.max(introStartSec + 2, outroEndSec - Math.min(8, durationSec * 0.25)).toFixed(2)
    );
    return {
      introStartSec,
      mixInSec: introStartSec,
      dropSec: introStartSec,
      mixOutSec: Math.min(mixOutFallback, Math.max(0, outroEndSec - 2)),
      outroEndSec,
    };
  }

  const stride = sampleRate >= 40000 ? 2 : 1;
  const effRate = sampleRate / stride;
  const dt = 1 / effRate;
  const alphaBass = dt / (1 / (2 * Math.PI * 160) + dt);
  const alphaVocLow = dt / (1 / (2 * Math.PI * 300) + dt);
  const alphaVocHigh = dt / (1 / (2 * Math.PI * 3000) + dt);

  let lpBass = 0;
  let lpVocLow = 0;
  let lpVocHigh = 0;

  const totalRms = new Float32Array(numBars);
  const bassRms = new Float32Array(numBars);
  const vocalRms = new Float32Array(numBars);

  for (let b = 0; b < numBars; b++) {
    const startSample = Math.max(
      0,
      Math.floor((firstBeatSec + b * safeBarSec) * sampleRate)
    );
    const endSample = Math.min(
      samples.length,
      Math.floor((firstBeatSec + (b + 1) * safeBarSec) * sampleRate)
    );
    let sumTotal = 0;
    let sumBass = 0;
    let sumVocal = 0;
    let count = 0;

    for (let i = startSample; i < endSample; i += stride) {
      const s = samples[i] ?? 0;
      lpBass += alphaBass * (s - lpBass);
      lpVocLow += alphaVocLow * (s - lpVocLow);
      lpVocHigh += alphaVocHigh * (s - lpVocHigh);
      const vocal = lpVocHigh - lpVocLow;

      sumTotal += s * s;
      sumBass += lpBass * lpBass;
      sumVocal += vocal * vocal;
      count++;
    }

    if (count > 0) {
      totalRms[b] = Math.sqrt(sumTotal / count);
      bassRms[b] = Math.sqrt(sumBass / count);
      vocalRms[b] = Math.sqrt(sumVocal / count);
    }
  }

  // Moyennes du corps principal sur [20%, 75%] des mesures
  const bodyStart = Math.floor(numBars * 0.2);
  const bodyEnd = Math.max(bodyStart + 1, Math.ceil(numBars * 0.75));
  let bodyTotal = 0;
  let bodyBass = 0;
  let bodyVocal = 0;
  let bodyCount = 0;

  for (let b = bodyStart; b < bodyEnd; b++) {
    bodyTotal += totalRms[b] ?? 0;
    bodyBass += bassRms[b] ?? 0;
    bodyVocal += vocalRms[b] ?? 0;
    bodyCount++;
  }
  if (bodyCount > 0) {
    bodyTotal /= bodyCount;
    bodyBass /= bodyCount;
    bodyVocal /= bodyCount;
  }

  const avgWindow = (arr: Float32Array, from: number, to: number): number => {
    const lo = Math.max(0, from);
    const hi = Math.min(numBars, to);
    if (hi <= lo) return 0;
    let sum = 0;
    for (let i = lo; i < hi; i++) sum += arr[i] ?? 0;
    return sum / (hi - lo);
  };

  // Entrée rythmique propre dans [introStartSec, min(24, duration * 0.22)]
  let mixInSec = introStartSec;
  if (durationSec >= 35 && numBars >= 8) {
    const firstBar = Math.max(
      0,
      Math.min(numBars - 1, Math.floor((introStartSec - firstBeatSec) / safeBarSec))
    );
    const maxMixInTime = Math.min(24, durationSec * 0.22);
    const startsWithBeat =
      (bassRms[firstBar] ?? 0) >= bodyBass * 0.45 &&
      (totalRms[firstBar] ?? 0) >= bodyTotal * 0.4;

    if (!startsWithBeat) {
      for (let b = firstBar + 1; b < numBars; b++) {
        const barTime = firstBeatSec + b * safeBarSec;
        if (barTime > maxMixInTime) break;
        if (
          (bassRms[b] ?? 0) >= bodyBass * 0.45 &&
          (totalRms[b] ?? 0) >= bodyTotal * 0.4
        ) {
          mixInSec = Number(Math.max(introStartSec, barTime).toFixed(2));
          break;
        }
      }
    }
  }

  // Détection du premier vrai Drop (entrée soudaine des basses / log-drums)
  let dropSec = introStartSec;
  if (durationSec >= 40 && numBars >= 12) {
    const maxDropBar = Math.min(
      numBars - 6,
      Math.floor(Math.min(75, durationSec * 0.42) / safeBarSec)
    );
    let bestDropScore = 0;
    let bestDropBar = -1;

    for (let b = 2; b <= maxDropBar; b++) {
      const prevAvgBass = avgWindow(bassRms, Math.max(0, b - 4), b);
      const nextAvgBass = avgWindow(bassRms, b, b + 4);
      const nextAvgTotal = avgWindow(totalRms, b, b + 4);
      const bassJump = (nextAvgBass - prevAvgBass) / Math.max(1e-4, bodyBass);

      if (
        bassJump >= 0.25 &&
        nextAvgBass >= bodyBass * 0.72 &&
        nextAvgTotal >= bodyTotal * 0.65
      ) {
        const alignBonus = b % 8 === 0 ? 0.65 : b % 4 === 0 ? 0.4 : 0;
        const score =
          bassJump * 2.2 +
          (nextAvgBass / Math.max(1e-4, bodyBass)) * 0.6 +
          alignBonus;
        if (score > bestDropScore) {
          bestDropScore = score;
          bestDropBar = b;
        }
      }
    }

    if (bestDropBar >= 2) {
      dropSec = Number(
        Math.max(introStartSec, firstBeatSec + bestDropBar * safeBarSec).toFixed(2)
      );
    }
  }

  // Choix musical autonome du point de mixOutSec sur une frontière de phrase 8 mesures encore énergique
  let mixOutSec: number;
  if (durationSec < 50 || numBars < 16) {
    const targetT = outroEndSec - Math.max(8, 4 * safeBarSec);
    const stepBars = Math.max(1, Math.round((targetT - firstBeatSec) / (4 * safeBarSec))) * 4;
    const candidate = firstBeatSec + stepBars * safeBarSec;
    mixOutSec = Number(
      Math.max(introStartSec + 4, Math.min(outroEndSec - 4, candidate)).toFixed(2)
    );
  } else {
    const maxLead = Math.max(16, Math.min(16 * safeBarSec, durationSec * 0.34));
    const maxOutTime = Math.max(introStartSec + 6 * safeBarSec, outroEndSec - maxLead);
    let minOutTime = outroEndSec * 0.54;
    if (maxOutTime <= minOutTime) {
      minOutTime = Math.max(introStartSec + 4 * safeBarSec, maxOutTime - 8 * safeBarSec);
    }

    let bestScore = -Infinity;
    let bestBar = Math.max(
      4,
      Math.min(
        numBars - 2,
        Math.round((maxOutTime - firstBeatSec) / (4 * safeBarSec)) * 4
      )
    );

    for (let b = 4; b <= numBars - 2; b++) {
      const t = firstBeatSec + b * safeBarSec;
      if (t < minOutTime || t > maxOutTime) continue;

      const prev4Total = avgWindow(totalRms, b - 4, b);
      const next4Total = avgWindow(totalRms, b, b + 4);
      const next4Bass = avgWindow(bassRms, b, b + 4);
      const next8Total = avgWindow(totalRms, b, b + 8);
      const next8Bass = avgWindow(bassRms, b, b + 8);
      const prev4Vocal = avgWindow(vocalRms, b - 4, b);
      const next4Vocal = avgWindow(vocalRms, b, b + 4);

      const grooveAlive =
        next8Bass >= bodyBass * 0.48 && next8Total >= bodyTotal * 0.48
          ? 1.6
          : next4Bass >= bodyBass * 0.35
            ? 0.4
            : -2.0;
      const sectionBoundary = Math.min(
        1.2,
        Math.abs(next4Total - prev4Total) / Math.max(1e-4, bodyTotal) +
          (Math.max(0, prev4Vocal - next4Vocal) / Math.max(1e-4, bodyVocal)) * 0.7
      );
      const phraseAlign =
        b % 8 === 0 ? 1.5 : b % 4 === 0 ? 0.85 : b % 2 === 0 ? 0.1 : -0.6;
      const posFrac = t / Math.max(1, outroEndSec);
      const positionPrior =
        Math.exp(-Math.pow((posFrac - 0.72) / 0.14, 2)) * 1.1;

      const score =
        grooveAlive + sectionBoundary * 1.1 + phraseAlign + positionPrior;

      if (score > bestScore) {
        bestScore = score;
        bestBar = b;
      }
    }

    const rawMixOut = firstBeatSec + bestBar * safeBarSec;
    mixOutSec = Number(
      Math.max(introStartSec + 4, Math.min(outroEndSec - 4, rawMixOut)).toFixed(2)
    );
  }

  return {
    introStartSec,
    mixInSec: Math.min(mixInSec, Math.max(introStartSec, outroEndSec - 8)),
    dropSec: Math.min(dropSec, Math.max(introStartSec, outroEndSec - 8)),
    mixOutSec,
    outroEndSec,
  };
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

  // Enveloppe basse-fréquence (<= 150 Hz via 2 LPF en cascade) par trames de ~20ms
  const hop = Math.max(64, Math.floor(sampleRate * 0.02));
  const numFrames = Math.floor(sliceLen / hop);
  if (numFrames < 60) {
    return { bpm: 120, confidence: 0.25, firstBeatSec: 0, barSec: 2 };
  }

  const dt = 1 / sampleRate;
  const rc = 1 / (2 * Math.PI * 150);
  const alpha = dt / (rc + dt);
  let lp1 = 0;
  let lp2 = 0;

  const bassOnset = new Float32Array(numFrames);
  let prevBassEnergy = 0;
  let meanOnset = 0;

  for (let f = 0; f < numFrames; f++) {
    const base = startOffset + f * hop;
    let energy = 0;
    for (let i = 0; i < hop; i++) {
      const s = samples[base + i] ?? 0;
      lp1 += alpha * (s - lp1);
      lp2 += alpha * (lp1 - lp2);
      energy += lp2 * lp2;
    }
    energy = Math.sqrt(energy / hop);
    const diff = Math.max(0, energy - prevBassEnergy);
    bassOnset[f] = diff;
    meanOnset += diff;
    prevBassEnergy = energy;
  }

  meanOnset /= numFrames;
  for (let f = 0; f < numFrames; f++) {
    bassOnset[f] = Math.max(0, (bassOnset[f] ?? 0) - meanOnset * 0.65);
  }

  const frameRate = sampleRate / hop;
  const minLag = Math.max(4, Math.floor((60 / 162) * frameRate));
  const maxLag = Math.min(Math.floor(numFrames / 2), Math.ceil((60 / 78) * frameRate));

  let bestLag = Math.round((60 / 112) * frameRate);
  let bestWeightedScore = -1;
  let bestRawScore = 0;
  let totalScore = 0;
  let lagCount = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let corr = 0;
    const limit = numFrames - lag;
    for (let i = 0; i < limit; i++) {
      corr += (bassOnset[i] ?? 0) * (bassOnset[i + lag] ?? 0);
    }
    corr /= Math.max(1, limit);
    totalScore += corr;
    lagCount++;

    const candidateBpm = (60 * frameRate) / lag;
    const tempoPrior = 1 + 0.25 * Math.exp(-Math.pow((candidateBpm - 112) / 28, 2));
    const weightedScore = corr * tempoPrior;

    if (weightedScore > bestWeightedScore) {
      bestWeightedScore = weightedScore;
      bestRawScore = corr;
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
  const ratio = avgScore > 0 ? bestRawScore / avgScore : 1;
  const confidence = Number(Math.max(0.2, Math.min(0.98, (ratio - 1) / 2.2)).toFixed(2));

  // Détection de phase du beatgrid sur les kicks basse fréquence (24 phases candidates dans [0, beatSec))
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
        bassOnset[Math.max(0, idx - 1)] ?? 0,
        bassOnset[idx] ?? 0,
        bassOnset[Math.min(numFrames - 1, idx + 1)] ?? 0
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
  const { bpm, confidence, firstBeatSec, barSec } = estimateBpmAndBeatgrid(
    samples,
    sampleRate
  );
  const cues = computeCuePoints(
    samples,
    sampleRate,
    durationSec,
    firstBeatSec,
    barSec
  );
  const { camelotKey, musicalKey } = estimateMusicalAndCamelotKey(
    samples,
    sampleRate
  );

  const response: AnalyzerWorkerResponse = {
    id,
    analysis: {
      analysisVersion: 3,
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
