export interface RhythmAnalysisResult {
  readonly bpm: number;
  readonly bpmConfidence: number;
  readonly firstBeatSec: number;
  readonly barSec: number;
  readonly beatGridSec: readonly number[];
  readonly downbeatsSec: readonly number[];
  readonly barsSec: readonly number[];
  readonly phrasesSec: readonly number[];
  readonly onsetsSec: readonly number[];
  readonly danceability: number;
}

const MAX_STORED_BEATS = 256;
const MAX_STORED_BARS = 128;
const MAX_STORED_ONSETS = 128;

/**
 * Plafonne les séries temporelles longues stockées dans IndexedDB en conservant
 * intégralement les zones d'intro (début) et d'outro (fin) utiles au mixage.
 */
function compactEdgeSeries(values: readonly number[], maxItems: number): number[] {
  if (values.length <= maxItems) return [...values];
  const headCount = Math.floor(maxItems / 2);
  const tailCount = maxItems - headCount;
  return [...values.slice(0, headCount), ...values.slice(values.length - tailCount)];
}

export function extractRhythmFeatures(
  samples: Float32Array,
  sampleRate: number,
  durationSec: number
): RhythmAnalysisResult {
  const safeDuration = Math.max(1, durationSec);
  if (samples.length < sampleRate * 4 || sampleRate <= 0) {
    const barSec = 2;
    return {
      bpm: 120,
      bpmConfidence: 0.2,
      firstBeatSec: 0,
      barSec,
      beatGridSec: [0, 0.5, 1, 1.5],
      downbeatsSec: [0],
      barsSec: [0],
      phrasesSec: [0],
      onsetsSec: [],
      danceability: 0.45,
    };
  }

  // Analyser jusqu'à 36s représentatives (centrées si morceau long)
  const maxSectionSamples = Math.floor(sampleRate * 36);
  const startOffset =
    samples.length > maxSectionSamples
      ? Math.floor((samples.length - maxSectionSamples) / 2)
      : 0;
  const sliceLen = Math.min(samples.length - startOffset, maxSectionSamples);

  const hop = Math.max(32, Math.floor(sampleRate * 0.008));
  const numFrames = Math.floor(sliceLen / hop);
  if (numFrames < 120) {
    return {
      bpm: 120,
      bpmConfidence: 0.25,
      firstBeatSec: 0,
      barSec: 2,
      beatGridSec: [0, 0.5, 1, 1.5],
      downbeatsSec: [0],
      barsSec: [0],
      phrasesSec: [0],
      onsetsSec: [],
      danceability: 0.45,
    };
  }

  // Double passe-bas 150 Hz en cascade pour isoler kicks & log-drums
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
  let sqDiff = 0;
  for (let f = 0; f < numFrames; f++) {
    const d = (bassOnset[f] ?? 0) - meanOnset;
    sqDiff += d * d;
  }
  const stdOnset = Math.sqrt(sqDiff / numFrames);
  const onsetThresh = meanOnset + stdOnset * 0.9;

  const sectionStartSec = startOffset / sampleRate;
  const frameRate = sampleRate / hop;
  const onsetsSec: number[] = [];
  let lastOnsetTime = -1;

  for (let f = 1; f < numFrames - 1; f++) {
    const val = bassOnset[f] ?? 0;
    if (
      val > onsetThresh &&
      val >= (bassOnset[f - 1] ?? 0) &&
      val >= (bassOnset[f + 1] ?? 0)
    ) {
      const t = sectionStartSec + f / frameRate;
      if (t - lastOnsetTime >= 0.08) {
        onsetsSec.push(Number(t.toFixed(3)));
        lastOnsetTime = t;
      }
    }
  }

  for (let f = 0; f < numFrames; f++) {
    bassOnset[f] = Math.max(0, (bassOnset[f] ?? 0) - meanOnset * 0.65);
  }

  const minLag = Math.max(4, Math.floor((60 / 172) * frameRate));
  const maxLag = Math.min(Math.floor(numFrames / 2), Math.ceil((60 / 64) * frameRate));
  const maxCorrLag = Math.min(Math.floor(numFrames * 0.7), maxLag * 3);
  const rawCorr = new Float64Array(maxCorrLag + 1);

  let totalScore = 0;
  let lagCount = 0;

  for (let lag = minLag; lag <= maxCorrLag; lag++) {
    let corr = 0;
    const limit = numFrames - lag;
    for (let i = 0; i < limit; i++) {
      corr += (bassOnset[i] ?? 0) * (bassOnset[i + lag] ?? 0);
    }
    corr /= Math.max(1, limit);
    rawCorr[lag] = corr;
    if (lag <= maxLag) {
      totalScore += corr;
      lagCount++;
    }
  }

  let bestLag = Math.round((60 / 112) * frameRate);
  let bestWeightedScore = -1;
  let bestRawScore = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    const c1 = rawCorr[lag] ?? 0;
    const c2 = lag * 2 <= maxCorrLag ? (rawCorr[lag * 2] ?? 0) : 0;
    const c3 = lag * 3 <= maxCorrLag ? (rawCorr[lag * 3] ?? 0) : 0;
    const combScore = c1 + 0.45 * c2 + 0.25 * c3;

    const candidateBpm = (60 * frameRate) / lag;
    const tempoPrior = 1 + 0.18 * Math.exp(-Math.pow((candidateBpm - 112) / 34, 2));
    const weighted = combScore * tempoPrior;

    if (weighted > bestWeightedScore) {
      bestWeightedScore = weighted;
      bestRawScore = c1;
      bestLag = lag;
    }
  }

  // Interpolation parabolique 3 points pour éliminer la quantification entière de lag
  let fractionalLag = bestLag;
  if (bestLag > minLag && bestLag < maxLag) {
    const yPrev = rawCorr[bestLag - 1] ?? 0;
    const yCurr = rawCorr[bestLag] ?? 0;
    const yNext = rawCorr[bestLag + 1] ?? 0;
    const denom = 2 * (yPrev - 2 * yCurr + yNext);
    if (Math.abs(denom) > 1e-12) {
      const delta = Math.max(-0.5, Math.min(0.5, (yPrev - yNext) / denom));
      fractionalLag = bestLag + delta;
    }
  }

  let rawBpm = (60 * frameRate) / Math.max(1, fractionalLag);
  while (rawBpm < 64) rawBpm *= 2;
  while (rawBpm > 172) rawBpm /= 2;

  const bpm = Number(rawBpm.toFixed(1));
  const beatSec = 60 / bpm;
  const barSec = Number((beatSec * 4).toFixed(3));
  const avgScore = lagCount > 0 ? totalScore / lagCount : 0;
  const ratio = avgScore > 0 ? bestRawScore / avgScore : 1;
  const bpmConfidence = Number(
    Math.max(0.18, Math.min(0.98, (ratio - 1) / 2.2)).toFixed(2)
  );

  // Détection de phase haute précision (48 candidats dans [0, beatSec))
  let bestPhaseInSection = 0;
  let bestPhaseEnergy = -1;
  const phaseSteps = 48;

  for (let p = 0; p < phaseSteps; p++) {
    const candidateSec = (p / phaseSteps) * beatSec;
    let score = 0;
    for (let beatT = candidateSec; beatT * frameRate < numFrames; beatT += beatSec) {
      const idx = Math.floor(beatT * frameRate);
      const peak = Math.max(
        bassOnset[Math.max(0, idx - 1)] ?? 0,
        bassOnset[idx] ?? 0,
        bassOnset[Math.min(numFrames - 1, idx + 1)] ?? 0
      );
      score += peak;
    }
    if (score > bestPhaseEnergy) {
      bestPhaseEnergy = score;
      bestPhaseInSection = candidateSec;
    }
  }

  const firstBeatSec = Number(
    ((sectionStartSec + bestPhaseInSection) % beatSec).toFixed(3)
  );

  const beatGridSec: number[] = [];
  const downbeatsSec: number[] = [];
  const barsSec: number[] = [];
  const phrasesSec: number[] = [];

  let beatIdx = 0;
  for (let t = firstBeatSec; t < safeDuration; t += beatSec) {
    const rounded = Number(t.toFixed(3));
    beatGridSec.push(rounded);
    if (beatIdx % 4 === 0) {
      const barIdx = beatIdx / 4;
      downbeatsSec.push(rounded);
      barsSec.push(rounded);
      if (barIdx % 4 === 0) {
        phrasesSec.push(rounded);
      }
    }
    beatIdx++;
  }

  // Danceability basée sur la stabilité rythmique et la densité d'impulsions
  const onsetRate = onsetsSec.length / Math.max(1, sliceLen / sampleRate);
  const pulseFit = Math.exp(-Math.pow((onsetRate - 2.2) / 2.2, 2));
  const danceability = Number(
    Math.max(0.1, Math.min(0.99, bpmConfidence * 0.72 + pulseFit * 0.28)).toFixed(3)
  );

  const compactBars = compactEdgeSeries(barsSec, MAX_STORED_BARS);

  return {
    bpm,
    bpmConfidence,
    firstBeatSec,
    barSec,
    beatGridSec: compactEdgeSeries(beatGridSec, MAX_STORED_BEATS),
    downbeatsSec: compactBars,
    barsSec: compactBars,
    phrasesSec,
    onsetsSec: compactEdgeSeries(onsetsSec, MAX_STORED_ONSETS),
    danceability,
  };
}
