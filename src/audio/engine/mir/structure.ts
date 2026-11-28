import type {
  CuePointsV4,
  SectionLabel,
  SilenceRegion,
  TrackSection,
} from '../types';
import type { BarAcousticFeature } from './vocalDetector';

const SILENCE_RMS_THRESHOLD = 0.008;

/**
 * Mesure la répétitivité de la seconde partie du morceau ([55 %..92 %])
 * par rapport à la première partie ([10 %..55 %]) par distance normalisée
 * sur des phrases de 4 mesures (énergie, basses, présence vocale, brillance).
 * Retourne un score dans [0, 1] (> 0.82 = 2e partie fortement répétitive).
 */
export function computeSecondHalfRepetition(
  barFeatures: readonly BarAcousticFeature[]
): number {
  const numBars = barFeatures.length;
  if (numBars < 24) return 0;

  // Normalisation globale par moyenne du morceau pour comparer les variations réelles
  let meanRms = 0;
  let meanBass = 0;
  let meanVoc = 0;
  let meanCent = 0;
  for (const f of barFeatures) {
    meanRms += f.totalRms;
    meanBass += f.bassRms;
    meanVoc += f.vocalPresenceRms;
    meanCent += f.centroidHz;
  }
  meanRms = Math.max(1e-4, meanRms / numBars);
  meanBass = Math.max(1e-4, meanBass / numBars);
  meanVoc = Math.max(1e-4, meanVoc / numBars);
  meanCent = Math.max(100, meanCent / numBars);

  interface PhraseVec {
    readonly startBar: number;
    readonly v0: number;
    readonly v1: number;
    readonly v2: number;
    readonly v3: number;
  }

  const phrases: PhraseVec[] = [];
  for (let b = 0; b + 4 <= numBars; b += 4) {
    let rms = 0;
    let bass = 0;
    let voc = 0;
    let cent = 0;
    for (let k = 0; k < 4; k++) {
      const f = barFeatures[b + k];
      if (!f) continue;
      rms += f.totalRms;
      bass += f.bassRms;
      voc += f.vocalPresenceRms;
      cent += f.centroidHz;
    }
    phrases.push({
      startBar: b,
      v0: rms / (4 * meanRms),
      v1: bass / (4 * meanBass),
      v2: voc / (4 * meanVoc),
      v3: cent / (4 * meanCent),
    });
  }

  const firstMin = Math.floor(numBars * 0.1);
  const splitBar = Math.floor(numBars * 0.55);
  const secondMax = Math.floor(numBars * 0.92);

  const firstHalf = phrases.filter(
    (p) => p.startBar >= firstMin && p.startBar < splitBar
  );
  const secondHalf = phrases.filter(
    (p) => p.startBar >= splitBar && p.startBar <= secondMax
  );
  if (firstHalf.length === 0 || secondHalf.length === 0) return 0;

  let simSum = 0;
  for (const s of secondHalf) {
    let bestSim = 0;
    for (const f of firstHalf) {
      const d0 = s.v0 - f.v0;
      const d1 = s.v1 - f.v1;
      const d2 = s.v2 - f.v2;
      const d3 = s.v3 - f.v3;
      const dist = Math.sqrt((d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) / 4);
      const sim = Math.exp(-dist * 1.4);
      if (sim > bestSim) bestSim = sim;
    }
    simSum += bestSim;
  }

  return Number((simSum / secondHalf.length).toFixed(3));
}

export function analyzeTrackStructure(
  samples: Float32Array,
  sampleRate: number,
  durationSec: number,
  firstBeatSec: number,
  barSec: number,
  barFeatures: readonly BarAcousticFeature[],
  energyCurve: readonly number[]
): {
  readonly silenceRegions: readonly SilenceRegion[];
  readonly sections: readonly TrackSection[];
  readonly cues: CuePointsV4;
} {
  const safeDuration = Math.max(1, durationSec);
  if (samples.length === 0 || sampleRate <= 0) {
    return {
      silenceRegions: [],
      sections: [
        {
          label: 'verse',
          startSec: 0,
          endSec: safeDuration,
          avgEnergy: 0.5,
          vocalDensity: 0.4,
        },
      ],
      cues: {
        introStartSec: 0,
        mixInSec: 0,
        dropSec: 0,
        mixOutSec: Math.max(1, safeDuration - 4),
        outroEndSec: safeDuration,
      },
    };
  }

  // 1. Détection des régions de silence (fenêtres 100 ms)
  const winSize = Math.max(128, Math.floor(sampleRate * 0.1));
  const totalWin = Math.floor(samples.length / winSize);
  const silenceRegions: SilenceRegion[] = [];
  let silenceStartWin: number | null = null;

  let introWindow = 0;
  let foundSignal = false;
  let outroWindow = Math.max(1, totalWin);

  for (let w = 0; w < totalWin; w++) {
    const base = w * winSize;
    let sumSq = 0;
    for (let i = 0; i < winSize; i++) {
      const s = samples[base + i] ?? 0;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / winSize);
    const isSilent = rms <= SILENCE_RMS_THRESHOLD;

    if (!foundSignal && !isSilent) {
      introWindow = w;
      foundSignal = true;
    }
    if (!isSilent) {
      outroWindow = w + 1;
    }

    if (isSilent && silenceStartWin === null) {
      silenceStartWin = w;
    } else if (!isSilent && silenceStartWin !== null) {
      const startSec = Number((silenceStartWin * 0.1).toFixed(2));
      const endSec = Number((w * 0.1).toFixed(2));
      if (endSec - startSec >= 0.4) {
        silenceRegions.push({
          startSec,
          endSec,
          durationSec: Number((endSec - startSec).toFixed(2)),
        });
      }
      silenceStartWin = null;
    }
  }

  if (silenceStartWin !== null) {
    const startSec = Number((silenceStartWin * 0.1).toFixed(2));
    const endSec = Number(safeDuration.toFixed(2));
    if (endSec - startSec >= 0.4) {
      silenceRegions.push({
        startSec,
        endSec,
        durationSec: Number((endSec - startSec).toFixed(2)),
      });
    }
  }

  const introStartSec = Number(
    Math.min(safeDuration * 0.25, introWindow * 0.1).toFixed(2)
  );
  const outroEndSec = Number(
    Math.max(introStartSec + 2, Math.min(safeDuration, outroWindow * 0.1)).toFixed(2)
  );

  const numBars = barFeatures.length;
  const safeBarSec = barSec > 0.4 ? barSec : 2;

  if (numBars < 4) {
    const mixOutFallback = Number(
      Math.max(
        introStartSec + 2,
        outroEndSec - Math.min(8, safeDuration * 0.25)
      ).toFixed(2)
    );
    return {
      silenceRegions,
      sections: [
        {
          label: 'verse',
          startSec: introStartSec,
          endSec: outroEndSec,
          avgEnergy: 0.5,
          vocalDensity: 0.3,
        },
      ],
      cues: {
        introStartSec,
        mixInSec: introStartSec,
        dropSec: introStartSec,
        mixOutSec: Math.min(mixOutFallback, Math.max(0, outroEndSec - 2)),
        outroEndSec,
      },
    };
  }

  // Moyennes du corps principal [20%, 75%]
  const bodyStart = Math.floor(numBars * 0.2);
  const bodyEnd = Math.max(bodyStart + 1, Math.ceil(numBars * 0.75));
  let bodyTotal = 0;
  let bodyBass = 0;
  let bodyVocal = 0;
  let bodyCount = 0;

  for (let b = bodyStart; b < bodyEnd; b++) {
    const bf = barFeatures[b];
    if (!bf) continue;
    bodyTotal += bf.totalRms;
    bodyBass += bf.bassRms;
    bodyVocal += bf.vocalPresenceRms;
    bodyCount++;
  }
  if (bodyCount > 0) {
    bodyTotal /= bodyCount;
    bodyBass /= bodyCount;
    bodyVocal /= bodyCount;
  }

  const avgBarsField = (
    from: number,
    to: number,
    pick: (f: BarAcousticFeature) => number
  ): number => {
    const lo = Math.max(0, from);
    const hi = Math.min(numBars, to);
    if (hi <= lo) return 0;
    let sum = 0;
    for (let i = lo; i < hi; i++) {
      const bf = barFeatures[i];
      if (bf) sum += pick(bf);
    }
    return sum / (hi - lo);
  };

  // 2. Segmentation en sections musicales (Intro, Verse, Chorus, Bridge, Outro)
  const sections: TrackSection[] = [];
  const boundaries: number[] = [0];
  for (let b = 8; b <= numBars - 8; b += 4) {
    const eBefore = avgBarsField(b - 4, b, (f) => f.totalRms);
    const eAfter = avgBarsField(b, b + 4, (f) => f.totalRms);
    const cBefore = avgBarsField(b - 4, b, (f) => f.centroidHz);
    const cAfter = avgBarsField(b, b + 4, (f) => f.centroidHz);
    const novelty =
      Math.abs(eAfter - eBefore) / Math.max(1e-4, bodyTotal) +
      Math.abs(cAfter - cBefore) / 1800;
    const prevBound = boundaries[boundaries.length - 1] ?? 0;
    if (novelty >= 0.48 && b - prevBound >= 8) {
      boundaries.push(b);
    }
  }
  if ((boundaries[boundaries.length - 1] ?? 0) < numBars) {
    boundaries.push(numBars);
  }

  for (let idx = 0; idx < boundaries.length - 1; idx++) {
    const bStart = boundaries[idx] ?? 0;
    const bEnd = boundaries[idx + 1] ?? numBars;
    const startSec = Number(
      (barFeatures[bStart]?.startSec ?? firstBeatSec + bStart * safeBarSec).toFixed(2)
    );
    const endSec = Number(
      (barFeatures[bEnd - 1]?.endSec ?? Math.min(outroEndSec, firstBeatSec + bEnd * safeBarSec)).toFixed(2)
    );

    let eSum = 0;
    let vSum = 0;
    let count = 0;
    for (let b = bStart; b < bEnd; b++) {
      eSum += energyCurve[b] ?? 0.5;
      const bf = barFeatures[b];
      if (bf) {
        vSum += (bf.vocalPresenceRms + bf.formantLowRms) / Math.max(1e-4, bf.totalRms);
      }
      count++;
    }
    const avgEnergy = Number((count > 0 ? eSum / count : 0.5).toFixed(3));
    const vocalDensity = Number(
      Math.min(1, count > 0 ? (vSum / count) * 0.9 : 0.4).toFixed(3)
    );

    let label: SectionLabel = 'verse';
    if (idx === 0 && startSec < safeDuration * 0.2) {
      label = 'intro';
    } else if (idx === boundaries.length - 2 && endSec >= outroEndSec * 0.85 && avgEnergy < 0.65) {
      label = 'outro';
    } else if (avgEnergy >= 0.66) {
      label = 'chorus';
    } else if (avgEnergy < 0.45 && idx > 0 && idx < boundaries.length - 2) {
      label = 'bridge';
    }

    sections.push({
      label,
      startSec,
      endSec,
      avgEnergy,
      vocalDensity,
    });
  }

  // 3. Points de repère mixInSec, dropSec, mixOutSec
  let mixInSec = introStartSec;
  if (safeDuration >= 35 && numBars >= 8) {
    const firstBar = Math.max(
      0,
      Math.min(numBars - 1, Math.floor((introStartSec - firstBeatSec) / safeBarSec))
    );
    const maxMixInTime = Math.min(36, safeDuration * 0.22);
    const startCheckHi = Math.min(numBars, firstBar + 2);
    const startBass = avgBarsField(firstBar, startCheckHi, (f) => f.bassRms);
    const startTotal = avgBarsField(firstBar, startCheckHi, (f) => f.totalRms);
    const startsWithBeat =
      startBass >= bodyBass * 0.78 && startTotal >= bodyTotal * 0.78;

    if (!startsWithBeat) {
      let bestFallbackBar = -1;
      let bestFallbackScore = 0;
      for (let b = firstBar + 1; b < numBars; b++) {
        const bf = barFeatures[b];
        if (!bf || bf.startSec > maxMixInTime) break;
        const prev = barFeatures[b - 1];
        const strongGroove =
          bf.bassRms >= bodyBass * 0.62 && bf.totalRms >= bodyTotal * 0.6;
        const clearLift =
          bf.totalRms >= bodyTotal * 0.72 &&
          prev !== undefined &&
          bf.totalRms > prev.totalRms * 1.15;
        if (strongGroove || clearLift) {
          mixInSec = Number(Math.max(introStartSec, bf.startSec).toFixed(2));
          bestFallbackBar = -1;
          break;
        }
        const jump = prev
          ? (bf.bassRms - prev.bassRms) / Math.max(1e-4, bodyBass) +
            (bf.totalRms - prev.totalRms) / Math.max(1e-4, bodyTotal)
          : 0;
        if (bf.totalRms >= bodyTotal * 0.55 && jump > bestFallbackScore) {
          bestFallbackScore = jump;
          bestFallbackBar = b;
        }
      }
      if (bestFallbackBar >= 0 && barFeatures[bestFallbackBar]) {
        mixInSec = Number(
          Math.max(introStartSec, barFeatures[bestFallbackBar]!.startSec).toFixed(2)
        );
      }
    }
  }

  let dropSec = introStartSec;
  if (safeDuration >= 40 && numBars >= 12) {
    const maxDropBar = Math.min(
      numBars - 6,
      Math.floor(Math.min(48, safeDuration * 0.26) / safeBarSec)
    );
    let bestDropScore = 0;
    let bestDropBar = -1;

    for (let b = 2; b <= maxDropBar; b++) {
      const prevAvgBass = avgBarsField(Math.max(0, b - 4), b, (f) => f.bassRms);
      const nextAvgBass = avgBarsField(b, b + 4, (f) => f.bassRms);
      const nextAvgTotal = avgBarsField(b, b + 4, (f) => f.totalRms);
      const bassJump = (nextAvgBass - prevAvgBass) / Math.max(1e-4, bodyBass);

      if (
        bassJump >= 0.2 &&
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

  let mixOutSec: number;
  if (safeDuration < 50 || numBars < 16) {
    const targetT = outroEndSec - Math.max(8, 4 * safeBarSec);
    const stepBars =
      Math.max(1, Math.round((targetT - firstBeatSec) / (4 * safeBarSec))) * 4;
    const candidate = firstBeatSec + stepBars * safeBarSec;
    mixOutSec = Number(
      Math.max(introStartSec + 4, Math.min(outroEndSec - 4, candidate)).toFixed(2)
    );
  } else {
    const secondHalfRepetition = computeSecondHalfRepetition(barFeatures);
    const isRepetitiveSecondHalf =
      safeDuration >= 90 && secondHalfRepetition >= 0.82;

    const minLead = Math.max(10, Math.min(8 * safeBarSec, safeDuration * 0.14));
    const maxRatioCap =
      safeDuration >= 90 ? (isRepetitiveSecondHalf ? 0.88 : 0.93) : 0.92;
    const hardMaxOut = Math.min(
      outroEndSec * maxRatioCap,
      Math.max(introStartSec + 6 * safeBarSec, outroEndSec - minLead)
    );
    const maxOutTime = Math.max(introStartSec + 6 * safeBarSec, hardMaxOut);
    let minOutTime = Math.min(
      maxOutTime,
      Math.max(
        outroEndSec * (isRepetitiveSecondHalf ? 0.74 : 0.78),
        outroEndSec - 56
      )
    );
    if (maxOutTime <= minOutTime) {
      minOutTime = Math.max(
        introStartSec + 4 * safeBarSec,
        maxOutTime - 8 * safeBarSec
      );
    }

    const posCenter = isRepetitiveSecondHalf ? 0.8 : 0.86;
    const posSpread = 0.06;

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

      const prev4Total = avgBarsField(b - 4, b, (f) => f.totalRms);
      const next4Total = avgBarsField(b, b + 4, (f) => f.totalRms);
      const next4Bass = avgBarsField(b, b + 4, (f) => f.bassRms);
      const next8Total = avgBarsField(b, b + 8, (f) => f.totalRms);
      const next8Bass = avgBarsField(b, b + 8, (f) => f.bassRms);
      const prev4Vocal = avgBarsField(b - 4, b, (f) => f.vocalPresenceRms);
      const next4Vocal = avgBarsField(b, b + 4, (f) => f.vocalPresenceRms);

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
      const lowVocalBonus = next4Vocal < bodyVocal * 0.75 ? 1.1 : 0;
      const phraseAlign =
        b % 8 === 0 ? 1.5 : b % 4 === 0 ? 0.85 : b % 2 === 0 ? 0.1 : -0.6;
      const posFrac = t / Math.max(1, outroEndSec);
      const positionPrior =
        Math.exp(-Math.pow((posFrac - posCenter) / posSpread, 2)) *
        (isRepetitiveSecondHalf ? 1.8 : 1.1);

      const score =
        grooveAlive +
        sectionBoundary * 1.1 +
        lowVocalBonus +
        phraseAlign +
        positionPrior;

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
    silenceRegions,
    sections,
    cues: {
      introStartSec,
      mixInSec: Math.min(mixInSec, Math.max(introStartSec, outroEndSec - 8)),
      dropSec: Math.min(dropSec, Math.max(introStartSec, outroEndSec - 8)),
      mixOutSec,
      outroEndSec,
    },
  };
}
