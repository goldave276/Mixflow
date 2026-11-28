import type {
  FullMirProfile,
  TrackVocalsSummary,
  VocalClass,
  VocalSegment,
} from '../types';

export interface BarAcousticFeature {
  readonly barIndex: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly totalRms: number;
  readonly bassRms: number;
  readonly chestRms: number; // 100-300 Hz
  readonly formantLowRms: number; // 300-1100 Hz
  readonly vocalPresenceRms: number; // 1100-3400 Hz
  readonly sibilanceRms: number; // 4000-8000 Hz
  readonly syllabicFlux: number; // Modulation intra-mesure ~3-7 Hz
  readonly centroidHz: number;
  readonly flatness: number;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function detectTrackVocals(
  barFeatures: readonly BarAcousticFeature[]
): TrackVocalsSummary {
  if (barFeatures.length === 0) {
    return {
      segments: [],
      overallVocalRatio: 0,
      dominantVocalClass: 'instrumental',
    };
  }

  const classCounts: Record<VocalClass, number> = {
    instrumental: 0,
    male_vocal: 0,
    female_vocal: 0,
    rap: 0,
    spoken: 0,
    choir: 0,
  };

  let vocalSum = 0;
  const segments: VocalSegment[] = [];

  for (const bar of barFeatures) {
    const safeTotal = Math.max(1e-5, bar.totalRms);
    const nonBassRms = Math.max(
      1e-5,
      Math.sqrt(Math.max(0, safeTotal * safeTotal - 0.65 * bar.bassRms * bar.bassRms))
    );
    const vocalBandEnergy =
      (bar.formantLowRms * 0.85 + bar.vocalPresenceRms * 1.15) / nonBassRms;
    const harmonicClarity = 1 - clamp(bar.flatness * 1.3, 0, 1);
    const rawProb = vocalBandEnergy * 1.05 + harmonicClarity * 0.22 - 0.15;
    const vocalProb = Number(clamp(rawProb, 0, 1).toFixed(3));

    let dominantClass: VocalClass = 'instrumental';
    if (vocalProb >= 0.36) {
      const sibRatio = bar.sibilanceRms / safeTotal;
      const bassRatio = bar.bassRms / safeTotal;
      const chestVsPresence =
        bar.chestRms / Math.max(1e-5, bar.vocalPresenceRms);

      if (bar.syllabicFlux >= 0.42 && (sibRatio > 0.12 || bar.syllabicFlux >= 0.55)) {
        dominantClass = bassRatio >= 0.28 ? 'rap' : 'spoken';
      } else if (
        vocalProb >= 0.74 &&
        bar.syllabicFlux < 0.18 &&
        bar.flatness < 0.35
      ) {
        dominantClass = 'choir';
      } else if (chestVsPresence >= 0.9 || bar.centroidHz < 1350) {
        dominantClass = 'male_vocal';
      } else {
        dominantClass = 'female_vocal';
      }
    }

    classCounts[dominantClass]++;
    vocalSum += vocalProb;

    const startSec = Number(bar.startSec.toFixed(2));
    const endSec = Number(bar.endSec.toFixed(2));
    const prev = segments[segments.length - 1];
    // Fusion RLE des mesures contiguës homogènes : réduit l'empreinte JSON IndexedDB
    // et accélère les requêtes temporelles sans perte de résolution aux transitions.
    if (
      prev &&
      prev.dominantClass === dominantClass &&
      Math.abs(prev.vocalProb - vocalProb) <= 0.06
    ) {
      segments[segments.length - 1] = {
        ...prev,
        endSec,
        vocalProb: Number(((prev.vocalProb + vocalProb) / 2).toFixed(3)),
      };
    } else {
      segments.push({
        barIndex: bar.barIndex,
        startSec,
        endSec,
        vocalProb,
        dominantClass,
      });
    }
  }

  const overallVocalRatio = Number((vocalSum / barFeatures.length).toFixed(3));

  let dominantVocalClass: VocalClass = 'instrumental';
  let maxVocalBars = 0;
  const nonInst: readonly VocalClass[] = [
    'male_vocal',
    'female_vocal',
    'rap',
    'spoken',
    'choir',
  ];
  for (const cls of nonInst) {
    if (classCounts[cls] > maxVocalBars) {
      maxVocalBars = classCounts[cls];
      dominantVocalClass = cls;
    }
  }
  if (overallVocalRatio < 0.32) {
    dominantVocalClass = 'instrumental';
  }

  return {
    segments,
    overallVocalRatio,
    dominantVocalClass,
  };
}

function getVocalActivityAtTime(
  vocals: TrackVocalsSummary,
  timeSec: number
): { readonly prob: number; readonly cls: VocalClass } {
  if (vocals.segments.length === 0) {
    return { prob: vocals.overallVocalRatio, cls: vocals.dominantVocalClass };
  }
  for (const seg of vocals.segments) {
    if (timeSec >= seg.startSec && timeSec <= seg.endSec) {
      return { prob: seg.vocalProb, cls: seg.dominantClass };
    }
  }
  const last = vocals.segments[vocals.segments.length - 1];
  if (last && timeSec > last.endSec) {
    return { prob: Math.max(0, last.vocalProb * 0.5), cls: last.dominantClass };
  }
  const first = vocals.segments[0];
  return first
    ? { prob: first.vocalProb, cls: first.dominantClass }
    : { prob: vocals.overallVocalRatio, cls: vocals.dominantVocalClass };
}

/**
 * Estime la probabilité de collision entre deux chanteurs / rappeurs sur la fenêtre de superposition.
 */
export function estimateVocalCollisionProbability(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  mixOutSec: number,
  entrySec: number,
  overlapSec: number
): number {
  const safeOverlap = Math.max(2, overlapSec);
  const steps = Math.max(6, Math.min(24, Math.round(safeOverlap / 1.5)));
  const stepRisks: number[] = [];
  let riskSum = 0;

  for (let i = 0; i < steps; i++) {
    const offset = ((i + 0.5) / steps) * safeOverlap;
    const outAct = getVocalActivityAtTime(fromMir.vocals, mixOutSec + offset);
    const inAct = getVocalActivityAtTime(toMir.vocals, entrySec + offset);

    // Deux voix actives simultanément => moyenne géométrique pénalisée + prise en compte du pic de collision
    const bothActive = outAct.prob >= 0.24 && inAct.prob >= 0.24;
    const pairRisk = bothActive
      ? Math.sqrt(outAct.prob * inAct.prob) *
        (outAct.prob >= 0.36 && inAct.prob >= 0.36 ? 1.1 : 0.95)
      : outAct.prob * inAct.prob * 0.85;
    const classMultiplier =
      outAct.cls !== 'instrumental' && inAct.cls !== 'instrumental'
        ? 1.15
        : outAct.cls !== 'instrumental' || inAct.cls !== 'instrumental'
          ? 0.95
          : 0.75;
    const stepRisk = Math.min(1, pairRisk * classMultiplier);
    stepRisks.push(stepRisk);
    riskSum += stepRisk;
  }

  stepRisks.sort((a, b) => b - a);
  const topK = Math.max(2, Math.ceil(steps * 0.25));
  let peakSum = 0;
  for (let i = 0; i < topK; i++) {
    peakSum += stepRisks[i] ?? 0;
  }
  const avgRisk = riskSum / steps;
  const peakRisk = peakSum / topK;
  const combined = avgRisk * 0.55 + peakRisk * 0.45;

  return Number(clamp(combined, 0, 1).toFixed(3));
}
