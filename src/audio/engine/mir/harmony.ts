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

export function estimateHarmonyFromChroma(chromaMean: readonly number[]): {
  readonly key: string;
  readonly camelotKey: string;
  readonly keyConfidence: number;
} {
  if (chromaMean.length < 12) {
    return { key: 'A minor', camelotKey: '8A', keyConfidence: 0.25 };
  }

  let total = 0;
  for (let i = 0; i < 12; i++) total += chromaMean[i] ?? 0;
  if (total <= 1e-8) {
    return { key: 'A minor', camelotKey: '8A', keyConfidence: 0.25 };
  }

  let bestPitch = 9;
  let bestIsMinor = true;
  let bestScore = -Infinity;
  let secondBestScore = -Infinity;

  for (let pitch = 0; pitch < 12; pitch++) {
    let majScore = 0;
    let minScore = 0;
    for (let k = 0; k < 12; k++) {
      const cVal = chromaMean[(pitch + k) % 12] ?? 0;
      majScore += cVal * (MAJOR_PROFILE[k] ?? 0);
      minScore += cVal * (MINOR_PROFILE[k] ?? 0);
    }

    for (const candidate of [
      { score: majScore, minor: false },
      { score: minScore, minor: true },
    ]) {
      if (candidate.score > bestScore) {
        secondBestScore = bestScore;
        bestScore = candidate.score;
        bestPitch = pitch;
        bestIsMinor = candidate.minor;
      } else if (candidate.score > secondBestScore) {
        secondBestScore = candidate.score;
      }
    }
  }

  const pitchName = PITCH_NAMES[bestPitch] ?? 'A';
  const camelotKey = bestIsMinor
    ? (CAMELOT_MINOR[bestPitch] ?? '8A')
    : (CAMELOT_MAJOR[bestPitch] ?? '8B');

  const margin =
    bestScore > 0 && secondBestScore > -Infinity
      ? (bestScore - secondBestScore) / Math.max(1e-5, bestScore)
      : 0.15;
  const keyConfidence = Number(
    Math.max(0.25, Math.min(0.98, 0.45 + margin * 2.5)).toFixed(2)
  );

  return {
    key: `${pitchName} ${bestIsMinor ? 'minor' : 'major'}`,
    camelotKey,
    keyConfidence,
  };
}

export function parseCamelotKey(
  key: string | undefined
): { readonly num: number; readonly mode: 'A' | 'B' } | null {
  if (!key) return null;
  const match = /^(\d{1,2})([AB])$/i.exec(key.trim());
  if (!match) return null;
  const num = Number.parseInt(match[1] ?? '', 10);
  const modeRaw = (match[2] ?? '').toUpperCase();
  if (!Number.isFinite(num) || num < 1 || num > 12) return null;
  if (modeRaw !== 'A' && modeRaw !== 'B') return null;
  return { num, mode: modeRaw };
}

export function computeCamelotCompatibility(
  keyA: string | undefined,
  keyB: string | undefined
): number {
  const a = parseCamelotKey(keyA);
  const b = parseCamelotKey(keyB);
  if (!a || !b) return 0.5;

  const rawDiff = Math.abs(a.num - b.num);
  const wheelDist = Math.min(rawDiff, 12 - rawDiff);

  if (a.mode === b.mode) {
    if (wheelDist === 0) return 1.0;
    if (wheelDist === 1) return 0.9;
    if (wheelDist === 2) return 0.72;
    if (wheelDist === 3) return 0.5;
    return 0.25;
  }

  if (wheelDist === 0) return 0.9;
  if (wheelDist === 1) return 0.65;
  return 0.3;
}

export function shiftCamelotSemitones(
  camelotKey: string,
  semitones: -1 | 0 | 1
): string {
  if (semitones === 0) return camelotKey;
  const parsed = parseCamelotKey(camelotKey);
  if (!parsed) return camelotKey;
  // +1 demi-ton = +7 heures sur le cercle des quintes ; -1 demi-ton = +5 heures
  const delta = semitones === 1 ? 7 : 5;
  const nextNum = ((parsed.num - 1 + delta) % 12) + 1;
  return `${nextNum}${parsed.mode}`;
}

export function computeRequiredSemitoneShift(
  keyA: string | undefined,
  keyB: string | undefined
): -1 | 0 | 1 | null {
  if (!keyA || !keyB) return 0;
  const direct = computeCamelotCompatibility(keyA, keyB);
  if (direct >= 0.7) return 0;

  const upCompat = computeCamelotCompatibility(keyA, shiftCamelotSemitones(keyB, 1));
  const downCompat = computeCamelotCompatibility(
    keyA,
    shiftCamelotSemitones(keyB, -1)
  );

  if (upCompat >= 0.85 && upCompat >= downCompat) return 1;
  if (downCompat >= 0.85) return -1;
  return null;
}

export interface TrackOrderInfo {
  readonly bpm?: number;
  readonly camelotKey?: string;
  readonly energy?: number;
  readonly confidence?: number;
  readonly analysisKind?: 'mir' | 'fallback';
}

export interface SmartOrderOptions {
  readonly anchorIndex?: number;
}

/** Plus petit écart relatif BPM avec repliement d'octave (1x, 2x, 0.5x). */
export function foldedBpmDiffRatio(bpmA?: number, bpmB?: number): number | null {
  if (!bpmA || !bpmB || bpmA <= 0 || bpmB <= 0) return null;
  return Math.min(
    Math.abs(bpmB / bpmA - 1),
    Math.abs((2 * bpmB) / bpmA - 1),
    Math.abs((0.5 * bpmB) / bpmA - 1)
  );
}

/**
 * Score normalisé [0..1] de compatibilité DJ entre A (sortant) et B (entrant) :
 * - BPM replié d'octave (45 %) avec palier fort au-delà de ±6 % / ±10 %
 * - Roue de Camelot (35 %)
 * - Continuité d'énergie (20 %, légère préférence pour une montée progressive douce)
 */
export function scorePairCompatibility(
  from: TrackOrderInfo,
  to: TrackOrderInfo
): number {
  const ratio = foldedBpmDiffRatio(from.bpm, to.bpm);
  let bpmScore = 0.5;
  if (ratio !== null) {
    if (ratio <= 0.06) {
      bpmScore = 1 - (ratio / 0.06) * 0.22;
    } else if (ratio <= 0.1) {
      bpmScore = 0.78 - ((ratio - 0.06) / 0.04) * 0.35;
    } else {
      bpmScore = Math.max(0, 0.43 - (ratio - 0.1) * 3.2);
    }
  }

  const camelotScore =
    from.camelotKey && to.camelotKey
      ? computeCamelotCompatibility(from.camelotKey, to.camelotKey)
      : 0.5;

  let energyScore = 0.65;
  if (
    from.energy !== undefined &&
    to.energy !== undefined &&
    Number.isFinite(from.energy) &&
    Number.isFinite(to.energy)
  ) {
    const delta = to.energy - from.energy;
    const dist = Math.abs(delta);
    energyScore = Math.max(0, 1 - dist * 1.45);
    // Légère prime pour une montée d'énergie naturelle (0..+0.15) plutôt qu'une chute.
    if (delta >= 0 && delta <= 0.15) {
      energyScore = Math.min(1, energyScore + 0.06);
    }
  }

  const qualityPenalty =
    from.analysisKind === 'fallback' ||
    to.analysisKind === 'fallback' ||
    (from.confidence !== undefined && from.confidence < 0.5) ||
    (to.confidence !== undefined && to.confidence < 0.5)
      ? 0.06
      : 0;

  return Math.max(
    0,
    Math.min(1, 0.45 * bpmScore + 0.35 * camelotScore + 0.2 * energyScore - qualityPenalty)
  );
}

/** Score moyen (0..1) d'une séquence ordonnée de pistes. */
export function computeSmartOrderAverageScore<T>(
  items: readonly T[],
  getInfo: (item: T) => TrackOrderInfo
): number {
  if (items.length < 2) return 1;
  let sum = 0;
  for (let i = 0; i < items.length - 1; i++) {
    const a = items[i];
    const b = items[i + 1];
    if (a === undefined || b === undefined) continue;
    sum += scorePairCompatibility(getInfo(a), getInfo(b));
  }
  return sum / (items.length - 1);
}

export function sortTracksHarmonically<T>(
  items: readonly T[],
  getInfo: (item: T) => TrackOrderInfo,
  options?: SmartOrderOptions
): T[] {
  if (items.length <= 2) return [...items];

  const remaining = items.map((item, idx) => ({ item, info: getInfo(item), idx }));
  const anchorIdx = options?.anchorIndex ?? -1;

  let first: (typeof remaining)[number] | undefined;
  if (anchorIdx >= 0 && anchorIdx < remaining.length) {
    first = remaining.splice(anchorIdx, 1)[0];
  } else {
    remaining.sort((a, b) => {
      const aFallback = a.info.analysisKind === 'fallback' ? 1 : 0;
      const bFallback = b.info.analysisKind === 'fallback' ? 1 : 0;
      if (aFallback !== bFallback) return aFallback - bFallback;
      const bpmDiff = (a.info.bpm ?? 120) - (b.info.bpm ?? 120);
      if (Math.abs(bpmDiff) > 2) return bpmDiff;
      return (a.info.energy ?? 0.5) - (b.info.energy ?? 0.5);
    });
    first = remaining.shift();
  }
  if (!first) return [];

  const ordered = [first];
  while (remaining.length > 0) {
    const current = ordered[ordered.length - 1];
    if (!current) break;

    let bestIdx = 0;
    let bestScore = -1;
    for (let i = 0; i < remaining.length; i++) {
      const candidate = remaining[i];
      if (!candidate) continue;
      const score = scorePairCompatibility(current.info, candidate.info);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }

    const chosen = remaining.splice(bestIdx, 1)[0];
    if (chosen) ordered.push(chosen);
  }

  return ordered.map((entry) => entry.item);
}
