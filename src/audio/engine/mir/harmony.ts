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

export function sortTracksHarmonically<T>(
  items: readonly T[],
  getInfo: (item: T) => { readonly bpm?: number; readonly camelotKey?: string }
): T[] {
  if (items.length <= 2) return [...items];

  const remaining = items.map((item) => ({ item, info: getInfo(item) }));
  remaining.sort((a, b) => (a.info.bpm ?? 120) - (b.info.bpm ?? 120));

  const first = remaining.shift();
  if (!first) return [];

  const ordered = [first];
  while (remaining.length > 0) {
    const current = ordered[ordered.length - 1];
    if (!current) break;

    let bestIdx = 0;
    let bestCost = Number.POSITIVE_INFINITY;
    const curBpm = current.info.bpm ?? 120;

    for (let i = 0; i < remaining.length; i++) {
      const candidate = remaining[i];
      if (!candidate) continue;
      const candBpm = candidate.info.bpm ?? 120;
      const bpmDiffRatio = Math.abs(curBpm - candBpm) / Math.max(60, curBpm);
      const harmonicCompat = computeCamelotCompatibility(
        current.info.camelotKey,
        candidate.info.camelotKey
      );
      const cost = bpmDiffRatio * 4 + (1 - harmonicCompat) * 1.6;
      if (cost < bestCost) {
        bestCost = cost;
        bestIdx = i;
      }
    }

    const chosen = remaining.splice(bestIdx, 1)[0];
    if (chosen) ordered.push(chosen);
  }

  return ordered.map((entry) => entry.item);
}
