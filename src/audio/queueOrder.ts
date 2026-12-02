/**
 * Logique pure de file de lecture : shuffle déterministe, repeat, réordonnancement.
 * Aucune dépendance DOM → testable en Node et réutilisable par le moteur audio.
 */

import { computeCamelotCompatibility } from './engine/mir/harmony';

export type RepeatMode = 'off' | 'one' | 'all';

export const REPEAT_MODES: readonly RepeatMode[] = ['off', 'all', 'one'];

export function nextRepeatMode(mode: RepeatMode): RepeatMode {
  const idx = REPEAT_MODES.indexOf(mode);
  return REPEAT_MODES[(idx + 1) % REPEAT_MODES.length] ?? 'off';
}

export function isRepeatMode(value: unknown): value is RepeatMode {
  return value === 'off' || value === 'one' || value === 'all';
}

/** PRNG mulberry32 : rapide, 32 bits, reproductible à graine égale. */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Génère une graine 32 bits non nulle et différente de `previousSeed`
 * via `crypto.getRandomValues` (ou entropie temporelle/Math.random en repli).
 */
export function generateRandomSeed(previousSeed?: number): number {
  let seed = 0;
  for (let attempt = 0; attempt < 5; attempt++) {
    if (
      typeof globalThis.crypto !== 'undefined' &&
      typeof globalThis.crypto.getRandomValues === 'function'
    ) {
      const buf = new Uint32Array(1);
      globalThis.crypto.getRandomValues(buf);
      seed = (buf[0] ?? 0) >>> 0;
    } else {
      seed = (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
    }
    if (seed === 0) seed = 1;
    if (previousSeed === undefined || seed !== (previousSeed >>> 0)) {
      return seed;
    }
  }
  const fallback = ((previousSeed ?? 0) + 0x9e3779b9) >>> 0;
  return fallback === 0 ? 1 : fallback;
}

export interface ShuffleTrackHint {
  readonly bpm?: number;
  readonly confidence?: number;
  readonly analysisKind?: 'mir' | 'fallback';
  readonly camelotKey?: string;
  readonly energy?: number;
  readonly durationSec?: number;
}

function foldedBpmRatio(bpmA?: number, bpmB?: number): number | null {
  if (!bpmA || !bpmB || bpmA <= 0 || bpmB <= 0) return null;
  return Math.min(
    Math.abs(bpmB / bpmA - 1),
    Math.abs((2 * bpmB) / bpmA - 1),
    Math.abs((0.5 * bpmB) / bpmA - 1)
  );
}

function candidateTier(
  current: ShuffleTrackHint | undefined,
  candidate: ShuffleTrackHint | undefined
): 1 | 2 | 3 {
  const isFallback = candidate?.analysisKind === 'fallback';
  const conf = candidate?.confidence ?? 0.7;
  const durOk = candidate?.durationSec === undefined || candidate.durationSec >= 45;
  if (isFallback || !durOk) return 3;

  const ratio = foldedBpmRatio(current?.bpm, candidate?.bpm);
  if (conf >= 0.6 && (ratio === null || ratio <= 0.06)) return 1;
  if (conf >= 0.45 && (ratio === null || ratio <= 0.08)) return 2;
  return 3;
}

function compatibilityScore(
  current: ShuffleTrackHint | undefined,
  candidate: ShuffleTrackHint | undefined,
  randomJitter: number
): number {
  let score = randomJitter;
  const ratio = foldedBpmRatio(current?.bpm, candidate?.bpm);
  if (ratio !== null) {
    score += 60 - ratio * 600;
  }

  const conf = candidate?.confidence ?? 0.7;
  score += (conf - 0.5) * 30;

  if (current?.camelotKey && candidate?.camelotKey) {
    score += computeCamelotCompatibility(current.camelotKey, candidate.camelotKey) * 28;
  }

  if (current?.energy !== undefined && candidate?.energy !== undefined) {
    score -= Math.abs(candidate.energy - current.energy) * 18;
  }
  return score;
}

/**
 * Ordre de lecture (permutation des index de la queue).
 * En shuffle, `anchorIndex` (piste en cours) est placé en tête pour que
 * toutes les autres pistes restent jouables après elle.
 * Quand `tracks` est fourni, le tirage reste aléatoire mais privilégie les
 * enchaînements à BPM compatibles (±8 %) et bonne confiance d'analyse.
 */
export function buildPlaybackOrder(
  length: number,
  shuffle: boolean,
  seed: number,
  anchorIndex = -1,
  tracks?: readonly ShuffleTrackHint[]
): readonly number[] {
  const identity = Array.from({ length }, (_, i) => i);
  if (!shuffle || length < 2) return identity;

  const hasAnchor = anchorIndex >= 0 && anchorIndex < length;
  const pool = hasAnchor ? identity.filter((i) => i !== anchorIndex) : [...identity];
  const rng = createSeededRng(seed);
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = pool[i];
    const other = pool[j];
    if (tmp === undefined || other === undefined) continue;
    pool[i] = other;
    pool[j] = tmp;
  }

  if (!tracks || tracks.length !== length) {
    return hasAnchor ? [anchorIndex, ...pool] : pool;
  }

  const ordered: number[] = [];
  let currentIdx = hasAnchor ? anchorIndex : (pool.shift() ?? 0);
  ordered.push(currentIdx);

  while (pool.length > 0) {
    let bestPos = 0;
    let bestTier: 1 | 2 | 3 = 3;
    let bestScore = -Infinity;
    const currentHint = tracks[currentIdx];
    for (let i = 0; i < pool.length; i++) {
      const candIdx = pool[i]!;
      const candHint = tracks[candIdx];
      const tier = candidateTier(currentHint, candHint);
      const score = compatibilityScore(currentHint, candHint, rng() * 14);
      if (tier < bestTier || (tier === bestTier && score > bestScore)) {
        bestTier = tier;
        bestScore = score;
        bestPos = i;
      }
    }
    const [picked] = pool.splice(bestPos, 1);
    if (picked !== undefined) {
      ordered.push(picked);
      currentIdx = picked;
    }
  }
  return ordered;
}

export interface NavigationInput {
  readonly currentIndex: number;
  readonly order: readonly number[];
  readonly repeat: RepeatMode;
  /** true = action utilisateur (bouton suivant) : ignore repeat `one`. */
  readonly manual: boolean;
}

/** Index de queue suivant, ou -1 si la lecture doit s'arrêter. */
export function resolveNextIndex({
  currentIndex,
  order,
  repeat,
  manual,
}: NavigationInput): number {
  if (order.length === 0) return -1;
  if (repeat === 'one' && !manual && currentIndex >= 0) return currentIndex;

  const pos = order.indexOf(currentIndex);
  if (pos === -1) return order[0] ?? -1;
  const nextPos = pos + 1;
  if (nextPos < order.length) return order[nextPos] ?? -1;
  return repeat === 'off' ? -1 : (order[0] ?? -1);
}

/** Index de queue précédent (reste sur la piste courante en début d'ordre sans repeat). */
export function resolvePreviousIndex({
  currentIndex,
  order,
  repeat,
}: Omit<NavigationInput, 'manual'>): number {
  if (order.length === 0) return -1;
  const pos = order.indexOf(currentIndex);
  if (pos === -1) return order[0] ?? -1;
  if (pos > 0) return order[pos - 1] ?? -1;
  return repeat === 'all' ? (order[order.length - 1] ?? -1) : currentIndex;
}

/** Déplace un élément (immutable). Index hors bornes → copie inchangée. */
export function moveItem<T>(items: readonly T[], from: number, to: number): T[] {
  const copy = [...items];
  if (from < 0 || from >= copy.length || to < 0 || to >= copy.length || from === to) {
    return copy;
  }
  const [moved] = copy.splice(from, 1);
  if (moved === undefined) return [...items];
  copy.splice(to, 0, moved);
  return copy;
}

/**
 * Fusionne l'ordre persistant d'une playlist avec la liste de référence :
 * conserve l'ordre existant, retire les clés disparues, ajoute les nouvelles à la fin.
 */
export function mergeOrderedByKey<T>(
  existing: readonly T[],
  reference: readonly T[],
  keyOf: (item: T) => string
): T[] {
  const refByKey = new Map(reference.map((item) => [keyOf(item), item]));
  const seen = new Set<string>();
  const merged: T[] = [];
  for (const item of existing) {
    const key = keyOf(item);
    const fresh = refByKey.get(key);
    if (fresh !== undefined && !seen.has(key)) {
      merged.push(fresh);
      seen.add(key);
    }
  }
  for (const item of reference) {
    const key = keyOf(item);
    if (!seen.has(key)) {
      merged.push(item);
      seen.add(key);
    }
  }
  return merged;
}
