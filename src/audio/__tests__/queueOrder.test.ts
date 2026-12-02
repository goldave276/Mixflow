import { describe, expect, it } from 'vitest';
import {
  buildPlaybackOrder,
  createSeededRng,
  generateRandomSeed,
  mergeOrderedByKey,
  moveItem,
  nextRepeatMode,
  resolveNextIndex,
  resolvePreviousIndex,
} from '../queueOrder';

const identity = (n: number) => Array.from({ length: n }, (_, i) => i);

describe('queueOrder — shuffle déterministe', () => {
  it('même graine → même ordre, graine différente → ordre différent', () => {
    const a = buildPlaybackOrder(20, true, 42);
    const b = buildPlaybackOrder(20, true, 42);
    const c = buildPlaybackOrder(20, true, 43);
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('produit une permutation complète sans doublon', () => {
    const order = buildPlaybackOrder(50, true, 7);
    expect([...order].sort((x, y) => x - y)).toEqual(identity(50));
  });

  it('place la piste en cours (ancre) en tête', () => {
    const order = buildPlaybackOrder(10, true, 99, 6);
    expect(order[0]).toBe(6);
    expect(new Set(order).size).toBe(10);
  });

  it('sans shuffle → ordre identité ; listes vides / singletons stables', () => {
    expect(buildPlaybackOrder(5, false, 1, 3)).toEqual(identity(5));
    expect(buildPlaybackOrder(0, true, 1)).toEqual([]);
    expect(buildPlaybackOrder(1, true, 1)).toEqual([0]);
  });

  it('PRNG borné dans [0, 1)', () => {
    const rng = createSeededRng(123);
    for (let i = 0; i < 1000; i++) {
      const v = rng();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
    }
  });

  it('shuffle intelligent : privilégie BPM compatibles (±6 %), confiance >= 0.60, Camelot et énergie', () => {
    const tracks = [
      { bpm: 114, confidence: 0.9, analysisKind: 'mir' as const, camelotKey: '8A', energy: 0.65, durationSec: 180 }, // 0: ancre
      { bpm: 85, confidence: 0.2, analysisKind: 'fallback' as const, camelotKey: '2B', energy: 0.2, durationSec: 180 }, // 1: Tier 3
      { bpm: 115, confidence: 0.85, analysisKind: 'mir' as const, camelotKey: '8A', energy: 0.68, durationSec: 190 }, // 2: Tier 1
      { bpm: 113, confidence: 0.88, analysisKind: 'mir' as const, camelotKey: '9A', energy: 0.62, durationSec: 200 }, // 3: Tier 1
      { bpm: 116, confidence: 0.52, analysisKind: 'mir' as const, camelotKey: '4B', energy: 0.9, durationSec: 180 }, // 4: Tier 2 (conf < 0.60)
    ];
    const order1 = buildPlaybackOrder(tracks.length, true, 101, 0, tracks);
    const order2 = buildPlaybackOrder(tracks.length, true, 202, 0, tracks);

    expect(order1[0]).toBe(0);
    expect([...order1].sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4]);
    // Tier 1 (2 et 3) passe avant Tier 2 (4), qui passe avant Tier 3 (1)
    expect(new Set([order1[1], order1[2]])).toEqual(new Set([2, 3]));
    expect(order1[3]).toBe(4);
    expect(order1[4]).toBe(1);
    expect(order2[4]).toBe(1);
    expect(order1).not.toEqual(order2);
  });
});

describe('queueOrder — repeat & navigation', () => {
  const order = [2, 0, 1];

  it('cycle repeat off → all → one → off', () => {
    expect(nextRepeatMode('off')).toBe('all');
    expect(nextRepeatMode('all')).toBe('one');
    expect(nextRepeatMode('one')).toBe('off');
  });

  it('suit l’ordre de lecture et s’arrête en fin sans repeat', () => {
    expect(resolveNextIndex({ currentIndex: 2, order, repeat: 'off', manual: false })).toBe(0);
    expect(resolveNextIndex({ currentIndex: 0, order, repeat: 'off', manual: false })).toBe(1);
    expect(resolveNextIndex({ currentIndex: 1, order, repeat: 'off', manual: false })).toBe(-1);
  });

  it('repeat all reboucle sur le début de l’ordre', () => {
    expect(resolveNextIndex({ currentIndex: 1, order, repeat: 'all', manual: false })).toBe(2);
  });

  it('repeat one rejoue la piste en fin naturelle mais pas sur « suivant » manuel', () => {
    expect(resolveNextIndex({ currentIndex: 0, order, repeat: 'one', manual: false })).toBe(0);
    expect(resolveNextIndex({ currentIndex: 0, order, repeat: 'one', manual: true })).toBe(1);
  });

  it('piste détachée (changement de playlist) → première de l’ordre', () => {
    expect(resolveNextIndex({ currentIndex: -1, order, repeat: 'off', manual: false })).toBe(2);
  });

  it('playlist vide → aucune piste', () => {
    expect(resolveNextIndex({ currentIndex: -1, order: [], repeat: 'all', manual: false })).toBe(-1);
    expect(resolvePreviousIndex({ currentIndex: -1, order: [], repeat: 'all' })).toBe(-1);
  });

  it('précédent : recule dans l’ordre, reboucle seulement en repeat all', () => {
    expect(resolvePreviousIndex({ currentIndex: 0, order, repeat: 'off' })).toBe(2);
    expect(resolvePreviousIndex({ currentIndex: 2, order, repeat: 'off' })).toBe(2);
    expect(resolvePreviousIndex({ currentIndex: 2, order, repeat: 'all' })).toBe(1);
  });
});

describe('queueOrder — réordonnancement', () => {
  it('déplace sans muter la source', () => {
    const src = ['a', 'b', 'c', 'd'];
    expect(moveItem(src, 0, 2)).toEqual(['b', 'c', 'a', 'd']);
    expect(moveItem(src, 3, 0)).toEqual(['d', 'a', 'b', 'c']);
    expect(src).toEqual(['a', 'b', 'c', 'd']);
  });

  it('ignore les déplacements hors bornes', () => {
    expect(moveItem(['a', 'b'], 0, -1)).toEqual(['a', 'b']);
    expect(moveItem(['a', 'b'], 1, 2)).toEqual(['a', 'b']);
  });

  it('fusion : conserve l’ordre manuel, retire les supprimés, ajoute les nouveaux en fin', () => {
    const existing = [{ id: 'c' }, { id: 'a' }, { id: 'gone' }];
    const reference = [{ id: 'a' }, { id: 'b' }, { id: 'c' }];
    const merged = mergeOrderedByKey(existing, reference, (x) => x.id);
    expect(merged.map((x) => x.id)).toEqual(['c', 'a', 'b']);
  });

  it('generateRandomSeed produit des graines distinctes non nulles et des permutations variées', () => {
    const s1 = generateRandomSeed(42);
    const s2 = generateRandomSeed(s1);
    expect(Number.isInteger(s1)).toBe(true);
    expect(s1).toBeGreaterThan(0);
    expect(s1).not.toBe(42);
    expect(s2).toBeGreaterThan(0);
    expect(s2).not.toBe(s1);

    const o1 = buildPlaybackOrder(12, true, s1, 0);
    const o2 = buildPlaybackOrder(12, true, s2, 0);
    expect(o1).not.toEqual(o2);
  });
});
