import { describe, expect, it } from 'vitest';
import {
  computeCamelotCompatibility,
  computeSmartOrderAverageScore,
  foldedBpmDiffRatio,
  parseCamelotKey,
  scorePairCompatibility,
  sortTracksHarmonically,
} from '../engine/mir/harmony';
import {
  buildFallbackCrossfadePlan,
  computeEchoDelaySec,
  computeEqualPowerCrossfade,
} from '../transitionFallback';
import type { TrackAnalysis } from '../../types/music';

function makeAnalysis(bpm: number, mixOutSec = 140, outroEndSec = 176): TrackAnalysis {
  return {
    bpm,
    confidence: 0.9,
    firstBeatSec: 0.1,
    barSec: (60 / bpm) * 4,
    camelotKey: '8A',
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      mixInSec: 8,
      dropSec: 24,
      mixOutSec,
      outroEndSec,
    },
    waveformPeaks: [0.5],
    lowPeaks: [0.5],
    highPeaks: [0.5],
  };
}

describe('harmony & transitionFallback (Option 1)', () => {
  it('calcule la compatibilité harmonique sur la roue Camelot (wrap 12 <-> 1)', () => {
    expect(parseCamelotKey('8A')).toEqual({ num: 8, mode: 'A' });
    expect(computeCamelotCompatibility('2A', '2A')).toBe(1);
    expect(computeCamelotCompatibility('4B', '4A')).toBe(0.9);
    expect(computeCamelotCompatibility('11A', '12A')).toBe(0.9);
    expect(computeCamelotCompatibility('12A', '1A')).toBe(0.9);
    expect(computeCamelotCompatibility('1A', '7A')).toBeLessThan(0.5);
  });

  it('trie harmoniquement et score les paires BPM (octave-folding) + Camelot + énergie', () => {
    expect(foldedBpmDiffRatio(114, 57)).toBe(0);
    const base = { bpm: 114, camelotKey: '8A', energy: 0.58, confidence: 0.9 };
    const greatHalfTime = { bpm: 57, camelotKey: '8A', energy: 0.64, confidence: 0.9 };
    const harshJump = { bpm: 132, camelotKey: '3B', energy: 0.15, confidence: 0.9 };

    expect(scorePairCompatibility(base, greatHalfTime)).toBeGreaterThan(0.88);
    expect(scorePairCompatibility(base, harshJump)).toBeLessThan(0.45);

    const tracks = [
      { id: 'far', bpm: 128, camelotKey: '7B' },
      { id: 't1', bpm: 113, camelotKey: '11A' },
      { id: 't2', bpm: 114, camelotKey: '12A' },
      { id: 't3', bpm: 119, camelotKey: '12A' },
    ];
    expect(sortTracksHarmonically(tracks, (t) => t).map((t) => t.id)).toEqual([
      't1',
      't2',
      't3',
      'far',
    ]);

    const setlist = [
      { id: 'clash', bpm: 132, camelotKey: '3B', energy: 0.2 },
      { id: 'anchor', bpm: 114, camelotKey: '8A', energy: 0.58 },
      { id: 'match', bpm: 57, camelotKey: '9A', energy: 0.64 },
      { id: 'bridge', bpm: 120, camelotKey: '9A', energy: 0.68 },
    ];
    const anchored = sortTracksHarmonically(setlist, (t) => t, { anchorIndex: 1 });
    expect(anchored[0]?.id).toBe('anchor');
    expect(anchored[1]?.id).toBe('match');
    expect(computeSmartOrderAverageScore(anchored, (t) => t)).toBeGreaterThan(
      computeSmartOrderAverageScore(setlist, (t) => t)
    );
  });

  it('produit un crossfade égal-puissance de secours de 4 s sans pitch warping', () => {
    const plan = buildFallbackCrossfadePlan({
      fromDeck: 'A',
      toDeck: 'B',
      fromDurationSec: 180,
      fromAnalysis: makeAnalysis(114, 150, 176),
      toAnalysis: makeAnalysis(126, 140, 178),
    });
    expect(plan.strategy).toBe('crossfade');
    expect(plan.durationSec).toBe(4);
    expect(plan.targetPlaybackRate).toBe(1);
    expect(plan.triggerAtSec).toBeGreaterThanOrEqual(140);
    expect(plan.entrySec).toBe(8);
    expect(computeEchoDelaySec(120, 0.5)).toBeCloseTo(0.25, 3);

    const start = computeEqualPowerCrossfade(0);
    const mid = computeEqualPowerCrossfade(0.5);
    const end = computeEqualPowerCrossfade(1);
    expect(start).toEqual({ outGain: 1, inGain: 0 });
    expect(mid.outGain ** 2 + mid.inGain ** 2).toBeCloseTo(1, 3);
    expect(end).toEqual({ outGain: 0, inGain: 1 });
  });
});
