import { describe, expect, it } from 'vitest';
import {
  buildTransitionPlan,
  computeBeatAlignedEntrySec,
  computeEchoDelaySec,
  computeHarmonicCompatibility,
  computeTargetPlaybackRate,
  computeTransitionCurves,
  computeTransitionDurationFromBars,
  sortTracksHarmonically,
} from '../autoMixBot';
import type { AutoMixConfig, TrackAnalysis } from '../../types/music';

function makeAnalysis(
  bpm: number,
  firstBeatSec: number,
  camelotKey = '8A',
  dropEntrySec = 16
): TrackAnalysis {
  return {
    bpm,
    confidence: 0.92,
    firstBeatSec,
    barSec: Number(((60 / bpm) * 4).toFixed(3)),
    camelotKey,
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      dropEntrySec,
      mixOutSec: 160,
      outroEndSec: 210,
    },
    waveformPeaks: new Array<number>(64).fill(0.5),
    lowPeaks: new Array<number>(64).fill(0.45),
    highPeaks: new Array<number>(64).fill(0.4),
  };
}

describe('autoMixBot 16-Bar & Harmonic DJ Engine', () => {
  const defaultConfig: AutoMixConfig = {
    enabled: true,
    style: 'phrase_16',
    transitionBars: 16,
    transitionDurationSec: 32,
    beatmatchEnabled: true,
    beatPhaseSync: true,
    harmonicTempoRamp: true,
    maxTempoShiftRatio: 0.08,
    skipDeadIntro: true,
    cutBeforeOutro: true,
  };

  it('calcule la compatibilité harmonique sur la roue Camelot (avec wrap 12 <-> 1)', () => {
    expect(computeHarmonicCompatibility('2A', '2A')).toBe(1);
    expect(computeHarmonicCompatibility('4B', '4A')).toBe(0.9);
    expect(computeHarmonicCompatibility('11A', '12A')).toBe(0.9);
    expect(computeHarmonicCompatibility('12A', '1A')).toBe(0.9);
    expect(computeHarmonicCompatibility('1A', '7A')).toBeLessThan(0.5);
  });

  it('trie harmoniquement les pistes par BPM et proximité Camelot', () => {
    const tracks = [
      { id: 'far', bpm: 128, camelotKey: '7B' },
      { id: 't1', bpm: 113, camelotKey: '11A' },
      { id: 't2', bpm: 114, camelotKey: '12A' },
      { id: 't3', bpm: 119, camelotKey: '12A' },
    ];
    const sorted = sortTracksHarmonically(tracks, (t) => t);
    expect(sorted.map((t) => t.id)).toEqual(['t1', 't2', 't3', 'far']);
  });

  it('calcule la durée en bars et réduit proprement sur morceaux courts', () => {
    const a120 = makeAnalysis(120, 0);
    // 16 bars à 120 BPM = 32s (autorisé sur morceau de 220s)
    const longTrack = computeTransitionDurationFromBars(16, 220, a120);
    expect(longTrack.effectiveBars).toBe(16);
    expect(longTrack.durationSec).toBe(32);

    // Sur une piste démo de 32s (max 45% = 14.4s), 16 bars est réduit à 4 bars (8s)
    const shortTrack = computeTransitionDurationFromBars(16, 32, a120);
    expect(shortTrack.effectiveBars).toBe(4);
    expect(shortTrack.durationSec).toBe(8);
  });

  it('borne le ratio de beatmatch à ±maxTempoShiftRatio', () => {
    expect(computeTargetPlaybackRate(120, 120, true, 0.08)).toBe(1);
    expect(computeTargetPlaybackRate(113, 119, true, 0.08)).toBeCloseTo(0.9496, 3);
    expect(computeTargetPlaybackRate(160, 100, true, 0.08)).toBe(1.08);
    expect(computeTargetPlaybackRate(124, 120, false, 0.08)).toBe(1);
  });

  it('calcule un délai Echo-Out synchronisé au BPM et aligne la phase des kicks', () => {
    expect(computeEchoDelaySec(120, 0.5)).toBe(0.25);

    const fromA = makeAnalysis(120, 0, '2A');
    const toB = makeAnalysis(120, 0, '2A', 16);
    const entry = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      skipDeadIntro: true,
      beatPhaseSync: true,
    });
    expect(entry).toBeCloseTo(16.25, 2);
  });

  it('construit un plan de transition respectant la fenêtre en bars', () => {
    const fromA = makeAnalysis(113, 0.1, '11A');
    const toB = makeAnalysis(119, 0.2, '12A');

    const plan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: defaultConfig,
      fromDurationSec: 220,
      fromAnalysis: fromA,
      toAnalysis: toB,
    });

    expect(plan.style).toBe('phrase_16');
    expect(plan.transitionBars).toBe(16);
    expect(plan.durationSec).toBeCloseTo(33.98, 1);
    expect(plan.targetPlaybackRate).toBeCloseTo(113 / 119, 3);
  });

  it('exécute les 3 courbes phrase_16 avec Bass-Swap vertical à la barre 8', () => {
    const beforeSwap = computeTransitionCurves(0.4, 'phrase_16');
    expect(beforeSwap.outGain).toBe(1);
    expect(beforeSwap.inGain).toBeGreaterThan(0.8);
    expect(beforeSwap.outLowDb).toBe(0);
    expect(beforeSwap.inLowDb).toBe(-26);

    const afterSwap = computeTransitionCurves(0.55, 'phrase_16');
    expect(afterSwap.outGain).toBe(1);
    expect(afterSwap.inGain).toBe(1);
    expect(afterSwap.outLowDb).toBe(-26);
    expect(afterSwap.inLowDb).toBe(0);

    const exitTail = computeTransitionCurves(0.9, 'phrase_16');
    expect(exitTail.outGain).toBeLessThan(0.4);
    expect(exitTail.inGain).toBe(1);
    expect(exitTail.outEchoSend).toBeGreaterThan(0);
  });

  it('pilote les courbes bass_swap, echo_drop et smooth_fade', () => {
    const eqSwap = computeTransitionCurves(0.5, 'bass_swap');
    expect(eqSwap.outLowDb).toBeCloseTo(-12, 1);
    expect(eqSwap.inLowDb).toBeCloseTo(-12, 1);

    const echoCut = computeTransitionCurves(0.6, 'echo_drop');
    expect(echoCut.outGain).toBe(0);
    expect(echoCut.outEchoSend).toBe(0.8);

    const fade = computeTransitionCurves(0.5, 'smooth_fade');
    expect(fade.outEchoSend).toBe(0);
    expect(fade.outGain).toBeCloseTo(Math.SQRT1_2, 3);
  });
});
