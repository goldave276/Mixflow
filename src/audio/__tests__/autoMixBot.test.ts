import { describe, expect, it } from 'vitest';
import {
  buildTransitionPlan,
  computeBeatAlignedEntrySec,
  computeEchoDelaySec,
  computeTargetPlaybackRate,
  computeTransitionCurves,
} from '../autoMixBot';
import type { AutoMixConfig, TrackAnalysis } from '../../types/music';

function makeAnalysis(
  bpm: number,
  firstBeatSec: number,
  dropEntrySec = 16
): TrackAnalysis {
  return {
    bpm,
    confidence: 0.92,
    firstBeatSec,
    barSec: Number(((60 / bpm) * 4).toFixed(3)),
    cues: {
      introStartSec: 0,
      dropEntrySec,
      mixOutSec: 120,
      outroEndSec: 150,
    },
    waveformPeaks: new Array<number>(64).fill(0.5),
  };
}

describe('autoMixBot DSP Pro', () => {
  const defaultConfig: AutoMixConfig = {
    enabled: true,
    style: 'cultur_loop',
    transitionDurationSec: 10,
    beatmatchEnabled: true,
    beatPhaseSync: true,
    beatLoopEnabled: true,
    maxTempoShiftRatio: 0.08,
    skipDeadIntro: true,
    cutBeforeOutro: true,
  };

  it('borne le ratio de beatmatch à ±maxTempoShiftRatio', () => {
    expect(computeTargetPlaybackRate(120, 120, true, 0.08)).toBe(1);
    expect(computeTargetPlaybackRate(124, 120, true, 0.08)).toBeCloseTo(1.0333, 3);
    expect(computeTargetPlaybackRate(160, 100, true, 0.08)).toBe(1.08);
    expect(computeTargetPlaybackRate(80, 140, true, 0.08)).toBe(0.92);
    expect(computeTargetPlaybackRate(124, 120, false, 0.08)).toBe(1);
  });

  it('calcule un délai Echo-Out synchronisé au BPM', () => {
    expect(computeEchoDelaySec(120, 0.5)).toBe(0.25);
    expect(computeEchoDelaySec(100, 0.5)).toBe(0.3);
    expect(computeEchoDelaySec(120, 0.75)).toBe(0.375);
    expect(computeEchoDelaySec(undefined, 0.5)).toBe(0.25);
  });

  it('aligne la phase des kicks de Deck B sur celle de Deck A', () => {
    // 120 BPM => beatSec = 0.5s. Deck A à 10.25s => phase = 0.5 du temps.
    const fromA = makeAnalysis(120, 0);
    const toB = makeAnalysis(120, 0, 16);
    const entry = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 180,
      fromAnalysis: fromA,
      toAnalysis: toB,
      skipDeadIntro: true,
      beatPhaseSync: true,
    });
    expect(entry).toBeCloseTo(16.25, 2);

    const noSync = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 180,
      fromAnalysis: fromA,
      toAnalysis: toB,
      skipDeadIntro: false,
      beatPhaseSync: false,
    });
    expect(noSync).toBe(0);
  });

  it('construit un plan respectant cutBeforeOutro et echoDelaySec', () => {
    const fromA = makeAnalysis(125, 0.1);
    const toB = makeAnalysis(122, 0.2);

    const plan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: defaultConfig,
      fromDurationSec: 155,
      fromAnalysis: fromA,
      toAnalysis: toB,
    });

    expect(plan.style).toBe('cultur_loop');
    expect(plan.triggerAtSec).toBeLessThanOrEqual(120);
    expect(plan.echoDelaySec).toBeCloseTo(0.24, 3);
    expect(plan.targetPlaybackRate).toBeCloseTo(125 / 122, 3);
  });

  it('pilote les courbes cultur_loop (Blend -> Echo Wash -> Drop 100%)', () => {
    const blend = computeTransitionCurves(0.4, 'cultur_loop');
    expect(blend.outGain).toBeGreaterThan(0.8);
    expect(blend.inGain).toBeGreaterThan(0.3);
    expect(blend.inLowDb).toBe(-24);
    expect(blend.outEchoSend).toBeGreaterThan(0.2);

    const wash = computeTransitionCurves(0.7, 'cultur_loop');
    expect(wash.outEchoSend).toBeGreaterThan(0.6);
    expect(wash.outGain).toBeLessThan(0.5);

    const drop = computeTransitionCurves(0.85, 'cultur_loop');
    expect(drop.outGain).toBe(0);
    expect(drop.inGain).toBe(1);
    expect(drop.inLowDb).toBe(0);
  });

  it('pilote les courbes echo_drop, club_eq et smooth_fade', () => {
    const echoCut = computeTransitionCurves(0.6, 'echo_drop');
    expect(echoCut.outGain).toBe(0);
    expect(echoCut.outEchoSend).toBe(0.8);

    const echoDrop = computeTransitionCurves(0.8, 'echo_drop');
    expect(echoDrop.inGain).toBe(1);
    expect(echoDrop.inLowDb).toBe(0);
    expect(echoDrop.outEchoSend).toBe(0);

    const eqSwap = computeTransitionCurves(0.5, 'club_eq');
    expect(eqSwap.outLowDb).toBeCloseTo(-11, 1);
    expect(eqSwap.inLowDb).toBeCloseTo(-11, 1);

    const fade = computeTransitionCurves(0.5, 'smooth_fade');
    expect(fade.outEchoSend).toBe(0);
    expect(fade.outGain).toBeCloseTo(Math.SQRT1_2, 3);
  });
});
