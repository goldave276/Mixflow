import { describe, expect, it } from 'vitest';
import {
  buildTransitionPlan,
  chooseAutonomousStrategy,
  computeBeatAlignedEntrySec,
  computeEchoDelaySec,
  computeHarmonicCompatibility,
  computePhaseLockRate,
  computeTargetPlaybackRate,
  computeTransitionCurves,
  sortTracksHarmonically,
} from '../autoMixBot';
import type { AutoMixConfig, TrackAnalysis } from '../../types/music';

function makeAnalysis(
  bpm: number,
  firstBeatSec: number,
  camelotKey = '8A',
  mixInSec = 8,
  confidence = 0.92
): TrackAnalysis {
  return {
    bpm,
    confidence,
    firstBeatSec,
    barSec: Number(((60 / bpm) * 4).toFixed(3)),
    camelotKey,
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      mixInSec,
      mixOutSec: 160,
      outroEndSec: 210,
    },
    waveformPeaks: new Array<number>(64).fill(0.5),
    lowPeaks: new Array<number>(64).fill(0.45),
    highPeaks: new Array<number>(64).fill(0.4),
  };
}

describe('autoMixBot Autonomous DJ Brain & PLL', () => {
  const defaultConfig: AutoMixConfig = {
    enabled: true,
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

  it('choisit automatiquement harmonic_blend, tight_swap ou echo_cut selon le duo de pistes', () => {
    const a112 = makeAnalysis(112, 0, '11A');
    const b115Compat = makeAnalysis(115, 0, '12A');
    const harmonic = chooseAutonomousStrategy(a112, b115Compat, 200);
    expect(harmonic.strategy).toBe('harmonic_blend');
    expect(harmonic.bars).toBe(8);

    const b118Clash = makeAnalysis(118, 0, '5B');
    const tight = chooseAutonomousStrategy(a112, b118Clash, 200);
    expect(tight.strategy).toBe('tight_swap');
    expect(tight.bars).toBe(4);

    const b132Far = makeAnalysis(132, 0, '11A');
    const echo = chooseAutonomousStrategy(a112, b132Far, 200);
    expect(echo.strategy).toBe('echo_cut');
    expect(echo.bars).toBe(2);

    const lowConf = makeAnalysis(114, 0, '11A', 8, 0.25);
    const fallbackEcho = chooseAutonomousStrategy(a112, lowConf, 200);
    expect(fallbackEcho.strategy).toBe('echo_cut');
    expect(fallbackEcho.bars).toBe(2);
  });

  it('corrige la dérive de phase des kicks en temps réel via la boucle PLL', () => {
    const fromA = makeAnalysis(120, 0, '8A');
    const toB = makeAnalysis(120, 0, '8A');

    // En phase (< 0.018 beat d'écart) : aucune correction
    expect(computePhaseLockRate(1, 10.002, 10.0, fromA, toB)).toBe(1);

    // Deck B en retard de phase (-0.1 beat) -> légère accélération (> 1)
    const faster = computePhaseLockRate(1, 10.2, 10.1, fromA, toB);
    expect(faster).toBeGreaterThan(1);
    expect(faster).toBeLessThanOrEqual(1.05);

    // Deck B en avance de phase (+0.1 beat) -> léger ralentissement (< 1)
    const slower = computePhaseLockRate(1, 10.1, 10.2, fromA, toB);
    expect(slower).toBeLessThan(1);
    expect(slower).toBeGreaterThanOrEqual(0.95);
  });

  it('borne le ratio de beatmatch à ±7.5%', () => {
    expect(computeTargetPlaybackRate(120, 120, true, 0.075)).toBe(1);
    expect(computeTargetPlaybackRate(113, 119, true, 0.075)).toBeCloseTo(0.9496, 3);
    expect(computeTargetPlaybackRate(160, 100, true, 0.075)).toBe(1.075);
  });

  it('calcule un délai Echo-Out synchronisé au BPM et aligne le point mixInSec sur le beat', () => {
    expect(computeEchoDelaySec(120, 0.5)).toBe(0.25);

    const fromA = makeAnalysis(120, 0, '2A');
    const toB = makeAnalysis(120, 0, '2A', 8);
    const blendEntry = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      strategy: 'harmonic_blend',
    });
    expect(blendEntry).toBeCloseTo(8.25, 2);

    const cutEntry = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      strategy: 'echo_cut',
    });
    expect(cutEntry).toBe(0);
  });

  it('construit un plan autonome et garantit la fin de transition avant la fin du morceau', () => {
    const fromA = makeAnalysis(113, 0.1, '11A');
    const toB = makeAnalysis(118, 0.2, '12A');

    const normalPlan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: defaultConfig,
      fromDurationSec: 220,
      fromAnalysis: fromA,
      toAnalysis: toB,
    });

    expect(normalPlan.strategy).toBe('harmonic_blend');
    expect(normalPlan.bars).toBe(8);
    expect(normalPlan.targetPlaybackRate).toBeCloseTo(113 / 118, 3);
    expect(normalPlan.triggerAtSec + normalPlan.durationSec).toBeLessThanOrEqual(
      fromA.cues.outroEndSec
    );

    // Même si mixOutSec est très tardif, triggerAtSec recule pour finir avant outroEndSec
    const lateCueAnalysis: TrackAnalysis = {
      ...fromA,
      cues: {
        ...fromA.cues,
        mixOutSec: 205,
        outroEndSec: 210,
      },
    };
    const clampedPlan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: defaultConfig,
      fromDurationSec: 215,
      fromAnalysis: lateCueAnalysis,
      toAnalysis: toB,
    });
    expect(clampedPlan.triggerAtSec + clampedPlan.durationSec).toBeLessThanOrEqual(
      lateCueAnalysis.cues.outroEndSec
    );
  });

  it('génère des courbes avec véritable Bass-Kill HPF 250 Hz, creux vocal -7 dB et Echo-Out propre', () => {
    const preSwap = computeTransitionCurves(0.25, 'harmonic_blend');
    expect(preSwap.outBassCutHz).toBe(20);
    expect(preSwap.inBassCutHz).toBe(250);
    expect(preSwap.inVocalMidDb).toBe(-7);
    expect(preSwap.outVocalMidDb).toBe(0);

    const postSwap = computeTransitionCurves(0.75, 'harmonic_blend');
    expect(postSwap.outBassCutHz).toBeGreaterThan(250);
    expect(postSwap.inBassCutHz).toBe(20);
    expect(postSwap.outVocalMidDb).toBe(-7);
    expect(postSwap.inVocalMidDb).toBe(0);
    expect(postSwap.outEchoSend).toBeGreaterThan(0);

    const tightSwap = computeTransitionCurves(0.45, 'tight_swap');
    expect(tightSwap.outBassCutHz).toBeGreaterThan(20);
    expect(tightSwap.inBassCutHz).toBeLessThan(250);

    const echoCutSweep = computeTransitionCurves(0.45, 'echo_cut');
    expect(echoCutSweep.inGain).toBe(0);
    expect(echoCutSweep.outEchoSend).toBeGreaterThan(0.6);
    expect(echoCutSweep.outBassCutHz).toBeGreaterThan(1000);

    const echoCutHandoff = computeTransitionCurves(0.5, 'echo_cut');
    expect(echoCutHandoff.outGain).toBeLessThan(0.6);
    expect(echoCutHandoff.inGain).toBeGreaterThan(0.4);
    expect(echoCutHandoff.outEchoSend).toBeGreaterThan(0);

    const echoCutTail = computeTransitionCurves(0.75, 'echo_cut');
    expect(echoCutTail.outGain).toBe(0);
    expect(echoCutTail.outEchoSend).toBe(0);
    expect(echoCutTail.inGain).toBe(1);
    expect(echoCutTail.inBassCutHz).toBe(20);
  });
});
