import { describe, expect, it } from 'vitest';
import {
  buildTransitionPlan,
  chooseAutonomousStrategy,
  computeBeatAlignedEntrySec,
  computeEchoDelaySec,
  computeHarmonicCompatibility,
  computeOctaveFoldedMatch,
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
  dropSec = 24,
  confidence = 0.92
): TrackAnalysis {
  return {
    analysisVersion: 3,
    bpm,
    confidence,
    firstBeatSec,
    barSec: Number(((60 / bpm) * 4).toFixed(3)),
    camelotKey,
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      mixInSec,
      dropSec,
      mixOutSec: 160,
      outroEndSec: 210,
    },
    waveformPeaks: new Array<number>(64).fill(0.5),
    lowPeaks: new Array<number>(64).fill(0.45),
    highPeaks: new Array<number>(64).fill(0.4),
  };
}

describe('autoMixBot Club Blend 16/8 & Drop Alignment', () => {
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

  it('applique octave-folding (half-time / double-time) sur les BPM', () => {
    const exactHalf = computeOctaveFoldedMatch(226, 113);
    expect(exactHalf.ratio).toBe(1);
    expect(exactHalf.diffRatio).toBe(0);
    expect(exactHalf.octaveScale).toBe(0.5);

    const afroHalf = computeOctaveFoldedMatch(156, 80);
    expect(afroHalf.ratio).toBeCloseTo(0.975, 3);
    expect(afroHalf.octaveScale).toBe(0.5);

    const rentToCelebrate = computeOctaveFoldedMatch(119, 127);
    expect(rentToCelebrate.ratio).toBeCloseTo(119 / 127, 3);
    expect(rentToCelebrate.diffRatio).toBeLessThan(0.085);
    expect(rentToCelebrate.octaveScale).toBe(1);
  });

  it('choisit club_blend_16 avec montée sur le drop, club_blend_8 sinon, et echo_cut si écart > 8.5%', () => {
    // Comme Rent Is Due (119 BPM, 6A) -> This Is How We Celebrate (127 BPM, 11A, drop à 32s = ~17 bars)
    const a119 = makeAnalysis(119, 0, '6A', 4, 16);
    const b127WithDrop = makeAnalysis(127, 0, '11A', 8, 32);
    const blend16 = chooseAutonomousStrategy(a119, b127WithDrop, 200);
    expect(blend16.strategy).toBe('club_blend_16');
    expect(blend16.bars).toBe(16);

    // Sans longue montée avant drop -> club_blend_8
    const b118Immediate = makeAnalysis(118, 0, '5B', 4, 8);
    const blend8 = chooseAutonomousStrategy(a119, b118Immediate, 200);
    expect(blend8.strategy).toBe('club_blend_8');
    expect(blend8.bars).toBe(8);

    // Écart de tempo > 8.5% -> echo_cut
    const b136TooFar = makeAnalysis(136, 0, '6A', 4, 32);
    const echo = chooseAutonomousStrategy(a119, b136TooFar, 200);
    expect(echo.strategy).toBe('echo_cut');
    expect(echo.bars).toBe(2);

    // Confiance rythmique faible -> echo_cut
    const lowConf = makeAnalysis(119, 0, '6A', 4, 32, 0.22);
    const fallbackEcho = chooseAutonomousStrategy(a119, lowConf, 200);
    expect(fallbackEcho.strategy).toBe('echo_cut');
    expect(fallbackEcho.bars).toBe(2);
  });

  it('aligne l entrée de Deck B exactement (bars/2) mesures avant son Drop pour taper à 50%', () => {
    const fromA = makeAnalysis(120, 0, '2A', 4, 16);
    // Drop à 32s = 16 mesures à 120 BPM (barSec = 2s) -> pour 16 bars, entrée à 32 - 8*2 = 16s
    const toB = makeAnalysis(120, 0, '7A', 8, 32);
    const entry16 = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      strategy: 'club_blend_16',
      transitionBars: 16,
    });
    expect(entry16).toBeCloseTo(16.25, 2);

    const cutEntry = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      strategy: 'echo_cut',
      transitionBars: 2,
    });
    expect(cutEntry).toBe(0);
  });

  it('corrige la dérive de phase des kicks via PLL y compris en demi-temps (156 <-> 80 BPM)', () => {
    const fromA = makeAnalysis(120, 0, '8A');
    const toB = makeAnalysis(120, 0, '8A');

    expect(computePhaseLockRate(1, 10.002, 10.0, fromA, toB)).toBe(1);
    const faster = computePhaseLockRate(1, 10.2, 10.1, fromA, toB);
    expect(faster).toBeGreaterThan(1);
    expect(faster).toBeLessThanOrEqual(1.05);

    // Demi-temps : 156 BPM * 0.5 = 78 BPM (beatSec = 60/78 = 0.7692s), comparé à 80 BPM (beatSec = 0.75s)
    const from156 = makeAnalysis(156, 0, '8A');
    const to80 = makeAnalysis(80, 0, '8A');
    const lockedHalf = computePhaseLockRate(0.975, 0.7692, 0.65, from156, to80);
    expect(lockedHalf).toBeGreaterThan(0.975);
    expect(lockedHalf).toBeLessThanOrEqual(1.05);
  });

  it('borne le ratio de beatmatch à ±8.5% et garantit la fin avant outroEndSec', () => {
    expect(computeTargetPlaybackRate(120, 120, true, 0.085)).toBe(1);
    expect(computeTargetPlaybackRate(226, 113, true, 0.085)).toBe(1);
    expect(computeTargetPlaybackRate(119, 127, true, 0.085)).toBeCloseTo(119 / 127, 3);
    expect(computeEchoDelaySec(120, 0.5)).toBe(0.25);

    const fromA = makeAnalysis(119, 0.1, '6A', 4, 16);
    const toB = makeAnalysis(127, 0.2, '11A', 8, 32);
    const lateCueAnalysis: TrackAnalysis = {
      ...fromA,
      cues: {
        ...fromA.cues,
        mixOutSec: 205,
        outroEndSec: 210,
      },
    };
    const plan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: defaultConfig,
      fromDurationSec: 215,
      fromAnalysis: lateCueAnalysis,
      toAnalysis: toB,
    });
    expect(plan.strategy).toBe('club_blend_16');
    expect(plan.triggerAtSec + plan.durationSec).toBeLessThanOrEqual(
      lateCueAnalysis.cues.outroEndSec
    );
  });

  it('exécute les courbes Club Blend (Bass-Kill 260 Hz, Swap vertical à 50%, Mashup Ride à 65%, sortie 90%)', () => {
    const buildUp = computeTransitionCurves(0.25, 'club_blend_16');
    expect(buildUp.outGain).toBe(1);
    expect(buildUp.outBassCutHz).toBe(20);
    expect(buildUp.inBassCutHz).toBe(260);
    expect(buildUp.inVocalMidDb).toBe(-4);

    const midSwap = computeTransitionCurves(0.5, 'club_blend_16');
    expect(midSwap.outBassCutHz).toBeCloseTo(150, 0);
    expect(midSwap.inBassCutHz).toBeCloseTo(140, 0);

    const mashupRide = computeTransitionCurves(0.65, 'club_blend_16');
    expect(mashupRide.outGain).toBeGreaterThan(0.85);
    expect(mashupRide.outBassCutHz).toBe(280);
    expect(mashupRide.inGain).toBe(1);
    expect(mashupRide.inBassCutHz).toBe(20);
    expect(mashupRide.outEchoSend).toBe(0);

    const softExit = computeTransitionCurves(0.9, 'club_blend_16');
    expect(softExit.outGain).toBeLessThan(0.5);
    expect(softExit.outBassCutHz).toBeGreaterThan(450);
    expect(softExit.outEchoSend).toBe(0.22);

    const echoSweep = computeTransitionCurves(0.45, 'echo_cut');
    expect(echoSweep.inGain).toBe(0);
    expect(echoSweep.outEchoSend).toBeGreaterThan(0.6);

    const echoDone = computeTransitionCurves(0.75, 'echo_cut');
    expect(echoDone.outGain).toBe(0);
    expect(echoDone.outEchoSend).toBe(0);
    expect(echoDone.inGain).toBe(1);
  });
});
