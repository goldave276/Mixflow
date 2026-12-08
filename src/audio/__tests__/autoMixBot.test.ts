import { describe, expect, it } from 'vitest';
import {
  buildTransitionPlan,
  computeBeatAlignedEntrySec,
  computeCamelotCompatibility,
  computeEchoDelaySec,
  computeOctaveFoldedMatch,
  computePhaseLockRate,
  computeSmartOrderAverageScore,
  computeTargetPlaybackRate,
  computeTempoBridgeRates,
  computeTransitionCurves,
  getDeferredIncomingStartProgress,
  scorePairCompatibility,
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
    analysisVersion: 4,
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

describe('autoMixBot Facade & ±6% Beatmatch Engine', () => {
  const defaultConfig: AutoMixConfig = {
    enabled: true,
  };

  it('calcule la compatibilité harmonique sur la roue Camelot (avec wrap 12 <-> 1)', () => {
    expect(computeCamelotCompatibility('2A', '2A')).toBe(1);
    expect(computeCamelotCompatibility('4B', '4A')).toBe(0.9);
    expect(computeCamelotCompatibility('11A', '12A')).toBe(0.9);
    expect(computeCamelotCompatibility('12A', '1A')).toBe(0.9);
    expect(computeCamelotCompatibility('1A', '7A')).toBeLessThan(0.5);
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

  it('score les paires BPM (avec octave-folding) + Camelot + énergie et préserve la piste ancrée', () => {
    const base = { bpm: 114, camelotKey: '8A', energy: 0.58, confidence: 0.9 };
    const greatHalfTime = { bpm: 57, camelotKey: '8A', energy: 0.64, confidence: 0.9 };
    const harshJump = { bpm: 132, camelotKey: '3B', energy: 0.15, confidence: 0.9 };

    expect(scorePairCompatibility(base, greatHalfTime)).toBeGreaterThan(0.88);
    expect(scorePairCompatibility(base, harshJump)).toBeLessThan(0.45);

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

  it('applique octave-folding (half-time / double-time) sur les BPM', () => {
    const exactHalf = computeOctaveFoldedMatch(226, 113);
    expect(exactHalf.ratio).toBe(1);
    expect(exactHalf.diffRatio).toBe(0);
    expect(exactHalf.octaveScale).toBe(0.5);

    const afroHalf = computeOctaveFoldedMatch(156, 80);
    expect(afroHalf.ratio).toBeCloseTo(0.975, 3);
    expect(afroHalf.octaveScale).toBe(0.5);
  });

  it('borne strictement le ratio de beatmatch à ±6% et finit avant outroEndSec', () => {
    expect(computeTargetPlaybackRate(120, 120, true)).toBe(1);
    expect(computeTargetPlaybackRate(226, 113, true)).toBe(1);
    expect(computeTargetPlaybackRate(119, 125, true)).toBeCloseTo(119 / 125, 3);
    expect(computeTargetPlaybackRate(135, 118, true)).toBe(1.06);
    expect(computeTargetPlaybackRate(160, 100, true)).toBe(0.94);
    expect(computeEchoDelaySec(120, 0.5)).toBe(0.25);

    const fromA = makeAnalysis(119, 0.1, '6A', 4, 16);
    const toB = makeAnalysis(124, 0.2, '7A', 8, 32);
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
      toDurationSec: 210,
      fromAnalysis: lateCueAnalysis,
      toAnalysis: toB,
    });
    expect(plan.score?.totalScore).toBeGreaterThan(0);
    expect(plan.explanation?.length).toBeGreaterThanOrEqual(3);
    expect(plan.triggerAtSec + plan.durationSec).toBeLessThanOrEqual(
      lateCueAnalysis.cues.outroEndSec
    );
  });

  it('conserve une chorégraphie de mix avec analyse fallback, sans inventer de pitch', () => {
    const fallbackA: TrackAnalysis = {
      ...makeAnalysis(120, 0),
      analysisKind: 'fallback',
    };
    const fallbackB: TrackAnalysis = {
      ...makeAnalysis(120, 0),
      analysisKind: 'fallback',
    };

    const plan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: defaultConfig,
      fromDurationSec: 180,
      toDurationSec: 180,
      fromAnalysis: fallbackA,
      toAnalysis: fallbackB,
    });

    expect(plan.strategy).toBe('beatmatch_blend');
    expect(plan.targetPlaybackRate).toBe(1);
    expect(plan.reason).toContain('Analyse audio partielle');
    expect(plan.choreography).toBeDefined();
  });

  it('aligne l entrée de Deck B exactement (bars/2) mesures avant son Drop', () => {
    const fromA = makeAnalysis(120, 0, '2A', 4, 16);
    const toB = makeAnalysis(120, 0, '7A', 8, 32);
    const entry16 = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      strategy: 'beatmatch_blend',
      transitionBars: 16,
    });
    expect(entry16).toBeCloseTo(16.25, 2);

    const cutEntry = computeBeatAlignedEntrySec({
      deckACurrentTime: 10.25,
      toDurationSec: 210,
      fromAnalysis: fromA,
      toAnalysis: toB,
      strategy: 'echo_out',
      transitionBars: 2,
    });
    expect(cutEntry).toBe(8);
  });

  it('corrige la dérive de phase des kicks via PLL y compris en demi-temps', () => {
    const fromA = makeAnalysis(120, 0, '8A');
    const toB = makeAnalysis(120, 0, '8A');

    expect(computePhaseLockRate(1, 10.002, 10.0, fromA, toB)).toBe(1);
    const faster = computePhaseLockRate(1, 10.2, 10.1, fromA, toB);
    expect(faster).toBeGreaterThan(1);
    expect(faster).toBeLessThanOrEqual(1.04);

    const from156 = makeAnalysis(156, 0, '8A');
    const to80 = makeAnalysis(80, 0, '8A');
    const lockedHalf = computePhaseLockRate(0.975, 0.7692, 0.65, from156, to80);
    expect(lockedHalf).toBeGreaterThan(0.975);
  });

  it('génère les courbes DSP anti-superposition beatmatch_blend, reverb_tail et echo_out', () => {
    const buildUp = computeTransitionCurves(0.25, 'beatmatch_blend');
    expect(buildUp.inHpfHz).toBe(320);
    expect(buildUp.inGain).toBeLessThanOrEqual(0.72);
    expect(buildUp.inMidDb).toBe(-8);
    expect(buildUp.outHpfHz).toBe(20);

    const postSwap = computeTransitionCurves(0.75, 'beatmatch_blend');
    expect(postSwap.outGain).toBeLessThanOrEqual(0.62);
    expect(postSwap.outHpfHz).toBeGreaterThanOrEqual(340);
    expect(postSwap.outMidDb).toBeLessThanOrEqual(-9);
    expect(postSwap.inGain).toBe(1);
    expect(postSwap.inHpfHz).toBe(20);
    expect(postSwap.outEchoSend).toBe(0.25);

    const rev = computeTransitionCurves(0.5, 'reverb_tail');
    expect(rev.outReverbSend).toBeGreaterThan(0.5);

    const echoBuild = computeTransitionCurves(0.32, 'echo_out');
    expect(echoBuild.inGain).toBe(0);
    expect(echoBuild.outEchoSend).toBeGreaterThan(0.45);
    const echoMid = computeTransitionCurves(0.5, 'echo_out');
    expect(echoMid.outGain).toBeGreaterThan(0.5);
    expect(echoMid.inGain).toBeGreaterThan(0.5);

    // Démarrage différé sur stratégies d'impact (aligné exactement sur l'ouverture d'inGain dans transitionCurves.ts)
    expect(getDeferredIncomingStartProgress('echo_out')).toBe(0.38);
    expect(getDeferredIncomingStartProgress('wash_out')).toBe(0.48);
    expect(getDeferredIncomingStartProgress('echo_freeze_throw')).toBe(0.48);
    expect(getDeferredIncomingStartProgress('instant_cut')).toBe(0.5);
    expect(getDeferredIncomingStartProgress('vinyl_brake')).toBe(0.52);
    expect(getDeferredIncomingStartProgress('riser_drop')).toBe(0.54);
    expect(getDeferredIncomingStartProgress('rhythmic_gate')).toBe(0.54);
    expect(getDeferredIncomingStartProgress('backspin_cut')).toBe(0.56);
    expect(getDeferredIncomingStartProgress('half_time_drop')).toBe(0.58);
    expect(getDeferredIncomingStartProgress('stutter_drop')).toBe(0.66);
    expect(getDeferredIncomingStartProgress('sub_swap_sculpt')).toBe(0);
    expect(getDeferredIncomingStartProgress('beatmatch_blend')).toBe(0);
    expect(getDeferredIncomingStartProgress('filter_sweep')).toBe(0);

    // Courbes créatives v8/v9 : Q résonant, vinyl_brake, backspin_cut, half_time_drop, riser_drop, sub_swap_sculpt
    const washPeak = computeTransitionCurves(0.45, 'wash_out');
    expect(washPeak.outFilterQ).toBeGreaterThan(2.5);
    expect(washPeak.outEchoSend).toBeGreaterThan(0.5);
    expect(washPeak.inGain).toBe(0);

    const brakeMid = computeTransitionCurves(0.52, 'vinyl_brake');
    expect(brakeMid.outPreservesPitch).toBe(false);
    expect(brakeMid.outRateMultiplier).toBeLessThan(0.75);

    const backspinPeak = computeTransitionCurves(0.48, 'backspin_cut');
    expect(backspinPeak.outPreservesPitch).toBe(false);
    expect(backspinPeak.outRateMultiplier).toBeGreaterThan(1.3);

    const halfTimeSlow = computeTransitionCurves(0.45, 'half_time_drop');
    expect(halfTimeSlow.outPreservesPitch).toBe(true);
    expect(halfTimeSlow.outRateMultiplier).toBeLessThan(0.85);

    const riserBuild = computeTransitionCurves(0.4, 'riser_drop');
    const riserSlam = computeTransitionCurves(0.56, 'riser_drop');
    expect(riserBuild.riserGain).toBeGreaterThan(0.05);
    expect(riserSlam.subImpactTrigger).toBe(true);

    const radioTease = computeTransitionCurves(0.3, 'sub_swap_sculpt');
    expect(radioTease.inHpfHz).toBeGreaterThan(700);
    expect(radioTease.inLpfHz).toBeLessThan(6000);

    expect(computeTransitionCurves(0.15, 'stutter_drop').stutterDivision).toBe(1);
    expect(computeTransitionCurves(0.38, 'stutter_drop').stutterDivision).toBe(2);
    expect(computeTransitionCurves(0.58, 'stutter_drop').stutterDivision).toBe(4);
    expect(computeTransitionCurves(0.75, 'stutter_drop').stutterDivision).toBe(0);

    const fsRes = computeTransitionCurves(0.5, 'filter_sweep');
    expect(fsRes.outFilterQ).toBeGreaterThan(2.5);

    // Pont de tempo dual-deck : A glisse vers le médian, B démarre au médian puis revient à 1.0
    const bridgeStart = computeTempoBridgeRates(0, 1.052);
    const bridgeMid = computeTempoBridgeRates(0.48, 1.052);
    const bridgeEnd = computeTempoBridgeRates(1, 1.052);
    expect(bridgeStart.fromRate).toBe(1);
    expect(bridgeStart.toRate).toBeCloseTo(1.052, 3);
    expect(bridgeMid.fromRate).toBeCloseTo(1 / 1.052, 3);
    expect(bridgeMid.toRate).toBeCloseTo(1.052, 3);
    expect(bridgeEnd.toRate).toBe(1);

    // Séparation basses sur filter_sweep
    const fsBefore = computeTransitionCurves(0.25, 'filter_sweep');
    const fsAfter = computeTransitionCurves(0.75, 'filter_sweep');
    expect(fsBefore.inLowDb).toBe(-10);
    expect(fsBefore.outLowDb).toBe(0);
    expect(fsAfter.outLowDb).toBe(-10);
    expect(fsAfter.inLowDb).toBe(0);

    // Bascule lissée et équilibrée sur energy_lift
    const liftBuild = computeTransitionCurves(0.5, 'energy_lift');
    const liftDrop = computeTransitionCurves(0.7, 'energy_lift');
    expect(liftBuild.inGain).toBeLessThanOrEqual(0.72);
    expect(liftBuild.inHpfHz).toBe(260);
    expect(liftDrop.inGain).toBe(1);
    expect(liftDrop.inHpfHz).toBe(20);

    // Voice Ducking EQ dynamique : creuse la bande vocale du morceau en second plan si risque vocal > 25 %
    const cfClean = computeTransitionCurves(0.25, 'crossfade', 0.1);
    const cfVocal = computeTransitionCurves(0.25, 'crossfade', 0.75);
    expect(cfVocal.inMidDb).toBeLessThan(cfClean.inMidDb - 3);
    expect(cfVocal.outMidDb).toBeCloseTo(cfClean.outMidDb, 1);
    const cfVocalAfter = computeTransitionCurves(0.75, 'crossfade', 0.75);
    expect(cfVocalAfter.outMidDb).toBeLessThan(cfClean.outMidDb - 3);
  });
});
