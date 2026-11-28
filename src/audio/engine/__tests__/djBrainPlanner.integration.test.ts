import { describe, expect, it } from 'vitest';
import {
  decideAutoMixTransition,
  selectBestTransitionPlan,
} from '../ai/decisionEngine';
import {
  ALL_REGISTERED_STRATEGIES,
  getStrategySpec,
} from '../ai/strategyRegistry';
import { computeDspAutomation } from '../ai/transitionCurves';
import { DJ_COMMAND_LIMITS } from '../djCommands';
import type {
  FullMirProfile,
  TransitionPlan,
  TransitionType,
  VocalClass,
} from '../types';

function makeScenarioMir(opts: {
  bpm: number;
  durationSec: number;
  camelotKey?: string;
  key?: string;
  vocalClass?: VocalClass;
  vocalMode?: 'instrumental' | 'continuous' | 'rap_outro_intro' | 'balanced';
  introDurationSec?: number;
  outroDurationSec?: number;
  acousticness?: number;
  danceability?: number;
  dynamicRangeDb?: number;
  emotionalEnergy?: number;
  dropSec?: number;
  mixInSec?: number;
  mixOutSec?: number;
}): FullMirProfile {
  const barSec = (60 / opts.bpm) * 4;
  const numBars = Math.max(4, Math.floor(opts.durationSec / barSec));
  const beatGridSec: number[] = [];
  const downbeatsSec: number[] = [];
  const barsSec: number[] = [];
  const phrasesSec: number[] = [];

  for (let b = 0; b < numBars; b++) {
    const t = Number((b * barSec).toFixed(2));
    barsSec.push(t);
    downbeatsSec.push(t);
    if (b % 4 === 0) phrasesSec.push(t);
    for (let k = 0; k < 4; k++) {
      beatGridSec.push(Number((t + k * (barSec / 4)).toFixed(2)));
    }
  }

  const vocalMode = opts.vocalMode ?? 'balanced';
  const vocalClass = opts.vocalClass ?? 'male_vocal';
  const segments = barsSec.map((startSec, barIndex) => {
    const ratio = barIndex / Math.max(1, numBars);
    let prob = 0.45;
    let cls: VocalClass = vocalClass;
    if (vocalMode === 'instrumental') {
      prob = 0.08;
      cls = 'instrumental';
    } else if (vocalMode === 'continuous') {
      prob = 0.88;
      cls = vocalClass;
    } else if (vocalMode === 'rap_outro_intro') {
      prob = ratio < 0.25 || ratio > 0.72 ? 0.9 : 0.35;
      cls = 'rap';
    } else if (ratio < 0.15 || ratio > 0.8) {
      prob = 0.14;
      cls = 'instrumental';
    }
    return {
      barIndex,
      startSec,
      endSec: Number((startSec + barSec).toFixed(2)),
      vocalProb: prob,
      dominantClass: cls,
    };
  });

  const overallVocalRatio =
    segments.reduce((acc, s) => acc + s.vocalProb, 0) / Math.max(1, segments.length);

  const introEnd = Math.min(opts.durationSec * 0.45, opts.introDurationSec ?? 12);
  const outroLen = Math.min(opts.durationSec * 0.3, opts.outroDurationSec ?? 16);
  const outroStart = Math.max(introEnd + 2, opts.durationSec - outroLen);

  const energyCurve = barsSec.map((t) => {
    if (t < introEnd) return 0.38;
    if (opts.dropSec !== undefined && Math.abs(t - opts.dropSec) <= barSec * 2) {
      return 0.95;
    }
    if (t >= outroStart) return 0.42;
    return opts.emotionalEnergy ?? 0.72;
  });

  return {
    bpm: opts.bpm,
    bpmConfidence: 0.9,
    firstBeatSec: 0,
    barSec: Number(barSec.toFixed(3)),
    beatGridSec,
    downbeatsSec,
    barsSec,
    phrasesSec,
    sections: [
      { label: 'intro', startSec: 0, endSec: introEnd, avgEnergy: 0.38, vocalDensity: 0.1 },
      { label: 'chorus', startSec: introEnd, endSec: outroStart, avgEnergy: 0.78, vocalDensity: overallVocalRatio },
      { label: 'outro', startSec: outroStart, endSec: opts.durationSec, avgEnergy: 0.42, vocalDensity: 0.15 },
    ],
    vocals: {
      segments,
      overallVocalRatio,
      dominantVocalClass: vocalMode === 'instrumental' ? 'instrumental' : vocalClass,
    },
    loudness: {
      integratedLufs: -14,
      rmsDb: -15,
      peakDb: -1,
      dynamicRangeDb: opts.dynamicRangeDb ?? 7,
      recommendedTrimGain: 1,
    },
    key: opts.key ?? 'A minor',
    camelotKey: opts.camelotKey ?? '8A',
    keyConfidence: 0.88,
    spectralCentroidHz: 1850,
    mfccMean: new Array<number>(13).fill(0),
    chromaMean: new Array<number>(12).fill(1 / 12),
    onsetsSec: [],
    silenceRegions: [],
    energyCurve,
    emotionalEnergy: opts.emotionalEnergy ?? 0.7,
    danceability: opts.danceability ?? 0.8,
    acousticness: opts.acousticness ?? 0.2,
    endingQuality: opts.outroDurationSec !== undefined && opts.outroDurationSec < 5 ? 0.35 : 0.78,
    beginningQuality: 0.78,
    cues: {
      introStartSec: 0,
      mixInSec: opts.mixInSec ?? 0,
      dropSec: opts.dropSec ?? introEnd,
      mixOutSec: opts.mixOutSec ?? Number(outroStart.toFixed(2)),
      outroEndSec: Math.max(2, opts.durationSec - 0.5),
    },
  };
}

function assertValidPlan(
  plan: TransitionPlan,
  fromDurationSec: number,
  toDurationSec: number
): void {
  expect(Number.isFinite(plan.outgoingStartSec)).toBe(true);
  expect(Number.isFinite(plan.outgoingEndSec)).toBe(true);
  expect(Number.isFinite(plan.incomingStartSec)).toBe(true);
  expect(Number.isFinite(plan.incomingEndSec)).toBe(true);
  expect(Number.isFinite(plan.durationSec)).toBe(true);
  expect(Number.isFinite(plan.targetPlaybackRate)).toBe(true);
  expect(Number.isFinite(plan.score.totalScore)).toBe(true);

  expect(plan.outgoingStartSec).toBeGreaterThanOrEqual(0);
  expect(plan.outgoingEndSec).toBeLessThanOrEqual(fromDurationSec + 0.01);
  expect(plan.incomingStartSec).toBeGreaterThanOrEqual(0);
  expect(plan.incomingEndSec).toBeLessThanOrEqual(toDurationSec + 0.01);
  expect(plan.durationSec).toBeGreaterThan(0);
  expect(plan.targetPlaybackRate).toBeGreaterThanOrEqual(DJ_COMMAND_LIMITS.beatmatchRateMin);
  expect(plan.targetPlaybackRate).toBeLessThanOrEqual(DJ_COMMAND_LIMITS.beatmatchRateMax);

  expect(plan.actions.length).toBeGreaterThanOrEqual(2);
  let prevAt = -1;
  for (const act of plan.actions) {
    expect(Number.isFinite(act.atSec)).toBe(true);
    expect(act.atSec).toBeGreaterThanOrEqual(prevAt);
    prevAt = act.atSec;
    if (act.type === 'set-gain') {
      expect(act.value).toBeGreaterThanOrEqual(DJ_COMMAND_LIMITS.gainMin);
      expect(act.value).toBeLessThanOrEqual(DJ_COMMAND_LIMITS.gainMax);
    }
  }
}

describe('DJ Brain Planner — 10 scénarios & invariants (Étape 10)', () => {
  it('couvre les 10 profils audio obligatoires sans erreur et dans les bornes', () => {
    const scenarios: Array<{
      name: string;
      fromDur: number;
      toDur: number;
      from: FullMirProfile;
      to: FullMirProfile;
    }> = [
      {
        name: '1. Deux instrumentaux compatibles',
        fromDur: 200,
        toDur: 200,
        from: makeScenarioMir({ bpm: 124, durationSec: 200, camelotKey: '8A', vocalMode: 'instrumental' }),
        to: makeScenarioMir({ bpm: 125, durationSec: 200, camelotKey: '9A', vocalMode: 'instrumental' }),
      },
      {
        name: '2. Voix continues sur A et B',
        fromDur: 180,
        toDur: 180,
        from: makeScenarioMir({ bpm: 118, durationSec: 180, vocalMode: 'continuous', vocalClass: 'female_vocal' }),
        to: makeScenarioMir({ bpm: 119, durationSec: 180, vocalMode: 'continuous', vocalClass: 'male_vocal' }),
      },
      {
        name: '3. Fin rap A + début rap B',
        fromDur: 170,
        toDur: 175,
        from: makeScenarioMir({ bpm: 94, durationSec: 170, vocalMode: 'rap_outro_intro' }),
        to: makeScenarioMir({ bpm: 95, durationSec: 175, vocalMode: 'rap_outro_intro' }),
      },
      {
        name: '4. Intro instrumentale longue > 30 s',
        fromDur: 210,
        toDur: 240,
        from: makeScenarioMir({ bpm: 128, durationSec: 210, vocalMode: 'instrumental' }),
        to: makeScenarioMir({
          bpm: 128,
          durationSec: 240,
          vocalMode: 'balanced',
          introDurationSec: 36,
          mixInSec: 8,
          dropSec: 36,
        }),
      },
      {
        name: '5. Outro très courte',
        fromDur: 150,
        toDur: 180,
        from: makeScenarioMir({ bpm: 122, durationSec: 150, outroDurationSec: 3, mixOutSec: 146 }),
        to: makeScenarioMir({ bpm: 122, durationSec: 180, vocalMode: 'balanced' }),
      },
      {
        name: '6. Écart BPM > 6 %',
        fromDur: 190,
        toDur: 190,
        from: makeScenarioMir({ bpm: 100, durationSec: 190 }),
        to: makeScenarioMir({ bpm: 128, durationSec: 190 }),
      },
      {
        name: '7. Tonalités incompatibles',
        fromDur: 185,
        toDur: 185,
        from: makeScenarioMir({ bpm: 124, durationSec: 185, camelotKey: '1A', key: 'G# minor' }),
        to: makeScenarioMir({ bpm: 124, durationSec: 185, camelotKey: '7B', key: 'F major' }),
      },
      {
        name: '8. Pistes acoustiques à forte dynamique',
        fromDur: 210,
        toDur: 210,
        from: makeScenarioMir({
          bpm: 88,
          durationSec: 210,
          acousticness: 0.88,
          danceability: 0.35,
          dynamicRangeDb: 13,
          emotionalEnergy: 0.48,
        }),
        to: makeScenarioMir({
          bpm: 90,
          durationSec: 210,
          acousticness: 0.84,
          danceability: 0.38,
          dynamicRangeDb: 12,
          emotionalEnergy: 0.52,
        }),
      },
      {
        name: '9. Électro avec drop marqué',
        fromDur: 220,
        toDur: 220,
        from: makeScenarioMir({ bpm: 128, durationSec: 220, vocalMode: 'instrumental', danceability: 0.92, emotionalEnergy: 0.85 }),
        to: makeScenarioMir({
          bpm: 128,
          durationSec: 220,
          vocalMode: 'instrumental',
          danceability: 0.94,
          emotionalEnergy: 0.9,
          dropSec: 32,
          mixInSec: 16,
        }),
      },
      {
        name: '10. Fichier court 20 s',
        fromDur: 20,
        toDur: 20,
        from: makeScenarioMir({ bpm: 120, durationSec: 20, introDurationSec: 4, outroDurationSec: 4, mixOutSec: 14 }),
        to: makeScenarioMir({ bpm: 120, durationSec: 20, introDurationSec: 4, outroDurationSec: 4 }),
      },
    ];

    for (const s of scenarios) {
      const plan = selectBestTransitionPlan({
        fromMir: s.from,
        toMir: s.to,
        fromDurationSec: s.fromDur,
        toDurationSec: s.toDur,
        options: { seed: 42, fromTrackId: `${s.name}-A`, toTrackId: `${s.name}-B` },
      });
      assertValidPlan(plan, s.fromDur, s.toDur);

      if (s.name.startsWith('6.')) {
        // Écart > 6 % : le rate de B doit rester borné sans timestretch extrême hors limites
        expect(plan.targetPlaybackRate).toBeGreaterThanOrEqual(DJ_COMMAND_LIMITS.beatmatchRateMin);
        expect(plan.targetPlaybackRate).toBeLessThanOrEqual(DJ_COMMAND_LIMITS.beatmatchRateMax);
      }
      if (s.name.startsWith('10.')) {
        expect(plan.durationSec).toBeLessThanOrEqual(12);
      }
    }
  });

  it('est strictement déterministe à seed égal et supporte la sérialisation JSON', () => {
    const a = makeScenarioMir({ bpm: 124, durationSec: 200, vocalMode: 'balanced' });
    const b = makeScenarioMir({ bpm: 126, durationSec: 210, camelotKey: '9A', vocalMode: 'balanced' });

    const p1 = selectBestTransitionPlan({
      fromMir: a,
      toMir: b,
      fromDurationSec: 200,
      toDurationSec: 210,
      recentStrategies: ['crossfade', 'echo_out'],
      options: { seed: 7, fromTrackId: 'a', toTrackId: 'b' },
    });
    const p2 = selectBestTransitionPlan({
      fromMir: a,
      toMir: b,
      fromDurationSec: 200,
      toDurationSec: 210,
      recentStrategies: ['crossfade', 'echo_out'],
      options: { seed: 7, fromTrackId: 'a', toTrackId: 'b' },
    });

    expect(p1).toEqual(p2);
    expect(JSON.parse(JSON.stringify(p1))).toEqual(p1);
  });

  it('respecte forceSafe et lockedStrategy via decideAutoMixTransition et selectBestTransitionPlan', () => {
    const a = makeScenarioMir({ bpm: 124, durationSec: 190, vocalMode: 'continuous' });
    const b = makeScenarioMir({ bpm: 124, durationSec: 190, vocalMode: 'continuous' });

    const safePlan = selectBestTransitionPlan({
      fromMir: a,
      toMir: b,
      fromDurationSec: 190,
      toDurationSec: 190,
      options: { forceSafe: true },
    });
    const safeSpec = getStrategySpec(safePlan.strategy);
    expect(safeSpec.safetyScore).toBeGreaterThanOrEqual(0.85);
    assertValidPlan(safePlan, 190, 190);

    const lockedType: TransitionType = 'echo_freeze_throw';
    const lockedDecision = decideAutoMixTransition(a, b, 190, 190, [], {
      lockedStrategy: lockedType,
    });
    expect(lockedDecision.transitionType).toBe(lockedType);
    expect(lockedDecision.plan?.strategy).toBe(lockedType);

    const lockedPlan = selectBestTransitionPlan({
      fromMir: a,
      toMir: b,
      fromDurationSec: 190,
      toDurationSec: 190,
      options: { lockedStrategy: 'filter_sweep' },
    });
    expect(lockedPlan.strategy).toBe('filter_sweep');
    assertValidPlan(lockedPlan, 190, 190);
  });

  it('gère un profil MIR dégénéré en repli sûr sans NaN', () => {
    const base = makeScenarioMir({ bpm: 120, durationSec: 120 });
    const degenerate: FullMirProfile = {
      ...base,
      bpm: 0,
      barSec: 0,
      barsSec: [],
      phrasesSec: [],
      beatGridSec: [],
      downbeatsSec: [],
      energyCurve: [],
      vocals: { segments: [], overallVocalRatio: 0, dominantVocalClass: 'instrumental' },
    };
    const plan = selectBestTransitionPlan({
      fromMir: degenerate,
      toMir: base,
      fromDurationSec: 120,
      toDurationSec: 120,
    });
    assertValidPlan(plan, 120, 120);
  });

  it('couvre toutes les 24 stratégies via ALL_REGISTERED_STRATEGIES et computeDspAutomation', () => {
    expect(ALL_REGISTERED_STRATEGIES).toHaveLength(24);
    const samplePs = [0, 0.25, 0.5, 0.75, 1];
    for (const spec of ALL_REGISTERED_STRATEGIES) {
      const actions = spec.buildActions({
        fromDeck: 'A',
        toDeck: 'B',
        startAtSec: 100,
        durationSec: 12,
        targetPlaybackRate: 1.02,
        echoDelaySec: 0.35,
        vocalCollisionProb: 0.2,
        deferredStartProgress: 0,
      });
      expect(actions.length).toBeGreaterThanOrEqual(2);
      for (const p of samplePs) {
        const pt = computeDspAutomation(p, spec.name, 0.2);
        expect(Number.isFinite(pt.outGain)).toBe(true);
        expect(Number.isFinite(pt.inGain)).toBe(true);
        expect(pt.outGain).toBeGreaterThanOrEqual(0);
        expect(pt.outGain).toBeLessThanOrEqual(1);
        expect(pt.inGain).toBeGreaterThanOrEqual(0);
        expect(pt.inGain).toBeLessThanOrEqual(1);
        expect(pt.outHpfHz).toBeGreaterThanOrEqual(20);
        expect(pt.outLpfHz).toBeLessThanOrEqual(20000);
        expect(pt.inHpfHz).toBeGreaterThanOrEqual(20);
        expect(pt.inLpfHz).toBeLessThanOrEqual(20000);
      }
    }
  });
});
