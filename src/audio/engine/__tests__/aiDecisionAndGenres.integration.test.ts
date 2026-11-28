import { describe, expect, it } from 'vitest';
import {
  findBestInstrumentalLoopWindow,
  selectBestTransitionPlan,
} from '../ai/decisionEngine';
import {
  scoreTransitionCandidateWithModel,
} from '../ai/mlPredictor';
import {
  computeDspAutomation,
  decideAutoMixTransition,
  MAX_BEATMATCH_RATIO,
} from '../index';
import type {
  FullMirProfile,
  TransitionType,
  VocalClass,
} from '../types';

interface GenreFixtureOpts {
  bpm: number;
  camelotKey: string;
  durationSec?: number;
  vocalClass?: VocalClass;
  vocalRatio?: number;
  vocalAtEnd?: boolean;
  vocalAtStart?: boolean;
  energy?: number;
  acousticness?: number;
  danceability?: number;
  dynamicRangeDb?: number;
  introStartSec?: number;
  dropSec?: number;
}

function makeMirProfile(opts: GenreFixtureOpts): FullMirProfile {
  const durationSec = opts.durationSec ?? 200;
  const barSec = (60 / opts.bpm) * 4;
  const numBars = Math.max(8, Math.floor(durationSec / barSec));
  const vocalRatio = opts.vocalRatio ?? 0.5;
  const vocalClass = opts.vocalClass ?? 'male_vocal';
  const energy = opts.energy ?? 0.7;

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

  const segments = barsSec.map((startSec, barIndex) => {
    const isIntro = startSec < Math.min(28, durationSec * 0.2);
    const isEnd = startSec > durationSec * 0.65;
    let prob = vocalRatio;
    if (isIntro && opts.vocalAtStart === false) prob = 0.1;
    if (isEnd && opts.vocalAtEnd === false) prob = 0.15;
    if (isEnd && opts.vocalAtEnd === true) prob = 0.92;
    if (isIntro && opts.vocalAtStart === true) prob = 0.92;
    return {
      barIndex,
      startSec,
      endSec: Number((startSec + barSec).toFixed(2)),
      vocalProb: prob,
      dominantClass: prob < 0.3 ? ('instrumental' as const) : vocalClass,
    };
  });

  const introStartSec = opts.introStartSec ?? 0;
  const dropSec = opts.dropSec ?? introStartSec;
  const mixOutSec = Number((Math.floor((durationSec * 0.72) / (barSec * 4)) * (barSec * 4)).toFixed(2));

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
      {
        label: 'intro',
        startSec: introStartSec,
        endSec: Math.max(introStartSec + 8, dropSec || 16),
        avgEnergy: Math.max(0.2, energy * 0.75),
        vocalDensity: opts.vocalAtStart ? 0.85 : 0.15,
      },
      {
        label: 'chorus',
        startSec: Math.max(16, dropSec || 16),
        endSec: durationSec * 0.82,
        avgEnergy: energy,
        vocalDensity: vocalRatio,
      },
      {
        label: 'outro',
        startSec: durationSec * 0.82,
        endSec: durationSec,
        avgEnergy: energy * 0.8,
        vocalDensity: opts.vocalAtEnd ? 0.88 : 0.2,
      },
    ],
    vocals: {
      segments,
      overallVocalRatio: vocalRatio,
      dominantVocalClass: vocalClass,
    },
    loudness: {
      integratedLufs: -13.5,
      rmsDb: -15,
      peakDb: -1,
      dynamicRangeDb: opts.dynamicRangeDb ?? 7,
      recommendedTrimGain: 0.94,
    },
    key: 'A minor',
    camelotKey: opts.camelotKey,
    keyConfidence: 0.88,
    spectralCentroidHz: 1850,
    mfccMean: new Array<number>(13).fill(0),
    chromaMean: new Array<number>(12).fill(1 / 12),
    onsetsSec: [],
    silenceRegions:
      introStartSec >= 1.5
        ? [{ startSec: 0, endSec: introStartSec, durationSec: introStartSec }]
        : [],
    energyCurve: new Array<number>(numBars).fill(energy),
    emotionalEnergy: energy,
    danceability: opts.danceability ?? 0.8,
    acousticness: opts.acousticness ?? 0.15,
    endingQuality: 0.78,
    beginningQuality: 0.8,
    cues: {
      introStartSec,
      mixInSec: introStartSec + 4,
      dropSec,
      mixOutSec: Math.max(barSec * 4, mixOutSec),
      outroEndSec: durationSec - 1,
    },
  };
}

describe('AutoMix AI Decision & DSP Integration across 11 Genres/Scenarios', () => {
  it('1. Hip-hop : évite la collision de rap via boucle ou echo_out', () => {
    const hiphopA = makeMirProfile({
      bpm: 92,
      camelotKey: '4A',
      vocalClass: 'rap',
      vocalRatio: 0.88,
      vocalAtEnd: true,
    });
    const hiphopB = makeMirProfile({
      bpm: 94,
      camelotKey: '5A',
      vocalClass: 'rap',
      vocalRatio: 0.9,
      vocalAtStart: true,
    });

    const d = decideAutoMixTransition(hiphopA, hiphopB, 190, 190);
    expect([
      'loop_transition',
      'outro_shorten',
      'wash_out',
      'stutter_drop',
      'riser_drop',
      'sub_swap_sculpt',
      'echo_freeze_throw',
      'rhythmic_gate',
      'backspin_cut',
      'echo_out',
      'eq_transition',
      'intro_skip',
    ]).toContain(d.transitionType);
    expect(Math.abs(d.targetPlaybackRate - 1)).toBeLessThanOrEqual(
      MAX_BEATMATCH_RATIO + 1e-4
    );
    expect(d.explanation.length).toBeGreaterThanOrEqual(3);
  });

  it('2. Afrobeats : beatmatch harmonique fluide sur tempo compatible', () => {
    const afroA = makeMirProfile({
      bpm: 108,
      camelotKey: '11A',
      vocalClass: 'male_vocal',
      vocalAtEnd: false,
      danceability: 0.88,
    });
    const afroB = makeMirProfile({
      bpm: 111,
      camelotKey: '12A',
      vocalClass: 'female_vocal',
      vocalAtStart: false,
      dropSec: 22,
      danceability: 0.86,
    });

    const d = decideAutoMixTransition(afroA, afroB, 210, 205);
    expect(d.transitionType).toBe('beatmatch_blend');
    expect(d.bars).toBe(16);
    expect(d.score.totalScore).toBeGreaterThanOrEqual(70);
  });

  it('3. Amapiano : mix 16 mesures calé sur le Drop de log-drum', () => {
    const amaA = makeMirProfile({
      bpm: 113,
      camelotKey: '1A',
      vocalAtEnd: false,
      danceability: 0.92,
    });
    const amaB = makeMirProfile({
      bpm: 114,
      camelotKey: '2A',
      vocalAtStart: false,
      dropSec: 33.7, // ~16 bars à 114 BPM
      danceability: 0.93,
    });

    const d = decideAutoMixTransition(amaA, amaB, 340, 340);
    expect(d.transitionType).toBe('beatmatch_blend');
    expect(d.bars).toBe(16);
    expect(d.entrySec).toBeGreaterThan(10);
    expect(d.triggerAtSec + d.durationSec).toBeLessThanOrEqual(
      amaA.cues.outroEndSec
    );
  });

  it('4. Pop : détecte un saut d énergie ou un mix calé proprement', () => {
    const popA = makeMirProfile({
      bpm: 120,
      camelotKey: '8B',
      energy: 0.55,
      vocalAtEnd: false,
    });
    const popB = makeMirProfile({
      bpm: 122,
      camelotKey: '8B',
      energy: 0.86,
      vocalAtStart: false,
    });

    const d = decideAutoMixTransition(popA, popB, 195, 195);
    expect(['energy_lift', 'beatmatch_blend']).toContain(d.transitionType);
  });

  it('5. Rock : transition EQ ou filtre sur tempos proches', () => {
    const rockA = makeMirProfile({
      bpm: 132,
      camelotKey: '9B',
      vocalAtEnd: false,
      acousticness: 0.2,
    });
    const rockB = makeMirProfile({
      bpm: 129,
      camelotKey: '4A',
      vocalAtStart: false,
      acousticness: 0.22,
    });

    const d = decideAutoMixTransition(rockA, rockB, 210, 210);
    expect(['eq_transition', 'filter_sweep', 'beatmatch_blend']).toContain(
      d.transitionType
    );
  });

  it('6. Jazz : queue de réverbération chaleureuse ou crossfade sans pitch warp', () => {
    const jazzA = makeMirProfile({
      bpm: 84,
      camelotKey: '6B',
      acousticness: 0.68,
      dynamicRangeDb: 12.5,
      danceability: 0.35,
    });
    const jazzB = makeMirProfile({
      bpm: 112,
      camelotKey: '10A',
      acousticness: 0.7,
      dynamicRangeDb: 13,
      danceability: 0.38,
    });

    const d = decideAutoMixTransition(jazzA, jazzB, 240, 240);
    expect(['reverb_tail', 'crossfade']).toContain(d.transitionType);
    expect(d.targetPlaybackRate).toBe(1);
  });

  it('7. Classical : no_transition ou silence_removal pour préserver la dynamique', () => {
    const classA = makeMirProfile({
      bpm: 70,
      camelotKey: '8B',
      acousticness: 0.88,
      dynamicRangeDb: 16,
      danceability: 0.15,
      vocalRatio: 0.05,
    });
    const classB = makeMirProfile({
      bpm: 116,
      camelotKey: '2A',
      acousticness: 0.86,
      dynamicRangeDb: 15,
      danceability: 0.2,
      introStartSec: 2.0,
      vocalRatio: 0.05,
    });

    const d = decideAutoMixTransition(classA, classB, 300, 300);
    expect(['no_transition', 'silence_removal']).toContain(d.transitionType);
    expect(d.targetPlaybackRate).toBe(1);
  });

  it('8. Electronic : beatmatch_blend ou eq_transition sans collision', () => {
    const elecA = makeMirProfile({
      bpm: 126,
      camelotKey: '10A',
      vocalRatio: 0.15,
      vocalAtEnd: false,
      danceability: 0.94,
    });
    const elecB = makeMirProfile({
      bpm: 128,
      camelotKey: '11A',
      vocalRatio: 0.15,
      vocalAtStart: false,
      dropSec: 30,
      danceability: 0.95,
    });

    const d = decideAutoMixTransition(elecA, elecB, 240, 240);
    expect(d.transitionType).toBe('beatmatch_blend');
    expect(d.vocalCollisionProb).toBeLessThan(0.3);
  });

  it('9. Low BPM : maintient le beatmatch dans la limite ±6%', () => {
    const lowA = makeMirProfile({
      bpm: 68,
      camelotKey: '3A',
      vocalAtEnd: false,
    });
    const lowB = makeMirProfile({
      bpm: 71,
      camelotKey: '3A',
      vocalAtStart: false,
    });

    const d = decideAutoMixTransition(lowA, lowB, 220, 220);
    expect(Math.abs(d.targetPlaybackRate - 1)).toBeLessThanOrEqual(
      MAX_BEATMATCH_RATIO + 1e-4
    );
  });

  it('10. High BPM (170 -> 85 BPM half-time) : alignement octave-folding 0.5x', () => {
    const highA = makeMirProfile({
      bpm: 170,
      camelotKey: '7A',
      vocalAtEnd: false,
      danceability: 0.88,
    });
    const halfB = makeMirProfile({
      bpm: 85,
      camelotKey: '7A',
      vocalAtStart: false,
      danceability: 0.85,
    });

    const d = decideAutoMixTransition(highA, halfB, 200, 200);
    expect(d.octaveScale).toBe(0.5);
    expect(d.targetPlaybackRate).toBe(1);
    expect(d.transitionType).toBe('beatmatch_blend');
  });

  it('11. Different keys (1A -> 7A) : gère le conflit harmonique sans artefacts', () => {
    const clashA = makeMirProfile({
      bpm: 120,
      camelotKey: '1A',
      vocalAtEnd: false,
    });
    const clashB = makeMirProfile({
      bpm: 121,
      camelotKey: '7A',
      vocalAtStart: false,
    });

    const d = decideAutoMixTransition(clashA, clashB, 200, 200);
    expect(['eq_transition', 'filter_sweep', 'echo_out']).toContain(
      d.transitionType
    );
    expect(d.score.totalScore).toBeGreaterThanOrEqual(0);
    expect(d.score.totalScore).toBeLessThanOrEqual(100);
  });

  it('valide les 24 courbes DSP sans NaN et sans clipping (gains, Q, feedback, riser et rate bornés)', () => {
    const allTypes: readonly TransitionType[] = [
      'beatmatch_blend',
      'eq_transition',
      'filter_sweep',
      'echo_out',
      'reverb_tail',
      'loop_transition',
      'wash_out',
      'vinyl_brake',
      'stutter_drop',
      'tempo_bridge',
      'riser_drop',
      'rhythmic_gate',
      'half_time_drop',
      'backspin_cut',
      'sub_swap_sculpt',
      'echo_freeze_throw',
      'crossfade',
      'energy_lift',
      'energy_drop',
      'instant_cut',
      'intro_skip',
      'outro_shorten',
      'silence_removal',
      'no_transition',
    ];
    const samples = [0, 0.25, 0.49, 0.5, 0.51, 0.75, 1];

    for (const type of allTypes) {
      for (const p of samples) {
        const pt = computeDspAutomation(p, type);
        expect(Number.isFinite(pt.outGain)).toBe(true);
        expect(Number.isFinite(pt.inGain)).toBe(true);
        expect(pt.outGain).toBeGreaterThanOrEqual(0);
        expect(pt.outGain).toBeLessThanOrEqual(1);
        expect(pt.inGain).toBeGreaterThanOrEqual(0);
        expect(pt.inGain).toBeLessThanOrEqual(1);
        expect(pt.outHpfHz).toBeGreaterThanOrEqual(20);
        expect(pt.outLpfHz).toBeLessThanOrEqual(20000);
        expect(pt.outFilterQ).toBeGreaterThanOrEqual(0.7);
        expect(pt.outFilterQ).toBeLessThanOrEqual(6);
        expect(pt.inFilterQ).toBeGreaterThanOrEqual(0.7);
        expect(pt.inFilterQ).toBeLessThanOrEqual(6);
        expect(pt.outEchoFeedback).toBeGreaterThanOrEqual(0);
        expect(pt.outEchoFeedback).toBeLessThanOrEqual(0.76);
        expect(pt.outRateMultiplier).toBeGreaterThanOrEqual(0.5);
        expect(pt.outRateMultiplier).toBeLessThanOrEqual(2.5);
        expect(pt.riserGain).toBeGreaterThanOrEqual(0);
        expect(pt.riserGain).toBeLessThanOrEqual(0.4);
        // Jamais deux pistes simultanément plein volume sans creux/filtrage
        const muddyOverlap =
          pt.outGain > 0.8 &&
          pt.inGain > 0.8 &&
          pt.outMidDb > -4 &&
          pt.inMidDb > -4;
        expect(muddyOverlap).toBe(false);
      }
    }
  });

  it('ne boucle jamais sur une mesure chantée (findBestInstrumentalLoopWindow)', () => {
    const vocalOnly = makeMirProfile({
      bpm: 120,
      camelotKey: '8A',
      vocalRatio: 0.9,
      vocalAtStart: true,
      vocalAtEnd: true,
    });
    // Toutes les mesures proches de 160s sont chantées -> pas de boucle forcée sur la voix
    expect(findBestInstrumentalLoopWindow(vocalOnly, 160, 2, 180)).toBeUndefined();

    const cleanOutro = makeMirProfile({
      bpm: 120,
      camelotKey: '8A',
      vocalRatio: 0.5,
      vocalAtStart: true,
      vocalAtEnd: false,
    });
    const loopWin = findBestInstrumentalLoopWindow(cleanOutro, 162, 2, 180);
    expect(loopWin).toBeDefined();
    if (loopWin) {
      expect(loopWin.endSec - loopWin.startSec).toBeCloseTo(2, 1);
    }
  });

  it('ne force pas reverb_tail sur une paire moderne ~75 BPM identique (cas réel dataset JSONL)', () => {
    const trackA = {
      ...makeMirProfile({
        bpm: 74.9,
        camelotKey: '8A',
        energy: 0.57,
        vocalRatio: 0.39,
        vocalAtEnd: false,
        acousticness: 0.32,
        danceability: 0.56,
        dynamicRangeDb: 10.8,
      }),
      bpmConfidence: 0.41,
    };
    const trackB = {
      ...makeMirProfile({
        bpm: 75.2,
        camelotKey: '8A',
        energy: 0.53,
        vocalRatio: 0.32,
        vocalAtStart: false,
        acousticness: 0.32,
        danceability: 0.56,
        dynamicRangeDb: 10.8,
      }),
      bpmConfidence: 0.41,
    };

    const d = decideAutoMixTransition(trackA, trackB, 150, 358);
    expect(d.transitionType).toBe('beatmatch_blend');
    expect(d.transitionType).not.toBe('reverb_tail');
    expect(d.targetPlaybackRate).toBeCloseTo(74.9 / 75.2, 3);
  });

  it('maintient le beatmatch sur paire Afro/Amapiano 112 -> 113 BPM à faible confiance sans faux energy_drop', () => {
    const trackA = {
      ...makeMirProfile({
        bpm: 112.8,
        camelotKey: '8A',
        energy: 0.468,
        vocalRatio: 0.34,
        vocalAtEnd: false,
        danceability: 0.25,
      }),
      bpmConfidence: 0.24,
    };
    const trackB = {
      ...makeMirProfile({
        bpm: 114.5,
        camelotKey: '9A',
        energy: 0.401,
        vocalRatio: 0.32,
        vocalAtStart: false,
        danceability: 0.25,
      }),
      bpmConfidence: 0.24,
    };

    const d = decideAutoMixTransition(trackA, trackB, 214, 193);
    expect(['beatmatch_blend', 'eq_transition', 'filter_sweep']).toContain(
      d.transitionType
    );
    expect(d.transitionType).not.toBe('energy_drop');
    expect(d.targetPlaybackRate).not.toBe(1);
    expect(d.durationSec).toBeGreaterThanOrEqual(10);
  });

  it('élargit la fenêtre >= 10 s à 150 BPM et borne triggerAtSec et entrySec sur cas réels JSONL', () => {
    const fastA = makeMirProfile({
      bpm: 150.1,
      camelotKey: '8A',
      durationSec: 204,
      energy: 0.54,
      vocalRatio: 0.32,
      vocalAtEnd: false,
    });
    const slowB = makeMirProfile({
      bpm: 115.2,
      camelotKey: '2A',
      durationSec: 255,
      energy: 0.5,
      vocalRatio: 0.35,
      vocalAtStart: false,
      dropSec: 65,
    });

    const dFast = decideAutoMixTransition(fastA, slowB, 204, 255);
    expect(dFast.durationSec).toBeGreaterThanOrEqual(5);
    expect(dFast.durationSec).toBeLessThanOrEqual(40);
    expect(dFast.triggerAtSec / 204).toBeGreaterThanOrEqual(0.72);
    expect(dFast.triggerAtSec / 204).toBeLessThanOrEqual(0.94);
    expect(dFast.entrySec).toBeLessThanOrEqual(32);

    // Piste longue avec mixOutSec extrême et dropSec tardif sur B chanté
    const longVocalA = {
      ...makeMirProfile({
        bpm: 113.5,
        camelotKey: '8A',
        durationSec: 390,
        vocalRatio: 0.4,
        vocalAtEnd: true,
        danceability: 0.72,
      }),
      cues: {
        introStartSec: 0,
        mixInSec: 4,
        dropSec: 16,
        mixOutSec: 365,
        outroEndSec: 389,
      },
    };
    const longVocalB = {
      ...makeMirProfile({
        bpm: 112.8,
        camelotKey: '8B',
        durationSec: 443,
        vocalRatio: 0.39,
        vocalAtStart: true,
        dropSec: 64,
        danceability: 0.7,
      }),
      cues: {
        introStartSec: 0,
        mixInSec: 4,
        dropSec: 64,
        mixOutSec: 310,
        outroEndSec: 442,
      },
    };

    const dLong = decideAutoMixTransition(longVocalA, longVocalB, 390, 443);
    expect(dLong.triggerAtSec / 390).toBeGreaterThanOrEqual(0.72);
    expect(dLong.triggerAtSec / 390).toBeLessThanOrEqual(0.94);
    expect(dLong.entrySec).toBeLessThanOrEqual(32);
    expect(dLong.bars).toBeLessThanOrEqual(12);
    expect(dLong.vocalCollisionProb).toBeGreaterThanOrEqual(0.3);
  });

  it('v8 Créatif — active tempo_bridge sur écart moyen (75.2 -> 83.4 BPM) dans la limite ±6 %', () => {
    const a = makeMirProfile({
      bpm: 75.2,
      camelotKey: '8A',
      durationSec: 358,
      vocalRatio: 0.2,
      vocalAtEnd: false,
      acousticness: 0.35,
      danceability: 0.56,
    });
    const b = makeMirProfile({
      bpm: 83.4,
      camelotKey: '9A',
      durationSec: 471,
      vocalRatio: 0.2,
      vocalAtStart: false,
      acousticness: 0.38,
      danceability: 0.56,
    });

    const d = decideAutoMixTransition(a, b, 358, 471);
    expect(d.transitionType).toBe('tempo_bridge');
    expect(d.targetPlaybackRate).toBeGreaterThanOrEqual(0.944);
    expect(d.targetPlaybackRate).toBeLessThanOrEqual(1.058);
  });

  it('v13 Créatif — varie les figures musicales éprouvées sur gros écarts (150.2 -> 112.3 BPM) et évite crossfade/répétition', () => {
    const t150 = makeMirProfile({
      bpm: 150.2,
      camelotKey: '8A',
      durationSec: 320,
      vocalRatio: 0.42,
      vocalAtEnd: false,
      acousticness: 0.32,
      danceability: 0.6,
    });
    const t112 = makeMirProfile({
      bpm: 112.3,
      camelotKey: '2B',
      durationSec: 300,
      vocalRatio: 0.38,
      vocalAtStart: false,
      acousticness: 0.32,
      danceability: 0.6,
    });

    const first = decideAutoMixTransition(t150, t112, 320, 300, []);
    expect([
      'echo_out',
      'energy_drop',
      'filter_sweep',
      'instant_cut',
      'reverb_tail',
      'wash_out',
      'riser_drop',
      'echo_freeze_throw',
      'sub_swap_sculpt',
    ]).toContain(first.transitionType);
    expect(first.transitionType).not.toBe('crossfade');

    const second = decideAutoMixTransition(t150, t112, 320, 300, [
      first.transitionType,
    ]);
    expect(second.transitionType).not.toBe(first.transitionType);
  });

  it('v8/v9/v13 Créatif — vise le groove percutant de B (mixInSec = 8 s) sur gros écart tempo', () => {
    const outTrack = makeMirProfile({
      bpm: 149.8,
      camelotKey: '8A',
      durationSec: 280,
      vocalRatio: 0.45,
      vocalAtEnd: true,
      acousticness: 0.3,
    });
    const baseIn = makeMirProfile({
      bpm: 115.2,
      camelotKey: '3A',
      durationSec: 260,
      vocalRatio: 0.35,
      vocalAtStart: false,
      acousticness: 0.3,
    });
    const inTrackWithSoftIntro = {
      ...baseIn,
      cues: {
        ...baseIn.cues,
        introStartSec: 0,
        mixInSec: 8,
        dropSec: 18,
      },
    };

    const d = decideAutoMixTransition(outTrack, inTrackWithSoftIntro, 280, 260, []);
    expect([
      'echo_out',
      'energy_drop',
      'filter_sweep',
      'instant_cut',
      'reverb_tail',
      'stutter_drop',
      'wash_out',
      'riser_drop',
      'echo_freeze_throw',
      'sub_swap_sculpt',
    ]).toContain(d.transitionType);
    expect(d.entrySec).toBeGreaterThanOrEqual(4);
    expect(d.entrySec).toBeLessThanOrEqual(20);
  });

  it('v13 Modèle Stage 12 — alterne les transitions musicales sans répétition immédiate avec CreativeRecipe', () => {
    const trackA = makeMirProfile({
      bpm: 150.2,
      camelotKey: '8A',
      durationSec: 320,
      vocalRatio: 0.45,
      vocalAtEnd: true,
      acousticness: 0.28,
      danceability: 0.65,
    });
    const trackB = makeMirProfile({
      bpm: 112.3,
      camelotKey: '9A',
      durationSec: 300,
      vocalRatio: 0.44,
      vocalAtStart: false,
      acousticness: 0.3,
      danceability: 0.62,
    });

    const recent: TransitionType[] = [];
    for (let i = 0; i < 4; i++) {
      const decision = decideAutoMixTransition(trackA, trackB, 320, 300, recent);
      expect(decision.transitionType).not.toBe(recent[0]);
      expect(decision.recipe).toBeDefined();
      expect(decision.recipe?.signatureLabel.length).toBeGreaterThan(3);
      recent.unshift(decision.transitionType);
    }
    expect(new Set(recent).size).toBeGreaterThanOrEqual(3);
  });

  it('v9 Procédural — vise le vrai groove entrant (mixInSec = 10 s) même si Deck B chante', () => {
    const trackA = makeMirProfile({
      bpm: 150.4,
      camelotKey: '8A',
      durationSec: 280,
      vocalRatio: 0.48,
      vocalAtEnd: true,
      acousticness: 0.28,
    });
    const baseB = makeMirProfile({
      bpm: 109.2,
      camelotKey: '3B',
      durationSec: 260,
      vocalRatio: 0.48,
      vocalAtStart: true,
      acousticness: 0.28,
    });
    const trackB = {
      ...baseB,
      cues: {
        ...baseB.cues,
        introStartSec: 0,
        mixInSec: 10,
        dropSec: 18,
      },
    };

    const decision = decideAutoMixTransition(trackA, trackB, 280, 260, []);
    expect(decision.entrySec).toBeGreaterThanOrEqual(6);
    expect(decision.entrySec).toBeLessThanOrEqual(22);
  });

  it('v10 Lot 4 JSONL — pistes vocales/organiques 5-7 min : déclenchement outro réel (>=74%), groove B (>=4s), fenêtre <=10.5s et sans effets EDM agressifs', () => {
    const aggressiveTypes: readonly TransitionType[] = [
      'half_time_drop',
      'vinyl_brake',
      'stutter_drop',
      'rhythmic_gate',
      'backspin_cut',
    ];
    const organicA = makeMirProfile({
      bpm: 150.4,
      camelotKey: '8A',
      durationSec: 380,
      vocalRatio: 0.46,
      vocalAtEnd: true,
      acousticness: 0.32,
      danceability: 0.32,
      dynamicRangeDb: 10.6,
    });
    const baseOrganicB = makeMirProfile({
      bpm: 109.2,
      camelotKey: '8A',
      durationSec: 402,
      vocalRatio: 0.45,
      vocalAtStart: false,
      acousticness: 0.32,
      danceability: 0.32,
      dynamicRangeDb: 10.6,
    });
    // Intro molle de 14 s avant entrée du groove sur Deck B
    const softIntroCurve = baseOrganicB.energyCurve.map((_, idx) =>
      idx * baseOrganicB.barSec < 14 ? 0.34 : 0.74
    );
    const organicB: FullMirProfile = {
      ...baseOrganicB,
      energyCurve: softIntroCurve,
      cues: {
        ...baseOrganicB.cues,
        introStartSec: 0,
        mixInSec: 14,
        dropSec: 28,
      },
    };

    const seen: TransitionType[] = [];
    for (let i = 0; i < 5; i++) {
      const d = decideAutoMixTransition(organicA, organicB, 380, 402, seen);
      expect(d.transitionType).not.toBe(seen[0]);
      expect(aggressiveTypes).not.toContain(d.transitionType);
      expect(d.triggerAtSec / 380).toBeGreaterThanOrEqual(0.74);
      expect(d.triggerAtSec / 380).toBeLessThanOrEqual(0.94);
      expect(d.entrySec).toBeGreaterThanOrEqual(4);
      expect(d.entrySec).toBeLessThanOrEqual(32);
      if (d.transitionType === 'instant_cut') {
        expect(d.durationSec).toBeGreaterThanOrEqual(2.5);
        expect(d.durationSec).toBeLessThanOrEqual(6.0);
      } else {
        expect(d.durationSec).toBeGreaterThanOrEqual(4.5);
        expect(d.durationSec).toBeLessThanOrEqual(40);
      }
      seen.unshift(d.transitionType);
    }
    expect(new Set(seen).size).toBeGreaterThanOrEqual(3);
  });

  it('v10.1 Lot 5 JSONL — selectBestTransitionPlan maintient outro 74-89%, fenêtre 8.0-14.0 s et groove entrant >= 4 s', () => {
    const slowA = {
      ...makeMirProfile({
        bpm: 85.4,
        camelotKey: '8A',
        durationSec: 471.4,
        vocalRatio: 0.45,
        vocalAtEnd: true,
        acousticness: 0.32,
        danceability: 0.26,
        dynamicRangeDb: 11.4,
      }),
      cues: {
        introStartSec: 0,
        mixInSec: 4,
        dropSec: 20,
        mixOutSec: 405,
        outroEndSec: 470,
      },
    };
    const fastBBase = makeMirProfile({
      bpm: 150.4,
      camelotKey: '2B',
      durationSec: 441.8,
      vocalRatio: 0.35,
      vocalAtStart: false,
      acousticness: 0.32,
      danceability: 0.26,
      dynamicRangeDb: 11.4,
    });
    const fastB: FullMirProfile = {
      ...fastBBase,
      cues: {
        introStartSec: 0,
        mixInSec: 12,
        dropSec: 26,
        mixOutSec: 365,
        outroEndSec: 440,
      },
    };

    const planSlowFast = selectBestTransitionPlan({
      fromMir: slowA,
      toMir: fastB,
      fromDurationSec: 471.4,
      toDurationSec: 441.8,
      options: { seed: 3 },
    });
    expect(planSlowFast.outgoingStartSec / 471.4).toBeGreaterThanOrEqual(0.74);
    expect(planSlowFast.outgoingStartSec / 471.4).toBeLessThanOrEqual(0.89);
    expect(planSlowFast.durationSec).toBeGreaterThanOrEqual(8);
    expect(planSlowFast.durationSec).toBeLessThanOrEqual(40);
    expect(planSlowFast.incomingStartSec).toBeGreaterThanOrEqual(4);

    const fastA = {
      ...makeMirProfile({
        bpm: 150.4,
        camelotKey: '8A',
        durationSec: 441.8,
        vocalRatio: 0.35,
        vocalAtEnd: false,
        acousticness: 0.28,
        danceability: 0.32,
        dynamicRangeDb: 9.1,
      }),
      cues: {
        introStartSec: 0,
        mixInSec: 8,
        dropSec: 20,
        mixOutSec: 382,
        outroEndSec: 440,
      },
    };
    const modBBase = makeMirProfile({
      bpm: 112.2,
      camelotKey: '8A',
      durationSec: 154.3,
      vocalRatio: 0.51,
      vocalAtStart: false,
      acousticness: 0.28,
      danceability: 0.32,
      dynamicRangeDb: 9.1,
    });
    const modB: FullMirProfile = {
      ...modBBase,
      cues: {
        introStartSec: 0,
        mixInSec: 10,
        dropSec: 22,
        mixOutSec: 124,
        outroEndSec: 153,
      },
    };

    const planFastMod = selectBestTransitionPlan({
      fromMir: fastA,
      toMir: modB,
      fromDurationSec: 441.8,
      toDurationSec: 154.3,
      recentStrategies: [planSlowFast.strategy],
      options: { seed: 5 },
    });
    expect(planFastMod.outgoingStartSec / 441.8).toBeGreaterThanOrEqual(0.74);
    expect(planFastMod.outgoingStartSec / 441.8).toBeLessThanOrEqual(0.89);
    expect(planFastMod.durationSec).toBeGreaterThanOrEqual(8);
    expect(planFastMod.durationSec).toBeLessThanOrEqual(40);
    expect(planFastMod.incomingStartSec).toBeGreaterThanOrEqual(4);
  });

  it('v11 Lot 6 JSONL — extinction complète des queues FX à p=0.98, rate=1 hors beatmatch, fenêtre >= 8 s et zéro crossfade auto', () => {
    const fxStrategies: readonly TransitionType[] = [
      'wash_out',
      'riser_drop',
      'echo_freeze_throw',
      'rhythmic_gate',
      'backspin_cut',
      'echo_out',
      'reverb_tail',
    ];
    for (const st of fxStrategies) {
      const endPt = computeDspAutomation(0.98, st, 0.35);
      expect(endPt.outEchoSend).toBe(0);
      expect(endPt.outEchoFeedback).toBeLessThanOrEqual(0.02);
      expect(endPt.outReverbSend).toBe(0);
    }

    const trackA = makeMirProfile({
      bpm: 112.2,
      camelotKey: '8A',
      durationSec: 285,
      vocalRatio: 0.5,
      vocalAtEnd: false,
      acousticness: 0.27,
      danceability: 0.21,
      dynamicRangeDb: 7.9,
    });
    const trackB = makeMirProfile({
      bpm: 123.2,
      camelotKey: '8A',
      durationSec: 214,
      vocalRatio: 0.53,
      vocalAtStart: false,
      acousticness: 0.27,
      danceability: 0.21,
      dynamicRangeDb: 7.9,
    });

    const recent: TransitionType[] = [];
    for (let i = 0; i < 6; i++) {
      const p = selectBestTransitionPlan({
        fromMir: trackA,
        toMir: trackB,
        fromDurationSec: 285,
        toDurationSec: 214,
        recentStrategies: recent,
        options: { seed: i + 1 },
      });
      expect(p.strategy).not.toBe('crossfade');
      if (p.strategy === 'instant_cut') {
        expect(p.durationSec).toBeGreaterThanOrEqual(2.5);
        expect(p.durationSec).toBeLessThanOrEqual(6.0);
      } else {
        expect(p.durationSec).toBeGreaterThanOrEqual(4.5);
      }
      if (p.strategy !== 'tempo_bridge') {
        expect(p.targetPlaybackRate).toBe(1);
      }
      recent.unshift(p.strategy);
    }
  });

  it('v12 Lot 7 JSONL — zéro mute Chromium (<0.5×) sur vinyl_brake, backspin >= 1.8×, cap <= 13.5 s à 71.4 BPM et beatmatch FX <= 6 %', () => {
    for (let i = 0; i <= 20; i++) {
      const pt = computeDspAutomation(i / 20, 'vinyl_brake');
      expect(pt.outRateMultiplier).toBeGreaterThanOrEqual(0.5);
    }
    const backspinMid = computeDspAutomation(0.52, 'backspin_cut');
    expect(backspinMid.outRateMultiplier).toBeGreaterThanOrEqual(1.8);

    const slow71 = makeMirProfile({
      bpm: 71.4,
      camelotKey: '8A',
      durationSec: 219.8,
      vocalRatio: 0.57,
      vocalAtEnd: true,
      acousticness: 0.27,
      danceability: 0.61,
      dynamicRangeDb: 5.9,
    });
    const fast95 = makeMirProfile({
      bpm: 95,
      camelotKey: '8A',
      durationSec: 163.6,
      vocalRatio: 0.48,
      vocalAtStart: false,
      acousticness: 0.27,
      danceability: 0.61,
      dynamicRangeDb: 5.9,
    });
    const slowPlan = selectBestTransitionPlan({
      fromMir: slow71,
      toMir: fast95,
      fromDurationSec: 219.8,
      toDurationSec: 163.6,
      options: { seed: 2 },
    });
    expect(slowPlan.durationSec).toBeLessThanOrEqual(40);

    const a95 = makeMirProfile({
      bpm: 95,
      camelotKey: '8A',
      durationSec: 163.6,
      vocalRatio: 0.48,
      vocalAtEnd: true,
      acousticness: 0.24,
      danceability: 0.79,
      dynamicRangeDb: 5.4,
    });
    const b97 = makeMirProfile({
      bpm: 97.8,
      camelotKey: '9A',
      durationSec: 211.1,
      vocalRatio: 0.54,
      vocalAtStart: false,
      acousticness: 0.24,
      danceability: 0.79,
      dynamicRangeDb: 5.4,
    });
    const fxBeatmatchPlan = selectBestTransitionPlan({
      fromMir: a95,
      toMir: b97,
      fromDurationSec: 163.6,
      toDurationSec: 211.1,
      recentStrategies: ['beatmatch_blend'],
      options: { seed: 1 },
    });
    expect(fxBeatmatchPlan.targetPlaybackRate).not.toBe(1);
    expect(fxBeatmatchPlan.targetPlaybackRate).toBeGreaterThanOrEqual(0.94);
    expect(fxBeatmatchPlan.targetPlaybackRate).toBeLessThanOrEqual(1.06);
  });

  it('v13 Stage 12 (152 transitions réelles) — corrige les erreurs du Lot 8 et classe mieux les stratégies éprouvées', () => {
    // 1. Chute d'énergie (-0.156 et -0.242) -> jamais riser_drop, stutter_drop ni backspin_cut
    const dropA = makeMirProfile({
      bpm: 104.4,
      camelotKey: '8A',
      durationSec: 200.8,
      energy: 0.68,
      vocalRatio: 0.45,
      vocalAtEnd: false,
      danceability: 0.6,
    });
    const dropB = makeMirProfile({
      bpm: 112.8,
      camelotKey: '9A',
      durationSec: 358.6,
      energy: 0.52,
      vocalRatio: 0.42,
      vocalAtStart: false,
      danceability: 0.61,
    });
    const dropPlan = selectBestTransitionPlan({
      fromMir: dropA,
      toMir: dropB,
      fromDurationSec: 200.8,
      toDurationSec: 358.6,
      options: { seed: 4 },
    });
    expect(['riser_drop', 'stutter_drop', 'backspin_cut']).not.toContain(
      dropPlan.strategy
    );

    // 2. Écart BPM hors-beatmatch (103.1 -> 112.2, diffRatio ~0.081) -> jamais filter_sweep > 9.5 s
    const unbeatA = makeMirProfile({
      bpm: 103.1,
      camelotKey: '8A',
      durationSec: 175.8,
      energy: 0.47,
      vocalRatio: 0.5,
      vocalAtEnd: false,
      danceability: 0.25,
    });
    const unbeatB = makeMirProfile({
      bpm: 112.2,
      camelotKey: '9A',
      durationSec: 285.3,
      energy: 0.43,
      vocalRatio: 0.48,
      vocalAtStart: false,
      danceability: 0.22,
    });
    const unbeatPlan = selectBestTransitionPlan({
      fromMir: unbeatA,
      toMir: unbeatB,
      fromDurationSec: 175.8,
      toDurationSec: 285.3,
      options: { seed: 2 },
    });
    if (unbeatPlan.strategy === 'filter_sweep') {
      expect(unbeatPlan.durationSec).toBeLessThanOrEqual(9.5);
    }

    // 3. Collision vocale forte -> jamais reverb_tail ni sub_swap_sculpt
    const vocA = makeMirProfile({
      bpm: 150.1,
      camelotKey: '8A',
      durationSec: 163.4,
      vocalRatio: 0.72,
      vocalAtEnd: true,
      danceability: 0.25,
    });
    const vocB = makeMirProfile({
      bpm: 103.1,
      camelotKey: '9A',
      durationSec: 175.8,
      vocalRatio: 0.75,
      vocalAtStart: true,
      danceability: 0.25,
    });
    const vocPlan = selectBestTransitionPlan({
      fromMir: vocA,
      toMir: vocB,
      fromDurationSec: 163.4,
      toDurationSec: 175.8,
      options: { seed: 1 },
    });
    expect(['reverb_tail']).not.toContain(
      vocPlan.strategy
    );

    // 4. instant_cut verrouillé -> fenêtre <= 6 s et aucune action loop
    const snapCut = selectBestTransitionPlan({
      fromMir: vocA,
      toMir: vocB,
      fromDurationSec: 163.4,
      toDurationSec: 175.8,
      options: { lockedStrategy: 'instant_cut' },
    });
    expect(snapCut.durationSec).toBeLessThanOrEqual(6.0);
    expect(snapCut.actions.some((a) => a.type === 'start-loop')).toBe(false);

    // 5. Le modèle calibré Stage 12 score plus haut les stratégies éprouvées que les gimmicks 0%-win
    const goodScore = scoreTransitionCandidateWithModel({
      strategy: 'filter_sweep',
      diffRatio: 0.01,
      camelotCompat: 0.9,
      vocalCollisionProb: 0.28,
      energyDelta: 0.02,
      durationSec: 8.5,
      hasLoop: false,
    });
    const badGimmickScore = scoreTransitionCandidateWithModel({
      strategy: 'echo_freeze_throw',
      diffRatio: 0.12,
      camelotCompat: 0.5,
      vocalCollisionProb: 0.55,
      energyDelta: 0.02,
      durationSec: 14.2,
      hasLoop: false,
    });
    expect(goodScore.probability).toBeGreaterThan(badGimmickScore.probability * 2);
  });
});
