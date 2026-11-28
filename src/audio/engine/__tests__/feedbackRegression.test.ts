import { describe, expect, it } from 'vitest';
import { decideAutoMixTransition, selectBestTransitionPlan } from '../ai/decisionEngine';
import type { FullMirProfile, VocalClass } from '../types';

function makeFeedbackMir(opts: {
  bpm: number;
  durationSec: number;
  energy: number;
  vocalRatio: number;
  acousticness: number;
  danceability: number;
  dynamicRangeDb: number;
  camelotKey?: string;
  introStartSec?: number;
  mixInSec?: number;
  dropSec?: number;
}): FullMirProfile {
  const barSec = (60 / opts.bpm) * 4;
  const bars = Math.max(8, Math.floor(opts.durationSec / barSec));
  const barsSec = Array.from({ length: bars }, (_, i) => Number((i * barSec).toFixed(3)));
  const beatGridSec = barsSec.flatMap((start) =>
    Array.from({ length: 4 }, (_, i) => Number((start + i * (barSec / 4)).toFixed(3)))
  );
  const segments = barsSec.map((startSec, barIndex) => ({
    barIndex,
    startSec,
    endSec: Number((startSec + barSec).toFixed(3)),
    vocalProb: opts.vocalRatio,
    dominantClass: 'male_vocal' as VocalClass,
  }));
  const introStartSec = opts.introStartSec ?? 0;
  const mixInSec = opts.mixInSec ?? Math.max(introStartSec, 8);
  const dropSec = opts.dropSec ?? Math.max(mixInSec + barSec * 2, 16);
  const outroStart = Math.max(introStartSec + 8, opts.durationSec * 0.82);

  return {
    bpm: opts.bpm,
    bpmConfidence: 0.9,
    firstBeatSec: 0,
    barSec: Number(barSec.toFixed(3)),
    beatGridSec,
    downbeatsSec: barsSec,
    barsSec,
    phrasesSec: barsSec.filter((_, i) => i % 4 === 0),
    sections: [
      { label: 'intro', startSec: 0, endSec: Math.max(8, dropSec), avgEnergy: opts.energy * 0.7, vocalDensity: opts.vocalRatio },
      { label: 'chorus', startSec: Math.max(8, dropSec), endSec: outroStart, avgEnergy: opts.energy, vocalDensity: opts.vocalRatio },
      { label: 'outro', startSec: outroStart, endSec: opts.durationSec, avgEnergy: opts.energy * 0.8, vocalDensity: opts.vocalRatio },
    ],
    vocals: {
      segments,
      overallVocalRatio: opts.vocalRatio,
      dominantVocalClass: 'male_vocal',
    },
    loudness: {
      integratedLufs: -13.5,
      rmsDb: -15,
      peakDb: -1,
      dynamicRangeDb: opts.dynamicRangeDb,
      recommendedTrimGain: 1,
    },
    key: 'A minor',
    camelotKey: opts.camelotKey ?? '8A',
    keyConfidence: 0.9,
    spectralCentroidHz: 1850,
    mfccMean: new Array(13).fill(0),
    chromaMean: new Array(12).fill(1 / 12),
    onsetsSec: barsSec,
    silenceRegions: [],
    energyCurve: new Array(bars).fill(opts.energy),
    emotionalEnergy: opts.energy,
    danceability: opts.danceability,
    acousticness: opts.acousticness,
    endingQuality: 0.78,
    beginningQuality: 0.8,
    cues: {
      introStartSec,
      mixInSec,
      dropSec,
      mixOutSec: Number((opts.durationSec * 0.72).toFixed(2)),
      outroEndSec: opts.durationSec - 1,
    },
  };
}

describe('feedback dataset 2026-11-28 (10) regression', () => {
  it('uses a tempo bridge for the 9.8% BPM gap and keeps a long phrase window', () => {
    const from = makeFeedbackMir({
      bpm: 75.2,
      durationSec: 358.583,
      energy: 0.534,
      vocalRatio: 0.324,
      acousticness: 0.375,
      danceability: 0.458,
      dynamicRangeDb: 12.965,
    });
    const to = makeFeedbackMir({
      bpm: 83.4,
      durationSec: 471.429,
      energy: 0.364,
      vocalRatio: 0.331,
      acousticness: 0.375,
      danceability: 0.458,
      dynamicRangeDb: 12.965,
    });

    const decision = decideAutoMixTransition(from, to, 358.583, 471.429);
    expect(decision.transitionType).toBe('tempo_bridge');
    expect(decision.bars).toBeGreaterThanOrEqual(8);
    expect(decision.durationSec).toBeGreaterThanOrEqual(20);
    expect(decision.entrySec).toBeGreaterThan(4);
  });

  it('does not label a 26.1% gap as a reverb/echo transition', () => {
    const from = makeFeedbackMir({
      bpm: 83.4,
      durationSec: 471.429,
      energy: 0.364,
      vocalRatio: 0.356,
      acousticness: 0.353,
      danceability: 0.418,
      dynamicRangeDb: 12.38,
    });
    const to = makeFeedbackMir({
      bpm: 112.8,
      durationSec: 443.585,
      energy: 0.575,
      vocalRatio: 0.356,
      acousticness: 0.353,
      danceability: 0.418,
      dynamicRangeDb: 12.38,
    });

    const plan = selectBestTransitionPlan({
      fromMir: from,
      toMir: to,
      fromDurationSec: 471.429,
      toDurationSec: 443.585,
    });
    expect(['reverb_tail', 'echo_out']).not.toContain(plan.strategy);
    expect(plan.durationSec).toBeGreaterThanOrEqual(16);
    expect(plan.incomingStartSec).toBeGreaterThan(1.5);
    expect(plan.targetPlaybackRate).toBe(1);
  });

  it('keeps close BPM pairs on a long phrase handover and resets to unity rate', () => {
    const from = makeFeedbackMir({
      bpm: 112.3,
      durationSec: 402.891,
      energy: 0.461,
      vocalRatio: 0.446,
      acousticness: 0.337,
      danceability: 0.334,
      dynamicRangeDb: 10.57,
    });
    const to = makeFeedbackMir({
      bpm: 112,
      durationSec: 285.336,
      energy: 0.456,
      vocalRatio: 0.501,
      acousticness: 0.337,
      danceability: 0.334,
      dynamicRangeDb: 10.57,
    });

    const plan = selectBestTransitionPlan({
      fromMir: from,
      toMir: to,
      fromDurationSec: 402.891,
      toDurationSec: 285.336,
    });
    expect(['echo_out', 'reverb_tail', 'energy_drop']).not.toContain(plan.strategy);
    expect(plan.bars).toBeGreaterThanOrEqual(8);
    expect(plan.durationSec).toBeGreaterThanOrEqual(20);
    expect(plan.incomingStartSec).toBeGreaterThan(1.5);
    expect(plan.outgoingEndSec).toBeLessThanOrEqual(from.cues.outroEndSec);
  });
});
