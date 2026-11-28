import { describe, expect, it } from 'vitest';
import {
  analyzeVocalCollision,
  extractVocalActivities,
} from '../mir/vocalDetector';
import type { FullMirProfile, VocalClass } from '../types';

function makeVocalTestMir(opts: {
  vocalStartSec?: number;
  vocalEndSec?: number;
  vocalProb: number;
  vocalClass: VocalClass;
  bpm?: number;
}): FullMirProfile {
  const bpm = opts.bpm ?? 120;
  const barSec = (60 / bpm) * 4;
  const numBars = 60;
  const segments = Array.from({ length: numBars }, (_, barIndex) => {
    const startSec = Number((barIndex * barSec).toFixed(2));
    const endSec = Number(((barIndex + 1) * barSec).toFixed(2));
    const inRange =
      (opts.vocalStartSec === undefined || startSec >= opts.vocalStartSec) &&
      (opts.vocalEndSec === undefined || startSec < opts.vocalEndSec);
    const prob = inRange ? opts.vocalProb : 0.08;
    return {
      barIndex,
      startSec,
      endSec,
      vocalProb: prob,
      dominantClass: prob < 0.25 ? ('instrumental' as const) : opts.vocalClass,
    };
  });

  return {
    bpm,
    bpmConfidence: 0.9,
    firstBeatSec: 0,
    barSec,
    beatGridSec: [0],
    downbeatsSec: [0],
    barsSec: [0],
    phrasesSec: [0],
    sections: [],
    vocals: {
      segments,
      overallVocalRatio: opts.vocalProb,
      dominantVocalClass: opts.vocalClass,
    },
    loudness: {
      integratedLufs: -14,
      rmsDb: -15,
      peakDb: -1,
      dynamicRangeDb: 7,
      recommendedTrimGain: 1,
    },
    key: 'A minor',
    camelotKey: '8A',
    keyConfidence: 0.85,
    spectralCentroidHz: 1800,
    mfccMean: new Array<number>(13).fill(0),
    chromaMean: new Array<number>(12).fill(1 / 12),
    onsetsSec: [],
    silenceRegions: [],
    energyCurve: [0.7],
    emotionalEnergy: 0.7,
    danceability: 0.8,
    acousticness: 0.2,
    endingQuality: 0.7,
    beginningQuality: 0.7,
    cues: {
      introStartSec: 0,
      mixInSec: 0,
      dropSec: 0,
      mixOutSec: 80,
      outroEndSec: 120,
    },
  };
}

describe('Vocal Collision Analysis & Reporting (Étape 5)', () => {
  it('extrait les activités vocales typées et valide deux morceaux instrumentaux', () => {
    const instA = makeVocalTestMir({ vocalProb: 0.08, vocalClass: 'instrumental' });
    const instB = makeVocalTestMir({ vocalProb: 0.1, vocalClass: 'instrumental' });

    expect(extractVocalActivities(instA.vocals)).toHaveLength(0);
    const report = analyzeVocalCollision(instA, instB, 80, 0, 16);
    expect(report.probability).toBeLessThan(0.35);
    expect(report.verdict).toBe('safe');
    expect(report.windows).toHaveLength(0);
  });

  it('rejette (> 0.62) une collision voix lead A + rap B avec explication lisible', () => {
    const leadA = makeVocalTestMir({ vocalProb: 0.88, vocalClass: 'female_vocal' });
    const rapB = makeVocalTestMir({ vocalProb: 0.92, vocalClass: 'rap' });

    const activities = extractVocalActivities(rapB.vocals);
    expect(activities[0]?.kind).toBe('rap');

    const report = analyzeVocalCollision(leadA, rapB, 80, 0, 16);
    expect(report.probability).toBeGreaterThan(0.62);
    expect(report.verdict).toBe('rejected');
    expect(report.windows.length).toBeGreaterThanOrEqual(1);
    expect(report.explanation).toContain('Collision refusée');
  });

  it('ne pénalise pas une sortie A silencieuse même si B chante dès le début', () => {
    const quietOutroA = makeVocalTestMir({
      vocalStartSec: 0,
      vocalEndSec: 72,
      vocalProb: 0.85,
      vocalClass: 'male_vocal',
    });
    const vocalStartB = makeVocalTestMir({
      vocalStartSec: 0,
      vocalEndSec: 40,
      vocalProb: 0.85,
      vocalClass: 'female_vocal',
    });

    const report = analyzeVocalCollision(quietOutroA, vocalStartB, 80, 0, 16);
    expect(report.probability).toBeLessThan(0.35);
    expect(report.verdict).toBe('safe');
  });

  it('détecte une collision modérée en transition avec voix de début B vs fin A', () => {
    const endVocalA = makeVocalTestMir({
      vocalStartSec: 76,
      vocalEndSec: 96,
      vocalProb: 0.45,
      vocalClass: 'male_vocal',
    });
    const startVocalB = makeVocalTestMir({
      vocalStartSec: 0,
      vocalEndSec: 18,
      vocalProb: 0.45,
      vocalClass: 'female_vocal',
    });

    const report = analyzeVocalCollision(endVocalA, startVocalB, 80, 0, 16);
    expect(report.probability).toBeGreaterThanOrEqual(0.35);
    expect(report.verdict).not.toBe('safe');
  });
});
