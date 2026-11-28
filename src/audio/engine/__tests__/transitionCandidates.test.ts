import { describe, expect, it } from 'vitest';
import {
  generateAlignedPairCandidates,
  generateIncomingCandidates,
  generateOutgoingCandidates,
} from '../ai/transitionCandidates';
import type { FullMirProfile, VocalClass } from '../types';

function makeCandidateTestMir(opts: {
  bpm: number;
  durationSec: number;
  vocalClass?: VocalClass;
  allVocal?: boolean;
  instrumentalOnly?: boolean;
  introStartSec?: number;
  mixInSec?: number;
  dropSec?: number;
  mixOutSec?: number;
}): FullMirProfile {
  const barSec = (60 / opts.bpm) * 4;
  const numBars = Math.max(8, Math.floor(opts.durationSec / barSec));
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

  const vocalClass = opts.vocalClass ?? 'male_vocal';
  const segments = barsSec.map((startSec, barIndex) => {
    const prob = opts.instrumentalOnly ? 0.08 : opts.allVocal ? 0.85 : 0.45;
    return {
      barIndex,
      startSec,
      endSec: Number((startSec + barSec).toFixed(2)),
      vocalProb: prob,
      dominantClass: prob < 0.3 ? ('instrumental' as const) : vocalClass,
    };
  });

  const energyCurve = barsSec.map((_, idx) =>
    idx < 4 ? 0.4 : idx === numBars - 4 ? 0.42 : 0.72
  );

  const introStartSec = opts.introStartSec ?? 0;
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
      { label: 'intro', startSec: introStartSec, endSec: 16, avgEnergy: 0.4, vocalDensity: 0.1 },
      { label: 'chorus', startSec: 16, endSec: opts.durationSec * 0.85, avgEnergy: 0.78, vocalDensity: 0.5 },
      { label: 'outro', startSec: opts.durationSec * 0.85, endSec: opts.durationSec, avgEnergy: 0.45, vocalDensity: 0.15 },
    ],
    vocals: {
      segments,
      overallVocalRatio: opts.instrumentalOnly ? 0.08 : opts.allVocal ? 0.85 : 0.45,
      dominantVocalClass: opts.instrumentalOnly ? 'instrumental' : vocalClass,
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
    keyConfidence: 0.88,
    spectralCentroidHz: 1800,
    mfccMean: new Array<number>(13).fill(0),
    chromaMean: new Array<number>(12).fill(1 / 12),
    onsetsSec: [],
    silenceRegions:
      introStartSec >= 1 ? [{ startSec: 0, endSec: introStartSec, durationSec: introStartSec }] : [],
    energyCurve,
    emotionalEnergy: 0.68,
    danceability: 0.8,
    acousticness: 0.2,
    endingQuality: 0.75,
    beginningQuality: 0.75,
    cues: {
      introStartSec,
      mixInSec: opts.mixInSec ?? introStartSec,
      dropSec: opts.dropSec ?? introStartSec,
      mixOutSec: opts.mixOutSec ?? Number((opts.durationSec * 0.72).toFixed(2)),
      outroEndSec: opts.durationSec - 1,
    },
  };
}

describe('Transition A/B Candidate Generator (Étape 4)', () => {
  it('produit plusieurs candidats distincts alignés sur grille et reproductibles (sans voix vs tout vocal)', () => {
    const instA = makeCandidateTestMir({ bpm: 120, durationSec: 200, instrumentalOnly: true });
    const instB = makeCandidateTestMir({
      bpm: 122,
      durationSec: 200,
      instrumentalOnly: true,
      mixInSec: 8,
      dropSec: 24,
    });

    const outInst = generateOutgoingCandidates(instA, 200);
    const inInst = generateIncomingCandidates(instB, 200, 8);
    expect(outInst.length).toBeGreaterThanOrEqual(3);
    expect(inInst.length).toBeGreaterThanOrEqual(2);
    expect(inInst.some((c) => c.startSec > 0)).toBe(true);

    const pairs1 = generateAlignedPairCandidates(instA, instB, 200, 200);
    const pairs2 = generateAlignedPairCandidates(instA, instB, 200, 200);
    expect(pairs1).toEqual(pairs2);
    expect(pairs1.length).toBeGreaterThanOrEqual(4);
    for (const p of pairs1) {
      expect(p.outgoingStartSec).toBeGreaterThanOrEqual(0);
      expect(p.outgoingEndSec).toBeLessThanOrEqual(200);
      expect(p.incomingStartSec).toBeGreaterThanOrEqual(0);
      expect(p.incomingEndSec).toBeLessThanOrEqual(200);
      expect(Math.abs(p.targetPlaybackRate - 1)).toBeLessThanOrEqual(0.0601);
      // Aligné sur multiple exact de barSec (2.0 s à 120 BPM)
      expect(p.outgoingStartSec % 2).toBeCloseTo(0, 1);
    }

    // Morceau vocal du début à la fin : trouve quand même des candidats propres dans les bornes
    const vocalA = makeCandidateTestMir({ bpm: 112, durationSec: 180, allVocal: true });
    const outVoc = generateOutgoingCandidates(vocalA, 180);
    expect(outVoc.length).toBeGreaterThanOrEqual(1);
    expect(outVoc[0]!.startSec).toBeGreaterThan(20);
  });

  it('gère intro longue et outro courte dans les limites du fichier', () => {
    const shortOutroA = makeCandidateTestMir({
      bpm: 128,
      durationSec: 65,
      instrumentalOnly: true,
      mixOutSec: 52,
    });
    const longIntroB = makeCandidateTestMir({
      bpm: 126,
      durationSec: 220,
      instrumentalOnly: true,
      introStartSec: 4.5,
      mixInSec: 12,
      dropSec: 28,
    });

    const outCands = generateOutgoingCandidates(shortOutroA, 65);
    expect(outCands.every((c) => c.startSec < 63)).toBe(true);

    const inCands = generateIncomingCandidates(longIntroB, 220, 8);
    expect(inCands.every((c) => c.startSec >= 4.5)).toBe(true);
    expect(inCands.some((c) => c.kind === 'mix_in' || c.kind === 'pre_drop')).toBe(true);
  });
});
