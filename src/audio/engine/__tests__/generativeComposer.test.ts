import { describe, expect, it } from 'vitest';
import {
  composeAndAuditionTransition,
  evaluateChoreographyDsp,
} from '../ai/generativeComposer';
import type { FullMirProfile } from '../types';
import type { AlignedPairCandidate } from '../ai/transitionCandidates';

function makeMir(overrides: Partial<FullMirProfile> = {}): FullMirProfile {
  const bpm = 120;
  const barSec = 2;
  const energyCurve = new Array<number>(80).fill(0.72);
  const base: FullMirProfile = {
    bpm,
    bpmConfidence: 0.92,
    firstBeatSec: 0,
    barSec,
    beatGridSec: [],
    downbeatsSec: [],
    barsSec: [],
    phrasesSec: [],
    sections: [
      { label: 'intro', startSec: 0, endSec: 16, avgEnergy: 0.46, vocalDensity: 0.08 },
      { label: 'chorus', startSec: 16, endSec: 100, avgEnergy: 0.76, vocalDensity: 0.22 },
      { label: 'outro', startSec: 100, endSec: 160, avgEnergy: 0.58, vocalDensity: 0.08 },
    ],
    vocals: {
      segments: [
        { barIndex: 0, startSec: 0, endSec: 160, vocalProb: 0.2, dominantClass: 'instrumental' },
      ],
      overallVocalRatio: 0.2,
      dominantVocalClass: 'instrumental',
    },
    loudness: {
      integratedLufs: -14,
      rmsDb: -16,
      peakDb: -1,
      dynamicRangeDb: 8,
      recommendedTrimGain: 1,
    },
    key: 'A minor',
    camelotKey: '8A',
    keyConfidence: 0.9,
    spectralCentroidHz: 1900,
    mfccMean: new Array<number>(13).fill(0),
    chromaMean: new Array<number>(12).fill(1 / 12),
    onsetsSec: [],
    silenceRegions: [],
    energyCurve,
    emotionalEnergy: 0.72,
    danceability: 0.78,
    acousticness: 0.18,
    endingQuality: 0.86,
    beginningQuality: 0.84,
    cues: {
      introStartSec: 0,
      mixInSec: 8,
      dropSec: 16,
      mixOutSec: 104,
      outroEndSec: 160,
    },
  };
  return { ...base, ...overrides };
}

function makePair(incomingKind: AlignedPairCandidate['incomingKind'], incomingStartSec: number): AlignedPairCandidate {
  return {
    outgoingStartSec: 104,
    outgoingEndSec: 116,
    incomingStartSec,
    incomingEndSec: incomingStartSec + 12,
    bars: 8,
    durationSec: 12,
    octaveScale: 1,
    targetPlaybackRate: 1,
    outgoingKind: 'phrase_end',
    incomingKind,
  };
}

describe('Generative transition composer', () => {
  it('auditionne plusieurs variantes puis garde le meilleur résultat de façon déterministe', () => {
    const params = {
      fromMir: makeMir(),
      toMir: makeMir({ spectralCentroidHz: 2800, chromaMean: new Array<number>(12).fill(0.08) }),
      pairs: [makePair('mix_in', 20), makePair('post_silence', 0)],
      fromDurationSec: 160,
      toDurationSec: 160,
      seed: 77,
    };

    const first = composeAndAuditionTransition(params);
    const second = composeAndAuditionTransition(params);

    expect(first.choreography.candidatesEvaluated).toBe(32);
    expect(first.choreography.topAlternatives.length).toBeGreaterThan(0);
    expect(first.pair.incomingKind).toBe('mix_in');
    expect(first.choreography.exitDeckA.reverbPeakSend).toBe(0);
    expect(first.choreography.entryDeckB.reverbBloomSend).toBe(0);
    if (
      first.choreography.handoff.mode === 'space_handoff' ||
      first.choreography.handoff.mode === 'air_pocket_drop' ||
      first.choreography.handoff.mode === 'clean_phrase_handover'
    ) {
      const overlapProgress = Math.max(
        0.05,
        first.choreography.handoff.swapPoint - first.choreography.handoff.crossWidth * 0.5
      );
      const overlap = evaluateChoreographyDsp(overlapProgress, first.choreography);
      expect(overlap.outGain).toBeGreaterThan(0);
      expect(overlap.inGain).toBeGreaterThan(0);
    }
    expect(second.choreography).toEqual(first.choreography);
  });
});
