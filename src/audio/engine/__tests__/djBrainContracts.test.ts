import { describe, expect, it } from 'vitest';
import type { TransitionPlan } from '../types';

describe('DJ Brain TransitionPlan & DjAction Contracts (Étape 2)', () => {
  it('sérialise un TransitionPlan complet en JSON avec actions ordonnées par temps', () => {
    const plan: TransitionPlan = {
      fromTrackId: 'track-a',
      toTrackId: 'track-b',
      outgoingStartSec: 142.4,
      outgoingEndSec: 174.4,
      incomingStartSec: 16.0,
      incomingEndSec: 48.0,
      startAtSec: 142.4,
      bars: 16,
      durationSec: 32,
      strategy: 'sub_swap_sculpt',
      targetPlaybackRate: 1.018,
      pitchLock: true,
      vocalCollisionProbability: 0.08,
      vocalReport: {
        probability: 0.08,
        verdict: 'safe',
        windows: [],
        explanation: 'Zone vocale propre (risque 8 %).',
      },
      score: {
        tempoCompatibility: 92,
        keyCompatibility: 90,
        phraseCompatibility: 98,
        vocalOverlapScore: 92,
        energyEvolution: 88,
        endingQuality: 80,
        beginningQuality: 85,
        transitionConfidence: 87,
        noveltyScore: 100,
        totalScore: 90.4,
      },
      effects: {
        fromEqLowDb: -12,
        toEqLowDb: -12,
        fromFilterHz: 20,
        toFilterHz: 4200,
        echoSend: 0.42,
        reverbSend: 0.25,
      },
      confidence: 0.87,
      reason: 'Phrase instrumentale de B, sortie de A sans voix, tonalité compatible.',
      explanation: ['Score 90.4/100', 'Zone vocale propre'],
      actions: [
        { type: 'start-deck', deck: 'B', atSec: 142.4 },
        { type: 'set-playback-rate', deck: 'B', value: 1.018, atSec: 142.4 },
        { type: 'set-eq', deck: 'A', lowDb: -12, midDb: 0, highDb: 0, atSec: 156.5 },
        { type: 'set-filter', deck: 'B', mode: 'highpass', hz: 20, q: 0.707, atSec: 159.7 },
        { type: 'set-gain', deck: 'A', value: 0, atSec: 174.4 },
        { type: 'cut-deck', deck: 'A', atSec: 174.4 },
      ],
    };

    const roundTrip = JSON.parse(JSON.stringify(plan)) as TransitionPlan;
    expect(roundTrip.fromTrackId).toBe('track-a');
    expect(roundTrip.toTrackId).toBe('track-b');
    expect(roundTrip.bars).toBe(16);
    expect(roundTrip.durationSec).toBe(32);
    expect(roundTrip.strategy).toBe('sub_swap_sculpt');
    expect(roundTrip.pitchLock).toBe(true);
    expect(roundTrip.vocalCollisionProbability).toBe(0.08);
    expect(roundTrip.confidence).toBe(0.87);
    expect(roundTrip.explanation.length).toBeGreaterThanOrEqual(1);

    for (let i = 1; i < roundTrip.actions.length; i++) {
      expect(roundTrip.actions[i]!.atSec).toBeGreaterThanOrEqual(
        roundTrip.actions[i - 1]!.atSec
      );
    }
  });
});
