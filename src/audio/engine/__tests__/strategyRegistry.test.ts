import { describe, expect, it } from 'vitest';
import {
  ALL_REGISTERED_STRATEGIES,
  getEligibleStrategies,
  getStrategySpec,
  STRATEGY_REGISTRY,
} from '../ai/strategyRegistry';
import type { TransitionType } from '../types';

const EXPECTED_24_TYPES: readonly TransitionType[] = [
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

describe('DJ Strategy Registry (Étape 6)', () => {
  it('enregistre les 24 stratégies dans les 7 familles avec buildActions chronologique sans NaN', () => {
    expect(ALL_REGISTERED_STRATEGIES).toHaveLength(24);
    for (const type of EXPECTED_24_TYPES) {
      const spec = STRATEGY_REGISTRY[type];
      expect(spec).toBeDefined();
      expect(spec.name).toBe(type);

      const actions = spec.buildActions({
        fromDeck: 'A',
        toDeck: 'B',
        startAtSec: 120,
        durationSec: 12,
        targetPlaybackRate: 1.02,
        echoDelaySec: 0.25,
        vocalCollisionProb: 0.35,
        deferredStartProgress: spec.isCleanCut ? 0.5 : 0,
      });

      expect(actions.length).toBeGreaterThanOrEqual(4);
      for (let i = 1; i < actions.length; i++) {
        expect(Number.isFinite(actions[i]!.atSec)).toBe(true);
        expect(actions[i]!.atSec).toBeGreaterThanOrEqual(actions[i - 1]!.atSec);
      }
    }
  });

  it('filtre correctement getEligibleStrategies selon le contexte BPM/voix/acoustique', () => {
    const farBpmVocal = getEligibleStrategies({
      diffRatio: 0.28,
      vocalRisk: 0.72,
      energyDelta: 0.05,
      acousticAvg: 0.25,
      danceAvg: 0.75,
      dynamicAvg: 7,
      camelotCompat: 0.5,
      fromDurationSec: 200,
      hasCleanLoop: false,
    }).map((s) => s.name);

    expect(farBpmVocal).not.toContain('beatmatch_blend');
    expect(farBpmVocal).not.toContain('eq_transition');
    expect(farBpmVocal).not.toContain('riser_drop');
    expect(farBpmVocal).not.toContain('backspin_cut');
    expect(farBpmVocal).not.toContain('reverb_tail');
    expect(farBpmVocal).toContain('echo_out');
    expect(farBpmVocal).toContain('instant_cut');

    const energyLiftClub = getEligibleStrategies({
      diffRatio: 0.2,
      vocalRisk: 0.3,
      energyDelta: 0.22,
      acousticAvg: 0.2,
      danceAvg: 0.72,
      dynamicAvg: 7,
      camelotCompat: 0.8,
      fromDurationSec: 200,
      hasCleanLoop: false,
    }).map((s) => s.name);
    expect(energyLiftClub).toContain('riser_drop');
    expect(energyLiftClub).toContain('backspin_cut');
    expect(energyLiftClub).toContain('stutter_drop');

    const classical = getStrategySpec('no_transition');
    expect(
      classical.preconditions({
        diffRatio: 0.3,
        vocalRisk: 0.05,
        energyDelta: 0,
        acousticAvg: 0.88,
        danceAvg: 0.2,
        dynamicAvg: 15,
        camelotCompat: 0.5,
        fromDurationSec: 240,
        hasCleanLoop: true,
      })
    ).toBe(true);
  });
});
