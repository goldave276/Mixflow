import { describe, expect, it } from 'vitest';
import {
  buildEmergencyResetActions,
  buildScheduledDjActions,
  clampDjAction,
  DJ_COMMAND_LIMITS,
  sortAndValidateActions,
  summarizePlanEffects,
} from '../djCommands';

describe('Safe DJ Command Layer (Étape 3)', () => {
  it('borne strictement gains, EQ, filtres, Q, echo et playbackRate', () => {
    const clampedGain = clampDjAction({ type: 'set-gain', deck: 'A', value: 4.5, atSec: -3 });
    expect(clampedGain.atSec).toBe(0);
    if (clampedGain.type === 'set-gain') {
      expect(clampedGain.value).toBe(DJ_COMMAND_LIMITS.gainMax);
    }

    const clampedEq = clampDjAction({
      type: 'set-eq',
      deck: 'B',
      lowDb: -45,
      midDb: 22,
      highDb: Number.NaN,
      atSec: 10,
    });
    if (clampedEq.type === 'set-eq') {
      expect(clampedEq.lowDb).toBe(DJ_COMMAND_LIMITS.eqMinDb);
      expect(clampedEq.midDb).toBe(DJ_COMMAND_LIMITS.eqMaxDb);
      expect(clampedEq.highDb).toBe(DJ_COMMAND_LIMITS.eqMinDb);
    }

    const clampedFilter = clampDjAction({
      type: 'set-filter',
      deck: 'A',
      mode: 'highpass',
      hz: 50000,
      q: 25,
      atSec: 2,
    });
    if (clampedFilter.type === 'set-filter') {
      expect(clampedFilter.hz).toBe(DJ_COMMAND_LIMITS.filterMaxHz);
      expect(clampedFilter.q).toBe(DJ_COMMAND_LIMITS.filterMaxQ);
    }

    const strictRate = clampDjAction(
      { type: 'set-playback-rate', deck: 'B', value: 1.5, atSec: 1 },
      true
    );
    if (strictRate.type === 'set-playback-rate') {
      expect(strictRate.value).toBe(DJ_COMMAND_LIMITS.beatmatchRateMax);
    }
  });

  it('trie chronologiquement les actions et génère des commandes sûres sans NaN', () => {
    const unordered = sortAndValidateActions([
      { type: 'cut-deck', deck: 'A', atSec: 120 },
      { type: 'start-deck', deck: 'B', atSec: 108 },
      { type: 'set-gain', deck: 'B', value: 0.75, atSec: 112 },
    ]);
    expect(unordered.map((a) => a.atSec)).toEqual([108, 112, 120]);

    const actions = buildScheduledDjActions({
      fromDeck: 'A',
      toDeck: 'B',
      strategy: 'wash_out',
      startAtSec: 110,
      durationSec: 10,
      targetPlaybackRate: 1.02,
      echoDelaySec: 0.25,
      vocalCollisionProb: 0.4,
      deferredStartProgress: 0.48,
      loopWindow: { startSec: 108, endSec: 110 },
    });

    expect(actions.length).toBeGreaterThan(15);
    expect(actions[0]?.atSec).toBe(110);
    expect(actions[actions.length - 1]?.type).toBe('cut-deck');
    for (let i = 1; i < actions.length; i++) {
      expect(actions[i]!.atSec).toBeGreaterThanOrEqual(actions[i - 1]!.atSec);
    }

    const summary = summarizePlanEffects('sub_swap_sculpt', 0.25);
    expect(summary.toEqLowDb).toBeLessThan(0);
    expect(summary.toFilterHz).toBeLessThanOrEqual(DJ_COMMAND_LIMITS.filterMaxHz);
  });

  it('génère des actions d arrêt d urgence réinitialisant gains, EQ, filtres et vitesses', () => {
    expect(DJ_COMMAND_LIMITS.creativeRateMin).toBe(0.5);
    expect(DJ_COMMAND_LIMITS.creativeRateMax).toBe(2.5);

    const reset = buildEmergencyResetActions('A', 'B', 114.5);
    expect(reset[0]).toEqual({ type: 'cut-deck', deck: 'B', atSec: 114.5 });
    const rates = reset.filter((a) => a.type === 'set-playback-rate');
    expect(rates).toHaveLength(2);
    for (const r of rates) {
      if (r.type === 'set-playback-rate') expect(r.value).toBe(1);
    }
  });
});
