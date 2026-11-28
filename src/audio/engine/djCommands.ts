import { evaluateChoreographyDsp } from './ai/generativeComposer';
import { computeDspAutomation } from './ai/transitionCurves';
import type {
  CreativeRecipe,
  DeckId,
  DjAction,
  DjEffectSummary,
  LoopWindow,
  TransitionChoreography,
  TransitionType,
} from './types';

export const DJ_COMMAND_LIMITS = {
  gainMin: 0,
  gainMax: 1,
  eqMinDb: -18,
  eqMaxDb: 6,
  filterMinHz: 20,
  filterMaxHz: 20000,
  filterMinQ: 0.7,
  filterMaxQ: 6.0,
  beatmatchRateMin: 0.94,
  beatmatchRateMax: 1.06,
  creativeRateMin: 0.5,
  creativeRateMax: 2.5,
  echoSendMin: 0,
  echoSendMax: 0.85,
  echoFeedbackMin: 0,
  echoFeedbackMax: 0.76,
  echoDelayMinSec: 0.1,
  echoDelayMaxSec: 0.85,
  reverbSendMin: 0,
  reverbSendMax: 0.85,
} as const;

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  return Math.max(min, Math.min(max, v));
}

function round3(v: number): number {
  return Number(clamp(v, -1e6, 1e6).toFixed(3));
}

export function clampDjAction(action: DjAction, beatmatchStrict = false): DjAction {
  const atSec = Math.max(0, round3(action.atSec));
  switch (action.type) {
    case 'set-gain':
      return {
        ...action,
        atSec,
        value: Number(
          clamp(action.value, DJ_COMMAND_LIMITS.gainMin, DJ_COMMAND_LIMITS.gainMax).toFixed(4)
        ),
      };
    case 'set-eq':
      return {
        ...action,
        atSec,
        lowDb: Number(
          clamp(action.lowDb, DJ_COMMAND_LIMITS.eqMinDb, DJ_COMMAND_LIMITS.eqMaxDb).toFixed(2)
        ),
        midDb: Number(
          clamp(action.midDb, DJ_COMMAND_LIMITS.eqMinDb, DJ_COMMAND_LIMITS.eqMaxDb).toFixed(2)
        ),
        highDb: Number(
          clamp(action.highDb, DJ_COMMAND_LIMITS.eqMinDb, DJ_COMMAND_LIMITS.eqMaxDb).toFixed(2)
        ),
      };
    case 'set-filter':
      return {
        ...action,
        atSec,
        hz: Number(
          clamp(action.hz, DJ_COMMAND_LIMITS.filterMinHz, DJ_COMMAND_LIMITS.filterMaxHz).toFixed(1)
        ),
        q: Number(
          clamp(action.q, DJ_COMMAND_LIMITS.filterMinQ, DJ_COMMAND_LIMITS.filterMaxQ).toFixed(2)
        ),
      };
    case 'set-playback-rate': {
      const minRate = beatmatchStrict
        ? DJ_COMMAND_LIMITS.beatmatchRateMin
        : DJ_COMMAND_LIMITS.creativeRateMin;
      const maxRate = beatmatchStrict
        ? DJ_COMMAND_LIMITS.beatmatchRateMax
        : DJ_COMMAND_LIMITS.creativeRateMax;
      return {
        ...action,
        atSec,
        value: Number(clamp(action.value, minRate, maxRate).toFixed(4)),
      };
    }
    case 'set-echo':
      return {
        ...action,
        atSec,
        send: Number(
          clamp(action.send, DJ_COMMAND_LIMITS.echoSendMin, DJ_COMMAND_LIMITS.echoSendMax).toFixed(3)
        ),
        delaySec: Number(
          clamp(
            action.delaySec,
            DJ_COMMAND_LIMITS.echoDelayMinSec,
            DJ_COMMAND_LIMITS.echoDelayMaxSec
          ).toFixed(4)
        ),
      };
    case 'set-reverb':
      return {
        ...action,
        atSec,
        send: Number(
          clamp(
            action.send,
            DJ_COMMAND_LIMITS.reverbSendMin,
            DJ_COMMAND_LIMITS.reverbSendMax
          ).toFixed(3)
        ),
      };
    case 'start-loop': {
      const startSec = Math.max(0, round3(action.startSec));
      const endSec = Math.max(startSec + 0.24, round3(action.endSec));
      return {
        ...action,
        atSec,
        startSec,
        endSec,
      };
    }
    case 'start-deck':
    case 'cut-deck':
      return {
        ...action,
        atSec,
      };
  }
}

export function sortAndValidateActions(
  actions: readonly DjAction[],
  beatmatchStrict = false
): readonly DjAction[] {
  return actions
    .map((a, idx) => ({ action: clampDjAction(a, beatmatchStrict), idx }))
    .sort((a, b) => a.action.atSec - b.action.atSec || a.idx - b.idx)
    .map((entry) => entry.action);
}

export interface BuildScheduledDjActionsParams {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly strategy: TransitionType;
  readonly startAtSec: number;
  readonly durationSec: number;
  readonly targetPlaybackRate: number;
  readonly echoDelaySec: number;
  readonly vocalCollisionProb: number;
  readonly deferredStartProgress: number;
  readonly loopWindow?: LoopWindow;
  readonly recipe?: CreativeRecipe;
  readonly choreography?: TransitionChoreography;
  readonly steps?: number;
}

/**
 * Traduit une stratégie et une durée en séquence chronologique de `DjAction` bornées,
 * indépendante de React et directement vérifiable/exécutable.
 */
export function buildScheduledDjActions(
  params: BuildScheduledDjActionsParams
): readonly DjAction[] {
  const {
    fromDeck,
    toDeck,
    strategy,
    startAtSec,
    durationSec,
    targetPlaybackRate,
    echoDelaySec,
    vocalCollisionProb,
    deferredStartProgress,
    loopWindow,
    recipe,
    choreography,
    steps = 4,
  } = params;

  const safeStart = Math.max(0, round3(startAtSec));
  const safeDur = Math.max(0.4, round3(durationSec));
  const safeEnd = round3(safeStart + safeDur);
  const actions: DjAction[] = [];

  const toStartAt = round3(safeStart + clamp(deferredStartProgress, 0, 0.95) * safeDur);
  actions.push({ type: 'start-deck', deck: toDeck, atSec: toStartAt });

  if (targetPlaybackRate !== 1) {
    actions.push({
      type: 'set-playback-rate',
      deck: toDeck,
      value: targetPlaybackRate,
      atSec: toStartAt,
    });
  }

  if (loopWindow && loopWindow.endSec > loopWindow.startSec + 0.2) {
    actions.push({
      type: 'start-loop',
      deck: fromDeck,
      startSec: loopWindow.startSec,
      endSec: loopWindow.endSec,
      atSec: safeStart,
    });
  }

  const numSteps = Math.max(2, Math.min(8, Math.round(steps)));
  for (let i = 0; i <= numSteps; i++) {
    const p = i / numSteps;
    const atSec = round3(safeStart + p * safeDur);
    const pt = choreography
      ? evaluateChoreographyDsp(p, choreography, vocalCollisionProb)
      : computeDspAutomation(p, strategy, vocalCollisionProb, recipe);

    actions.push(
      { type: 'set-gain', deck: fromDeck, value: pt.outGain, atSec },
      { type: 'set-gain', deck: toDeck, value: pt.inGain, atSec },
      {
        type: 'set-eq',
        deck: fromDeck,
        lowDb: pt.outLowDb,
        midDb: pt.outMidDb,
        highDb: pt.outHighDb,
        atSec,
      },
      {
        type: 'set-eq',
        deck: toDeck,
        lowDb: pt.inLowDb,
        midDb: pt.inMidDb,
        highDb: pt.inHighDb,
        atSec,
      },
      {
        type: 'set-filter',
        deck: fromDeck,
        mode: pt.outLpfHz < 19000 ? 'lowpass' : 'highpass',
        hz: pt.outLpfHz < 19000 ? pt.outLpfHz : pt.outHpfHz,
        q: pt.outFilterQ,
        atSec,
      },
      {
        type: 'set-filter',
        deck: toDeck,
        mode: pt.inLpfHz < 19000 ? 'lowpass' : 'highpass',
        hz: pt.inLpfHz < 19000 ? pt.inLpfHz : pt.inHpfHz,
        q: pt.inFilterQ,
        atSec,
      }
    );

    if (pt.outEchoSend > 0.01) {
      actions.push({
        type: 'set-echo',
        deck: fromDeck,
        send: pt.outEchoSend,
        delaySec: echoDelaySec,
        atSec,
      });
    }
    if (pt.outReverbSend > 0.01) {
      actions.push({
        type: 'set-reverb',
        deck: fromDeck,
        send: pt.outReverbSend,
        atSec,
      });
    }
    if (pt.outRateMultiplier !== 1) {
      actions.push({
        type: 'set-playback-rate',
        deck: fromDeck,
        value: pt.outRateMultiplier,
        atSec,
      });
    }
  }

  actions.push(
    { type: 'set-playback-rate', deck: toDeck, value: 1, atSec: safeEnd },
    { type: 'cut-deck', deck: fromDeck, atSec: safeEnd }
  );

  return sortAndValidateActions(actions, false);
}

/**
 * Résume les réglages d'effets principaux de la stratégie (à mi-transition) pour diagnostic JSON.
 */
export function summarizePlanEffects(
  strategy: TransitionType,
  vocalCollisionProb: number,
  recipe?: CreativeRecipe,
  choreography?: TransitionChoreography
): DjEffectSummary {
  const mid = choreography
    ? evaluateChoreographyDsp(0.45, choreography, vocalCollisionProb)
    : computeDspAutomation(0.45, strategy, vocalCollisionProb, recipe);
  return {
    fromEqLowDb: mid.outLowDb,
    toEqLowDb: mid.inLowDb,
    fromFilterHz: mid.outLpfHz < 19000 ? mid.outLpfHz : mid.outHpfHz,
    toFilterHz: mid.inLpfHz < 19000 ? mid.inLpfHz : mid.inHpfHz,
    echoSend: Number(clamp(mid.outEchoSend, 0, DJ_COMMAND_LIMITS.echoSendMax).toFixed(3)),
    reverbSend: Number(
      clamp(mid.outReverbSend, 0, DJ_COMMAND_LIMITS.reverbSendMax).toFixed(3)
    ),
  };
}

/**
 * Actions d'arrêt d'urgence ou d'annulation remettant les deux platines dans un état sûr connu.
 */
export function buildEmergencyResetActions(
  fromDeck: DeckId,
  toDeck: DeckId,
  atSec = 0
): readonly DjAction[] {
  const t = Math.max(0, round3(atSec));
  return sortAndValidateActions([
    { type: 'cut-deck', deck: toDeck, atSec: t },
    { type: 'set-gain', deck: fromDeck, value: 1, atSec: t },
    { type: 'set-gain', deck: toDeck, value: 0, atSec: t },
    { type: 'set-eq', deck: fromDeck, lowDb: 0, midDb: 0, highDb: 0, atSec: t },
    { type: 'set-eq', deck: toDeck, lowDb: 0, midDb: 0, highDb: 0, atSec: t },
    { type: 'set-filter', deck: fromDeck, mode: 'highpass', hz: 20, q: 0.707, atSec: t },
    { type: 'set-filter', deck: toDeck, mode: 'lowpass', hz: 20000, q: 0.707, atSec: t },
    { type: 'set-echo', deck: fromDeck, send: 0, delaySec: 0.25, atSec: t },
    { type: 'set-echo', deck: toDeck, send: 0, delaySec: 0.25, atSec: t },
    { type: 'set-reverb', deck: fromDeck, send: 0, atSec: t },
    { type: 'set-reverb', deck: toDeck, send: 0, atSec: t },
    { type: 'set-playback-rate', deck: fromDeck, value: 1, atSec: t },
    { type: 'set-playback-rate', deck: toDeck, value: 1, atSec: t },
  ]);
}
