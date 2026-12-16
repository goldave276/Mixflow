import type { BotTransitionPlan } from '../../types/music';
import type { DeckId, DjAction, TransitionChoreography, TransitionType } from '../engine/types';

/**
 * Contrat réseau canonique du DJ Brain.
 *
 * `src` choisit le plan en temps réel, puis le backend peut l'auditionner ou
 * l'évaluer sans recalculer une seconde transition indépendante.
 */
export interface TransitionPlanContract {
  readonly schema: 'mixflow.transition-plan.v1';
  readonly from_deck: BotTransitionPlan['fromDeck'];
  readonly to_deck: BotTransitionPlan['toDeck'];
  readonly strategy: BotTransitionPlan['strategy'];
  readonly bars: number;
  readonly duration_sec: number;
  readonly outgoing_start_sec: number;
  readonly incoming_start_sec: number;
  readonly target_playback_rate: number;
  readonly echo_delay_sec: number;
  readonly confidence: number | null;
  readonly vocal_collision_probability: number | null;
  readonly reason: string;
  readonly actions: readonly DjAction[];
  readonly choreography?: TransitionChoreography;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function readNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`Réponse IA invalide : transition_plan.${field}`);
  }
  return value;
}

function readString(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`Réponse IA invalide : transition_plan.${field}`);
  }
  return value;
}

const TRANSITION_TYPES: ReadonlySet<string> = new Set([
  'beatmatch_blend', 'eq_transition', 'filter_sweep', 'echo_out', 'reverb_tail',
  'loop_transition', 'wash_out', 'vinyl_brake', 'stutter_drop', 'tempo_bridge',
  'riser_drop', 'rhythmic_gate', 'half_time_drop', 'backspin_cut',
  'sub_swap_sculpt', 'echo_freeze_throw', 'crossfade', 'energy_lift', 'energy_drop',
  'instant_cut', 'intro_skip', 'outro_shorten', 'silence_removal', 'no_transition',
]);

function readBoundedNumber(
  value: unknown,
  field: string,
  min: number,
  max: number
): number {
  const parsed = readNumber(value, field);
  if (parsed < min || parsed > max) {
    throw new Error(`Réponse IA invalide : transition_plan.${field}`);
  }
  return parsed;
}

function parseAction(value: unknown, index: number): DjAction {
  if (!isRecord(value)) {
    throw new Error(`Réponse IA invalide : transition_plan.actions[${index}]`);
  }
  const prefix = `transition_plan.actions[${index}]`;
  const type = value.type;
  const deck = value.deck;
  if (deck !== 'A' && deck !== 'B') throw new Error(`Réponse IA invalide : ${prefix}.deck`);
  const atSec = readBoundedNumber(value.atSec, `${prefix}.atSec`, 0, Number.MAX_SAFE_INTEGER);
  if (type === 'set-gain') {
    return { type, deck, value: readBoundedNumber(value.value, `${prefix}.value`, 0, 1.5), atSec };
  }
  if (type === 'set-eq') {
    return {
      type,
      deck,
      lowDb: readBoundedNumber(value.lowDb, `${prefix}.lowDb`, -36, 36),
      midDb: readBoundedNumber(value.midDb, `${prefix}.midDb`, -36, 36),
      highDb: readBoundedNumber(value.highDb, `${prefix}.highDb`, -36, 36),
      atSec,
    };
  }
  if (type === 'set-filter') {
    if (value.mode !== 'lowpass' && value.mode !== 'highpass') {
      throw new Error(`Réponse IA invalide : ${prefix}.mode`);
    }
    return {
      type,
      deck,
      mode: value.mode,
      hz: readBoundedNumber(value.hz, `${prefix}.hz`, 20, 22050),
      q: readBoundedNumber(value.q, `${prefix}.q`, 0.1, 20),
      atSec,
    };
  }
  if (type === 'set-playback-rate') {
    return { type, deck, value: readBoundedNumber(value.value, `${prefix}.value`, 0.5, 2), atSec };
  }
  if (type === 'set-echo') {
    return {
      type,
      deck,
      send: readBoundedNumber(value.send, `${prefix}.send`, 0, 1),
      delaySec: readBoundedNumber(value.delaySec, `${prefix}.delaySec`, 0, 2),
      atSec,
    };
  }
  if (type === 'set-reverb') {
    return { type, deck, send: readBoundedNumber(value.send, `${prefix}.send`, 0, 1), atSec };
  }
  if (type === 'start-loop') {
    const startSec = readBoundedNumber(value.startSec, `${prefix}.startSec`, 0, Number.MAX_SAFE_INTEGER);
    const endSec = readBoundedNumber(value.endSec, `${prefix}.endSec`, 0, Number.MAX_SAFE_INTEGER);
    if (endSec <= startSec) throw new Error(`Réponse IA invalide : ${prefix}.endSec`);
    return { type, deck, startSec, endSec, atSec };
  }
  if (type === 'start-deck' || type === 'cut-deck') return { type, deck, atSec };
  throw new Error(`Réponse IA invalide : ${prefix}.type`);
}

/** Parse le plan renvoyé par le cerveau Python sans rendre le lecteur dépendant de Pydantic. */
export function parseTransitionPlanContract(
  value: unknown
): TransitionPlanContract | null {
  if (value === undefined || value === null) return null;
  if (!isRecord(value) || value.schema !== 'mixflow.transition-plan.v1') {
    throw new Error('Réponse IA invalide : transition_plan.schema');
  }
  const actions = value.actions;
  if (!Array.isArray(actions)) {
    throw new Error('Réponse IA invalide : transition_plan.actions');
  }
  const fromDeck = value.from_deck === 'A' || value.from_deck === 'B' ? value.from_deck : null;
  const toDeck = value.to_deck === 'A' || value.to_deck === 'B' ? value.to_deck : null;
  if (!fromDeck) throw new Error('Réponse IA invalide : transition_plan.from_deck');
  if (!toDeck) throw new Error('Réponse IA invalide : transition_plan.to_deck');
  if (fromDeck === toDeck) throw new Error('Réponse IA invalide : transition_plan decks identiques');
  const strategy = readString(value.strategy, 'strategy');
  if (!TRANSITION_TYPES.has(strategy)) throw new Error('Réponse IA invalide : transition_plan.strategy');
  return {
    schema: 'mixflow.transition-plan.v1',
    from_deck: fromDeck,
    to_deck: toDeck,
    strategy: strategy as TransitionType,
    bars: readBoundedNumber(value.bars, 'bars', 2, 64),
    duration_sec: readBoundedNumber(value.duration_sec, 'duration_sec', 0.1, 3600),
    outgoing_start_sec: readBoundedNumber(value.outgoing_start_sec, 'outgoing_start_sec', 0, 86400),
    incoming_start_sec: readBoundedNumber(value.incoming_start_sec, 'incoming_start_sec', 0, 86400),
    target_playback_rate: readBoundedNumber(value.target_playback_rate, 'target_playback_rate', 0.5, 2),
    echo_delay_sec: readBoundedNumber(value.echo_delay_sec, 'echo_delay_sec', 0, 2),
    confidence:
      value.confidence === null || value.confidence === undefined
        ? null
        : readBoundedNumber(value.confidence, 'confidence', 0, 1),
    vocal_collision_probability:
      value.vocal_collision_probability === null || value.vocal_collision_probability === undefined
        ? null
        : readBoundedNumber(value.vocal_collision_probability, 'vocal_collision_probability', 0, 1),
    reason: typeof value.reason === 'string' ? value.reason : '',
    actions: actions.map(parseAction),
    ...(isRecord(value.choreography)
      ? { choreography: value.choreography as unknown as TransitionChoreography }
      : {}),
  };
}

/** Adaptation du plan Python vers l'état minimal attendu par le lecteur live. */
export function toBotTransitionPlan(
  plan: TransitionPlanContract,
  fromDeck: BotTransitionPlan['fromDeck'],
  toDeck: BotTransitionPlan['toDeck']
): BotTransitionPlan {
  const runtimeDeckByContractDeck: Record<DeckId, DeckId> = {
    A: fromDeck,
    B: toDeck,
  };
  return {
    fromDeck,
    toDeck,
    strategy: plan.strategy,
    bars: plan.bars,
    durationSec: plan.duration_sec,
    triggerAtSec: plan.outgoing_start_sec,
    entrySec: plan.incoming_start_sec,
    targetPlaybackRate: plan.target_playback_rate,
    echoDelaySec: plan.echo_delay_sec,
    confidence: plan.confidence ?? undefined,
    vocalCollisionProb: plan.vocal_collision_probability ?? undefined,
    reason: plan.reason,
    actions: plan.actions.map((action) => ({
      ...action,
      deck: runtimeDeckByContractDeck[action.deck],
    })),
    isActive: false,
    progress: 0,
  };
}

export function toTransitionPlanContract(
  plan: BotTransitionPlan
): TransitionPlanContract {
  const detailedPlan = plan.plan;
  return {
    schema: 'mixflow.transition-plan.v1',
    from_deck: plan.fromDeck,
    to_deck: plan.toDeck,
    strategy: plan.strategy,
    bars: plan.bars,
    duration_sec: plan.durationSec,
    outgoing_start_sec: detailedPlan?.outgoingStartSec ?? plan.triggerAtSec,
    incoming_start_sec: detailedPlan?.incomingStartSec ?? plan.entrySec ?? 0,
    target_playback_rate: plan.targetPlaybackRate,
    echo_delay_sec: plan.echoDelaySec,
    confidence: plan.confidence ?? null,
    vocal_collision_probability: plan.vocalCollisionProb ?? null,
    reason: plan.reason,
    actions: plan.actions ?? detailedPlan?.actions ?? [],
    ...(plan.choreography || detailedPlan?.choreography
      ? { choreography: plan.choreography ?? detailedPlan?.choreography }
      : {}),
  };
}
