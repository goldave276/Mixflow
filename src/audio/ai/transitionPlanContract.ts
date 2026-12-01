import type { BotTransitionPlan } from '../../types/music';
import type { DjAction, TransitionChoreography } from '../engine/types';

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

/** Parse le plan renvoyé par le cerveau Python sans rendre le lecteur dépendant de Pydantic. */
export function parseTransitionPlanContract(
  value: unknown
): TransitionPlanContract | null {
  if (value === undefined || value === null) return null;
  if (!isRecord(value) || value.schema !== 'mixflow.transition-plan.v1') {
    throw new Error('Réponse IA invalide : transition_plan.schema');
  }
  const actions = value.actions;
  if (!Array.isArray(actions) || actions.some((action) => !isRecord(action))) {
    throw new Error('Réponse IA invalide : transition_plan.actions');
  }
  return {
    schema: 'mixflow.transition-plan.v1',
    from_deck: value.from_deck === 'A' || value.from_deck === 'B' ? value.from_deck : (() => { throw new Error('Réponse IA invalide : transition_plan.from_deck'); })(),
    to_deck: value.to_deck === 'A' || value.to_deck === 'B' ? value.to_deck : (() => { throw new Error('Réponse IA invalide : transition_plan.to_deck'); })(),
    strategy: readString(value.strategy, 'strategy') as BotTransitionPlan['strategy'],
    bars: readNumber(value.bars, 'bars'),
    duration_sec: readNumber(value.duration_sec, 'duration_sec'),
    outgoing_start_sec: readNumber(value.outgoing_start_sec, 'outgoing_start_sec'),
    incoming_start_sec: readNumber(value.incoming_start_sec, 'incoming_start_sec'),
    target_playback_rate: readNumber(value.target_playback_rate, 'target_playback_rate'),
    echo_delay_sec: readNumber(value.echo_delay_sec, 'echo_delay_sec'),
    confidence:
      value.confidence === null || value.confidence === undefined
        ? null
        : readNumber(value.confidence, 'confidence'),
    vocal_collision_probability:
      value.vocal_collision_probability === null || value.vocal_collision_probability === undefined
        ? null
        : readNumber(value.vocal_collision_probability, 'vocal_collision_probability'),
    reason: typeof value.reason === 'string' ? value.reason : '',
    actions: actions as readonly DjAction[],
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
    actions: detailedPlan?.actions ?? [],
    ...(plan.choreography || detailedPlan?.choreography
      ? { choreography: plan.choreography ?? detailedPlan?.choreography }
      : {}),
  };
}
