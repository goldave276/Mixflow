import { computeCamelotCompatibility } from '../mir/harmony';
import { computeOctaveFoldedMatch } from './transitionScorer';
import type { BotTransitionPlan, TrackAnalysis } from '../../../types/music';

export type FeedbackRating = 'good' | 'bad';

export type FeedbackTag =
  | 'wrong_strategy'
  | 'too_simple'
  | 'vocal_clash'
  | 'bad_bpm_sync_out'
  | 'trigger_a_early'
  | 'trigger_a_late'
  | 'entry_b_early'
  | 'entry_b_late'
  | 'window_too_short'
  | 'window_too_long'
  | 'bad_transition_start'
  | 'bad_transition_end'
  | 'bad_window'
  | 'bad_trigger_a'
  | 'bad_entry_b'
  | 'too_fast'
  | 'bad_timing';

export const ACTIVE_FEEDBACK_TAGS: readonly FeedbackTag[] = [
  'wrong_strategy',
  'too_simple',
  'vocal_clash',
  'bad_bpm_sync_out',
  'trigger_a_early',
  'trigger_a_late',
  'entry_b_early',
  'entry_b_late',
  'window_too_short',
  'window_too_long',
  'bad_transition_start',
  'bad_transition_end',
];

export const FEEDBACK_TAG_LABELS: Readonly<Record<FeedbackTag, string>> = {
  wrong_strategy: 'Stratégie',
  too_simple: 'Transition trop simple',
  vocal_clash: 'Collision vocale',
  bad_bpm_sync_out: 'Mauvaise synchro BPM sortie',
  trigger_a_early: 'A trop tôt',
  trigger_a_late: 'A trop tard',
  entry_b_early: 'B trop tôt',
  entry_b_late: 'B trop tard',
  window_too_short: 'Fenêtre courte',
  window_too_long: 'Fenêtre longue',
  bad_transition_start: 'Début mauvais',
  bad_transition_end: 'Fin mauvaise',
  bad_window: 'Fenêtre / durée',
  bad_trigger_a: 'Déclenchement A',
  bad_entry_b: 'Début B',
  too_fast: 'Trop rapide / brutal',
  bad_timing: 'Mauvais moment',
};

export interface TransitionFeatureVector {
  readonly fromBpm: number;
  readonly toBpm: number;
  readonly diffRatio: number;
  readonly octaveScale: 0.5 | 1 | 2;
  readonly camelotCompat: number;
  readonly fromEnergy: number;
  readonly toEnergy: number;
  readonly energyDelta: number;
  readonly fromVocalRatio: number;
  readonly toVocalRatio: number;
  readonly vocalCollisionProb: number;
  readonly acousticAvg: number;
  readonly danceAvg: number;
  readonly dynamicAvg: number;
  readonly fromDurationSec: number;
  readonly toDurationSec: number;
}

export interface TransitionDecisionSnapshot {
  readonly strategy: BotTransitionPlan['strategy'];
  readonly bars: number;
  readonly durationSec: number;
  readonly triggerAtSec: number;
  readonly triggerFraction: number;
  readonly entrySec: number;
  readonly targetPlaybackRate: number;
  readonly heuristicScore: number;
  readonly heuristicConfidence: number;
  readonly hasLoop: boolean;
}

export interface CompletedTransitionContext {
  readonly transitionId: string;
  readonly completedAt: string;
  readonly fromLabel: string;
  readonly toLabel: string;
  readonly features: TransitionFeatureVector;
  readonly decision: TransitionDecisionSnapshot;
}

export interface TransitionFeedbackRecord {
  readonly schema: 'mixflow.transition-feedback.v1';
  readonly id: string;
  readonly recordedAt: string;
  readonly fromLabel: string;
  readonly toLabel: string;
  readonly rating: FeedbackRating;
  readonly tags: readonly FeedbackTag[];
  readonly features: TransitionFeatureVector;
  readonly decision: TransitionDecisionSnapshot;
}

export interface DatasetSummary {
  readonly total: number;
  readonly goodCount: number;
  readonly badCount: number;
  readonly goodRatePct: number;
  readonly readyForTraining: boolean;
  readonly minTargetSamples: number;
}

const STORAGE_KEY = 'mixflow.ai-feedback.v1';
const MAX_STORED_RECORDS = 500;
export const MIN_TRAINING_SAMPLES = 150;
export const MIN_TRAINING_NEGATIVE_SAMPLES = 30;

function round3(value: number): number {
  return Number((Number.isFinite(value) ? value : 0).toFixed(3));
}

export function extractTransitionContext(params: {
  readonly transitionId: string;
  readonly fromLabel: string;
  readonly toLabel: string;
  readonly fromDurationSec: number;
  readonly toDurationSec: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
  readonly plan: BotTransitionPlan;
}): CompletedTransitionContext {
  const {
    transitionId,
    fromLabel,
    toLabel,
    fromDurationSec,
    toDurationSec,
    fromAnalysis,
    toAnalysis,
    plan,
  } = params;

  const fromBpm = fromAnalysis?.bpm ?? 120;
  const toBpm = toAnalysis?.bpm ?? 120;
  const { diffRatio, octaveScale } = computeOctaveFoldedMatch(fromBpm, toBpm);
  const camelotCompat = computeCamelotCompatibility(
    fromAnalysis?.camelotKey ?? '8A',
    toAnalysis?.camelotKey ?? '8A'
  );

  const fromEnergy = fromAnalysis?.mir?.emotionalEnergy ?? 0.6;
  const toEnergy = toAnalysis?.mir?.emotionalEnergy ?? 0.6;
  const fromVocalRatio = fromAnalysis?.mir?.vocals.overallVocalRatio ?? 0.4;
  const toVocalRatio = toAnalysis?.mir?.vocals.overallVocalRatio ?? 0.4;
  const acousticAvg =
    ((fromAnalysis?.mir?.acousticness ?? 0.25) +
      (toAnalysis?.mir?.acousticness ?? 0.25)) /
    2;
  const danceAvg =
    ((fromAnalysis?.mir?.danceability ?? 0.7) +
      (toAnalysis?.mir?.danceability ?? 0.7)) /
    2;
  const dynamicAvg =
    ((fromAnalysis?.mir?.loudness.dynamicRangeDb ?? 7) +
      (toAnalysis?.mir?.loudness.dynamicRangeDb ?? 7)) /
    2;

  const safeFromDur = Math.max(1, fromDurationSec);

  return {
    transitionId,
    completedAt: new Date().toISOString(),
    fromLabel,
    toLabel,
    features: {
      fromBpm: round3(fromBpm),
      toBpm: round3(toBpm),
      diffRatio: round3(diffRatio),
      octaveScale,
      camelotCompat: round3(camelotCompat),
      fromEnergy: round3(fromEnergy),
      toEnergy: round3(toEnergy),
      energyDelta: round3(toEnergy - fromEnergy),
      fromVocalRatio: round3(fromVocalRatio),
      toVocalRatio: round3(toVocalRatio),
      vocalCollisionProb: round3(plan.vocalCollisionProb ?? 0),
      acousticAvg: round3(acousticAvg),
      danceAvg: round3(danceAvg),
      dynamicAvg: round3(dynamicAvg),
      fromDurationSec: round3(fromDurationSec),
      toDurationSec: round3(toDurationSec),
    },
    decision: {
      strategy: plan.strategy,
      bars: plan.bars,
      durationSec: round3(plan.durationSec),
      triggerAtSec: round3(plan.triggerAtSec),
      triggerFraction: round3(plan.triggerAtSec / safeFromDur),
      entrySec: round3(plan.entrySec ?? 0),
      targetPlaybackRate: Number(plan.targetPlaybackRate.toFixed(4)),
      heuristicScore: round3(plan.score?.totalScore ?? 0),
      heuristicConfidence: round3(plan.confidence ?? 0),
      hasLoop: Boolean(plan.loopWindow),
    },
  };
}

export function createFeedbackRecord(
  context: CompletedTransitionContext,
  rating: FeedbackRating,
  tags: readonly FeedbackTag[] = []
): TransitionFeedbackRecord {
  return {
    schema: 'mixflow.transition-feedback.v1',
    id: context.transitionId,
    recordedAt: new Date().toISOString(),
    fromLabel: context.fromLabel,
    toLabel: context.toLabel,
    rating,
    tags: rating === 'good' ? [] : Array.from(new Set(tags)),
    features: context.features,
    decision: context.decision,
  };
}

export function appendFeedbackRecord(
  existing: readonly TransitionFeedbackRecord[],
  next: TransitionFeedbackRecord
): readonly TransitionFeedbackRecord[] {
  const withoutDuplicate = existing.filter((r) => r.id !== next.id);
  const merged = [...withoutDuplicate, next];
  if (merged.length <= MAX_STORED_RECORDS) return merged;
  return merged.slice(merged.length - MAX_STORED_RECORDS);
}

export function computeDatasetSummary(
  records: readonly TransitionFeedbackRecord[]
): DatasetSummary {
  const total = records.length;
  let goodCount = 0;
  let badCount = 0;
  for (const r of records) {
    if (r.rating === 'good') goodCount++;
    else badCount++;
  }
  const goodRatePct = total > 0 ? Math.round((goodCount / total) * 100) : 0;
  const readyForTraining =
    total >= MIN_TRAINING_SAMPLES && badCount >= MIN_TRAINING_NEGATIVE_SAMPLES;
  return {
    total,
    goodCount,
    badCount,
    goodRatePct,
    readyForTraining,
    minTargetSamples: MIN_TRAINING_SAMPLES,
  };
}

export function serializeDatasetToJsonl(
  records: readonly TransitionFeedbackRecord[]
): string {
  return records.map((r) => JSON.stringify(r)).join('\n');
}

export function parseFeedbackRecords(
  raw: string | null
): readonly TransitionFeedbackRecord[] {
  if (!raw) return [];
  try {
    const data: unknown = JSON.parse(raw);
    if (!Array.isArray(data)) return [];
    const valid: TransitionFeedbackRecord[] = [];
    for (const item of data) {
      if (typeof item !== 'object' || item === null) continue;
      const rec = item as Record<string, unknown>;
      if (
        rec.schema === 'mixflow.transition-feedback.v1' &&
        typeof rec.id === 'string' &&
        (rec.rating === 'good' || rec.rating === 'bad') &&
        typeof rec.features === 'object' &&
        rec.features !== null &&
        typeof rec.decision === 'object' &&
        rec.decision !== null
      ) {
        valid.push(item as TransitionFeedbackRecord);
      }
    }
    return valid;
  } catch {
    return [];
  }
}

/** Parse plusieurs exports JSONL sans faire confiance à l'ordre des fichiers. */
export function parseFeedbackJsonl(raw: string): readonly TransitionFeedbackRecord[] {
  const parsed: unknown[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      parsed.push(JSON.parse(trimmed) as unknown);
    } catch {
      // Une ligne invalide ne doit pas empêcher l'import du reste du dataset.
    }
  }
  return parseFeedbackRecords(JSON.stringify(parsed));
}

export function mergeFeedbackRecords(
  existing: readonly TransitionFeedbackRecord[],
  imported: readonly TransitionFeedbackRecord[]
): readonly TransitionFeedbackRecord[] {
  return imported.reduce(
    (records, record) => appendFeedbackRecord(records, record),
    existing
  );
}

export function loadFeedbackRecords(): readonly TransitionFeedbackRecord[] {
  try {
    return parseFeedbackRecords(globalThis.localStorage?.getItem(STORAGE_KEY) ?? null);
  } catch {
    return [];
  }
}

export function saveFeedbackRecords(
  records: readonly TransitionFeedbackRecord[]
): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(records));
  } catch {
    // Quota localStorage plein ou navigation privée : ne pas bloquer l'audio
  }
}
