import { describe, expect, it } from 'vitest';
import { ANALYSIS_VERSION } from '../../analysisVersion';
import type { BotTransitionPlan, TrackAnalysis } from '../../../types/music';
import {
  ACTIVE_FEEDBACK_TAGS,
  appendFeedbackRecord,
  computeDatasetSummary,
  createFeedbackRecord,
  extractTransitionContext,
  getDjFeedbackAssessment,
  MIN_TRAINING_NEGATIVE_SAMPLES,
  MIN_TRAINING_SAMPLES,
  parseFeedbackRecords,
  serializeDatasetToJsonl,
} from '../ai/feedbackDataset';

function makeTrack(bpm: number, camelotKey: string): TrackAnalysis {
  return {
    analysisVersion: ANALYSIS_VERSION,
    bpm,
    confidence: 0.9,
    firstBeatSec: 0,
    barSec: (60 / bpm) * 4,
    camelotKey,
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      mixInSec: 4,
      dropSec: 16,
      mixOutSec: 120,
      outroEndSec: 180,
    },
    waveformPeaks: [],
    lowPeaks: [],
    highPeaks: [],
  };
}

const SAMPLE_PLAN: BotTransitionPlan = {
  fromDeck: 'A',
  toDeck: 'B',
  strategy: 'beatmatch_blend',
  bars: 8,
  durationSec: 16,
  triggerAtSec: 112,
  entrySec: 8,
  targetPlaybackRate: 0.9836,
  echoDelaySec: 0.25,
  confidence: 0.84,
  vocalCollisionProb: 0.22,
  isActive: false,
  progress: 1,
  reason: 'Mix harmonique',
};

describe('feedbackDataset — Phase 8.1 collecte & métriques', () => {
  it('extrait un vecteur de 16 features MIR anonymisées et sérialise en JSONL valide', () => {
    const ctx = extractTransitionContext({
      transitionId: 'tr_1',
      fromLabel: 'Track A',
      toLabel: 'Track B',
      fromDurationSec: 180,
      toDurationSec: 200,
      fromAnalysis: makeTrack(120, '8A'),
      toAnalysis: makeTrack(122, '9A'),
      plan: SAMPLE_PLAN,
    });

    expect(ctx.features.fromBpm).toBe(120);
    expect(ctx.features.toBpm).toBe(122);
    expect(ctx.features.camelotCompat).toBe(0.9);
    expect(ctx.decision.triggerFraction).toBeCloseTo(112 / 180, 2);

    const bad = createFeedbackRecord(ctx, 'bad', [
      'vocal_clash',
      'vocal_clash',
      'too_simple',
      'bad_bpm_sync_out',
      'trigger_a_early',
      'trigger_a_late',
      'entry_b_early',
      'entry_b_late',
      'window_too_short',
      'window_too_long',
      'bad_transition_start',
      'bad_transition_end',
      'wrong_strategy',
    ]);
    expect(bad.tags).toEqual([
      'vocal_clash',
      'too_simple',
      'bad_bpm_sync_out',
      'trigger_a_early',
      'trigger_a_late',
      'entry_b_early',
      'entry_b_late',
      'window_too_short',
      'window_too_long',
      'bad_transition_start',
      'bad_transition_end',
      'wrong_strategy',
    ]);
    expect(ACTIVE_FEEDBACK_TAGS).toEqual([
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
    ]);

    const jsonl = serializeDatasetToJsonl([bad]);
    const parsedLine = JSON.parse(jsonl) as Record<string, unknown>;
    expect(parsedLine.schema).toBe('mixflow.transition-feedback.v1');
    expect(parsedLine.rating).toBe('bad');

    // Rétrocompatibilité avec anciens enregistrements (bad_window, bad_trigger_a, bad_entry_b, too_fast, bad_timing)
    const legacyParsed = parseFeedbackRecords(
      JSON.stringify([
        {
          ...bad,
          tags: ['bad_window', 'bad_trigger_a', 'bad_entry_b', 'too_fast', 'bad_timing'],
        },
      ])
    );
    expect(legacyParsed).toHaveLength(1);
    expect(legacyParsed[0]?.tags).toEqual([
      'bad_window',
      'bad_trigger_a',
      'bad_entry_b',
      'too_fast',
      'bad_timing',
    ]);
  });

  it('déduplique par transitionId et calcule readyForTraining selon les seuils Phase 8', () => {
    const ctx = extractTransitionContext({
      transitionId: 'tr_dup',
      fromLabel: 'A',
      toLabel: 'B',
      fromDurationSec: 180,
      toDurationSec: 180,
      plan: SAMPLE_PLAN,
    });

    let records = appendFeedbackRecord([], createFeedbackRecord(ctx, 'bad', ['too_fast']));
    // Changer d'avis sur la même transition remplace la note sans doublon
    records = appendFeedbackRecord(records, createFeedbackRecord(ctx, 'good', ['too_fast']));
    expect(records).toHaveLength(1);
    expect(records[0]?.rating).toBe('good');
    expect(records[0]?.tags).toEqual([]);

    const smallSummary = computeDatasetSummary(records);
    expect(smallSummary.total).toBe(1);
    expect(smallSummary.goodRatePct).toBe(100);
    expect(smallSummary.readyForTraining).toBe(false);

    // Atteindre les seuils (>= 150 dont >= 30 bad)
    const full = Array.from({ length: MIN_TRAINING_SAMPLES }, (_, i) =>
      createFeedbackRecord(
        { ...ctx, transitionId: `tr_${i}` },
        i < MIN_TRAINING_NEGATIVE_SAMPLES ? 'bad' : 'good'
      )
    );
    const fullSummary = computeDatasetSummary(full);
    expect(fullSummary.readyForTraining).toBe(true);
    expect(fullSummary.badCount).toBe(MIN_TRAINING_NEGATIVE_SAMPLES);
  });

  it('sépare la qualité DJ de l’innovation et conserve les notes legacy', () => {
    const ctx = extractTransitionContext({
      transitionId: 'tr_dj_rating',
      fromLabel: 'A',
      toLabel: 'B',
      fromDurationSec: 180,
      toDurationSec: 180,
      plan: SAMPLE_PLAN,
    });

    const signature = createFeedbackRecord(ctx, 'signature');
    const needsWork = createFeedbackRecord(ctx, 'needs_work', ['wrong_strategy'], {
      innovation: 0.72,
    });

    expect(signature.assessment?.quality).toBe(1);
    expect(signature.assessment?.innovation).toBe(1);
    expect(needsWork.assessment?.innovation).toBe(0.72);
    expect(getDjFeedbackAssessment('good').innovation).toBeCloseTo(0.42);

    const summary = computeDatasetSummary([signature, needsWork]);
    expect(summary.signatureCount).toBe(1);
    expect(summary.needsWorkCount).toBe(1);
    expect(summary.goodCount).toBe(1);
    expect(summary.badCount).toBe(1);
  });

  it('parse robustement localStorage corrompu ou incomplet', () => {
    expect(parseFeedbackRecords(null)).toEqual([]);
    expect(parseFeedbackRecords('{bad')).toEqual([]);
    expect(parseFeedbackRecords('[{"schema":"wrong"}]')).toEqual([]);
  });
});
