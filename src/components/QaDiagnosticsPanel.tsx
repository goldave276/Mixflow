import { useMemo, useState } from 'react';
import {
  computeDatasetSummary,
  FEEDBACK_TAG_LABELS,
  type CompletedTransitionContext,
  type FeedbackRating,
  type FeedbackTag,
  type TransitionFeedbackRecord,
} from '../audio/engine/ai/feedbackDataset';
import { browserCanPlayType, probeFormatSupport } from '../audio/formatSupport';
import type { BotTransitionPlan, DeckSnapshot } from '../types/music';

export interface QaDiagnosticsPanelProps {
  readonly activeDeck: DeckSnapshot;
  readonly transition: BotTransitionPlan | null;
  readonly lastCompletedTransition: CompletedTransitionContext | null;
  readonly feedbackRecords: readonly TransitionFeedbackRecord[];
  readonly onRateTransition: (
    context: CompletedTransitionContext,
    rating: FeedbackRating,
    tags: readonly FeedbackTag[]
  ) => void;
  readonly onExportDataset: () => void;
  readonly onClearDataset: () => void;
}

const ALL_TAGS: readonly FeedbackTag[] = [
  'vocal_clash',
  'too_fast',
  'bad_timing',
  'wrong_strategy',
];

export function QaDiagnosticsPanel({
  activeDeck,
  transition,
  lastCompletedTransition,
  feedbackRecords,
  onRateTransition,
  onExportDataset,
  onClearDataset,
}: QaDiagnosticsPanelProps) {
  const [selectedTags, setSelectedTags] = useState<readonly FeedbackTag[]>([]);
  const formatReport = useMemo(
    () => Array.from(probeFormatSupport(browserCanPlayType()).entries()),
    []
  );
  const datasetSummary = useMemo(
    () => computeDatasetSummary(feedbackRecords),
    [feedbackRecords]
  );
  const existingRating = useMemo(() => {
    if (!lastCompletedTransition) return null;
    return (
      feedbackRecords.find((r) => r.id === lastCompletedTransition.transitionId) ??
      null
    );
  }, [feedbackRecords, lastCompletedTransition]);

  const toggleTag = (tag: FeedbackTag) => {
    setSelectedTags((prev) =>
      prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]
    );
  };

  const pitchShiftPct = transition
    ? `${transition.targetPlaybackRate >= 1 ? '+' : ''}${((transition.targetPlaybackRate - 1) * 100).toFixed(2)} %`
    : null;

  return (
    <div className="diag-panel" aria-label="Diagnostic QA formats et DJ Brain">
      <div className="diag-section">
        <div className="diag-title">Formats navigateur (canPlayType)</div>
        <div className="diag-formats-grid">
          {formatReport.map(([label, status]) => (
            <span
              key={label}
              data-format={label}
              className={`diag-format-chip support-${status}`}
            >
              {label}: <strong>{status}</strong>
            </span>
          ))}
        </div>
      </div>

      <div className="diag-section">
        <div className="diag-title">
          Décision DJ Brain (Phase 7)
          {activeDeck.bpm !== undefined && (
            <span className="diag-deck-meta">
              {' '}
              · Piste : {activeDeck.bpm.toFixed(1)} BPM
              {activeDeck.camelotKey ? ` · ${activeDeck.camelotKey}` : ''}
            </span>
          )}
        </div>

        {!transition ? (
          <p className="diag-empty">
            Aucune transition planifiée (lance une piste avec AutoMix activé et au moins 2 titres).
          </p>
        ) : (
          <>
            <div className="diag-kv-grid">
              <span>
                Stratégie : <strong>{transition.strategy}</strong>
              </span>
              <span>
                Fenêtre : <strong>{transition.bars} mesures ({transition.durationSec.toFixed(1)} s)</strong>
              </span>
              <span>
                Déclenchement : <strong>{transition.triggerAtSec.toFixed(1)} s</strong>
              </span>
              {transition.entrySec !== undefined && (
                <span>
                  Entrée B : <strong>{transition.entrySec.toFixed(1)} s</strong>
                </span>
              )}
              {transition.loopWindow && (
                <span>
                  Boucle A :{' '}
                  <strong>
                    {transition.loopWindow.startSec.toFixed(1)}–{transition.loopWindow.endSec.toFixed(1)} s
                  </strong>
                </span>
              )}
              <span>
                Rate : <strong>{transition.targetPlaybackRate.toFixed(4)}× ({pitchShiftPct})</strong>
              </span>
              {transition.vocalCollisionProb !== undefined && (
                <span>
                  Collision vocale : <strong>{Math.round(transition.vocalCollisionProb * 100)} %</strong>
                </span>
              )}
              {transition.confidence !== undefined && (
                <span>
                  Confiance : <strong>{Math.round(transition.confidence * 100)} %</strong>
                </span>
              )}
            </div>

            <p className="diag-reason">{transition.reason}</p>

            {transition.explanation && transition.explanation.length > 0 && (
              <ul className="diag-list">
                {transition.explanation.map((line, idx) => (
                  <li key={idx}>{line}</li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>

      <div className="diag-section">
        <div className="diag-title">
          Dataset IA (Phase 8) · {datasetSummary.total}/{datasetSummary.minTargetSamples} notées
          {datasetSummary.total > 0 && (
            <span className="diag-deck-meta">
              {' '}
              ({datasetSummary.goodRatePct} % propres)
            </span>
          )}
        </div>

        {lastCompletedTransition ? (
          <div className="diag-feedback-box">
            <p className="diag-reason">
              Dernière transition : <strong>{lastCompletedTransition.fromLabel}</strong> →{' '}
              <strong>{lastCompletedTransition.toLabel}</strong> (
              {lastCompletedTransition.decision.strategy})
            </p>

            <div className="diag-formats-grid">
              {ALL_TAGS.map((tag) => {
                const active = selectedTags.includes(tag);
                return (
                  <button
                    key={tag}
                    type="button"
                    className={`btn btn-secondary btn-sm mode-toggle ${active ? 'active' : ''}`}
                    aria-pressed={active}
                    onClick={() => toggleTag(tag)}
                  >
                    {FEEDBACK_TAG_LABELS[tag]}
                  </button>
                );
              })}
            </div>

            <div className="upload-bar">
              <button
                type="button"
                className={`btn btn-secondary btn-sm mode-toggle ${
                  existingRating?.rating === 'good' ? 'active' : ''
                }`}
                onClick={() => {
                  onRateTransition(lastCompletedTransition, 'good', []);
                  setSelectedTags([]);
                }}
              >
                👍 Propre
              </button>
              <button
                type="button"
                className={`btn btn-secondary btn-sm mode-toggle ${
                  existingRating?.rating === 'bad' ? 'active' : ''
                }`}
                onClick={() =>
                  onRateTransition(lastCompletedTransition, 'bad', selectedTags)
                }
              >
                👎 À revoir
              </button>
            </div>
          </div>
        ) : (
          <p className="diag-empty">
            Laisse une transition AutoMix se terminer pour la noter (👍 / 👎) et alimenter le dataset d’entraînement.
          </p>
        )}

        <div className="upload-bar">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={datasetSummary.total === 0}
            onClick={onExportDataset}
          >
            ↓ Export JSONL ({datasetSummary.total})
          </button>
          {datasetSummary.total > 0 && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onClearDataset}
            >
              Vider
            </button>
          )}
          {datasetSummary.readyForTraining && (
            <span className="badge badge-exact">Prêt pour entraînement Python</span>
          )}
        </div>
      </div>

      <div className="diag-section">
        <div className="diag-title">Raccourcis clavier</div>
        <p className="diag-reason">
          Espace : lecture/pause · S : stop · ←/→ : ±5 s · Shift+←/→ : piste · ↑/↓ : volume · M : muet
        </p>
      </div>
    </div>
  );
}
