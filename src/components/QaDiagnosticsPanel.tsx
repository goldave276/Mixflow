import { useMemo } from 'react';
import {
  computeDatasetSummary,
  type TransitionFeedbackRecord,
} from '../audio/engine/ai/feedbackDataset';
import { ALL_REGISTERED_STRATEGIES } from '../audio/engine/ai/strategyRegistry';
import { browserCanPlayType, probeFormatSupport } from '../audio/formatSupport';
import type { AutoStrategy, BotTransitionPlan, DeckSnapshot } from '../types/music';
import type { TransitionFeedbackStatus } from '../audio/ai/audioIntelligenceClient';

export interface QaDiagnosticsPanelProps {
  readonly activeDeck: DeckSnapshot;
  readonly transition: BotTransitionPlan | null;
  readonly feedbackRecords: readonly TransitionFeedbackRecord[];
  readonly nextForceSafe: boolean;
  readonly nextLockedStrategy: AutoStrategy | null;
  readonly onToggleForceSafe: (enabled: boolean) => void;
  readonly onLockNextStrategy: (strategy: AutoStrategy | null) => void;
  readonly onSkipNext: () => void;
  readonly onExportDataset: () => void;
  readonly onImportDataset: (files: readonly File[]) => Promise<void> | void;
  readonly onClearDataset: () => void;
  readonly onTrainBackend: () => Promise<void> | void;
  readonly isTrainingBackend: boolean;
  readonly backendTrainingStatus: string | null;
  readonly backendModelReady: boolean;
  readonly backendModelId: string | null;
  readonly backendModelQuality: Pick<
    TransitionFeedbackStatus,
    'cvRocAuc' | 'cvF1Bad' | 'evaluationFolds'
  > | null;
}

export function QaDiagnosticsPanel({
  activeDeck,
  transition,
  feedbackRecords,
  nextForceSafe,
  nextLockedStrategy,
  onToggleForceSafe,
  onLockNextStrategy,
  onSkipNext,
  onExportDataset,
  onImportDataset,
  onClearDataset,
  onTrainBackend,
  isTrainingBackend,
  backendTrainingStatus,
  backendModelReady,
  backendModelId,
  backendModelQuality,
}: QaDiagnosticsPanelProps) {
  const formatReport = useMemo(
    () => Array.from(probeFormatSupport(browserCanPlayType()).entries()),
    []
  );
  const datasetSummary = useMemo(
    () => computeDatasetSummary(feedbackRecords),
    [feedbackRecords]
  );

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
              {activeDeck.bpm !== undefined && (
                <span>
                  BPM cible :{' '}
                  <strong>
                    {(activeDeck.bpm * transition.targetPlaybackRate).toFixed(1)} BPM
                  </strong>
                </span>
              )}
              {transition.recipe && (
                <span>
                  Effet en cours : <strong>{transition.recipe.signatureLabel}</strong>
                </span>
              )}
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

            <div className="upload-bar">
              <button
                type="button"
                className={`btn btn-secondary btn-sm mode-toggle ${nextForceSafe ? 'active' : ''}`}
                aria-pressed={nextForceSafe}
                onClick={() => onToggleForceSafe(!nextForceSafe)}
              >
                🛡 Transition sûre
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onSkipNext}
              >
                ⏭ Passer
              </button>
              <select
                id="mixflow-lock-strategy"
                name="lockStrategy"
                className="btn btn-secondary btn-sm"
                aria-label="Verrouiller cette stratégie pour la prochaine transition"
                value={nextLockedStrategy ?? ''}
                onChange={(e) => {
                  const val = e.currentTarget.value;
                  onLockNextStrategy(val ? (val as AutoStrategy) : null);
                }}
              >
                <option value="">🔒 Stratégie auto</option>
                {ALL_REGISTERED_STRATEGIES.map((spec) => (
                  <option key={spec.name} value={spec.name}>
                    {spec.name}
                  </option>
                ))}
              </select>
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
              ({datasetSummary.goodRatePct} % positives · ✨ {datasetSummary.signatureCount} · ✅ {datasetSummary.cleanCount} · 🧪 {datasetSummary.needsWorkCount} · ⛔ {datasetSummary.avoidCount})
            </span>
          )}
        </div>

        <p className="diag-reason">
          Note le geste de DJ : Signature, Propre, À développer ou À éviter. Les tags expliquent ensuite ce que le cerveau doit corriger.
        </p>

        <div className="upload-bar">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={datasetSummary.total === 0}
            onClick={onExportDataset}
          >
            ↓ Export JSONL ({datasetSummary.total})
          </button>
          <label className="btn btn-secondary btn-sm" htmlFor="mixflow-import-jsonl">
            ↑ Importer JSONL
            <input
              id="mixflow-import-jsonl"
              type="file"
              accept=".jsonl,application/x-ndjson,application/json"
              multiple
              hidden
              onChange={(event) => {
                const files = event.currentTarget.files
                  ? Array.from(event.currentTarget.files)
                  : [];
                event.currentTarget.value = '';
                void onImportDataset(files);
              }}
            />
          </label>
          {datasetSummary.total > 0 && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onClearDataset}
            >
              Vider
            </button>
          )}
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={
              isTrainingBackend ||
              datasetSummary.total < 4 ||
              datasetSummary.badCount === 0
            }
            onClick={() => void onTrainBackend()}
          >
            {isTrainingBackend ? '🧠 Entraînement…' : '🧠 Entraîner le backend'}
          </button>
          {datasetSummary.readyForTraining && (
            <span className="badge badge-exact">Prêt pour entraînement Python</span>
          )}
          {backendModelReady && (
            <span className="badge badge-exact">
              Modèle backend actif{backendModelId ? ` · ${backendModelId.slice(-12)}` : ''}
            </span>
          )}
          {backendModelReady && backendModelQuality && backendModelQuality.cvRocAuc !== null && backendModelQuality.cvF1Bad !== null && (
            <span className="badge badge-exact">
              CV : AUC {backendModelQuality.cvRocAuc.toFixed(3)} · F1 bad {backendModelQuality.cvF1Bad.toFixed(3)} ({backendModelQuality.evaluationFolds} folds)
            </span>
          )}
        </div>
        {backendTrainingStatus && (
          <p className="diag-reason">{backendTrainingStatus}</p>
        )}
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
