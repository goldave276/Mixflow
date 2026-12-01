import { useEffect, useRef, useState } from 'react';
import {
  DJ_FX_LIMITS,
  isDjFxActive,
  resolveFilterFrequencies,
  type DjFxState,
} from '../audio/djFx';
import {
  ACTIVE_FEEDBACK_TAGS,
  FEEDBACK_RATING_DESCRIPTIONS,
  FEEDBACK_RATING_LABELS,
  FEEDBACK_TAG_LABELS,
  MIN_TRAINING_SAMPLES,
  type CompletedTransitionContext,
  type DjFeedbackAssessment,
  isCorrectionRating,
  type DjFeedbackRating,
  type FeedbackRating,
  type FeedbackTag,
  type TransitionFeedbackRecord,
} from '../audio/engine/ai/feedbackDataset';
import type { EngineState } from '../audio/dualDeckEngine';
import type {
  AudioIntelligencePreview,
  DuelPair,
  DuelStatus,
  TransitionFeedbackStatus,
} from '../audio/ai/audioIntelligenceClient';
import type { RepeatMode } from '../audio/queueOrder';
import type { AutoStrategy } from '../types/music';
import { QaDiagnosticsPanel } from './QaDiagnosticsPanel';

export interface DeckPlayerProps {
  readonly engineState: EngineState;
  readonly autoMixEnabled: boolean;
  readonly onToggleAutoMix: () => void;
  readonly onTogglePlay: () => void;
  readonly onStop: () => void;
  readonly onPrev: () => void;
  readonly onNext: () => void;
  readonly onJumpToTransition: () => Promise<void> | void;
  readonly onGenerateAiPreview: () => Promise<void> | void;
  readonly aiPreview: AudioIntelligencePreview | null;
  readonly aiPreviewContext: CompletedTransitionContext | null;
  readonly isGeneratingAiPreview: boolean;
  readonly onGenerateDuel: () => Promise<void> | void;
  readonly onVoteDuel: (winner: 'a' | 'b' | 'tie') => Promise<void> | void;
  readonly activeDuel: DuelPair | null;
  readonly duelStatus: DuelStatus | null;
  readonly isGeneratingDuel: boolean;
  readonly isVotingDuel: boolean;
  readonly onSeek: (timeSec: number) => void;
  readonly onVolumeChange: (volume: number) => void;
  readonly onToggleShuffle: () => void;
  readonly onCycleRepeat: () => void;
  readonly onFxChange: (patch: Partial<DjFxState>) => void;
  readonly onResetFx: () => void;
  readonly onToggleForceSafe: (enabled: boolean) => void;
  readonly onLockNextStrategy: (strategy: AutoStrategy | null) => void;
  readonly feedbackRecords: readonly TransitionFeedbackRecord[];
  readonly onRateTransition: (
    context: CompletedTransitionContext,
    rating: FeedbackRating,
    tags: readonly FeedbackTag[],
    assessment?: Partial<DjFeedbackAssessment>
  ) => void;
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
  readonly getFrequencyData: (target: Uint8Array<ArrayBuffer>) => boolean;
}

const REPEAT_LABELS: Readonly<Record<RepeatMode, string>> = {
  off: 'Répéter : non',
  all: 'Répéter : tout',
  one: 'Répéter : un titre',
};

const DJ_RATING_OPTIONS: readonly {
  readonly rating: DjFeedbackRating;
  readonly label: string;
  readonly description: string;
}[] = (['signature', 'clean', 'needs_work', 'avoid'] as const).map((rating) => ({
  rating,
  label: FEEDBACK_RATING_LABELS[rating],
  description: FEEDBACK_RATING_DESCRIPTIONS[rating],
}));

const DJ_INNOVATION_OPTIONS: readonly {
  readonly value: number;
  readonly label: string;
  readonly description: string;
}[] = [
  { value: 1, label: '🚀 Réinventée', description: 'Une vraie idée de DJ, cohérente et mémorable' },
  { value: 0.72, label: '💡 Inspirée', description: 'Une variation intéressante qui mérite d’être conservée' },
  { value: 0.38, label: '🎛 Classique', description: 'Efficace, mais sans prise de risque particulière' },
  { value: 0.08, label: '⚠️ Forcée', description: 'L’effet semble ajouté sans servir la musique' },
];

function formatTime(totalSec: number): string {
  if (!Number.isFinite(totalSec) || totalSec <= 0) return '0:00';
  const rounded = Math.floor(totalSec);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
}

export function DeckPlayer({
  engineState,
  autoMixEnabled,
  onToggleAutoMix,
  onTogglePlay,
  onStop,
  onPrev,
  onNext,
  onJumpToTransition,
  onGenerateAiPreview,
  aiPreview,
  aiPreviewContext,
  isGeneratingAiPreview,
  onGenerateDuel,
  onVoteDuel,
  activeDuel,
  duelStatus,
  isGeneratingDuel,
  isVotingDuel,
  onSeek,
  onVolumeChange,
  onToggleShuffle,
  onCycleRepeat,
  onFxChange,
  onResetFx,
  onToggleForceSafe,
  onLockNextStrategy,
  feedbackRecords,
  onRateTransition,
  onExportDataset,
  onImportDataset,
  onClearDataset,
  onTrainBackend,
  isTrainingBackend,
  backendTrainingStatus,
  backendModelReady,
  backendModelId,
  backendModelQuality,
  getFrequencyData,
}: DeckPlayerProps) {
  const [showFx, setShowFx] = useState(false);
  const [showDiagnostics, setShowDiagnostics] = useState(false);
  const [dismissedTransitionId, setDismissedTransitionId] = useState<string | null>(null);
  const [isJumpingToTransition, setIsJumpingToTransition] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeDeck = engineState.decks[engineState.activeDeck];
  const nextEntry =
    engineState.nextIndex >= 0 ? engineState.queue[engineState.nextIndex] : undefined;

  const isPlaying = activeDeck.state === 'playing';
  const canStop =
    activeDeck.state === 'playing' ||
    activeDeck.state === 'paused' ||
    activeDeck.state === 'ready';
  const volumePercent = Math.round(engineState.masterVolume * 100);
  const isMixing = Boolean(engineState.transition?.isActive);
  const fx = engineState.userFx;
  const fxActive = isDjFxActive(fx);
  const filterFreqs = resolveFilterFrequencies(fx.filterPosition);
  const filterLabel =
    Math.abs(fx.filterPosition) < DJ_FX_LIMITS.filterDeadzone
      ? 'Neutre'
      : fx.filterPosition < 0
        ? `LPF ${filterFreqs.lpfHz} Hz`
        : `HPF ${filterFreqs.hpfHz} Hz`;
  const formatEqDb = (db: number) => `${db > 0 ? '+' : ''}${db.toFixed(1)} dB`;
  const progressRatio =
    activeDeck.durationSec > 0
      ? Math.min(1, Math.max(0, activeDeck.currentTimeSec / activeDeck.durationSec))
      : 0;

  const lastTransition = engineState.lastCompletedTransition;
  const lastTransitionRecord = lastTransition
    ? (feedbackRecords.find((r) => r.id === lastTransition.transitionId) ?? null)
    : null;
  const aiPreviewRecord = aiPreviewContext
    ? (feedbackRecords.find((r) => r.id === aiPreviewContext.transitionId) ?? null)
    : null;
  const showQuickFeedback =
    lastTransition !== null && dismissedTransitionId !== lastTransition.transitionId;

  const handleToggleQuickTag = (tag: FeedbackTag) => {
    if (!lastTransition) return;
    const currentTags = lastTransitionRecord?.tags ?? [];
    const nextTags = currentTags.includes(tag)
      ? currentTags.filter((t) => t !== tag)
      : [...currentTags, tag];
    const currentRating = lastTransitionRecord?.rating;
    onRateTransition(
      lastTransition,
      currentRating && isCorrectionRating(currentRating) ? currentRating : 'needs_work',
      nextTags
    );
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const buffer = new ArrayBuffer(64);
    const bins = new Uint8Array(buffer);
    let rafId = 0;

    const render = () => {
      const width = canvas.width;
      const height = canvas.height;
      ctx.clearRect(0, 0, width, height);

      const hasData = isPlaying && getFrequencyData(bins);
      const barCount = 36;
      const gap = 3;
      const barWidth = Math.max(2, (width - gap * (barCount - 1)) / barCount);

      for (let i = 0; i < barCount; i++) {
        const val = hasData ? (bins[i] ?? 0) / 255 : 0.08;
        const barH = Math.max(3, val * (height - 6));
        const x = i * (barWidth + gap);
        const y = (height - barH) / 2;

        ctx.fillStyle = isMixing
          ? 'rgba(30, 215, 96, 0.85)'
          : autoMixEnabled
            ? 'rgba(139, 92, 246, 0.82)'
            : 'rgba(148, 163, 184, 0.55)';
        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barH, 3);
        ctx.fill();
      }

      if (isPlaying) {
        rafId = requestAnimationFrame(render);
      }
    };

    render();
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [isPlaying, isMixing, autoMixEnabled, getFrequencyData]);

  return (
    <section className="card apple-player-card" aria-label="Lecteur AutoMix">
      <div className="card-header">
        <span className="now-playing-label">En lecture</span>
        <button
          type="button"
          className={`automix-pill ${autoMixEnabled ? 'active' : ''}`}
          aria-pressed={autoMixEnabled}
          onClick={onToggleAutoMix}
        >
          <span className="automix-dot" />
          AutoMix · {autoMixEnabled ? 'Activé' : 'Désactivé'}
        </button>
      </div>

      {engineState.error && (
        <div className="error-banner">{engineState.error}</div>
      )}

      <div className="now-playing-hero">
        <div
          className={`now-playing-disc ${isPlaying ? 'spinning' : ''} ${
            isMixing ? 'mixing' : ''
          }`}
          aria-hidden="true"
        >
          <div className="now-playing-disc-core" />
        </div>

        <div className="now-playing-meta">
          <h2 className="now-playing-title">
            {activeDeck.title || 'Choisis un titre dans ta playlist'}
          </h2>
          <p className="now-playing-artist">
            {activeDeck.artist || 'Importe tes fichiers audio pour lancer AutoMix'}
          </p>

          <div className="up-next-line">
            <span className={`mix-status-pill ${isMixing ? 'mixing' : ''}`}>
              {engineState.botStatusLabel}
            </span>
            {nextEntry && (
              <span className="up-next-track">
                À suivre : <strong>{nextEntry.title}</strong> — {nextEntry.artist}
              </span>
            )}
            {autoMixEnabled && engineState.transition && !isMixing && (
              <>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={isJumpingToTransition}
                  aria-label="Écouter directement la transition choisie"
                  title="Sauter 5 s avant la transition choisie"
                  onClick={() => {
                    setIsJumpingToTransition(true);
                    Promise.resolve(onJumpToTransition()).finally(() => {
                      setIsJumpingToTransition(false);
                    });
                  }}
                >
                  {isJumpingToTransition ? '⏳ Préparation…' : '⚡ Écouter transition'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={isGeneratingAiPreview}
                  aria-label="Générer un preview avec le moteur IA Python"
                  title="Auditionner le renderer IA FastAPI sur A et B"
                  onClick={() => void onGenerateAiPreview()}
                >
                  {isGeneratingAiPreview ? '⏳ IA…' : '🧠 Preview IA'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={isGeneratingDuel}
                  aria-label="Générer un duel A/B pour entraîner le goût IA"
                  title="Comparer deux transitions concurrentes (stems/Policy) et voter"
                  onClick={() => void onGenerateDuel()}
                >
                  {isGeneratingDuel ? '⏳ Duel…' : '⚔️ Duel A/B'}
                </button>
              </>
            )}
          </div>
        </div>
      </div>

      {activeDuel && (
        <div className="ai-preview-panel" role="region" aria-label="Duel A/B AutoMix">
          <div>
            <strong>⚔️ Duel A/B ({activeDuel.mode})</strong>
            <span>
              {' '}· {activeDuel.pair}
              {duelStatus
                ? ` · Goût: ${duelStatus.duelCount} duels · Policy: ${duelStatus.experienceCount} exp.`
                : ''}
            </span>
          </div>
          <div className="quick-feedback-row">
            <span className="quick-feedback-label">
              Version A ({activeDuel.scoreA.toFixed(2)} · voc {activeDuel.vocalOverlapA.toFixed(2)})
            </span>
            <audio controls preload="none" src={activeDuel.previewAUrl} />
          </div>
          <div className="quick-feedback-row">
            <span className="quick-feedback-label">
              Version B ({activeDuel.scoreB.toFixed(2)} · voc {activeDuel.vocalOverlapB.toFixed(2)})
            </span>
            <audio controls preload="none" src={activeDuel.previewBUrl} />
          </div>
          <div className="quick-feedback-actions">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('a')}
            >
              👍 Préférer A
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('b')}
            >
              👍 Préférer B
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('tie')}
            >
              🤝 Égalité
            </button>
          </div>
        </div>
      )}

      {aiPreview && (
        <div className="ai-preview-panel" role="region" aria-label="Preview IA AutoMix">
          <div>
            <strong>Preview IA · {aiPreview.bars} mesures</strong>
            <span>
              {' '}· entrée B {formatTime(aiPreview.startBSec)} · {aiPreview.candidatesEvaluated} variantes
            </span>
          </div>
          <audio controls preload="none" src={aiPreview.previewUrl} />
          <small>
            {aiPreview.transitionPlan
              ? '🧠 Plan Python DJ Brain autoritaire · '
              : aiPreview.planApplied
                ? '🧠 Plan DJ Brain partagé · '
                : ''}
            {aiPreview.selectedProfile}
          </small>
          {aiPreviewContext && (
            <div className="quick-feedback-bar ai-preview-feedback">
              <div className="quick-feedback-row">
                <span className="quick-feedback-label">Noter ce Preview IA</span>
                <div className="quick-feedback-actions">
                  {DJ_RATING_OPTIONS.map((option) => (
                    <button
                      key={option.rating}
                      type="button"
                      className={`btn btn-secondary btn-sm mode-toggle ${
                        aiPreviewRecord?.rating === option.rating ? 'active' : ''
                      }`}
                      aria-pressed={aiPreviewRecord?.rating === option.rating}
                      aria-label={`Noter le Preview IA : ${option.label}`}
                      title={option.description}
                      onClick={() =>
                        onRateTransition(
                          aiPreviewContext,
                          option.rating,
                          isCorrectionRating(option.rating)
                            ? aiPreviewRecord?.tags ?? []
                            : []
                        )
                      }
                    >
                      {option.label}
                    </button>
                  ))}
                </div>
              </div>
              {aiPreviewRecord && isCorrectionRating(aiPreviewRecord.rating) && (
                <div className="diag-formats-grid">
                  {ACTIVE_FEEDBACK_TAGS.map((tag) => {
                    const active = aiPreviewRecord.tags.includes(tag);
                    const nextTags = active
                      ? aiPreviewRecord.tags.filter((item) => item !== tag)
                      : [...aiPreviewRecord.tags, tag];
                    return (
                      <button
                        key={tag}
                        type="button"
                        className={`btn btn-secondary btn-sm mode-toggle ${
                          active ? 'active' : ''
                        }`}
                        aria-pressed={active}
                        onClick={() =>
                          onRateTransition(
                            aiPreviewContext,
                            aiPreviewRecord?.rating && isCorrectionRating(aiPreviewRecord.rating)
                              ? aiPreviewRecord.rating
                              : 'needs_work',
                            nextTags
                          )
                        }
                      >
                        {FEEDBACK_TAG_LABELS[tag]}
                      </button>
                    );
                  })}
                </div>
              )}
              {aiPreviewRecord && (
                <div className="dj-innovation-feedback" aria-label="Évaluer l'innovation du Preview IA">
                  <span className="quick-feedback-label">Innovation</span>
                  <div className="quick-feedback-actions">
                    {DJ_INNOVATION_OPTIONS.map((option) => {
                      const active =
                        Math.abs((aiPreviewRecord.assessment?.innovation ?? -1) - option.value) < 0.05;
                      return (
                        <button
                          key={option.label}
                          type="button"
                          className={`btn btn-secondary btn-sm mode-toggle ${active ? 'active' : ''}`}
                          aria-pressed={active}
                          title={option.description}
                          onClick={() =>
                            onRateTransition(
                              aiPreviewContext,
                              aiPreviewRecord.rating,
                              aiPreviewRecord.tags,
                              { innovation: option.value }
                            )
                          }
                        >
                          {option.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {showQuickFeedback && lastTransition && (
        <div
          className="quick-feedback-bar"
          role="region"
          aria-label="Noter la dernière transition AutoMix"
        >
          <div className="quick-feedback-row">
            <span className="quick-feedback-label">
              {lastTransition.decision.strategy} · {feedbackRecords.length}/{MIN_TRAINING_SAMPLES}
            </span>
            <div className="quick-feedback-actions">
              {DJ_RATING_OPTIONS.map((option) => (
                <button
                  key={option.rating}
                  type="button"
                  className={`btn btn-secondary btn-sm mode-toggle ${
                    lastTransitionRecord?.rating === option.rating ? 'active' : ''
                  }`}
                  aria-pressed={lastTransitionRecord?.rating === option.rating}
                  aria-label={`Noter cette transition : ${option.label}`}
                  title={option.description}
                  onClick={() =>
                    onRateTransition(
                      lastTransition,
                      option.rating,
                      isCorrectionRating(option.rating)
                        ? lastTransitionRecord?.tags ?? []
                        : []
                    )
                  }
                >
                  {option.label}
                </button>
              ))}
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                aria-label="Masquer la notation"
                title="Masquer"
                onClick={() => setDismissedTransitionId(lastTransition.transitionId)}
              >
                ✕
              </button>
            </div>
          </div>

          <div className="quick-feedback-meta">
            Fenêtre {lastTransition.decision.durationSec.toFixed(1)} s ({lastTransition.decision.bars} m)
            {' · '}A {Math.round(lastTransition.decision.triggerFraction * 100)} % (
            {formatTime(lastTransition.decision.triggerAtSec)})
            {' · '}B {formatTime(lastTransition.decision.entrySec)}
            {' · '}Voix {Math.round(lastTransition.features.vocalCollisionProb * 100)} %
          </div>

          {lastTransitionRecord && isCorrectionRating(lastTransitionRecord.rating) && (
            <div className="diag-formats-grid">
              {ACTIVE_FEEDBACK_TAGS.map((tag) => {
                const active = lastTransitionRecord.tags.includes(tag);
                return (
                  <button
                    key={tag}
                    type="button"
                    className={`btn btn-secondary btn-sm mode-toggle ${active ? 'active' : ''}`}
                    aria-pressed={active}
                    onClick={() => handleToggleQuickTag(tag)}
                  >
                    {FEEDBACK_TAG_LABELS[tag]}
                  </button>
                );
              })}
            </div>
          )}
          {lastTransitionRecord && (
            <div className="dj-innovation-feedback" aria-label="Évaluer l'innovation de la transition">
              <span className="quick-feedback-label">Innovation</span>
              <div className="quick-feedback-actions">
                {DJ_INNOVATION_OPTIONS.map((option) => {
                  const active =
                    Math.abs((lastTransitionRecord.assessment?.innovation ?? -1) - option.value) < 0.05;
                  return (
                    <button
                      key={option.label}
                      type="button"
                      className={`btn btn-secondary btn-sm mode-toggle ${active ? 'active' : ''}`}
                      aria-pressed={active}
                      title={option.description}
                      onClick={() =>
                        onRateTransition(
                          lastTransition,
                          lastTransitionRecord.rating,
                          lastTransitionRecord.tags,
                          { innovation: option.value }
                        )
                      }
                    >
                      {option.label}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      <canvas
        ref={canvasRef}
        width={480}
        height={44}
        className="spectrum-canvas"
      />

      <div className="timeline-block">
        <div
          className="timeline-track"
          role="slider"
          aria-label="Position de lecture"
          aria-valuemin={0}
          aria-valuemax={Math.round(activeDeck.durationSec || 0)}
          aria-valuenow={Math.round(activeDeck.currentTimeSec || 0)}
          tabIndex={0}
          onClick={(e) => {
            if (!activeDeck.durationSec) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.min(
              1,
              Math.max(0, (e.clientX - rect.left) / rect.width)
            );
            onSeek(ratio * activeDeck.durationSec);
          }}
          onKeyDown={(e) => {
            if (!activeDeck.durationSec) return;
            if (e.key === 'ArrowLeft') {
              e.preventDefault();
              e.stopPropagation();
              onSeek(activeDeck.currentTimeSec - 5);
            } else if (e.key === 'ArrowRight') {
              e.preventDefault();
              e.stopPropagation();
              onSeek(activeDeck.currentTimeSec + 5);
            } else if (e.key === 'Home') {
              e.preventDefault();
              e.stopPropagation();
              onSeek(0);
            } else if (e.key === 'End') {
              e.preventDefault();
              e.stopPropagation();
              onSeek(activeDeck.durationSec);
            }
          }}
        >
          <div
            className="timeline-fill"
            style={{ width: `${(progressRatio * 100).toFixed(2)}%` }}
          />
        </div>
        <div className="timeline-times">
          <span>{formatTime(activeDeck.currentTimeSec)}</span>
          <span>{formatTime(activeDeck.durationSec)}</span>
        </div>
      </div>

      <div className="transport-row">
        <button
          type="button"
          className="btn btn-secondary"
          aria-label="Piste précédente"
          onClick={onPrev}
        >
          ⏮
        </button>

        <button
          type="button"
          className="btn btn-primary transport-play-btn"
          onClick={onTogglePlay}
        >
          {isPlaying ? '⏸ Pause' : '▶ Lecture'}
        </button>

        <button
          type="button"
          className="btn btn-secondary"
          aria-label="Piste suivante"
          onClick={onNext}
        >
          ⏭
        </button>

        <button
          type="button"
          className="btn btn-secondary"
          aria-label="Arrêter la lecture"
          onClick={onStop}
          disabled={!canStop}
        >
          ⏹
        </button>
      </div>

      <div className="transport-row transport-secondary">
        <button
          type="button"
          className={`btn btn-secondary mode-toggle ${engineState.shuffle ? 'active' : ''}`}
          aria-pressed={engineState.shuffle}
          aria-label="Lecture aléatoire"
          title="Lecture aléatoire"
          onClick={onToggleShuffle}
        >
          🔀
        </button>

        <button
          type="button"
          className={`btn btn-secondary mode-toggle ${
            engineState.repeat !== 'off' ? 'active' : ''
          }`}
          aria-label={REPEAT_LABELS[engineState.repeat]}
          title={REPEAT_LABELS[engineState.repeat]}
          onClick={onCycleRepeat}
        >
          {engineState.repeat === 'one' ? '🔂' : '🔁'}
        </button>

        <label className="volume-control" htmlFor="mixflow-volume">
          <span aria-hidden="true">{volumePercent === 0 ? '🔇' : '🔊'}</span>
          <input
            id="mixflow-volume"
            name="volume"
            type="range"
            min={0}
            max={100}
            step={1}
            value={volumePercent}
            aria-label="Volume"
            aria-valuetext={`${volumePercent} %`}
            onChange={(e) => onVolumeChange(Number(e.currentTarget.value) / 100)}
          />
        </label>

        <button
          type="button"
          className={`btn btn-secondary btn-sm mode-toggle ${fxActive ? 'active' : ''}`}
          aria-expanded={showFx}
          onClick={() => setShowFx((v) => !v)}
        >
          🎛 Effets
        </button>

        <button
          type="button"
          className={`btn btn-secondary btn-sm mode-toggle ${showDiagnostics ? 'active' : ''}`}
          aria-expanded={showDiagnostics}
          onClick={() => setShowDiagnostics((v) => !v)}
        >
          🩺 Diagnostic
        </button>
      </div>

      {showFx && (
        <div className="fx-panel" aria-label="Contrôles des effets DJ">
          <div className="fx-panel-header">
            <span className="fx-panel-title">
              Effets DJ {isMixing ? '(piloté par AutoMix)' : ''}
            </span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onResetFx}
              disabled={isMixing || !fxActive}
            >
              Réinitialiser
            </button>
          </div>

          <div className="fx-grid">
            <label className="fx-control" htmlFor="mixflow-fx-low">
              <span className="fx-control-head">
                <span>Graves</span>
                <span>{formatEqDb(fx.lowDb)}</span>
              </span>
              <input
                id="mixflow-fx-low"
                name="fxLowDb"
                type="range"
                min={DJ_FX_LIMITS.eqMinDb}
                max={DJ_FX_LIMITS.eqMaxDb}
                step={0.5}
                value={fx.lowDb}
                disabled={isMixing}
                aria-label="Égaliseur graves"
                onChange={(e) =>
                  onFxChange({ lowDb: Number(e.currentTarget.value) })
                }
              />
            </label>

            <label className="fx-control" htmlFor="mixflow-fx-mid">
              <span className="fx-control-head">
                <span>Médiums</span>
                <span>{formatEqDb(fx.midDb)}</span>
              </span>
              <input
                id="mixflow-fx-mid"
                name="fxMidDb"
                type="range"
                min={DJ_FX_LIMITS.eqMinDb}
                max={DJ_FX_LIMITS.eqMaxDb}
                step={0.5}
                value={fx.midDb}
                disabled={isMixing}
                aria-label="Égaliseur médiums"
                onChange={(e) =>
                  onFxChange({ midDb: Number(e.currentTarget.value) })
                }
              />
            </label>

            <label className="fx-control" htmlFor="mixflow-fx-high">
              <span className="fx-control-head">
                <span>Aigus</span>
                <span>{formatEqDb(fx.highDb)}</span>
              </span>
              <input
                id="mixflow-fx-high"
                name="fxHighDb"
                type="range"
                min={DJ_FX_LIMITS.eqMinDb}
                max={DJ_FX_LIMITS.eqMaxDb}
                step={0.5}
                value={fx.highDb}
                disabled={isMixing}
                aria-label="Égaliseur aigus"
                onChange={(e) =>
                  onFxChange({ highDb: Number(e.currentTarget.value) })
                }
              />
            </label>

            <label className="fx-control" htmlFor="mixflow-fx-filter">
              <span className="fx-control-head">
                <span>Filtre LPF / HPF</span>
                <span>{filterLabel}</span>
              </span>
              <input
                id="mixflow-fx-filter"
                name="fxFilter"
                type="range"
                min={-100}
                max={100}
                step={1}
                value={Math.round(fx.filterPosition * 100)}
                disabled={isMixing}
                aria-label="Filtre LPF / HPF"
                aria-valuetext={filterLabel}
                onChange={(e) =>
                  onFxChange({ filterPosition: Number(e.currentTarget.value) / 100 })
                }
              />
            </label>

            <label className="fx-control" htmlFor="mixflow-fx-echo">
              <span className="fx-control-head">
                <span>Echo</span>
                <span>{Math.round(fx.echoSend * 100)} %</span>
              </span>
              <input
                id="mixflow-fx-echo"
                name="fxEcho"
                type="range"
                min={0}
                max={75}
                step={1}
                value={Math.round(fx.echoSend * 100)}
                disabled={isMixing}
                aria-label="Niveau Echo"
                onChange={(e) =>
                  onFxChange({ echoSend: Number(e.currentTarget.value) / 100 })
                }
              />
            </label>

            <label className="fx-control" htmlFor="mixflow-fx-reverb">
              <span className="fx-control-head">
                <span>Reverb</span>
                <span>{Math.round(fx.reverbSend * 100)} %</span>
              </span>
              <input
                id="mixflow-fx-reverb"
                name="fxReverb"
                type="range"
                min={0}
                max={75}
                step={1}
                value={Math.round(fx.reverbSend * 100)}
                disabled={isMixing}
                aria-label="Niveau Reverb"
                onChange={(e) =>
                  onFxChange({ reverbSend: Number(e.currentTarget.value) / 100 })
                }
              />
            </label>
          </div>
        </div>
      )}

      {showDiagnostics && (
        <QaDiagnosticsPanel
          activeDeck={activeDeck}
          transition={engineState.transition}
          feedbackRecords={feedbackRecords}
          nextForceSafe={engineState.nextForceSafe}
          nextLockedStrategy={engineState.nextLockedStrategy}
          onToggleForceSafe={onToggleForceSafe}
          onLockNextStrategy={onLockNextStrategy}
          onSkipNext={onNext}
          onExportDataset={onExportDataset}
          onImportDataset={onImportDataset}
          onClearDataset={onClearDataset}
          onTrainBackend={onTrainBackend}
          isTrainingBackend={isTrainingBackend}
          backendTrainingStatus={backendTrainingStatus}
          backendModelReady={backendModelReady}
          backendModelId={backendModelId}
          backendModelQuality={backendModelQuality}
        />
      )}
    </section>
  );
}
