import { useEffect, useRef, useState } from 'react';
import type { EngineState } from '../audio/dualDeckEngine';
import {
  DUEL_ARCHETYPE_LABELS,
  DUEL_REASON_TAGS,
  type DuelPair,
  type DuelReasonTag,
  type DuelStatus,
} from '../audio/ai/audioIntelligenceClient';
import type { RepeatMode } from '../audio/queueOrder';

export interface DeckPlayerProps {
  readonly engineState: EngineState;
  readonly autoMixEnabled: boolean;
  readonly onToggleAutoMix: () => void;
  readonly onTogglePlay: () => void;
  readonly onStop: () => void;
  readonly onPrev: () => void;
  readonly onNext: () => void;
  readonly onJumpToTransition: () => Promise<void> | void;
  readonly stemsPrepState: 'idle' | 'preparing' | 'ready' | 'fallback';
  readonly stemsPrepReason: string | null;
  readonly onGenerateDuel?: () => Promise<void> | void;
  readonly onNextDuel?: () => Promise<void> | void;
  readonly onCloseDuel: () => void;
  readonly onVoteDuel: (
    winner: 'a' | 'b' | 'tie' | 'neither',
    rating: number,
    comment: string,
    reasonTags: readonly DuelReasonTag[]
  ) => Promise<void> | void;
  readonly activeDuel: DuelPair | null;
  readonly duelStatus?: DuelStatus | null;
  readonly duelRating: number;
  readonly duelComment: string;
  readonly duelReasonTags: readonly DuelReasonTag[];
  readonly onDuelRatingChange: (rating: number) => void;
  readonly onDuelCommentChange: (comment: string) => void;
  readonly onToggleDuelReasonTag: (tag: DuelReasonTag) => void;
  readonly duelPrefetchState?: 'idle' | 'prefetching' | 'ready';
  readonly isGeneratingDuel?: boolean;
  readonly isVotingDuel: boolean;
  readonly onSeek: (timeSec: number) => void;
  readonly onVolumeChange: (volume: number) => void;
  readonly onToggleShuffle: () => void;
  readonly onCycleRepeat: () => void;
  readonly getFrequencyData: (target: Uint8Array<ArrayBuffer>) => boolean;
}

const REPEAT_LABELS: Readonly<Record<RepeatMode, string>> = {
  off: 'Répéter : non',
  all: 'Répéter : tout',
  one: 'Répéter : un titre',
};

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
  stemsPrepState,
  stemsPrepReason,
  onNextDuel,
  onCloseDuel,
  onVoteDuel,
  activeDuel,
  duelStatus,
  duelRating,
  duelComment,
  duelReasonTags,
  onDuelRatingChange,
  onDuelCommentChange,
  onToggleDuelReasonTag,
  duelPrefetchState = 'idle',
  isGeneratingDuel = false,
  isVotingDuel,
  onSeek,
  onVolumeChange,
  onToggleShuffle,
  onCycleRepeat,
  getFrequencyData,
}: DeckPlayerProps) {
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
  const progressRatio =
    activeDeck.durationSec > 0
      ? Math.min(1, Math.max(0, activeDeck.currentTimeSec / activeDeck.durationSec))
      : 0;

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
          ? 'rgba(16, 185, 129, 0.92)'
          : autoMixEnabled
            ? 'rgba(34, 211, 238, 0.82)'
            : 'rgba(148, 163, 184, 0.50)';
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
        <span className="now-playing-label">🎧 Écoute en direct</span>
        <button
          type="button"
          className={`automix-pill ${autoMixEnabled ? 'active' : ''}`}
          aria-pressed={autoMixEnabled}
          onClick={onToggleAutoMix}
        >
          <span className="automix-dot" />
          {autoMixEnabled ? '✨ Mix IA actif' : 'Mix IA en pause'}
        </button>
      </div>

      {engineState.error && (
        <div className="error-banner">{engineState.error}</div>
      )}

      <div className="now-playing-hero">
        <div
          className={`now-playing-disc ${isPlaying ? 'spinning' : ''} ${isMixing ? 'mixing' : ''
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
            {isMixing && (
              <span className="mix-status-pill mixing">✨ Transition en cours</span>
            )}
            {nextEntry && (
              <span className="up-next-track">
                À suivre : <strong>{nextEntry.title}</strong> — {nextEntry.artist}
              </span>
            )}
            {autoMixEnabled && engineState.transition && !isMixing && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={isJumpingToTransition || stemsPrepState === 'preparing'}
                aria-label="Écouter directement la transition choisie"
                title={
                  stemsPrepState === 'fallback' && stemsPrepReason
                    ? `Mode Secours : ${stemsPrepReason}`
                    : "Sauter 5 s avant la transition IA"
                }
                onClick={() => {
                  setIsJumpingToTransition(true);
                  Promise.resolve(onJumpToTransition()).finally(() => {
                    setIsJumpingToTransition(false);
                  });
                }}
              >
                {isJumpingToTransition || stemsPrepState === 'preparing'
                  ? '⏳ Préparation…'
                  : '✨ Aperçu transition'}
              </button>
            )}
          </div>
        </div>
      </div>

      {activeDuel && (
        <div className="ai-preview-panel" role="region" aria-label="Duel A/B AutoMix">
          <div className="quick-feedback-row">
            <div>
              <strong>⚔️ Duel A/B ({activeDuel.mode})</strong>
              <span>
                {' '}· {activeDuel.pair}
                {' '}· {activeDuel.bars} mesures / {formatTime(activeDuel.durationSec)}
                {' '}· risque {activeDuel.risk}%
                {duelStatus
                  ? ` · Goût: ${duelStatus.duelCount} duels · Policy: ${duelStatus.experienceCount} exp.`
                  : ''}
              </span>
            </div>
            <div className="quick-feedback-actions">
              {duelPrefetchState === 'ready' && (
                <span className="duel-prefetch-pill ready">⚡ Suivant prêt</span>
              )}
              {duelPrefetchState === 'prefetching' && (
                <span className="duel-prefetch-pill">⏳ Pré-rendu suivant…</span>
              )}
              {onNextDuel && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={isGeneratingDuel || isVotingDuel}
                  onClick={() => void onNextDuel()}
                >
                  ⏭️ Duel suivant
                </button>
              )}
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onCloseDuel}
                aria-label="Fermer la session de duel"
              >
                ✕ Fermer
              </button>
            </div>
          </div>
          <div className="quick-feedback-row">
            <span className="quick-feedback-label">
              Version A{' '}
              <span className="duel-archetype-badge">
                {DUEL_ARCHETYPE_LABELS[activeDuel.archetypeA] ?? activeDuel.archetypeA}
              </span>{' '}
              ({activeDuel.scoreA.toFixed(2)} · voc {activeDuel.vocalOverlapA.toFixed(2)})
            </span>
            <audio controls preload="none" src={activeDuel.previewAUrl} />
          </div>
          <div className="quick-feedback-row">
            <span className="quick-feedback-label">
              Version B{' '}
              <span className="duel-archetype-badge">
                {DUEL_ARCHETYPE_LABELS[activeDuel.archetypeB] ?? activeDuel.archetypeB}
              </span>{' '}
              ({activeDuel.scoreB.toFixed(2)} · voc {activeDuel.vocalOverlapB.toFixed(2)})
            </span>
            <audio controls preload="none" src={activeDuel.previewBUrl} />
          </div>
          <div className="duel-tags-row" role="group" aria-label="Tags de diagnostic du duel">
            {DUEL_REASON_TAGS.map((tag) => {
              const selected = duelReasonTags.includes(tag.id);
              return (
                <button
                  key={tag.id}
                  type="button"
                  className={selected ? 'duel-tag-chip active' : 'duel-tag-chip'}
                  aria-pressed={selected}
                  disabled={isVotingDuel}
                  onClick={() => onToggleDuelReasonTag(tag.id)}
                >
                  {tag.label}
                </button>
              );
            })}
          </div>
          <div className="quick-feedback-actions">
            <label className="quick-feedback-label" htmlFor="duel-rating">
              Note du duel : <strong>{duelRating}/10</strong>
            </label>
            <input
              id="duel-rating"
              className="range-input"
              type="range"
              min="1"
              max="10"
              step="1"
              value={duelRating}
              onChange={(event) => onDuelRatingChange(Number(event.target.value))}
              aria-label="Note du duel sur 10"
            />
            <textarea
              className="textarea-input duel-comment-input"
              value={duelComment}
              onChange={(event) => onDuelCommentChange(event.target.value)}
              placeholder="Commentaire libre : énergie, voix, basses, surprise…"
              maxLength={4000}
              aria-label="Commentaire libre sur le duel"
            />
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('a', duelRating, duelComment, duelReasonTags)}
            >
              👍 Préférer A [1]
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('b', duelRating, duelComment, duelReasonTags)}
            >
              👍 Préférer B [2]
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('tie', duelRating, duelComment, duelReasonTags)}
            >
              🤝 Égalité [3]
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isVotingDuel}
              onClick={() => void onVoteDuel('neither', duelRating, duelComment, duelReasonTags)}
            >
              👎 Je n&apos;aime pas [4]
            </button>
          </div>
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
          className={`btn btn-secondary mode-toggle ${engineState.repeat !== 'off' ? 'active' : ''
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
      </div>
    </section>
  );
}
