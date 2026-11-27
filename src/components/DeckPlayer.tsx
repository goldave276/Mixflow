import { useEffect, useRef } from 'react';
import type { EngineState } from '../audio/dualDeckEngine';

export interface DeckPlayerProps {
  readonly engineState: EngineState;
  readonly autoMixEnabled: boolean;
  readonly onToggleAutoMix: () => void;
  readonly onTogglePlay: () => void;
  readonly onPrev: () => void;
  readonly onNext: () => void;
  readonly onSeek: (timeSec: number) => void;
  readonly onTriggerTransition: () => void;
  readonly getFrequencyData: (target: Uint8Array<ArrayBuffer>) => boolean;
}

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
  onPrev,
  onNext,
  onSeek,
  onTriggerTransition,
  getFrequencyData,
}: DeckPlayerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeDeck = engineState.decks[engineState.activeDeck];
  const nextEntry =
    engineState.currentIndex >= 0
      ? engineState.queue[engineState.currentIndex + 1]
      : undefined;

  const isPlaying = activeDeck.state === 'playing';
  const isMixing = Boolean(engineState.transition?.isActive);
  const hasNextTrack = Boolean(nextEntry);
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
          </div>
        </div>
      </div>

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
          className="btn btn-ghost"
          disabled={!hasNextTrack || isMixing}
          onClick={onTriggerTransition}
        >
          {isMixing ? 'Enchaînement…' : 'Enchaîner maintenant'}
        </button>
      </div>
    </section>
  );
}
