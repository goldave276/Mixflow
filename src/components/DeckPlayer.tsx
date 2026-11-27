import { useEffect, useRef } from 'react';
import type { BotTransitionPlan, DeckId, DeckSnapshot } from '../types/music';

export interface DeckPlayerViewState {
  readonly activeDeck: DeckId;
  readonly queueCount: number;
  readonly currentIndex: number;
  readonly nextPreview?: { readonly title: string; readonly artist: string };
  readonly decks: {
    readonly A: DeckSnapshot;
    readonly B: DeckSnapshot;
  };
  readonly transition: BotTransitionPlan | null;
  readonly botStatusLabel: string;
  readonly error: string | null;
}

interface DeckPlayerProps {
  readonly engineState: DeckPlayerViewState;
  readonly modeLabel: string;
  readonly transitionButtonLabel?: string;
  readonly onTogglePlay: () => void;
  readonly onPrev: () => void;
  readonly onNext: () => void;
  readonly onSeek: (timeSec: number) => void;
  readonly onTriggerTransition: () => void;
  readonly getFrequencyData: (target: Uint8Array<ArrayBuffer>) => boolean;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const total = Math.floor(sec);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export function DeckPlayer({
  engineState,
  modeLabel,
  transitionButtonLabel = '⚡ Tester la transition Club',
  onTogglePlay,
  onPrev,
  onNext,
  onSeek,
  onTriggerTransition,
  getFrequencyData,
}: DeckPlayerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeDeck =
    engineState.activeDeck === 'A' ? engineState.decks.A : engineState.decks.B;
  const standbyDeck =
    engineState.activeDeck === 'A' ? engineState.decks.B : engineState.decks.A;

  const isPlaying = activeDeck.state === 'playing';
  const isTransitionActive = engineState.transition?.isActive === true;
  const hasNextTrack =
    engineState.currentIndex >= 0 &&
    engineState.currentIndex + 1 < engineState.queueCount;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const buffer = new Uint8Array(new ArrayBuffer(64));
    let raf = 0;
    let lastDraw = 0;

    const renderFrame = (now: number) => {
      if (now - lastDraw >= 40) {
        lastDraw = now;
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        if (width > 0 && height > 0) {
          if (canvas.width !== Math.floor(width * dpr)) {
            canvas.width = Math.floor(width * dpr);
            canvas.height = Math.floor(height * dpr);
          }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, width, height);

          const hasData = isPlaying && getFrequencyData(buffer);
          const bars = 32;
          const gap = 4;
          const barWidth = Math.max(2, (width - gap * (bars - 1)) / bars);

          for (let i = 0; i < bars; i++) {
            const raw = hasData
              ? (buffer[i] ?? 0) / 255
              : isPlaying
                ? 0.22 + 0.36 * Math.abs(Math.sin(now * 0.004 + i * 0.45))
                : 0.08;
            const barH = Math.max(4, raw * (height - 8));
            const x = i * (barWidth + gap);
            const y = height - barH;

            ctx.fillStyle = isTransitionActive
              ? '#ff3b6b'
              : i % 2 === 0
                ? '#7c5cff'
                : '#1ed760';
            ctx.fillRect(x, y, barWidth, barH);
          }
        }
      }

      if (isPlaying) {
        raf = requestAnimationFrame(renderFrame);
      }
    };

    raf = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, isTransitionActive, getFrequencyData]);

  const duration = Math.max(0.1, activeDeck.durationSec);
  const progressPct = Math.min(100, (activeDeck.currentTimeSec / duration) * 100);

  const mixOutPct = engineState.transition
    ? Math.min(100, (engineState.transition.triggerAtSec / duration) * 100)
    : null;
  const mixZoneWidthPct = engineState.transition
    ? Math.min(100 - (mixOutPct ?? 0), (engineState.transition.durationSec / duration) * 100)
    : 0;

  return (
    <section className="card" aria-label="Lecteur Dual-Deck">
      <div className="card-header">
        <h2 className="card-title">{modeLabel}</h2>
        <span className="bpm-chip">
          File : {engineState.queueCount > 0 ? `${Math.max(0, engineState.currentIndex + 1)}/${engineState.queueCount}` : '0'}
        </span>
      </div>

      <div className={`bot-banner ${isTransitionActive ? 'mixing' : ''}`}>
        <div>
          <span className="bot-dot" />
          <strong>{engineState.botStatusLabel}</strong>
        </div>
        {engineState.transition && (
          <span>
            Tempo ×{engineState.transition.targetPlaybackRate.toFixed(2)}
          </span>
        )}
      </div>

      {engineState.error && <div className="error-banner">{engineState.error}</div>}

      <div className="decks-row">
        <div className="deck-box active">
          <div className="deck-box-head">
            <span>Deck {activeDeck.deckId} · À l’antenne</span>
            <span className="bpm-chip">
              {activeDeck.bpm ? `${activeDeck.bpm} BPM` : '— BPM'}
            </span>
          </div>
          <div className="deck-track-title">
            {activeDeck.title ?? 'Aucune piste chargée'}
          </div>
          <div className="deck-track-artist">
            {activeDeck.artist ?? 'Importe un pack démo ou tes fichiers locaux'}
          </div>
          <div className="deck-meter-bar">
            <div
              className="deck-meter-fill"
              style={{ width: `${Math.round(activeDeck.gain * 100)}%` }}
            />
          </div>
        </div>

        <div className="deck-box">
          <div className="deck-box-head">
            <span>Deck {standbyDeck.deckId} · Suivant</span>
            <span className="bpm-chip">
              {standbyDeck.bpm ? `${standbyDeck.bpm} BPM` : '— BPM'}
            </span>
          </div>
          <div className="deck-track-title">
            {standbyDeck.title ??
              (hasNextTrack
                ? engineState.nextPreview?.title
                : 'En attente de piste')}
          </div>
          <div className="deck-track-artist">
            {standbyDeck.artist ??
              (hasNextTrack
                ? engineState.nextPreview?.artist
                : 'Fin de file')}
          </div>
          <div className="deck-meter-bar">
            <div
              className="deck-meter-fill"
              style={{ width: `${Math.round(standbyDeck.gain * 100)}%` }}
            />
          </div>
        </div>
      </div>

      <canvas ref={canvasRef} className="spectrum-canvas" aria-hidden="true" />

      <div className="timeline-wrap">
        <div
          className="timeline-track"
          role="slider"
          aria-label="Position de lecture"
          aria-valuemin={0}
          aria-valuemax={Math.round(duration)}
          aria-valuenow={Math.round(activeDeck.currentTimeSec)}
          tabIndex={0}
          onClick={(e) => {
            if (activeDeck.state === 'empty') return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            onSeek(ratio * duration);
          }}
        >
          {mixOutPct !== null && (
            <div
              className="timeline-mixzone"
              style={{ left: `${mixOutPct}%`, width: `${mixZoneWidthPct}%` }}
              title="Zone de transition Club DJ"
            />
          )}
          <div className="timeline-progress" style={{ width: `${progressPct}%` }} />
        </div>
        <div className="timeline-times">
          <span>{formatTime(activeDeck.currentTimeSec)}</span>
          <span>
            {engineState.transition
              ? `Mix Out à ${formatTime(engineState.transition.triggerAtSec)}`
              : 'Mix Out —'}
          </span>
          <span>{formatTime(activeDeck.durationSec)}</span>
        </div>
      </div>

      <div className="transport-row">
        <div className="transport-main">
          <button
            type="button"
            className="btn btn-secondary"
            disabled={engineState.queueCount === 0}
            onClick={onPrev}
            aria-label="Piste précédente"
          >
            ⏮
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={engineState.queueCount === 0}
            onClick={onTogglePlay}
          >
            {isPlaying ? '⏸ Pause' : '▶ Lecture'}
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={!hasNextTrack}
            onClick={onNext}
            aria-label="Piste suivante"
          >
            ⏭
          </button>
        </div>

        <button
          type="button"
          className="btn btn-secondary"
          disabled={!isPlaying || !hasNextTrack || isTransitionActive}
          onClick={onTriggerTransition}
        >
          {transitionButtonLabel}
        </button>
      </div>
    </section>
  );
}
