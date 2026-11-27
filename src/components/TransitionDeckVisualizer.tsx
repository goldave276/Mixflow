import { useMemo } from 'react';
import {
  computeHarmonicCompatibility,
  computeTransitionCurves,
} from '../audio/autoMixBot';
import type {
  BotTransitionPlan,
  DeckSnapshot,
  TrackAnalysis,
  TransitionBars,
  TransitionStyle,
} from '../types/music';

interface TransitionDeckVisualizerProps {
  readonly activeDeck: DeckSnapshot;
  readonly standbyDeck: DeckSnapshot;
  readonly nextPreview?: {
    readonly title: string;
    readonly artist: string;
    readonly analysis?: TrackAnalysis;
  };
  readonly transition: BotTransitionPlan | null;
  readonly selectedBars: TransitionBars;
  readonly selectedStyle: TransitionStyle;
  readonly onChangeBars: (bars: TransitionBars) => void;
}

function buildCurvePolyline(
  style: TransitionStyle,
  deckRole: 'out' | 'in',
  metric: 'gain' | 'low' | 'midHigh'
): string {
  const steps = 40;
  const points: string[] = [];

  for (let i = 0; i <= steps; i++) {
    const p = i / steps;
    const c = computeTransitionCurves(p, style);
    let yNorm = 0.5;

    if (metric === 'gain') {
      yNorm = deckRole === 'out' ? c.outGain : c.inGain;
    } else if (metric === 'low') {
      const db = deckRole === 'out' ? c.outLowDb : c.inLowDb;
      yNorm = Math.max(0, Math.min(1, (db + 26) / 26));
    } else {
      const db =
        deckRole === 'out'
          ? (c.outMidDb + c.outHighDb) * 0.5
          : (c.inMidDb + c.inHighDb) * 0.5;
      yNorm = Math.max(0, Math.min(1, (db + 12) / 12));
    }

    const x = (p * 100).toFixed(1);
    const y = (94 - yNorm * 86).toFixed(1);
    points.push(`${x},${y}`);
  }

  return points.join(' ');
}

function DualBandWave({
  lowPeaks,
  highPeaks,
  bars,
  style,
  deckRole,
  progress,
  isTransitionActive,
}: {
  readonly lowPeaks?: readonly number[];
  readonly highPeaks?: readonly number[];
  readonly bars: TransitionBars;
  readonly style: TransitionStyle;
  readonly deckRole: 'out' | 'in';
  readonly progress: number;
  readonly isTransitionActive: boolean;
}) {
  const low = lowPeaks && lowPeaks.length > 0 ? lowPeaks : new Array<number>(48).fill(0.38);
  const high = highPeaks && highPeaks.length > 0 ? highPeaks : new Array<number>(48).fill(0.32);

  const gainLine = useMemo(
    () => buildCurvePolyline(style, deckRole, 'gain'),
    [style, deckRole]
  );
  const lowLine = useMemo(
    () => buildCurvePolyline(style, deckRole, 'low'),
    [style, deckRole]
  );
  const midHighLine = useMemo(
    () => buildCurvePolyline(style, deckRole, 'midHigh'),
    [style, deckRole]
  );

  return (
    <div className="stacked-wave-box">
      <div className="stacked-wave-bars" aria-hidden="true">
        {low.map((lowVal, idx) => {
          const highVal = high[idx] ?? 0.25;
          const lowH = Math.max(12, Math.round(lowVal * 95));
          const highH = Math.max(10, Math.round(highVal * 82));
          return (
            <div key={idx} className="dual-bar-col">
              <span className="dual-bar-high" style={{ height: `${highH}%` }} />
              <span className="dual-bar-low" style={{ height: `${lowH}%` }} />
            </div>
          );
        })}
      </div>

      {/* Grille verticale des mesures (4 / 8 / 16 bars) + Courbes Jaune / Cyan / Rose */}
      <svg
        className="automation-svg"
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {Array.from({ length: bars - 1 }, (_, idx) => {
          const x = ((idx + 1) / bars) * 100;
          const isBarGroup = (idx + 1) % 4 === 0;
          return (
            <line
              key={idx}
              x1={x}
              y1={0}
              x2={x}
              y2={100}
              stroke={isBarGroup ? 'rgba(255,255,255,0.22)' : 'rgba(255,255,255,0.08)'}
              strokeWidth={isBarGroup ? 0.55 : 0.35}
            />
          );
        })}
        <polyline
          fill="none"
          stroke="#ec4899"
          strokeWidth="1.4"
          strokeOpacity="0.88"
          points={midHighLine}
        />
        <polyline
          fill="none"
          stroke="#22d3ee"
          strokeWidth="1.6"
          strokeOpacity="0.95"
          points={lowLine}
        />
        <polyline
          fill="none"
          stroke="#facc15"
          strokeWidth="1.8"
          strokeOpacity="0.98"
          points={gainLine}
        />
      </svg>

      {isTransitionActive && (
        <div
          className="transition-playhead"
          style={{ left: `${Math.min(100, progress * 100)}%` }}
        />
      )}
    </div>
  );
}

export function TransitionDeckVisualizer({
  activeDeck,
  standbyDeck,
  nextPreview,
  transition,
  selectedBars,
  selectedStyle,
  onChangeBars,
}: TransitionDeckVisualizerProps) {
  const effectiveBars = transition?.transitionBars ?? selectedBars;
  const effectiveStyle = transition?.style ?? selectedStyle;
  const isTransitionActive = transition?.isActive === true;
  const progress = transition?.progress ?? 0;

  const nextBpm = standbyDeck.bpm ?? nextPreview?.analysis?.bpm;
  const nextKey = standbyDeck.camelotKey ?? nextPreview?.analysis?.camelotKey;
  const compat = computeHarmonicCompatibility(activeDeck.camelotKey, nextKey);

  return (
    <div className="stacked-dj-panel">
      {/* PISTE SORTANTE (DECK A) */}
      <div className="stacked-track-card active">
        <div className="stacked-track-head">
          <div className="stacked-track-meta">
            <span className="deck-tag">DECK {activeDeck.deckId}</span>
            <strong className="deck-track-title">
              {activeDeck.title ?? 'Aucune piste chargée'}
            </strong>
            <span className="deck-track-artist">
              {activeDeck.artist ?? 'Importe tes fichiers audio ou le Pack Démo'}
            </span>
          </div>
          <div className="dsp-badges">
            {activeDeck.camelotKey && (
              <span className="camelot-badge">{activeDeck.camelotKey}</span>
            )}
            <span className="bpm-chip">
              {activeDeck.bpm ? `${activeDeck.bpm} BPM` : '— BPM'}
            </span>
          </div>
        </div>

        <DualBandWave
          lowPeaks={activeDeck.lowPeaks}
          highPeaks={activeDeck.highPeaks}
          bars={effectiveBars}
          style={effectiveStyle}
          deckRole="out"
          progress={progress}
          isTransitionActive={isTransitionActive}
        />
      </div>

      {/* SÉLECTEUR RAPIDE 4 / 8 / 16 BARS + LÉGENDE COURBES */}
      <div className="bars-toolbar">
        <div className="bars-segmented" role="group" aria-label="Durée en mesures">
          {([4, 8, 16] as const).map((bars) => (
            <button
              key={bars}
              type="button"
              className={`bars-btn ${selectedBars === bars ? 'selected' : ''}`}
              onClick={() => onChangeBars(bars)}
            >
              {bars} bars
            </button>
          ))}
        </div>

        <div className="curve-legend">
          <span className="legend-item legend-vol">Vol</span>
          <span className="legend-item legend-bass">Bass</span>
          <span className="legend-item legend-high">Mid/High</span>
          {activeDeck.camelotKey && nextKey && (
            <span className={`camelot-compat ${compat >= 0.85 ? 'good' : ''}`}>
              {compat >= 0.85 ? 'Harmonique ✓' : `Compat ${Math.round(compat * 100)}%`}
            </span>
          )}
        </div>
      </div>

      {/* PISTE ENTRANTE (DECK B) */}
      <div className="stacked-track-card">
        <div className="stacked-track-head">
          <div className="stacked-track-meta">
            <span className="deck-tag">DECK {standbyDeck.deckId}</span>
            <strong className="deck-track-title">
              {standbyDeck.title ?? nextPreview?.title ?? 'En attente de piste'}
            </strong>
            <span className="deck-track-artist">
              {standbyDeck.artist ?? nextPreview?.artist ?? 'Fin de file'}
            </span>
          </div>
          <div className="dsp-badges">
            {nextKey && <span className="camelot-badge">{nextKey}</span>}
            <span className="bpm-chip">
              {nextBpm ? `${nextBpm} BPM` : '— BPM'}
            </span>
          </div>
        </div>

        <DualBandWave
          lowPeaks={standbyDeck.lowPeaks ?? nextPreview?.analysis?.lowPeaks}
          highPeaks={standbyDeck.highPeaks ?? nextPreview?.analysis?.highPeaks}
          bars={effectiveBars}
          style={effectiveStyle}
          deckRole="in"
          progress={progress}
          isTransitionActive={isTransitionActive}
        />
      </div>
    </div>
  );
}
