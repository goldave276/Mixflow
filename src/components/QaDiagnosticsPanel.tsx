import { useMemo } from 'react';
import { browserCanPlayType, probeFormatSupport } from '../audio/formatSupport';
import type { BotTransitionPlan, DeckSnapshot } from '../types/music';

export interface QaDiagnosticsPanelProps {
  readonly activeDeck: DeckSnapshot;
  readonly transition: BotTransitionPlan | null;
}

export function QaDiagnosticsPanel({
  activeDeck,
  transition,
}: QaDiagnosticsPanelProps) {
  const formatReport = useMemo(
    () => Array.from(probeFormatSupport(browserCanPlayType()).entries()),
    []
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
        <div className="diag-title">Raccourcis clavier</div>
        <p className="diag-reason">
          Espace : lecture/pause · S : stop · ←/→ : ±5 s · Shift+←/→ : piste · ↑/↓ : volume · M : muet
        </p>
      </div>
    </div>
  );
}
