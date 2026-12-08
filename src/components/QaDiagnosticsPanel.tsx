import { useMemo } from 'react';
import { browserCanPlayType, probeFormatSupport } from '../audio/formatSupport';
import type { BotTransitionPlan, DeckSnapshot } from '../types/music';
import type { DuelStatus } from '../audio/ai/audioIntelligenceClient';

export interface QaDiagnosticsPanelProps {
  readonly activeDeck: DeckSnapshot;
  readonly transition: BotTransitionPlan | null;
  readonly duelStatus: DuelStatus | null;
  readonly stemsPrepState: 'idle' | 'preparing' | 'ready' | 'fallback';
  readonly stemsPrepReason: string | null;
  readonly onSkipNext: () => void;
}

export function QaDiagnosticsPanel({
  activeDeck,
  transition,
  duelStatus,
  stemsPrepState,
  stemsPrepReason,
  onSkipNext,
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
          Moteur Stems Python &amp; Secours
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
                className="btn btn-secondary btn-sm"
                onClick={onSkipNext}
              >
                ⏭ Passer
              </button>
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
        <div className="diag-title">IA Unifiée (Stems + Policy + Goût)</div>
        {duelStatus ? (
          <div className="upload-bar">
            <span className={`badge ${duelStatus.stemsAvailable ? 'badge-exact' : 'badge-warn'}`}>
              Stems : {duelStatus.stemsAvailable ? 'Actif' : 'Indisponible'}
            </span>
            <span className={`badge ${duelStatus.policyReady ? 'badge-exact' : 'badge-warn'}`}>
              Policy : {duelStatus.experienceCount} expériences
            </span>
            <span className={`badge ${duelStatus.tasteReady ? 'badge-exact' : 'badge-warn'}`}>
              Goût : {duelStatus.duelCount} duels
            </span>
          </div>
        ) : (
          <p className="diag-reason">
            Backend local non détecté : le lecteur utilise le fondu navigateur en secours.
          </p>
        )}
        {stemsPrepState === 'fallback' && stemsPrepReason && (
          <p className="diag-reason">
            Secours transition active : {stemsPrepReason}
          </p>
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
