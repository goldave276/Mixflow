import { useEffect, useState } from 'react';

type TutorialTab = 'keys' | 'online' | 'riot' | 'automix';

export interface TutorialModalProps {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly isOnline: boolean;
  readonly riotOnline: boolean;
  readonly riotLiveConnected: boolean;
  readonly storageUsedLabel: string;
  readonly onCheckBackendHealth: (signal: AbortSignal) => Promise<boolean>;
}

const TABS: ReadonlyArray<{ readonly id: TutorialTab; readonly label: string }> = [
  { id: 'keys', label: '🔑 Clés & Setup' },
  { id: 'online', label: '🌐 Sons en ligne' },
  { id: 'riot', label: '⚡ RIOT DJ & Gestes' },
  { id: 'automix', label: '🎛️ AutoMix & IA' },
];

export function TutorialModal({
  open,
  onClose,
  isOnline,
  riotOnline,
  riotLiveConnected,
  storageUsedLabel,
  onCheckBackendHealth,
}: TutorialModalProps) {
  const [activeTab, setActiveTab] = useState<TutorialTab>('keys');
  const [backendStatus, setBackendStatus] = useState<'checking' | 'online' | 'offline'>(
    'checking'
  );

  useEffect(() => {
    if (!open) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);

    const controller = new AbortController();
    const timer = globalThis.setTimeout(() => controller.abort(), 1500);
    setBackendStatus('checking');

    void onCheckBackendHealth(controller.signal)
      .then((ok) => {
        if (!controller.signal.aborted) {
          setBackendStatus(ok ? 'online' : 'offline');
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setBackendStatus('offline');
        }
      })
      .finally(() => {
        globalThis.clearTimeout(timer);
      });

    return () => {
      window.removeEventListener('keydown', onKeyDown);
      controller.abort();
      globalThis.clearTimeout(timer);
    };
  }, [open, onClose, onCheckBackendHealth]);

  if (!open) return null;

  return (
    <div
      className="tutorial-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <section
        className="tutorial-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="tutorial-dialog-title"
      >
        <header className="tutorial-header">
          <div>
            <h2 id="tutorial-dialog-title" className="tutorial-title">
              📖 Guide & Nouveautés MixFlow × RIOT
            </h2>
            <p className="tutorial-subtitle">
              Configuration multi-machines, clés API, recherche en ligne et copilote DJ.
            </p>
          </div>
          <button
            type="button"
            className="btn-ghost btn-compact"
            onClick={onClose}
            aria-label="Fermer le tutoriel"
          >
            ✕
          </button>
        </header>

        <div className="tutorial-status-grid" aria-label="État des services locaux">
          <div className="tutorial-status-chip is-ok">
            <span className="tutorial-chip-label">Cache PWA</span>
            <strong>{storageUsedLabel}</strong>
          </div>
          <div className={`tutorial-status-chip ${isOnline ? 'is-ok' : 'is-warn'}`}>
            <span className="tutorial-chip-label">Audius (0 clé)</span>
            <strong>{isOnline ? 'Prêt' : 'Hors-ligne'}</strong>
          </div>
          <div
            className={`tutorial-status-chip ${
              backendStatus === 'online'
                ? 'is-ok'
                : backendStatus === 'checking'
                  ? 'is-neutral'
                  : 'is-warn'
            }`}
          >
            <span className="tutorial-chip-label">Audio AI :18080</span>
            <strong>
              {backendStatus === 'checking'
                ? 'Test…'
                : backendStatus === 'online'
                  ? 'Connecté'
                  : 'Arrêté'}
            </strong>
          </div>
          <div className={`tutorial-status-chip ${riotOnline ? 'is-ok' : 'is-warn'}`}>
            <span className="tutorial-chip-label">RIOT :8790</span>
            <strong>
              {riotOnline
                ? riotLiveConnected
                  ? 'En ligne · WS'
                  : 'En ligne'
                : 'Arrêté'}
            </strong>
          </div>
        </div>

        <nav className="tutorial-tabs" aria-label="Sections du tutoriel">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={`tutorial-tab ${activeTab === tab.id ? 'is-active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>

        <div className="tutorial-body">
          {activeTab === 'keys' && (
            <div className="tutorial-section">
              <div className="tutorial-callout">
                <strong>Aucune clé payante obligatoire :</strong> le mixeur hors-ligne, la
                recherche <strong>Audius</strong> et <strong>RIOT avec Ollama local</strong>{' '}
                fonctionnent immédiatement sans aucune clé API.
              </div>

              <h3>1. Clés optionnelles à renseigner</h3>
              <ul className="tutorial-list">
                <li>
                  <code>JAMENDO_CLIENT_ID</code> dans <code>backend/.env</code> — gratuite sur{' '}
                  <code>developer.jamendo.com</code> (active le catalogue Creative Commons).
                </li>
                <li>
                  <code>FREESOUND_API_KEY</code> dans <code>backend/.env</code> — gratuite sur{' '}
                  <code>freesound.org/apiv2/apply</code> (active samples, boucles et FX).
                </li>
                <li>
                  <code>HF_TOKEN</code> dans <code>backend/.env</code> — utile uniquement si tu
                  actives <code>MIXFLOW_ENABLE_CLAP=1</code>.
                </li>
                <li>
                  <code>VITE_AUDIO_AI_URL</code> / <code>VITE_RIOT_URL</code> dans{' '}
                  <code>.env</code> — facultatives en local (défaut{' '}
                  <code>127.0.0.1:18080</code> et <code>127.0.0.1:8790</code>).
                </li>
                <li>
                  <strong>Côté RIOT Studio</strong> : tes clés LLM habituelles (ex.{' '}
                  <code>GROQ_API_KEY</code>) ou Ollama local (<code>0 clé</code>).
                </li>
              </ul>

              <h3>2. Démarrage universel (Windows / macOS / Linux)</h3>
              <pre className="tutorial-code">
{`# Terminal 1 — Interface MixFlow (obligatoire)
npm install
npm run dev

# Terminal 2 — Moteur Audio AI :18080 (recommandé : Stems, Duels, Jamendo/Freesound)
npm run engine:local

# Terminal 3 — RIOT Studio :8790 (optionnel : Copilote DJ, Gestes, Voix)
riot --app`}
              </pre>
              <p className="tutorial-note">
                Pour le backend Python la première fois : créez <code>backend/.venv</code>,
                installez <code>backend/requirements.txt</code> et assurez-vous que{' '}
                <code>ffmpeg</code> est dans votre <code>PATH</code>.
              </p>
            </div>
          )}

          {activeTab === 'online' && (
            <div className="tutorial-section">
              <h3>Chercher et mixer sans téléchargement manuel</h3>
              <ol className="tutorial-list">
                <li>
                  Dans le panneau Bibliothèque à droite, clique sur{' '}
                  <strong>🌐 Sons en ligne</strong>.
                </li>
                <li>
                  Tape un titre, artiste ou genre (ex. <em>Amapiano</em>, <em>Afro House</em>)
                  et choisis la source :
                  <ul>
                    <li>
                      <strong>Toutes sources</strong> : interroge le moteur <code>:18080</code>{' '}
                      (Audius + Jamendo + Freesound si configurés) et bascule automatiquement
                      sur Audius navigateur s’il est éteint.
                    </li>
                    <li>
                      <strong>Audius</strong> : morceaux complets sans aucune clé API.
                    </li>
                    <li>
                      <strong>Jamendo (CC)</strong> / <strong>Freesound</strong> : nécessitent{' '}
                      <code>npm run engine:local</code> + leur clé gratuite dans{' '}
                      <code>backend/.env</code>.
                    </li>
                  </ul>
                </li>
                <li>
                  Clique sur <strong>+ File</strong> pour télécharger dans le cache navigateur
                  (OPFS / IndexedDB) + lancer l’analyse MIR (BPM, Camelot, voix, structure), ou
                  directement sur <strong>▶ Mixer</strong> pour jouer immédiatement sur le deck.
                </li>
              </ol>
              <p className="tutorial-note">
                Une fois affichée avec <strong>✓ En cache</strong>, la piste reste mixable même
                sans connexion Internet.
              </p>
            </div>
          )}

          {activeTab === 'riot' && (
            <div className="tutorial-section">
              <h3>Mode Autonome Non-DJ (🤖 Auto-DJ + transitions auto)</h3>
              <p>
                Pas besoin d’être DJ ni de taper un prompt : clique simplement sur{' '}
                <strong>🤖 Auto-DJ</strong> pour que RIOT (ou le tri harmonique local hors ligne)
                organise automatiquement toute la playlist. Pendant la lecture avec AutoMix ON,
                RIOT choisit aussi tout seul chaque transition selon de vraies règles DJ (roue de
                Camelot ±1, beatmatch <code>±6 %</code> / demi-temps, rupture Open Format si
                écart &gt; <code>14 %</code>, protection anti-clash vocal).
              </p>

              <h3>Copilote DJ avancé (⚡ RIOT DJ)</h3>
              <p>
                Tu peux aussi cliquer sur <strong>⚡ RIOT DJ</strong> et choisir en 1 clic une
                ambiance (<strong>🔥 Soirée</strong>, <strong>🌊 Détente</strong>,{' '}
                <strong>🎯 Fluide</strong>) ou écrire ta propre consigne. MixFlow conserve 100 % du
                DSP et du beatmatch PLL.
              </p>

              <h3>Gestes caméra & Auto-Ducking Voix (WS /ws/dj)</h3>
              <p>
                Le bouton <strong>🎙️ Gestes & Voix ON</strong> dans le panneau RIOT DJ écoute les
                événements temps réel :
              </p>
              <ul className="tutorial-list">
                <li>
                  <strong>Main ouverte (1 s)</strong> → Play / Pause
                </li>
                <li>
                  <strong>Swipe droite</strong> → Déclenche la transition planifiée (ou piste
                  suivante)
                </li>
                <li>
                  <strong>Swipe gauche</strong> → Piste précédente
                </li>
                <li>
                  <strong>Pincement haut / bas</strong> → Volume master ±10 %
                </li>
                <li>
                  <strong>Poing fermé (1 s)</strong> → Stop
                </li>
                <li>
                  <strong>Voix TTS RIOT</strong> → Baisse automatiquement le mix à{' '}
                  <strong>40 %</strong> pendant l’annonce puis restaure ton volume exact.
                </li>
              </ul>

              <h3>Mixer depuis le chat ou la voix de RIOT</h3>
              <p className="tutorial-note">
                Demande directement dans RIOT : <em>« Enchaîne un mix entre X et Y »</em> —
                l’outil <code>enchainement_automix</code> appelle MixFlow <code>:18080</code>{' '}
                (Demucs + Critic) par défaut et bascule automatiquement sur le moteur local si
                besoin.
              </p>
            </div>
          )}

          {activeTab === 'automix' && (
            <div className="tutorial-section">
              <h3>Moteur DSP & IA locale embarquée</h3>
              <ul className="tutorial-list">
                <li>
                  <strong>Beatmatch PLL & EQ Sculpt</strong> : recalage temporel en phase,
                  crossfade égal-puissance et coupe des basses pour éviter les boues de fréquences.
                </li>
                <li>
                  <strong>Stems Demucs (optionnel)</strong> : créez{' '}
                  <code>backend/.venv-stems</code> avec <code>demucs</code> pour séparer
                  voix/batterie/basse sur les fenêtres de transition (compatible Windows, macOS
                  et Linux).
                </li>
                <li>
                  <strong>Duels A/B (⚔️)</strong> : compare deux rendus candidats à l’aveugle
                  pour entraîner localement le modèle de préférence DJ.
                </li>
                <li>
                  <strong>Playlists portables</strong> : exporte/importe tes setlists au format{' '}
                  <code>.mixflow.json</code> pour les réutiliser sur une autre machine.
                </li>
              </ul>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
