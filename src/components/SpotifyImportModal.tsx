import { useState } from 'react';
import {
  clearSpotifySession,
  fetchPlaylistTracks,
  fetchUserPlaylists,
  getLoopbackUrl,
  getRedirectUri,
  getStoredSpotifyClientId,
  isLocalhostOrigin,
  startSpotifyLogin,
  type SpotifyPlaylistSummary,
  type SpotifySession,
} from '../spotify/spotifyAuth';
import {
  buildPlaylistFromSpotifyTracks,
  parseExportifyCsv,
  parseSpotifyJson,
} from '../spotify/playlistParsers';
import type { ImportedPlaylist } from '../types/music';

interface SpotifyImportModalProps {
  readonly isOpen: boolean;
  readonly session: SpotifySession | null;
  readonly onClose: () => void;
  readonly onPlaylistImported: (playlist: ImportedPlaylist) => Promise<void>;
  readonly onLoadDemoPack: () => Promise<void>;
  readonly onSessionCleared: () => void;
}

type ImportTab = 'oauth' | 'text' | 'demo';

const SAMPLE_CSV = `Track Name,Artist Name(s),Album Name,Duration (ms),Track URI
Midnight Pulse,MixFlow Studio,Club AutoMix Sessions,32000,spotify:track:demo1
Lomé Sunset Groove,"Kofi, Neon",Club AutoMix Sessions,32000,spotify:track:demo2
Neon Drift,Pulse Collective,Club AutoMix Sessions,32000,spotify:track:demo3`;

export function SpotifyImportModal({
  isOpen,
  session,
  onClose,
  onPlaylistImported,
  onLoadDemoPack,
  onSessionCleared,
}: SpotifyImportModalProps) {
  const [tab, setTab] = useState<ImportTab>('demo');
  const [clientId, setClientId] = useState<string>(() => getStoredSpotifyClientId());
  const [spotifyPlaylists, setSpotifyPlaylists] = useState<
    readonly SpotifyPlaylistSummary[]
  >([]);
  const [playlistName, setPlaylistName] = useState('Ma Playlist Spotify');
  const [rawText, setRawText] = useState('');
  const [status, setStatus] = useState<'idle' | 'loading' | 'error'>('idle');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedUri, setCopiedUri] = useState(false);

  if (!isOpen) return null;

  const redirectUri = getRedirectUri();

  const handleFetchSpotifyPlaylists = async () => {
    if (!session) return;
    setStatus('loading');
    setErrorMsg(null);
    try {
      const list = await fetchUserPlaylists(session.accessToken);
      setSpotifyPlaylists(list);
      setStatus('idle');
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Erreur Spotify.');
    }
  };

  const handleImportSpotifyPlaylist = async (pl: SpotifyPlaylistSummary) => {
    if (!session) return;
    setStatus('loading');
    setErrorMsg(null);
    try {
      const tracks = await fetchPlaylistTracks(session.accessToken, pl.id);
      const imported = buildPlaylistFromSpotifyTracks(
        pl.name,
        'spotify_oauth',
        tracks
      );
      await onPlaylistImported(imported);
      setStatus('idle');
      onClose();
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Échec import playlist.');
    }
  };

  const handleImportText = async () => {
    setStatus('loading');
    setErrorMsg(null);
    try {
      const trimmed = rawText.trim();
      const playlist =
        trimmed.startsWith('[') || trimmed.startsWith('{')
          ? parseSpotifyJson(trimmed, playlistName)
          : parseExportifyCsv(trimmed, playlistName);
      await onPlaylistImported(playlist);
      setStatus('idle');
      setRawText('');
      onClose();
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Format non reconnu.');
    }
  };

  const handleDemo = async () => {
    setStatus('loading');
    setErrorMsg(null);
    try {
      await onLoadDemoPack();
      setStatus('idle');
      onClose();
    } catch (err) {
      setStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Impossible de créer le pack démo.');
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Importer une playlist Spotify">
      <div className="modal-card">
        <div className="card-header">
          <h2 className="card-title">Transférer une playlist Spotify</h2>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClose}>
            ✕ Fermer
          </button>
        </div>

        <div className="modal-tabs">
          <button
            type="button"
            className={`btn btn-sm ${tab === 'demo' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setTab('demo')}
          >
            Pack Démo
          </button>
          <button
            type="button"
            className={`btn btn-sm ${tab === 'text' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setTab('text')}
          >
            CSV / JSON
          </button>
          <button
            type="button"
            className={`btn btn-sm ${tab === 'oauth' ? 'btn-spotify' : 'btn-secondary'}`}
            onClick={() => setTab('oauth')}
          >
            Spotify OAuth
          </button>
        </div>

        {errorMsg && <div className="error-banner">{errorMsg}</div>}

        {tab === 'demo' && (
          <div className="field-group">
            <p className="brand-sub">
              Génère immédiatement 4 pistes Club synthétisées hors-ligne (120–124 BPM, 32s chacune)
              et leur playlist Spotify associée pour tester le Bot Club DJ Bass-Swap sans fichier externe.
            </p>
            <button
              type="button"
              className="btn btn-primary"
              disabled={status === 'loading'}
              onClick={() => void handleDemo()}
            >
              {status === 'loading'
                ? 'Synthèse audio en cours…'
                : '🎧 Générer le Pack Démo Club (4 pistes)'}
            </button>
          </div>
        )}

        {tab === 'text' && (
          <div className="field-group">
            <label className="field-group">
              <span>Nom de la playlist</span>
              <input
                type="text"
                className="text-input"
                value={playlistName}
                onChange={(e) => setPlaylistName(e.target.value)}
              />
            </label>

            <label className="field-group">
              <span>Colle un CSV (Exportify) ou JSON Spotify, ou charge un fichier :</span>
              <input
                type="file"
                accept=".csv,.json,text/csv,application/json"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (!file) return;
                  setPlaylistName(file.name.replace(/\.(csv|json)$/i, ''));
                  void file.text().then((txt) => setRawText(txt));
                }}
              />
              <textarea
                className="textarea-input"
                placeholder="Track Name,Artist Name(s),Album Name,Duration (ms)..."
                value={rawText}
                onChange={(e) => setRawText(e.target.value)}
              />
            </label>

            <div className="upload-bar">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setRawText(SAMPLE_CSV)}
              >
                Insérer exemple CSV
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={status === 'loading' || rawText.trim().length === 0}
                onClick={() => void handleImportText()}
              >
                {status === 'loading' ? 'Importation…' : 'Importer la playlist'}
              </button>
            </div>
          </div>
        )}

        {tab === 'oauth' && (
          <div className="field-group">
            {isLocalhostOrigin() && (
              <div className="error-banner" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <span>
                  Spotify refuse <code>localhost</code> comme Redirect URI. Bascule sur l’adresse loopback{' '}
                  <code>127.0.0.1</code> :
                </span>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => window.location.assign(getLoopbackUrl())}
                >
                  Basculer sur {getLoopbackUrl()}
                </button>
              </div>
            )}
            <p className="brand-sub">
              Connexion OAuth 2.0 PKCE directe depuis le navigateur (zéro serveur).
              Ajoute cette Redirect URI dans ton Spotify Developer Dashboard :
            </p>
            <div className="upload-bar">
              <code className="text-input" style={{ flex: 1 }}>
                {redirectUri}
              </code>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  void navigator.clipboard?.writeText(redirectUri);
                  setCopiedUri(true);
                  setTimeout(() => setCopiedUri(false), 1800);
                }}
              >
                {copiedUri ? 'Copié ✓' : 'Copier URI'}
              </button>
            </div>
            <small className="brand-sub">
              Vérifie que l’URI dans Spotify Dashboard correspond exactement (avec le <code>/</code> final) et clique sur <strong>Save</strong>.
            </small>

            {!session ? (
              <>
                <label className="field-group">
                  <span>Spotify Client ID</span>
                  <input
                    type="text"
                    className="text-input"
                    placeholder="Ex: 4f8b9d..."
                    value={clientId}
                    onChange={(e) => setClientId(e.target.value)}
                  />
                </label>
                <button
                  type="button"
                  className="btn btn-spotify"
                  onClick={() => {
                    void startSpotifyLogin(clientId).catch((err: unknown) => {
                      setErrorMsg(
                        err instanceof Error ? err.message : 'Erreur lancement OAuth.'
                      );
                    });
                  }}
                >
                  Se connecter à Spotify
                </button>
              </>
            ) : (
              <>
                {!session.hasPlaybackScopes && (
                  <div className="bot-banner">
                    <span>
                      Autorise les droits de lecture pour jouer tes titres Spotify directement (Premium requis) :
                    </span>
                    <button
                      type="button"
                      className="btn btn-spotify btn-sm"
                      onClick={() => {
                        void startSpotifyLogin(clientId, true).catch((err: unknown) => {
                          setErrorMsg(
                            err instanceof Error ? err.message : 'Erreur réautorisation.'
                          );
                        });
                      }}
                    >
                      Activer lecture directe
                    </button>
                  </div>
                )}
                <div className="upload-bar">
                  <button
                    type="button"
                    className="btn btn-spotify"
                    disabled={status === 'loading'}
                    onClick={() => void handleFetchSpotifyPlaylists()}
                  >
                    {status === 'loading'
                      ? 'Chargement…'
                      : 'Charger mes playlists Spotify'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      clearSpotifySession();
                      onSessionCleared();
                      setSpotifyPlaylists([]);
                    }}
                  >
                    Déconnecter
                  </button>
                </div>

                {spotifyPlaylists.length > 0 && (
                  <div className="spotify-playlist-list">
                    {spotifyPlaylists.map((pl) => (
                      <div key={pl.id} className="track-row">
                        <div className="track-info">
                          <div className="track-title">{pl.name}</div>
                          <div className="track-meta">
                            <span>{pl.trackCount} titres</span>
                            <span>· {pl.ownerName}</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={status === 'loading'}
                          onClick={() => void handleImportSpotifyPlaylist(pl)}
                        >
                          Importer
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
