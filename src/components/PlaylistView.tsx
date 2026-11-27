import { useRef } from 'react';
import { isPlayableSpotifyTrackId } from '../spotify/spotifyAuth';
import type {
  AsyncState,
  ImportedPlaylist,
  LocalAudioAsset,
  PlaylistTrackItem,
} from '../types/music';

interface PlaylistViewProps {
  readonly playlistsState: AsyncState<readonly ImportedPlaylist[]>;
  readonly activePlaylistId: string | null;
  readonly assets: readonly LocalAudioAsset[];
  readonly currentPlayingItemId: string | null;
  readonly ingestionProgress: string | null;
  readonly spotifyReady: boolean;
  readonly spotifyNeedsUpgrade: boolean;
  readonly spotifyError: string | null;
  readonly onSelectPlaylist: (id: string) => void;
  readonly onDeletePlaylist: (id: string) => void;
  readonly onFilesSelected: (files: FileList) => void;
  readonly onPlayItem: (item: PlaylistTrackItem) => void;
  readonly onPlaySpotifyItem: (item: PlaylistTrackItem) => void;
  readonly onActivateSpotifyPlayback: () => void;
  readonly onManualLink: (itemId: string, assetId: string) => void;
  readonly onOpenImport: () => void;
}

function matchBadgeLabel(item: PlaylistTrackItem): {
  readonly className: string;
  readonly text: string;
} {
  if (item.matchStatus === 'matched_exact') {
    return {
      className: 'badge badge-exact',
      text: `Exact ${Math.round(item.matchScore * 100)}%`,
    };
  }
  if (item.matchStatus === 'matched_fuzzy') {
    return {
      className: 'badge badge-fuzzy',
      text: `Approximatif ${Math.round(item.matchScore * 100)}%`,
    };
  }
  return { className: 'badge badge-unmatched', text: 'Fichier manquant' };
}

export function PlaylistView({
  playlistsState,
  activePlaylistId,
  assets,
  currentPlayingItemId,
  ingestionProgress,
  spotifyReady,
  spotifyNeedsUpgrade,
  spotifyError,
  onSelectPlaylist,
  onDeletePlaylist,
  onFilesSelected,
  onPlayItem,
  onPlaySpotifyItem,
  onActivateSpotifyPlayback,
  onManualLink,
  onOpenImport,
}: PlaylistViewProps) {
  const filesInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  const assetById = new Map<string, LocalAudioAsset>(
    assets.map((a) => [a.assetId, a])
  );

  const playlists =
    playlistsState.status === 'success' ? playlistsState.data : [];
  const activePlaylist =
    playlists.find((p) => p.id === activePlaylistId) ?? playlists[0] ?? null;

  const matchedCount = activePlaylist
    ? activePlaylist.tracks.filter((t) => t.localAssetId !== undefined).length
    : 0;
  const spotifyStreamableCount = activePlaylist
    ? activePlaylist.tracks.filter((t) =>
        isPlayableSpotifyTrackId(t.meta.spotifyId)
      ).length
    : 0;

  return (
    <section className="card" aria-label="Playlists et bibliothèque locale">
      <div className="card-header">
        <h2 className="card-title">Playlists & Fichiers Offline</h2>
        <span className="bpm-chip">{assets.length} fichiers en cache</span>
      </div>

      <div className="upload-bar">
        <input
          ref={filesInputRef}
          type="file"
          multiple
          accept="audio/*"
          className="hidden-file-input"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              onFilesSelected(e.target.files);
              e.target.value = '';
            }
          }}
        />
        <input
          ref={(el) => {
            folderInputRef.current = el;
            if (el) {
              el.setAttribute('webkitdirectory', '');
            }
          }}
          type="file"
          multiple
          accept="audio/*"
          className="hidden-file-input"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              onFilesSelected(e.target.files);
              e.target.value = '';
            }
          }}
        />
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => filesInputRef.current?.click()}
        >
          + Fichiers audio
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => folderInputRef.current?.click()}
        >
          + Dossier local
        </button>
      </div>

      {ingestionProgress && (
        <div className="bot-banner">
          <span>{ingestionProgress}</span>
        </div>
      )}

      {playlistsState.status === 'loading' && (
        <div className="state-box">Chargement de la bibliothèque hors-ligne…</div>
      )}

      {playlistsState.status === 'error' && (
        <div className="error-banner">{playlistsState.error}</div>
      )}

      {(playlistsState.status === 'empty' || !activePlaylist) &&
        playlistsState.status !== 'loading' && (
          <div className="state-box">
            <span>
              Aucune playlist importée. Transfère depuis Spotify ou génère le Pack Démo Club.
            </span>
            <button
              type="button"
              className="btn btn-spotify"
              onClick={onOpenImport}
            >
              Importer une playlist
            </button>
          </div>
        )}

      {activePlaylist && (
        <>
          <div className="playlist-tabs">
            {playlists.map((pl) => (
              <button
                key={pl.id}
                type="button"
                className={`playlist-tab ${
                  pl.id === activePlaylist.id ? 'active' : ''
                }`}
                onClick={() => onSelectPlaylist(pl.id)}
              >
                {pl.name} ({pl.tracks.length})
              </button>
            ))}
          </div>

          <div className="card-header">
            <span className="brand-sub">
              {matchedCount}/{activePlaylist.tracks.length} pistes hors-ligne
              {spotifyReady && spotifyStreamableCount > 0
                ? ` · ${spotifyStreamableCount} en stream Spotify`
                : ''}
            </span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => onDeletePlaylist(activePlaylist.id)}
            >
              Supprimer
            </button>
          </div>

          {spotifyNeedsUpgrade && spotifyStreamableCount > 0 && (
            <div className="bot-banner">
              <span>
                Active la lecture Spotify directe (Premium) pour jouer ces {spotifyStreamableCount} titres sans MP3 locaux :
              </span>
              <button
                type="button"
                className="btn btn-spotify btn-sm"
                onClick={onActivateSpotifyPlayback}
              >
                Autoriser lecture Spotify
              </button>
            </div>
          )}

          {spotifyError && <div className="error-banner">{spotifyError}</div>}

          <div className="track-list">
            {activePlaylist.tracks.map((item) => {
              const linkedAsset = item.localAssetId
                ? assetById.get(item.localAssetId)
                : undefined;
              const canStreamSpotify =
                !linkedAsset &&
                spotifyReady &&
                isPlayableSpotifyTrackId(item.meta.spotifyId);
              const badge =
                activePlaylist.source === 'local_folder' && linkedAsset
                  ? { className: 'badge badge-exact', text: 'Fichier local · Hors-ligne' }
                  : canStreamSpotify
                    ? { className: 'badge badge-exact', text: 'Spotify Stream' }
                    : matchBadgeLabel(item);
              const isCurrent = item.itemId === currentPlayingItemId;

              return (
                <div
                  key={item.itemId}
                  className={`track-row ${isCurrent ? 'playing' : ''}`}
                >
                  <div className="track-info">
                    <div className="track-title">{item.meta.title}</div>
                    <div className="track-meta">
                      <span>{item.meta.artists.join(', ')}</span>
                      <span className={badge.className}>{badge.text}</span>
                      {linkedAsset?.analysis && (
                        <span>· {linkedAsset.analysis.bpm} BPM</span>
                      )}
                    </div>
                  </div>

                  {linkedAsset ? (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => onPlayItem(item)}
                    >
                      {isCurrent ? '▶ En cours' : '▶ Mix'}
                    </button>
                  ) : (
                    <div className="upload-bar" style={{ justifyContent: 'flex-end' }}>
                      {canStreamSpotify && (
                        <button
                          type="button"
                          className="btn btn-spotify btn-sm"
                          onClick={() => onPlaySpotifyItem(item)}
                        >
                          {isCurrent ? '▶ En cours' : '▶ Spotify'}
                        </button>
                      )}
                      {assets.length > 0 && (
                        <select
                          aria-label={`Lier un fichier à ${item.meta.title}`}
                          className="text-input"
                          style={{ width: 'auto', maxWidth: 140, padding: '6px 8px' }}
                          defaultValue=""
                          onChange={(e) => {
                            if (e.target.value) {
                              onManualLink(item.itemId, e.target.value);
                            }
                          }}
                        >
                          <option value="">Lier MP3…</option>
                          {assets.map((asset) => (
                            <option key={asset.assetId} value={asset.assetId}>
                              {asset.fileName}
                            </option>
                          ))}
                        </select>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}
