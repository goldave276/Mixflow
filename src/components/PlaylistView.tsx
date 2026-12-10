import { useMemo, useRef, useState } from 'react';
import type {
  OnlineLibrarySearchResult,
  OnlineProviderFilter,
  OnlineTrackResult,
} from '../audio/ai/onlineLibraryClient';
import type {
  AsyncState,
  LocalAudioAsset,
  MixPlaylist,
  PlaylistTrackItem,
} from '../types/music';

interface PlaylistViewProps {
  readonly playlistsState: AsyncState<readonly MixPlaylist[]>;
  readonly activePlaylistId: string | null;
  readonly assets: readonly LocalAudioAsset[];
  readonly currentPlayingItemId: string | null;
  readonly ingestionProgress: string | null;
  readonly isGeneratingDemo: boolean;
  readonly onSelectPlaylist: (id: string) => void;
  readonly onCreatePlaylist: (name: string, initialAssetIds?: readonly string[]) => void;
  readonly onDeletePlaylist: (id: string) => void;
  readonly onAddTrackToPlaylist: (playlistId: string, assetId: string) => void;
  readonly onAddTracksToPlaylist?: (playlistId: string, assetIds: readonly string[]) => void;
  readonly onRemoveTracksFromPlaylist: (
    playlistId: string,
    itemIds: readonly string[]
  ) => void;
  readonly onDeleteAssets: (assetIds: readonly string[]) => void;
  readonly onFilesSelected: (files: FileList) => void;
  readonly onLoadDemoPack: () => void;
  readonly autoOrderEnabled: boolean;
  readonly onToggleAutoOrder: (playlistId: string) => void;
  readonly riotOnline: boolean;
  readonly riotLiveConnected: boolean;
  readonly riotBridgeEnabled: boolean;
  readonly riotCurating: boolean;
  readonly riotRationale: string | null;
  readonly riotDirectiveCount: number;
  readonly onToggleRiotBridge: () => void;
  readonly onCurateWithRiot: (playlistId: string, prompt: string) => void;
  readonly onAutoDjMix: (playlistId: string) => void;
  readonly onPlayItem: (item: PlaylistTrackItem) => void;
  readonly onMoveTrack: (playlistId: string, itemId: string, offset: -1 | 1) => void;
  readonly onExportPlaylist: (playlistId: string) => void;
  readonly onImportPlaylistFile: (file: File) => void;
  readonly isOnline: boolean;
  readonly importingOnlineKey: string | null;
  readonly onSearchOnline: (
    query: string,
    provider: OnlineProviderFilter
  ) => Promise<OnlineLibrarySearchResult>;
  readonly onImportOnlineTrack: (
    track: OnlineTrackResult,
    via: 'backend' | 'audius-direct',
    playNow: boolean
  ) => void;
}

function formatTrackDuration(totalSec: number | undefined): string {
  if (!totalSec || !Number.isFinite(totalSec) || totalSec <= 0) return '';
  const rounded = Math.floor(totalSec);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
}

export function PlaylistView({
  playlistsState,
  activePlaylistId,
  assets,
  currentPlayingItemId,
  ingestionProgress,
  isGeneratingDemo,
  onSelectPlaylist,
  onCreatePlaylist,
  onDeletePlaylist,
  onAddTrackToPlaylist,
  onAddTracksToPlaylist,
  onRemoveTracksFromPlaylist,
  onDeleteAssets,
  onFilesSelected,
  onLoadDemoPack,
  autoOrderEnabled,
  onToggleAutoOrder,
  riotOnline,
  riotLiveConnected,
  riotBridgeEnabled,
  riotCurating,
  riotRationale,
  riotDirectiveCount,
  onToggleRiotBridge,
  onCurateWithRiot,
  onAutoDjMix,
  onPlayItem,
  onMoveTrack,
  onExportPlaylist,
  onImportPlaylistFile,
  isOnline,
  importingOnlineKey,
  onSearchOnline,
  onImportOnlineTrack,
}: PlaylistViewProps) {
  const filesInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const playlistImportInputRef = useRef<HTMLInputElement | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [showNewPlaylist, setShowNewPlaylist] = useState(false);
  const [newPlaylistName, setNewPlaylistName] = useState('');
  const [newPlaylistAssetIds, setNewPlaylistAssetIds] = useState<ReadonlySet<string>>(
    () => new Set()
  );
  const [showRiotCopilot, setShowRiotCopilot] = useState(false);
  const [riotPrompt, setRiotPrompt] = useState('');
  const [showOnlineCatalog, setShowOnlineCatalog] = useState(false);
  const [onlineQuery, setOnlineQuery] = useState('');
  const [onlineProvider, setOnlineProvider] = useState<OnlineProviderFilter>('all');
  const [isSearchingOnline, setIsSearchingOnline] = useState(false);
  const [onlineSearchError, setOnlineSearchError] = useState<string | null>(null);
  const [onlineResults, setOnlineResults] = useState<OnlineLibrarySearchResult | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedItemIds, setSelectedItemIds] = useState<ReadonlySet<string>>(
    () => new Set()
  );

  const assetById = useMemo(
    () => new Map<string, LocalAudioAsset>(assets.map((a) => [a.assetId, a])),
    [assets]
  );

  const playlists =
    playlistsState.status === 'success' ? playlistsState.data : [];
  const activePlaylist =
    playlists.find((p) => p.id === activePlaylistId) ?? playlists[0] ?? null;

  const customPlaylists = playlists.filter((p) => p.source === 'custom');

  const filteredTracks = useMemo(() => {
    if (!activePlaylist) return [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return activePlaylist.tracks;
    return activePlaylist.tracks.filter((item) => {
      return (
        item.meta.title.toLowerCase().includes(q) ||
        item.meta.artists.join(' ').toLowerCase().includes(q)
      );
    });
  }, [activePlaylist, searchQuery]);

  // Réordonnancement uniquement sur la vue complète : index visibles = index réels.
  const canReorder = searchQuery.trim() === '' && !selectionMode;

  const visibleSelectedItems = useMemo(
    () => filteredTracks.filter((t) => selectedItemIds.has(t.itemId)),
    [filteredTracks, selectedItemIds]
  );

  const toggleItemSelected = (itemId: string) => {
    setSelectedItemIds((prev) => {
      const next = new Set(prev);
      if (next.has(itemId)) {
        next.delete(itemId);
      } else {
        next.add(itemId);
      }
      return next;
    });
  };

  const toggleSelectAllVisible = () => {
    if (
      filteredTracks.length > 0 &&
      visibleSelectedItems.length === filteredTracks.length
    ) {
      setSelectedItemIds(new Set());
    } else {
      setSelectedItemIds(new Set(filteredTracks.map((t) => t.itemId)));
    }
  };

  const exitSelectionMode = () => {
    setSelectionMode(false);
    setSelectedItemIds(new Set());
  };

  const handleCreateSubmit = () => {
    const trimmed = newPlaylistName.trim();
    if (!trimmed) return;
    onCreatePlaylist(trimmed, Array.from(newPlaylistAssetIds));
    setNewPlaylistName('');
    setNewPlaylistAssetIds(new Set());
    setShowNewPlaylist(false);
  };

  const toggleNewPlaylistAsset = (assetId: string) => {
    setNewPlaylistAssetIds((prev) => {
      const next = new Set(prev);
      if (next.has(assetId)) next.delete(assetId);
      else next.add(assetId);
      return next;
    });
  };

  const handleOnlineSearchSubmit = async () => {
    const trimmed = onlineQuery.trim();
    if (!trimmed || isSearchingOnline) return;
    setIsSearchingOnline(true);
    setOnlineSearchError(null);
    try {
      const res = await onSearchOnline(trimmed, onlineProvider);
      setOnlineResults(res);
    } catch (err) {
      setOnlineSearchError(
        err instanceof Error ? err.message : 'Erreur lors de la recherche en ligne.'
      );
    } finally {
      setIsSearchingOnline(false);
    }
  };

  return (
    <section
      className={`card ${isDragging ? 'dropzone-active' : ''}`}
      aria-label="Bibliothèque audio locale et playlists"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        if (e.dataTransfer.files.length > 0) {
          onFilesSelected(e.dataTransfer.files);
        }
      }}
    >
      <div className="card-header">
        <h2 className="card-title">Bibliothèque & Playlists</h2>
        <span className="bpm-chip">{assets.length} pistes offline</span>
      </div>

      <div className="upload-bar">
        <input
          ref={filesInputRef}
          id="mixflow-audio-files"
          name="audioFiles"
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
          id="mixflow-audio-folder"
          name="audioFolder"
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
          className="btn btn-primary btn-sm"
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
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={isGeneratingDemo}
          onClick={onLoadDemoPack}
        >
          {isGeneratingDemo ? 'Synthèse…' : '🎧 Pack Démo'}
        </button>
        <input
          ref={playlistImportInputRef}
          id="mixflow-import-playlist"
          name="importPlaylist"
          type="file"
          accept=".json,.m3u,.m3u8,application/json,audio/x-mpegurl"
          className="hidden-file-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              onImportPlaylistFile(file);
              e.target.value = '';
            }
          }}
        />
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => setShowNewPlaylist((v) => !v)}
        >
          + Playlist
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => playlistImportInputRef.current?.click()}
        >
          ↑ Importer
        </button>
        <button
          type="button"
          className={`btn btn-secondary btn-sm mode-toggle ${showOnlineCatalog ? 'active' : ''}`}
          aria-pressed={showOnlineCatalog}
          onClick={() => setShowOnlineCatalog((v) => !v)}
        >
          🌐 Sons en ligne
        </button>
      </div>

      {showOnlineCatalog && (
        <div className="online-library-panel" role="region" aria-label="Recherche de sons en ligne">
          <div className="quick-feedback-row">
            <span className="quick-feedback-label">
              Catalogue en ligne {isOnline ? '(Audius · Jamendo · Freesound)' : '(Hors-ligne)'}
            </span>
            {onlineResults && (
              <span className="quick-feedback-meta">
                Source : {onlineResults.via === 'backend' ? 'MixFlow Engine' : 'Audius Direct'}
              </span>
            )}
          </div>
          <div className="upload-bar">
            <input
              id="mixflow-online-search"
              name="onlineSearch"
              type="search"
              className="text-input"
              style={{ flex: 1 }}
              placeholder="Rechercher un titre, artiste ou genre (ex. Burna Boy, Amapiano, House)…"
              aria-label="Rechercher un titre ou son en ligne"
              value={onlineQuery}
              onChange={(e) => setOnlineQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void handleOnlineSearchSubmit();
              }}
            />
            <select
              id="mixflow-online-provider"
              name="onlineProvider"
              aria-label="Source du catalogue en ligne"
              className="btn btn-secondary btn-sm"
              value={onlineProvider}
              onChange={(e) => setOnlineProvider(e.target.value as OnlineProviderFilter)}
            >
              <option value="all">Toutes sources</option>
              <option value="audius">Audius</option>
              <option value="jamendo">Jamendo (CC)</option>
              <option value="freesound">Freesound</option>
            </select>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={!isOnline || !onlineQuery.trim() || isSearchingOnline}
              onClick={() => void handleOnlineSearchSubmit()}
            >
              {isSearchingOnline ? 'Recherche…' : 'Chercher'}
            </button>
          </div>

          {onlineSearchError && (
            <div className="error-banner">{onlineSearchError}</div>
          )}

          {onlineResults && onlineResults.items.length === 0 && !onlineSearchError && (
            <div className="quick-feedback-meta">Aucun morceau trouvé pour « {onlineResults.query} ».</div>
          )}

          {onlineResults && onlineResults.items.length > 0 && (
            <ul className="online-results-list">
              {onlineResults.items.map((track) => {
                const key = `online:${track.provider}:${track.trackId}`;
                const isBusy = importingOnlineKey === key;
                const alreadyCached = assets.some((a) => a.sourceKey === key);
                return (
                  <li key={key} className="online-result-row">
                    <div className="track-main">
                      <div className="track-title">
                        {track.title}
                        <span className="badge badge-exact" style={{ marginLeft: 6 }}>
                          {track.provider}
                        </span>
                      </div>
                      <div className="track-sub">
                        {track.artist} · {formatTrackDuration(track.durationSec)}
                        {track.genre ? ` · ${track.genre}` : ''}
                      </div>
                    </div>
                    <div className="track-actions">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={Boolean(importingOnlineKey)}
                        onClick={() => onImportOnlineTrack(track, onlineResults.via, false)}
                      >
                        {isBusy ? 'Import…' : alreadyCached ? '✓ En cache' : '+ File'}
                      </button>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={Boolean(importingOnlineKey)}
                        onClick={() => onImportOnlineTrack(track, onlineResults.via, true)}
                      >
                        {isBusy ? '…' : '▶ Mixer'}
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}

      {showNewPlaylist && (
        <div className="new-playlist-panel">
          <div className="upload-bar">
            <input
              id="mixflow-new-playlist"
              name="newPlaylistName"
              type="text"
              className="text-input"
              style={{ flex: 1 }}
              placeholder="Nom de la playlist (ex. Soirée Afro)"
              aria-label="Nom de la nouvelle playlist"
              value={newPlaylistName}
              onChange={(e) => setNewPlaylistName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleCreateSubmit();
              }}
            />
            <button
              type="button"
              className="btn btn-success btn-sm"
              onClick={handleCreateSubmit}
            >
              Créer{newPlaylistAssetIds.size > 0 ? ` (${newPlaylistAssetIds.size})` : ''}
            </button>
          </div>
          {assets.length > 0 && (
            <div className="new-playlist-picker">
              <div className="quick-feedback-row">
                <span className="quick-feedback-meta">
                  Cocher les sons à inclure ({newPlaylistAssetIds.size}/{assets.length})
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    setNewPlaylistAssetIds(
                      newPlaylistAssetIds.size === assets.length
                        ? new Set()
                        : new Set(assets.map((a) => a.assetId))
                    )
                  }
                >
                  {newPlaylistAssetIds.size === assets.length ? 'Tout décocher' : 'Tout cocher'}
                </button>
              </div>
              <div className="new-playlist-tracks">
                {assets.map((asset) => {
                  const checked = newPlaylistAssetIds.has(asset.assetId);
                  return (
                    <label key={asset.assetId} className="new-playlist-track-option">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleNewPlaylistAsset(asset.assetId)}
                      />
                      <span>
                        {asset.title} — <small>{asset.artist}</small>
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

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
              Glisse tes fichiers MP3/M4A/FLAC ici, choisis un dossier local ou génère le Pack Démo Club (120–124 BPM).
            </span>
            <div className="upload-bar">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => filesInputRef.current?.click()}
              >
                Ajouter mes musiques
              </button>
              <button
                type="button"
                className="btn btn-success"
                disabled={isGeneratingDemo}
                onClick={onLoadDemoPack}
              >
                🎧 Pack Démo Club
              </button>
            </div>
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
                onClick={() => {
                  onSelectPlaylist(pl.id);
                  setSelectedItemIds(new Set());
                }}
              >
                {pl.name} ({pl.tracks.length})
              </button>
            ))}
          </div>

          <div className="card-header">
            <input
              id="mixflow-track-search"
              name="trackSearch"
              type="search"
              className="text-input search-input"
              placeholder="Filtrer par titre ou artiste…"
              aria-label="Filtrer par titre ou artiste"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <div className="upload-bar">
              {activePlaylist.tracks.length >= 2 && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={riotCurating}
                  onClick={() => onAutoDjMix(activePlaylist.id)}
                  title="Organiser automatiquement la playlist pour des transitions fluides sans rien configurer"
                >
                  {riotCurating ? 'Auto-DJ…' : '🤖 Auto-DJ'}
                </button>
              )}
              {activePlaylist.tracks.length >= 2 && (
                <button
                  type="button"
                  className={`btn btn-secondary btn-sm mode-toggle ${autoOrderEnabled ? 'active' : ''}`}
                  aria-pressed={autoOrderEnabled}
                  onClick={() => onToggleAutoOrder(activePlaylist.id)}
                  title="Trier automatiquement par compatibilité BPM, Camelot et énergie tout en gardant ↑/↓ manuels possibles"
                >
                  {autoOrderEnabled ? '✨ Auto-ordre ON' : '✨ Auto-ordre OFF'}
                </button>
              )}
              {activePlaylist.tracks.length >= 2 && (
                <button
                  type="button"
                  className={`btn btn-secondary btn-sm mode-toggle ${showRiotCopilot ? 'active' : ''}`}
                  aria-pressed={showRiotCopilot}
                  onClick={() => setShowRiotCopilot((v) => !v)}
                >
                  ⚡ RIOT DJ {riotLiveConnected ? '●' : ''}
                </button>
              )}
              {activePlaylist.tracks.length > 0 && (
                <button
                  type="button"
                  className={`btn btn-secondary btn-sm mode-toggle ${selectionMode ? 'active' : ''}`}
                  aria-pressed={selectionMode}
                  onClick={() => {
                    if (selectionMode) {
                      exitSelectionMode();
                    } else {
                      setSelectionMode(true);
                    }
                  }}
                >
                  {selectionMode ? '✕ Annuler sélection' : '☑ Sélectionner'}
                </button>
              )}
              {activePlaylist.tracks.length > 0 && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onExportPlaylist(activePlaylist.id)}
                >
                  ↓ Exporter
                </button>
              )}
              {activePlaylist.source !== 'local_library' && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => onDeletePlaylist(activePlaylist.id)}
                >
                  Supprimer
                </button>
              )}
            </div>
          </div>

          {showRiotCopilot && (
            <div className="riot-copilot-bar" role="region" aria-label="Copilote DJ RIOT">
              <div className="quick-feedback-row">
                <span className="quick-feedback-label">
                  Copilote RIOT {riotOnline ? '· Connecté (:8790)' : '· Hors ligne'}
                </span>
                <button
                  type="button"
                  className={`btn btn-secondary btn-sm mode-toggle ${riotBridgeEnabled && riotLiveConnected ? 'active' : ''}`}
                  aria-pressed={riotBridgeEnabled}
                  onClick={onToggleRiotBridge}
                >
                  {riotBridgeEnabled
                    ? riotLiveConnected
                      ? '🎙️ Gestes & Voix ON'
                      : '🎙️ En attente RIOT'
                    : '🎙️ Gestes OFF'}
                </button>
              </div>
              <div className="upload-bar">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={riotCurating}
                  onClick={() =>
                    onCurateWithRiot(
                      activePlaylist.id,
                      'Set soirée club progressif avec drops nets et énergie montante, sans clash vocal'
                    )
                  }
                >
                  🔥 Soirée
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={riotCurating}
                  onClick={() =>
                    onCurateWithRiot(
                      activePlaylist.id,
                      'Ambiance détente et transitions longues très douces sans rupture brutale'
                    )
                  }
                >
                  🌊 Détente
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={riotCurating}
                  onClick={() =>
                    onCurateWithRiot(
                      activePlaylist.id,
                      'Fluidité harmonique maximale et protection vocale stricte sur chaque transition'
                    )
                  }
                >
                  🎯 Fluide
                </button>
              </div>
              <div className="upload-bar">
                <input
                  id="mixflow-riot-prompt"
                  name="riotPrompt"
                  type="text"
                  className="text-input"
                  style={{ flex: 1 }}
                  placeholder="Consigne DJ (ex. Montée Afro/Amapiano sans clash vocal)"
                  aria-label="Consigne pour le copilote DJ RIOT"
                  value={riotPrompt}
                  onChange={(e) => setRiotPrompt(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && riotPrompt.trim() && !riotCurating) {
                      onCurateWithRiot(activePlaylist.id, riotPrompt.trim());
                    }
                  }}
                />
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={!riotPrompt.trim() || riotCurating}
                  onClick={() => onCurateWithRiot(activePlaylist.id, riotPrompt.trim())}
                >
                  {riotCurating ? 'Curation…' : 'Organiser'}
                </button>
              </div>
              {riotRationale && (
                <div className="quick-feedback-meta">
                  {riotRationale}
                  {riotDirectiveCount > 0 ? ` (${riotDirectiveCount} directives de transition)` : ''}
                </div>
              )}
            </div>
          )}

          {selectionMode && filteredTracks.length > 0 && (
            <div className="selection-bar" role="region" aria-label="Actions de sélection multiple">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={toggleSelectAllVisible}
              >
                {visibleSelectedItems.length === filteredTracks.length
                  ? 'Tout désélectionner'
                  : `Tout sélectionner (${filteredTracks.length})`}
              </button>

              {customPlaylists.length > 0 && (
                <select
                  id="mixflow-batch-add-playlist"
                  name="batchAddPlaylist"
                  aria-label="Ajouter la sélection à une playlist"
                  className="btn btn-secondary btn-sm"
                  defaultValue=""
                  disabled={visibleSelectedItems.length === 0}
                  onChange={(e) => {
                    const targetId = e.target.value;
                    if (!targetId) return;
                    const ids = visibleSelectedItems.map((t) => t.assetId);
                    if (onAddTracksToPlaylist) {
                      onAddTracksToPlaylist(targetId, ids);
                    } else {
                      ids.forEach((id) => onAddTrackToPlaylist(targetId, id));
                    }
                    e.currentTarget.value = '';
                    exitSelectionMode();
                  }}
                >
                  <option value="">
                    + Ajouter à playlist ({visibleSelectedItems.length})…
                  </option>
                  {customPlaylists.map((pl) => (
                    <option key={pl.id} value={pl.id}>
                      {pl.name}
                    </option>
                  ))}
                </select>
              )}

              {activePlaylist.source === 'custom' && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={visibleSelectedItems.length === 0}
                  onClick={() => {
                    onRemoveTracksFromPlaylist(
                      activePlaylist.id,
                      visibleSelectedItems.map((t) => t.itemId)
                    );
                    exitSelectionMode();
                  }}
                >
                  Retirer de la playlist ({visibleSelectedItems.length})
                </button>
              )}

              <button
                type="button"
                className="btn btn-danger btn-sm"
                disabled={visibleSelectedItems.length === 0}
                onClick={() => {
                  onDeleteAssets(visibleSelectedItems.map((t) => t.assetId));
                  exitSelectionMode();
                }}
              >
                🗑 Supprimer ({visibleSelectedItems.length})
              </button>
            </div>
          )}

          {filteredTracks.length === 0 ? (
            <div className="state-box">
              <span>Aucune piste dans cette vue.</span>
            </div>
          ) : (
            <div className="track-list">
              {filteredTracks.map((item, rowIndex) => {
                const asset = assetById.get(item.assetId);
                const isCurrent = item.itemId === currentPlayingItemId;

                const isSelected = selectedItemIds.has(item.itemId);

                return (
                  <div
                    key={item.itemId}
                    className={`track-row ${isCurrent ? 'playing' : ''} ${
                      isSelected ? 'selected' : ''
                    }`}
                  >
                    {selectionMode && (
                      <input
                        id={`mixflow-select-${item.itemId}`}
                        name={`selectTrack_${item.itemId}`}
                        type="checkbox"
                        className="track-select-checkbox"
                        checked={isSelected}
                        aria-label={`Sélectionner ${item.meta.title}`}
                        onChange={() => toggleItemSelected(item.itemId)}
                      />
                    )}
                    <div className="track-info">
                      <div className="track-title">{item.meta.title}</div>
                      <div className="track-meta">
                        <span>{item.meta.artists.join(', ')}</span>
                        <span className="badge badge-exact">Hors-ligne</span>
                        {asset && asset.durationSec > 0 && (
                          <span>· {formatTrackDuration(asset.durationSec)}</span>
                        )}
                      </div>
                    </div>

                    <div className="upload-bar" style={{ justifyContent: 'flex-end' }}>
                      {canReorder && filteredTracks.length > 1 && (
                        <>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            aria-label={`Monter ${item.meta.title}`}
                            title="Monter"
                            disabled={rowIndex === 0}
                            onClick={() => onMoveTrack(activePlaylist.id, item.itemId, -1)}
                          >
                            ↑
                          </button>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            aria-label={`Descendre ${item.meta.title}`}
                            title="Descendre"
                            disabled={rowIndex === filteredTracks.length - 1}
                            onClick={() => onMoveTrack(activePlaylist.id, item.itemId, 1)}
                          >
                            ↓
                          </button>
                        </>
                      )}
                      {customPlaylists.length > 0 &&
                        activePlaylist.source !== 'custom' && (
                          <select
                            id={`mixflow-add-${item.itemId}`}
                            name={`addToPlaylist_${item.itemId}`}
                            aria-label={`Ajouter ${item.meta.title} à une playlist`}
                            className="text-input"
                            style={{ width: 'auto', maxWidth: 120, padding: '6px 8px' }}
                            defaultValue=""
                            onChange={(e) => {
                              if (e.target.value) {
                                onAddTrackToPlaylist(e.target.value, item.assetId);
                                e.target.value = '';
                              }
                            }}
                          >
                            <option value="">+ Playlist…</option>
                            {customPlaylists.map((cp) => (
                              <option key={cp.id} value={cp.id}>
                                {cp.name}
                              </option>
                            ))}
                          </select>
                        )}
                      {customPlaylists.length > 0 && (
                <select
                  id="mixflow-batch-add-playlist"
                  name="batchAddPlaylist"
                  aria-label="Ajouter la sélection à une playlist"
                  className="btn btn-secondary btn-sm"
                  defaultValue=""
                  disabled={visibleSelectedItems.length === 0}
                  onChange={(e) => {
                    const targetId = e.target.value;
                    if (!targetId) return;
                    const ids = visibleSelectedItems.map((t) => t.assetId);
                    if (onAddTracksToPlaylist) {
                      onAddTracksToPlaylist(targetId, ids);
                    } else {
                      ids.forEach((id) => onAddTrackToPlaylist(targetId, id));
                    }
                    e.currentTarget.value = '';
                    exitSelectionMode();
                  }}
                >
                  <option value="">
                    + Ajouter à playlist ({visibleSelectedItems.length})…
                  </option>
                  {customPlaylists.map((pl) => (
                    <option key={pl.id} value={pl.id}>
                      {pl.name}
                    </option>
                  ))}
                </select>
              )}

              {activePlaylist.source === 'custom' && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          aria-label={`Retirer ${item.meta.title} de la playlist`}
                          title="Retirer de la playlist"
                          onClick={() =>
                            onRemoveTracksFromPlaylist(activePlaylist.id, [item.itemId])
                          }
                        >
                          ✕
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm btn-danger-ghost"
                        aria-label={`Supprimer ${item.meta.title} de la bibliothèque`}
                        title="Supprimer le fichier audio"
                        onClick={() => onDeleteAssets([item.assetId])}
                      >
                        🗑
                      </button>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => onPlayItem(item)}
                      >
                        {isCurrent ? '▶ En cours' : '▶ Mix'}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </section>
  );
}
