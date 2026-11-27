import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { analyzeAudioBlob } from './audio/audioAnalyzer';
import { generateDemoPack } from './audio/demoSynth';
import {
  DualDeckEngine,
  type EngineState,
  type QueueEntry,
} from './audio/dualDeckEngine';
import {
  SpotifyPlayerEngine,
  type SpotifyEngineState,
} from './audio/spotifyPlayerEngine';
import { BotSettingsPanel } from './components/BotSettingsPanel';
import {
  DeckPlayer,
  type DeckPlayerViewState,
} from './components/DeckPlayer';
import { PlaylistView } from './components/PlaylistView';
import { SpotifyImportModal } from './components/SpotifyImportModal';
import {
  getStoredSpotifyClientId,
  getStoredSpotifySession,
  handleSpotifyCallback,
  startSpotifyLogin,
  type SpotifySession,
} from './spotify/spotifyAuth';
import {
  matchTrackToAssets,
  parseFileNameMetadata,
  rematchPlaylist,
} from './spotify/trackMatcher';
import {
  DEFAULT_AUTOMIX_CONFIG,
  deletePlaylist,
  getAllAssets,
  getAllPlaylists,
  getAutoMixConfig,
  saveAsset,
  saveAutoMixConfig,
  savePlaylist,
  updateAssetAnalysis,
} from './storage/libraryDb';
import { getStorageQuota, saveAudioBlob } from './storage/opfsStore';
import type {
  AsyncState,
  AutoMixConfig,
  ImportedPlaylist,
  LocalAudioAsset,
  PlaylistTrackItem,
} from './types/music';

function createAssetId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `asset_${crypto.randomUUID()}`;
  }
  return `asset_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 Mo';
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(1)} Mo`;
}

const LOCAL_LIBRARY_PLAYLIST_ID = 'pl_local_library';

function buildLocalLibraryPlaylist(
  localAssets: readonly LocalAudioAsset[]
): ImportedPlaylist {
  return {
    id: LOCAL_LIBRARY_PLAYLIST_ID,
    name: 'Mes fichiers locaux',
    source: 'local_folder',
    importedAt: Date.now(),
    tracks: localAssets.map((asset) => {
      const cleanName = asset.fileName
        .replace(/\.(mp3|m4a|aac|flac|wav|ogg|opus|webm)$/i, '')
        .replace(/^\d{1,3}[\s._-]+/, '')
        .trim();
      const parts = cleanName.split(/\s+[-–—]\s+/);
      const hasArtist = parts.length >= 2 && (parts[0]?.trim().length ?? 0) > 0;
      const artist = hasArtist ? (parts[0]?.trim() ?? 'Fichier local') : 'Fichier local';
      const title = hasArtist ? parts.slice(1).join(' - ').trim() || cleanName : cleanName;

      return {
        itemId: `local_${asset.assetId}`,
        meta: {
          spotifyId: `local_${asset.assetId}`,
          title: title || asset.fileName,
          artists: [artist],
          album: 'Bibliothèque hors-ligne',
          durationMs: Math.round(asset.durationSec * 1000),
        },
        matchStatus: 'matched_exact',
        matchScore: 1,
        localAssetId: asset.assetId,
      };
    }),
  };
}

function toLocalPlayerViewState(state: EngineState): DeckPlayerViewState {
  const next =
    state.currentIndex >= 0
      ? state.queue[state.currentIndex + 1]
      : undefined;
  return {
    activeDeck: state.activeDeck,
    queueCount: state.queue.length,
    currentIndex: state.currentIndex,
    nextPreview: next ? { title: next.title, artist: next.artist } : undefined,
    decks: state.decks,
    transition: state.transition,
    botStatusLabel: state.botStatusLabel,
    error: state.error,
  };
}

function toSpotifyPlayerViewState(sp: SpotifyEngineState): DeckPlayerViewState {
  const hasTrack = sp.title !== undefined;
  const activeState = sp.isPlaying ? 'playing' : hasTrack ? 'paused' : 'empty';

  return {
    activeDeck: 'A',
    queueCount: sp.queueCount,
    currentIndex: sp.currentIndex,
    nextPreview: sp.nextTitle
      ? { title: sp.nextTitle, artist: sp.nextArtist ?? '' }
      : undefined,
    decks: {
      A: {
        deckId: 'A',
        state: activeState,
        title: sp.title,
        artist: sp.artist,
        currentTimeSec: sp.positionSec,
        durationSec: sp.durationSec,
        playbackRate: 1,
        gain: sp.volume,
      },
      B: {
        deckId: 'B',
        state: sp.nextTitle ? 'ready' : 'empty',
        title: sp.nextTitle,
        artist: sp.nextArtist,
        currentTimeSec: 0,
        durationSec: 0,
        playbackRate: 1,
        gain: sp.fadePhase === 'fading_out' ? sp.fadeProgress : 0,
      },
    },
    transition:
      sp.durationSec > 12 && sp.nextTitle
        ? {
            fromDeck: 'A',
            toDeck: 'B',
            style: 'smooth_fade',
            durationSec: sp.fadeDurationSec,
            triggerAtSec: sp.triggerAtSec,
            targetPlaybackRate: 1,
            isActive: sp.fadePhase !== 'none',
            progress: sp.fadeProgress,
          }
        : null,
    botStatusLabel: sp.botStatusLabel,
    error: sp.error,
  };
}

export function App() {
  const engineRef = useRef<DualDeckEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new DualDeckEngine(DEFAULT_AUTOMIX_CONFIG);
  }
  const engine = engineRef.current;

  const spotifyEngineRef = useRef<SpotifyPlayerEngine | null>(null);
  if (!spotifyEngineRef.current) {
    spotifyEngineRef.current = new SpotifyPlayerEngine(DEFAULT_AUTOMIX_CONFIG);
  }
  const spotifyEngine = spotifyEngineRef.current;

  const [engineState, setEngineState] = useState<EngineState>(() => engine.getState());
  const [spotifyState, setSpotifyState] = useState<SpotifyEngineState>(() =>
    spotifyEngine.getState()
  );
  const [playbackMode, setPlaybackMode] = useState<'local' | 'spotify'>('local');
  const [config, setConfig] = useState<AutoMixConfig>(DEFAULT_AUTOMIX_CONFIG);
  const [playlistsState, setPlaylistsState] = useState<
    AsyncState<readonly ImportedPlaylist[]>
  >({ status: 'loading' });
  const [assets, setAssets] = useState<readonly LocalAudioAsset[]>([]);
  const [activePlaylistId, setActivePlaylistId] = useState<string | null>(null);
  const [isImportOpen, setIsImportOpen] = useState(false);
  const [spotifySession, setSpotifySession] = useState<SpotifySession | null>(() =>
    getStoredSpotifySession()
  );
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  const [storageUsedBytes, setStorageUsedBytes] = useState<number>(0);
  const [ingestionProgress, setIngestionProgress] = useState<string | null>(null);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const refreshQuota = useCallback(async () => {
    const quota = await getStorageQuota();
    setStorageUsedBytes(quota.usageBytes);
  }, []);

  useEffect(() => {
    const unsubscribe = engine.subscribe(setEngineState);
    const unsubSpotify = spotifyEngine.subscribe(setSpotifyState);
    return () => {
      unsubscribe();
      unsubSpotify();
      engine.dispose();
      spotifyEngine.disconnect();
    };
  }, [engine, spotifyEngine]);

  useEffect(() => {
    if (isOnline && spotifySession?.hasPlaybackScopes) {
      void spotifyEngine.connect(
        () => getStoredSpotifySession()?.accessToken ?? null
      );
    }
  }, [isOnline, spotifySession, spotifyEngine]);

  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    const bootstrap = async () => {
      try {
        const [loadedConfig, initialPlaylists, loadedAssets] = await Promise.all([
          getAutoMixConfig(),
          getAllPlaylists(),
          getAllAssets(),
        ]);

        if (cancelled) return;
        let loadedPlaylists = initialPlaylists;
        if (loadedAssets.length > 0) {
          const localPl = buildLocalLibraryPlaylist(loadedAssets);
          await savePlaylist(localPl);
          loadedPlaylists = await getAllPlaylists();
        }
        if (cancelled) return;

        setConfig(loadedConfig);
        engine.setConfig(loadedConfig);
        spotifyEngine.setConfig(loadedConfig);
        setAssets(loadedAssets);
        setPlaylistsState(
          loadedPlaylists.length > 0
            ? { status: 'success', data: loadedPlaylists }
            : { status: 'empty' }
        );
        if (loadedPlaylists[0]) {
          setActivePlaylistId(loadedPlaylists[0].id);
        }
        await refreshQuota();

        const callbackSession = await handleSpotifyCallback();
        if (!cancelled && callbackSession) {
          setSpotifySession(callbackSession);
          setIsImportOpen(true);
        }
      } catch (err) {
        if (cancelled) return;
        const message =
          err instanceof Error ? err.message : 'Erreur chargement bibliothèque.';
        setGlobalError(message);
        setPlaylistsState({ status: 'error', error: message });
      }
    };

    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, [engine, spotifyEngine, refreshQuota]);

  const activePlaylist = useMemo(() => {
    if (playlistsState.status !== 'success') return null;
    return (
      playlistsState.data.find((p) => p.id === activePlaylistId) ??
      playlistsState.data[0] ??
      null
    );
  }, [playlistsState, activePlaylistId]);

  const queueEntries = useMemo<readonly QueueEntry[]>(() => {
    if (!activePlaylist) return [];
    const byId = new Map(assets.map((a) => [a.assetId, a]));
    const entries: QueueEntry[] = [];
    for (const item of activePlaylist.tracks) {
      if (!item.localAssetId) continue;
      const asset = byId.get(item.localAssetId);
      if (!asset) continue;
      entries.push({
        itemId: item.itemId,
        title: item.meta.title,
        artist: item.meta.artists.join(', '),
        coverUrl: item.meta.coverUrl,
        asset,
      });
    }
    return entries;
  }, [activePlaylist, assets]);

  useEffect(() => {
    engine.loadQueue(queueEntries);
  }, [engine, queueEntries]);

  const handleConfigChange = (next: AutoMixConfig) => {
    setConfig(next);
    engine.setConfig(next);
    spotifyEngine.setConfig(next);
    void saveAutoMixConfig(next);
  };

  const rematchAndPersistAllPlaylists = useCallback(
    async (nextAssets: readonly LocalAudioAsset[]) => {
      const current = await getAllPlaylists();
      const updated = current.map((pl) => rematchPlaylist(pl, nextAssets));
      await Promise.all(updated.map((pl) => savePlaylist(pl)));
      setPlaylistsState(
        updated.length > 0 ? { status: 'success', data: updated } : { status: 'empty' }
      );
    },
    []
  );

  const ingestLocalFiles = useCallback(
    async (files: readonly File[]) => {
      const audioFiles = files.filter(
        (f) =>
          f.type.startsWith('audio/') ||
          /\.(mp3|m4a|aac|flac|wav|ogg|opus|webm)$/i.test(f.name)
      );
      if (audioFiles.length === 0) {
        setGlobalError('Aucun fichier audio compatible détecté.');
        return;
      }

      setGlobalError(null);
      const nextAssets = [...assets];

      // Traitement séquentiel (1 fichier à la fois) pour préserver la RAM sur mobile
      for (let i = 0; i < audioFiles.length; i++) {
        const file = audioFiles[i];
        if (!file) continue;

        setIngestionProgress(
          `Analyse offline ${i + 1}/${audioFiles.length} : ${file.name}`
        );

        const assetId = createAssetId();
        const opfsPath = await saveAudioBlob(assetId, file);
        const parsed = parseFileNameMetadata(file.name);

        const baseAsset: LocalAudioAsset = {
          assetId,
          fileName: file.name,
          mimeType: file.type || 'audio/mpeg',
          sizeBytes: file.size,
          durationSec: 0,
          opfsPath,
          titleNormalized: parsed.title,
          artistNormalized: parsed.artist,
        };
        await saveAsset(baseAsset);

        const { durationSec, analysis } = await analyzeAudioBlob(file);
        const analyzedAsset =
          (await updateAssetAnalysis(assetId, analysis, durationSec)) ?? {
            ...baseAsset,
            durationSec,
            analysis,
          };

        nextAssets.push(analyzedAsset);
      }

      setAssets(nextAssets);
      const localPlaylist = buildLocalLibraryPlaylist(nextAssets);
      await savePlaylist(localPlaylist);
      await rematchAndPersistAllPlaylists(nextAssets);
      setActivePlaylistId(LOCAL_LIBRARY_PLAYLIST_ID);
      void spotifyEngine.pause();
      setPlaybackMode('local');
      await refreshQuota();
      setIngestionProgress(null);
    },
    [assets, refreshQuota, rematchAndPersistAllPlaylists, spotifyEngine]
  );

  const handlePlaylistImported = async (imported: ImportedPlaylist) => {
    const matched = rematchPlaylist(imported, assets);
    await savePlaylist(matched);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
    setActivePlaylistId(matched.id);
  };

  const handleLoadDemoPack = async () => {
    const { playlist, files } = await generateDemoPack();
    const createdAssets: LocalAudioAsset[] = [...assets];

    for (let i = 0; i < files.length; i++) {
      const entry = files[i];
      if (!entry) continue;
      setIngestionProgress(`Préparation piste démo ${i + 1}/${files.length}…`);
      const assetId = createAssetId();
      const opfsPath = await saveAudioBlob(assetId, entry.file);
      const parsed = parseFileNameMetadata(entry.file.name);
      const baseAsset: LocalAudioAsset = {
        assetId,
        fileName: entry.file.name,
        mimeType: entry.file.type,
        sizeBytes: entry.file.size,
        durationSec: 32,
        opfsPath,
        titleNormalized: parsed.title,
        artistNormalized: parsed.artist,
      };
      await saveAsset(baseAsset);
      const { durationSec, analysis } = await analyzeAudioBlob(entry.file);
      const analyzed =
        (await updateAssetAnalysis(assetId, analysis, durationSec)) ?? {
          ...baseAsset,
          durationSec,
          analysis,
        };
      createdAssets.push(analyzed);
    }

    setAssets(createdAssets);
    const matched = rematchPlaylist(playlist, createdAssets);
    await savePlaylist(matched);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
    setActivePlaylistId(matched.id);
    await refreshQuota();
    setIngestionProgress(null);
  };

  const handleDeletePlaylist = async (id: string) => {
    await deletePlaylist(id);
    const all = await getAllPlaylists();
    setPlaylistsState(
      all.length > 0 ? { status: 'success', data: all } : { status: 'empty' }
    );
    if (activePlaylistId === id) {
      setActivePlaylistId(all[0]?.id ?? null);
    }
  };

  const handleManualLink = async (itemId: string, assetId: string) => {
    if (!activePlaylist) return;
    const asset = assets.find((a) => a.assetId === assetId);
    if (!asset) return;

    const updatedPlaylist: ImportedPlaylist = {
      ...activePlaylist,
      tracks: activePlaylist.tracks.map((item) => {
        if (item.itemId !== itemId) return item;
        const score = matchTrackToAssets(item.meta, [asset]).matchScore;
        return {
          ...item,
          localAssetId: asset.assetId,
          matchStatus: 'matched_exact',
          matchScore: Math.max(0.85, score),
        };
      }),
    };

    await savePlaylist(updatedPlaylist);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
  };

  const handlePlayItem = (item: PlaylistTrackItem) => {
    const queueIdx = queueEntries.findIndex((q) => q.itemId === item.itemId);
    if (queueIdx !== -1) {
      void spotifyEngine.pause();
      setPlaybackMode('local');
      void engine.playTrackAt(queueIdx);
    }
  };

  const handlePlaySpotifyItem = (item: PlaylistTrackItem) => {
    if (!activePlaylist) return;
    const itemIdx = activePlaylist.tracks.findIndex(
      (t) => t.itemId === item.itemId
    );
    if (itemIdx === -1) return;

    const activeLocalDeck =
      engineState.activeDeck === 'A' ? engineState.decks.A : engineState.decks.B;
    if (activeLocalDeck.state === 'playing') {
      void engine.togglePlayPause();
    }
    setPlaybackMode('spotify');
    void spotifyEngine.playPlaylistFromIndex(activePlaylist.tracks, itemIdx);
  };

  const handleActivateSpotifyPlayback = () => {
    const clientId = getStoredSpotifyClientId();
    if (!clientId) {
      setIsImportOpen(true);
      return;
    }
    void startSpotifyLogin(clientId, true).catch((err: unknown) => {
      setGlobalError(
        err instanceof Error ? err.message : 'Erreur autorisation Spotify.'
      );
    });
  };

  const currentPlayingItemId =
    playbackMode === 'spotify'
      ? spotifyState.currentItemId
      : engineState.currentIndex >= 0
        ? (queueEntries[engineState.currentIndex]?.itemId ?? null)
        : null;

  const getFrequencyData = useCallback(
    (target: Uint8Array<ArrayBuffer>) =>
      playbackMode === 'local' ? engine.getFrequencyData(target) : false,
    [engine, playbackMode]
  );

  const playerViewState = useMemo(
    () =>
      playbackMode === 'spotify'
        ? toSpotifyPlayerViewState(spotifyState)
        : toLocalPlayerViewState(engineState),
    [playbackMode, spotifyState, engineState]
  );

  const spotifyReady =
    isOnline &&
    spotifySession?.hasPlaybackScopes === true &&
    spotifyState.sdkStatus === 'ready';
  const spotifyNeedsUpgrade =
    isOnline && spotifySession !== null && !spotifySession.hasPlaybackScopes;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <img src="/icon.svg" alt="MixFlow" className="brand-logo" />
          <div>
            <h1 className="brand-title">MixFlow</h1>
            <p className="brand-sub">
              Bot Club DJ & Playlists Spotify · Cache {formatBytes(storageUsedBytes)}
            </p>
          </div>
        </div>

        <div className="topbar-actions">
          <span className={`status-pill ${isOnline ? 'online' : 'offline'}`}>
            {isOnline ? 'En ligne' : 'Hors-ligne prêt'}
          </span>
          <button
            type="button"
            className="btn btn-spotify btn-sm"
            onClick={() => setIsImportOpen(true)}
          >
            + Importer Spotify
          </button>
        </div>
      </header>

      {globalError && <div className="error-banner">{globalError}</div>}

      <main className="workspace-grid">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <DeckPlayer
            engineState={playerViewState}
            modeLabel={
              playbackMode === 'spotify'
                ? 'Spotify Stream · Afro-Club Drop'
                : 'Console Dual-Deck · Afro-Club DJ'
            }
            transitionButtonLabel="🔥 Tester le Cut / Drop"
            onTogglePlay={() =>
              void (playbackMode === 'spotify'
                ? spotifyEngine.togglePlayPause()
                : engine.togglePlayPause())
            }
            onPrev={() =>
              void (playbackMode === 'spotify'
                ? spotifyEngine.skipPrevious()
                : engine.skipPrevious())
            }
            onNext={() =>
              void (playbackMode === 'spotify'
                ? spotifyEngine.skipNext()
                : engine.skipNext())
            }
            onSeek={(t) =>
              playbackMode === 'spotify'
                ? void spotifyEngine.seek(t)
                : engine.seekActive(t)
            }
            onTriggerTransition={() =>
              void (playbackMode === 'spotify'
                ? spotifyEngine.triggerTransitionNow()
                : engine.triggerTransitionNow())
            }
            getFrequencyData={getFrequencyData}
          />
          <BotSettingsPanel config={config} onChange={handleConfigChange} />
        </div>

        <PlaylistView
          playlistsState={playlistsState}
          activePlaylistId={activePlaylist?.id ?? null}
          assets={assets}
          currentPlayingItemId={currentPlayingItemId}
          ingestionProgress={ingestionProgress}
          spotifyReady={spotifyReady}
          spotifyNeedsUpgrade={spotifyNeedsUpgrade}
          spotifyError={playbackMode === 'spotify' ? null : spotifyState.error}
          onSelectPlaylist={setActivePlaylistId}
          onDeletePlaylist={(id) => void handleDeletePlaylist(id)}
          onFilesSelected={(fileList) =>
            void ingestLocalFiles(Array.from(fileList))
          }
          onPlayItem={handlePlayItem}
          onPlaySpotifyItem={handlePlaySpotifyItem}
          onActivateSpotifyPlayback={handleActivateSpotifyPlayback}
          onManualLink={(itemId, assetId) =>
            void handleManualLink(itemId, assetId)
          }
          onOpenImport={() => setIsImportOpen(true)}
        />
      </main>

      <SpotifyImportModal
        isOpen={isImportOpen}
        session={spotifySession}
        onClose={() => setIsImportOpen(false)}
        onPlaylistImported={handlePlaylistImported}
        onLoadDemoPack={handleLoadDemoPack}
        onSessionCleared={() => {
          setSpotifySession(null);
          spotifyEngine.disconnect();
          if (playbackMode === 'spotify') {
            setPlaybackMode('local');
          }
        }}
      />
    </div>
  );
}
