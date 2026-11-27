import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { analyzeAudioBlob } from './audio/audioAnalyzer';
import { generateDemoPack } from './audio/demoSynth';
import {
  DualDeckEngine,
  type EngineState,
  type QueueEntry,
} from './audio/dualDeckEngine';
import { BotSettingsPanel } from './components/BotSettingsPanel';
import { DeckPlayer } from './components/DeckPlayer';
import { PlaylistView } from './components/PlaylistView';
import { SpotifyImportModal } from './components/SpotifyImportModal';
import {
  getStoredSpotifySession,
  handleSpotifyCallback,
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

export function App() {
  const engineRef = useRef<DualDeckEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new DualDeckEngine(DEFAULT_AUTOMIX_CONFIG);
  }
  const engine = engineRef.current;

  const [engineState, setEngineState] = useState<EngineState>(() => engine.getState());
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
    return () => {
      unsubscribe();
      engine.dispose();
    };
  }, [engine]);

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
        const [loadedConfig, loadedPlaylists, loadedAssets] = await Promise.all([
          getAutoMixConfig(),
          getAllPlaylists(),
          getAllAssets(),
        ]);

        if (cancelled) return;
        setConfig(loadedConfig);
        engine.setConfig(loadedConfig);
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
  }, [engine, refreshQuota]);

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
      await rematchAndPersistAllPlaylists(nextAssets);
      await refreshQuota();
      setIngestionProgress(null);
    },
    [assets, refreshQuota, rematchAndPersistAllPlaylists]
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
      void engine.playTrackAt(queueIdx);
    }
  };

  const currentPlayingItemId =
    engineState.currentIndex >= 0
      ? (queueEntries[engineState.currentIndex]?.itemId ?? null)
      : null;

  const getFrequencyData = useCallback(
    (target: Uint8Array<ArrayBuffer>) => engine.getFrequencyData(target),
    [engine]
  );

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
            engineState={engineState}
            onTogglePlay={() => void engine.togglePlayPause()}
            onPrev={() => void engine.skipPrevious()}
            onNext={() => void engine.skipNext()}
            onSeek={(t) => engine.seekActive(t)}
            onTriggerTransition={() => void engine.triggerTransitionNow()}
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
          onSelectPlaylist={setActivePlaylistId}
          onDeletePlaylist={(id) => void handleDeletePlaylist(id)}
          onFilesSelected={(fileList) =>
            void ingestLocalFiles(Array.from(fileList))
          }
          onPlayItem={handlePlayItem}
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
        onSessionCleared={() => setSpotifySession(null)}
      />
    </div>
  );
}
