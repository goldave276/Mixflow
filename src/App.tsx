import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { analyzeAudioBlob } from './audio/audioAnalyzer';
import {
  AudioIntelligenceClient,
  type AudioIntelligencePreview,
  type DuelPair,
  type DuelReasonTag,
  type DuelStatus,
} from './audio/ai/audioIntelligenceClient';
import {
  OnlineLibraryClient,
  type OnlineLibrarySearchResult,
  type OnlineProviderFilter,
  type OnlineTrackResult,
} from './audio/ai/onlineLibraryClient';
import {
  AUTONOMOUS_DJ_PROMPT,
  RiotCopilotClient,
  normalizeRiotIntent,
  parseDjBridgeEvent,
  type RiotDjStatus,
  type RiotPairDirective,
} from './audio/ai/riotClient';
import {
  computeSmartOrderAverageScore,
  sortTracksHarmonically,
  type TrackOrderInfo,
} from './audio/engine/mir/harmony';
import { generateDemoPack } from './audio/demoSynth';
import {
  DualDeckEngine,
  type EngineState,
  type QueueEntry,
  type StemsBridgePayload,
} from './audio/dualDeckEngine';
import { DeckPlayer } from './components/DeckPlayer';
import { PlaylistView } from './components/PlaylistView';
import { QaDiagnosticsPanel } from './components/QaDiagnosticsPanel';
import { TutorialModal } from './components/TutorialModal';
import {
  DEFAULT_AUTOMIX_CONFIG,
  deleteAsset,
  deletePlaylist,
  getAllAssets,
  getAllPlaylists,
  getAutoMixConfig,
  saveAsset,
  saveAutoMixConfig,
  savePlaylist,
  updateAssetAnalysis,
} from './storage/libraryDb';
import {
  deleteAudioBlob,
  getStorageQuota,
  readAudioBlob,
  saveAudioBlob,
} from './storage/opfsStore';
import type {
  AsyncState,
  AutoMixConfig,
  LocalAudioAsset,
  MixPlaylist,
  PlaylistTrackItem,
} from './types/music';
import { parseFileDisplayMeta } from './utils/fileMeta';
import {
  computeMuteToggle,
  resolveKeyboardShortcut,
} from './utils/keyboardShortcuts';
import {
  buildExportFilename,
  parseImportedPlaylist,
  resolveImportedTracks,
  serializePlaylistToJson,
} from './utils/playlistPortability';
import { pruneDeletedAssets } from './utils/libraryDeletion';
import {
  generateRandomSeed,
  mergeOrderedByKey,
  moveItem,
  nextRepeatMode,
} from './audio/queueOrder';
import { needsReanalysis } from './audio/analysisVersion';
import { browserCanPlayType, fileSupport } from './audio/formatSupport';
import {
  clampVolume,
  loadPlaybackPrefs,
  savePlaybackPrefs,
  type PlaybackPrefs,
} from './storage/playbackPrefs';

const LOCAL_LIBRARY_PLAYLIST_ID = 'pl_local_library';
const MAX_PREWARMED_BRIDGES = 3;

interface PrewarmedBridgeEntry {
  readonly bridge: StemsBridgePayload;
  readonly transitionPlan: AudioIntelligencePreview['transitionPlan'];
}

function getLruPrewarmedBridge(
  cache: Map<string, PrewarmedBridgeEntry>,
  key: string
): PrewarmedBridgeEntry | undefined {
  const entry = cache.get(key);
  if (!entry) return undefined;
  cache.delete(key);
  cache.set(key, entry);
  return entry;
}

function setLruPrewarmedBridge(
  cache: Map<string, PrewarmedBridgeEntry>,
  attemptedPairs: Set<string>,
  key: string,
  value: PrewarmedBridgeEntry
): void {
  if (cache.has(key)) {
    cache.delete(key);
  } else {
    while (cache.size >= MAX_PREWARMED_BRIDGES) {
      const oldestKey = cache.keys().next().value;
      if (oldestKey === undefined) break;
      attemptedPairs.delete(oldestKey);
      cache.delete(oldestKey);
    }
  }
  cache.set(key, value);
}

function resolveDuelPairEntries(
  queueEntries: readonly QueueEntry[],
  currentIndex: number,
  nextIndex: number,
  offset: number
): readonly [QueueEntry, QueueEntry] | null {
  if (queueEntries.length < 2) return null;
  if (offset === 0 && currentIndex >= 0 && nextIndex >= 0 && currentIndex !== nextIndex) {
    const first = queueEntries[currentIndex];
    const second = queueEntries[nextIndex];
    if (first && second) return [first, second];
  }
  const baseIndex = currentIndex >= 0 ? currentIndex : 0;
  const idxA = ((baseIndex + offset) % queueEntries.length + queueEntries.length) % queueEntries.length;
  const idxB = (idxA + 1) % queueEntries.length;
  if (idxA === idxB) return null;
  const entryA = queueEntries[idxA];
  const entryB = queueEntries[idxB];
  return entryA && entryB ? [entryA, entryB] : null;
}

function createUniqueId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 Mo';
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(1)} Mo`;
}

function assetToTrackItem(asset: LocalAudioAsset, itemIdPrefix = 'local'): PlaylistTrackItem {
  return {
    itemId: `${itemIdPrefix}_${asset.assetId}`,
    meta: {
      id: asset.assetId,
      title: asset.title,
      artists: [asset.artist],
      album: 'Bibliothèque hors-ligne',
      durationMs: Math.round(asset.durationSec * 1000),
    },
    assetId: asset.assetId,
  };
}

function buildLocalLibraryPlaylist(
  localAssets: readonly LocalAudioAsset[],
  existing?: MixPlaylist
): MixPlaylist {
  const freshTracks = localAssets.map((asset) => assetToTrackItem(asset));
  return {
    id: LOCAL_LIBRARY_PLAYLIST_ID,
    name: 'Mes fichiers locaux',
    source: 'local_library',
    createdAt: existing?.createdAt ?? Date.now(),
    // Préserve l'ordre manuel persisté ; nouveaux fichiers ajoutés en fin.
    tracks: existing
      ? mergeOrderedByKey(existing.tracks, freshTracks, (t) => t.itemId)
      : freshTracks,
  };
}

function findLocalLibrary(playlists: readonly MixPlaylist[]): MixPlaylist | undefined {
  return playlists.find((p) => p.id === LOCAL_LIBRARY_PLAYLIST_ID);
}

export function App() {
  const playbackPrefsRef = useRef<PlaybackPrefs | null>(null);
  if (!playbackPrefsRef.current) {
    const loaded = loadPlaybackPrefs();
    playbackPrefsRef.current = loaded.shuffle
      ? { ...loaded, shuffleSeed: generateRandomSeed(loaded.shuffleSeed) }
      : loaded;
    if (loaded.shuffle) {
      savePlaybackPrefs(playbackPrefsRef.current);
    }
  }
  const lastNonZeroVolumeRef = useRef<number>(
    playbackPrefsRef.current.volume > 0.01 ? playbackPrefsRef.current.volume : 0.85
  );
  const engineRef = useRef<DualDeckEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new DualDeckEngine(
      DEFAULT_AUTOMIX_CONFIG,
      playbackPrefsRef.current
    );
  }
  const engine = engineRef.current;
  const audioIntelligenceClient = useMemo(() => new AudioIntelligenceClient(), []);
  const onlineLibraryClient = useMemo(() => new OnlineLibraryClient(), []);
  const riotClient = useMemo(() => new RiotCopilotClient(), []);

  const [engineState, setEngineState] = useState<EngineState>(() => engine.getState());
  const [config, setConfig] = useState<AutoMixConfig>(DEFAULT_AUTOMIX_CONFIG);
  const [playlistsState, setPlaylistsState] = useState<
    AsyncState<readonly MixPlaylist[]>
  >({ status: 'loading' });
  const [assets, setAssets] = useState<readonly LocalAudioAsset[]>([]);
  const [activePlaylistId, setActivePlaylistId] = useState<string | null>(null);
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  const [storageUsedBytes, setStorageUsedBytes] = useState<number>(0);
  const [ingestionProgress, setIngestionProgress] = useState<string | null>(null);
  const [isGeneratingDemo, setIsGeneratingDemo] = useState<boolean>(false);
  const [globalError, setGlobalError] = useState<string | null>(null);
  const [stemsPrepState, setStemsPrepState] = useState<'idle' | 'preparing' | 'ready' | 'fallback'>('idle');
  const [stemsPrepReason, setStemsPrepReason] = useState<string | null>(null);
  const [activeDuel, setActiveDuel] = useState<DuelPair | null>(null);
  const [duelStatus, setDuelStatus] = useState<DuelStatus | null>(null);
  const [duelRating, setDuelRating] = useState<number>(5);
  const [duelComment, setDuelComment] = useState<string>('');
  const [duelReasonTags, setDuelReasonTags] = useState<readonly DuelReasonTag[]>([]);
  const [duelPrefetchState, setDuelPrefetchState] = useState<'idle' | 'prefetching' | 'ready'>('idle');
  const [isGeneratingDuel, setIsGeneratingDuel] = useState(false);
  const [isVotingDuel, setIsVotingDuel] = useState(false);
  const duelPairOffsetRef = useRef<number>(0);
  const prefetchedDuelRef = useRef<{ readonly duel: DuelPair; readonly offset: number } | null>(null);
  const nextDuelControllerRef = useRef<AbortController | null>(null);
  const generateDuelControllerRef = useRef<AbortController | null>(null);
  const isVotingDuelRef = useRef<boolean>(false);
  const [riotStatus, setRiotStatus] = useState<RiotDjStatus | null>(null);
  const [riotBridgeEnabled, setRiotBridgeEnabled] = useState<boolean>(true);
  const [riotLiveConnected, setRiotLiveConnected] = useState<boolean>(false);
  const [riotCurating, setRiotCurating] = useState<boolean>(false);
  const [riotRationale, setRiotRationale] = useState<string | null>(null);
  const [riotDirectives, setRiotDirectives] = useState<readonly RiotPairDirective[]>([]);
  const riotDirectivesRef = useRef<readonly RiotPairDirective[]>([]);
  riotDirectivesRef.current = riotDirectives;
  const lookaheadControllerRef = useRef<{ key: string; controller: AbortController } | null>(null);
  const [importingOnlineKey, setImportingOnlineKey] = useState<string | null>(null);
  const [showTutorial, setShowTutorial] = useState<boolean>(false);
  const [showSettingsLab, setShowSettingsLab] = useState<boolean>(false);
  const [mobileTab, setMobileTab] = useState<'listen' | 'library' | 'explore'>('listen');
  const [autoOrderEnabled, setAutoOrderEnabled] = useState<boolean>(
    () => playbackPrefsRef.current?.autoOrder ?? false
  );
  const pendingAutoPlayItemIdRef = useRef<string | null>(null);
  const autoPreviewPairsRef = useRef<Set<string>>(new Set());
  const prewarmedBridgesRef = useRef<Map<string, PrewarmedBridgeEntry>>(new Map());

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
    void audioIntelligenceClient
      .getDuelStatus()
      .then((status) => {
        if (!cancelled) setDuelStatus(status);
      })
      .catch(() => {
        if (!cancelled) setDuelStatus(null);
      });
    const riotAbort = new AbortController();
    const riotTimeout = globalThis.setTimeout(() => riotAbort.abort(), 1200);
    void riotClient
      .getStatus(riotAbort.signal)
      .then((status) => {
        if (!cancelled) setRiotStatus(status);
      })
      .catch(() => {
        if (!cancelled) setRiotStatus(null);
      })
      .finally(() => globalThis.clearTimeout(riotTimeout));
    return () => {
      cancelled = true;
      riotAbort.abort();
      globalThis.clearTimeout(riotTimeout);
    };
  }, [audioIntelligenceClient, riotClient]);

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
          const localPl = buildLocalLibraryPlaylist(
            loadedAssets,
            findLocalLibrary(initialPlaylists)
          );
          await savePlaylist(localPl);
          loadedPlaylists = await getAllPlaylists();
        }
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

        // Re-analyser silencieusement les fichiers déjà en cache s'ils n'ont pas encore le profil MIR complet v5
        const assetsNeedingUpgrade = loadedAssets.filter((a) =>
          needsReanalysis(a.analysis)
        );
        if (assetsNeedingUpgrade.length > 0 && !cancelled) {
          const upgraded = [...loadedAssets];
          for (const item of assetsNeedingUpgrade) {
            if (cancelled) break;
            const blob = await readAudioBlob(item.opfsPath);
            if (!blob) continue;
            const { durationSec, analysis } = await analyzeAudioBlob(blob);
            const updated = await updateAssetAnalysis(
              item.assetId,
              analysis,
              durationSec
            );
            if (updated) {
              const idx = upgraded.findIndex((a) => a.assetId === item.assetId);
              if (idx !== -1) upgraded[idx] = updated;
            }
          }
          if (!cancelled) {
            setAssets(upgraded);
          }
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
      const asset = byId.get(item.assetId);
      if (!asset) continue;
      entries.push({
        itemId: item.itemId,
        title: item.meta.title,
        artist: item.meta.artists.join(', '),
        asset,
      });
    }
    return entries;
  }, [activePlaylist, assets]);

  useEffect(() => {
    engine.loadQueue(queueEntries);
    const pendingItemId = pendingAutoPlayItemIdRef.current;
    if (pendingItemId) {
      const idx = queueEntries.findIndex((q) => q.itemId === pendingItemId);
      if (idx !== -1) {
        pendingAutoPlayItemIdRef.current = null;
        void engine.playTrackAt(idx, true);
      }
    }
  }, [engine, queueEntries]);

  const requestStemsBridgeForPair = useCallback(
    async (
      fromEntry: QueueEntry,
      toEntry: QueueEntry,
      signal?: AbortSignal
    ): Promise<{
      readonly preview: AudioIntelligencePreview;
      readonly bridge: StemsBridgePayload | null;
    }> => {
      const [blobA, blobB] = await Promise.all([
        readAudioBlob(fromEntry.asset.opfsPath),
        readAudioBlob(toEntry.asset.opfsPath),
      ]);
      if (!blobA || !blobB) {
        throw new Error('Audio local indisponible pour le plan IA.');
      }
      const pairDirective = riotDirectivesRef.current.find(
        (d) => d.fromItemId === fromEntry.itemId && d.toItemId === toEntry.itemId
      );
      const intent = normalizeRiotIntent(pairDirective);
      const isLocalEngine =
        typeof window !== 'undefined' &&
        (window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost');
      const supportsOpus =
        !isLocalEngine &&
        typeof document !== 'undefined' &&
        typeof document.createElement === 'function' &&
        document.createElement('audio').canPlayType('audio/webm; codecs="opus"') !== '';
      const preview = await audioIntelligenceClient.renderPreview(blobA, blobB, {
        fileNameA: fromEntry.asset.fileName,
        fileNameB: toEntry.asset.fileName,
        bars: 0,
        minBars: 2,
        maxBars: 64,
        risk: config.transitionRisk,
        maxStretch: 0.08,
        useStems: true,
        intent,
        outputFormat: supportsOpus ? 'opus' : 'wav',
        signal,
      });
      const hasStemsBridge =
        preview.bridgeStartASec !== null &&
        preview.bridgeResumeBSec !== null &&
        preview.bridgeDurationSec !== null;
      return {
        preview,
        bridge: hasStemsBridge
          ? {
            fromItemId: fromEntry.itemId,
            toItemId: toEntry.itemId,
            wavUrl: preview.previewUrl,
            startASec: preview.bridgeStartASec!,
            resumeBSec: preview.bridgeResumeBSec!,
            durationSec: preview.bridgeDurationSec!,
          }
          : null,
      };
    },
    [audioIntelligenceClient, config.transitionRisk]
  );

  useEffect(() => {
    const currentEntry =
      engineState.currentIndex >= 0 ? queueEntries[engineState.currentIndex] : undefined;
    const nextEntry =
      engineState.nextIndex >= 0 ? queueEntries[engineState.nextIndex] : undefined;
    const followingEntry =
      engineState.followingIndex >= 0
        ? queueEntries[engineState.followingIndex]
        : undefined;
    if (!config.enabled || !isOnline || !currentEntry || !nextEntry) {
      setStemsPrepState('idle');
      setStemsPrepReason(null);
      return;
    }

    let cancelled = false;
    const controller = new AbortController();
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 180_000);

    const scheduleLookahead = () => {
      if (cancelled || !followingEntry || followingEntry.itemId === nextEntry.itemId) return;
      const nextKey = [nextEntry.itemId, followingEntry.itemId].join(':');
      if (
        prewarmedBridgesRef.current.has(nextKey) ||
        autoPreviewPairsRef.current.has(nextKey)
      ) {
        return;
      }
      if (
        lookaheadControllerRef.current &&
        lookaheadControllerRef.current.key !== nextKey
      ) {
        lookaheadControllerRef.current.controller.abort();
      }
      const lookaheadController = new AbortController();
      lookaheadControllerRef.current = { key: nextKey, controller: lookaheadController };
      autoPreviewPairsRef.current.add(nextKey);
      void requestStemsBridgeForPair(nextEntry, followingEntry, lookaheadController.signal)
        .then(({ preview, bridge }) => {
          if (bridge) {
            setLruPrewarmedBridge(
              prewarmedBridgesRef.current,
              autoPreviewPairsRef.current,
              nextKey,
              {
                bridge,
                transitionPlan: preview.transitionPlan,
              }
            );
          } else {
            autoPreviewPairsRef.current.delete(nextKey);
          }
        })
        .catch(() => {
          autoPreviewPairsRef.current.delete(nextKey);
        });
    };

    const pairKey = [currentEntry.itemId, nextEntry.itemId].join(':');
    const cached = getLruPrewarmedBridge(prewarmedBridgesRef.current, pairKey);
    if (cached) {
      if (cached.transitionPlan) {
        engine.setAuthoritativeAiPlan(
          cached.transitionPlan,
          currentEntry.itemId,
          nextEntry.itemId
        );
      } else {
        engine.clearAuthoritativeAiPlan();
      }
      if (!engine.getState().stemsBridgeReady) {
        setStemsPrepState('preparing');
        setStemsPrepReason(null);
        void engine.setStemsBridge(cached.bridge).then((ok) => {
          if (cancelled) return;
          setStemsPrepState(ok ? 'ready' : 'fallback');
          setStemsPrepReason(ok ? null : 'Décodage audio du pont Stems impossible');
          if (ok) scheduleLookahead();
        });
      } else {
        setStemsPrepState('ready');
        setStemsPrepReason(null);
        scheduleLookahead();
      }
      return () => {
        cancelled = true;
        controller.abort();
        globalThis.clearTimeout(timeoutId);
      };
    }
    if (autoPreviewPairsRef.current.has(pairKey)) {
      if (engine.getState().stemsBridgeReady) {
        setStemsPrepState('ready');
        setStemsPrepReason(null);
        scheduleLookahead();
      }
      return () => {
        cancelled = true;
        controller.abort();
        globalThis.clearTimeout(timeoutId);
      };
    }
    autoPreviewPairsRef.current.add(pairKey);

    setStemsPrepState('preparing');
    setStemsPrepReason(null);
    void requestStemsBridgeForPair(currentEntry, nextEntry, controller.signal)
      .then(async ({ preview, bridge }) => {
        if (bridge) {
          setLruPrewarmedBridge(
            prewarmedBridgesRef.current,
            autoPreviewPairsRef.current,
            pairKey,
            {
              bridge,
              transitionPlan: preview.transitionPlan,
            }
          );
        }
        if (cancelled) return;
        const liveState = engine.getState();
        const liveCurrent =
          liveState.currentIndex >= 0 ? liveState.queue[liveState.currentIndex] : undefined;
        const liveNext =
          liveState.nextIndex >= 0 ? liveState.queue[liveState.nextIndex] : undefined;
        if (liveCurrent?.itemId !== currentEntry.itemId || liveNext?.itemId !== nextEntry.itemId) {
          return;
        }
        if (bridge && preview.transitionPlan) {
          engine.setAuthoritativeAiPlan(
            preview.transitionPlan,
            currentEntry.itemId,
            nextEntry.itemId
          );
        } else {
          engine.clearAuthoritativeAiPlan();
        }
        if (bridge) {
          const loaded = await engine.setStemsBridge(bridge);
          if (!cancelled) {
            setStemsPrepState(loaded ? 'ready' : 'fallback');
            setStemsPrepReason(loaded ? null : 'Décodage audio du pont Stems impossible');
            if (loaded) scheduleLookahead();
          }
          return;
        }
        if (!cancelled) {
          setStemsPrepState('fallback');
          setStemsPrepReason(
            preview.stemFallbackReason ?? 'Séparation Stems non appliquée pour cette paire'
          );
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setStemsPrepState('fallback');
          setStemsPrepReason(
            error instanceof Error && error.message.trim().length > 0
              ? error.message
              : 'Backend local non joignable'
          );
        }
      })
      .finally(() => globalThis.clearTimeout(timeoutId));

    return () => {
      cancelled = true;
      if (!prewarmedBridgesRef.current.has(pairKey)) {
        autoPreviewPairsRef.current.delete(pairKey);
      }
      controller.abort();
      globalThis.clearTimeout(timeoutId);
    };
  }, [
    config.enabled,
    engine,
    engineState.currentIndex,
    engineState.followingIndex,
    engineState.nextIndex,
    isOnline,
    queueEntries,
    requestStemsBridgeForPair,
  ]);

  const handleConfigChange = (next: AutoMixConfig) => {
    setConfig(next);
    engine.setConfig(next);
    void saveAutoMixConfig(next);
  };

  useEffect(() => {
    setDuelRating(5);
    setDuelComment('');
    setDuelReasonTags([]);
  }, [activeDuel?.duelId]);

  useEffect(() => {
    return () => {
      nextDuelControllerRef.current?.abort();
      nextDuelControllerRef.current = null;
      setDuelPrefetchState('idle');
    };
  }, [activeDuel?.duelId]);

  const handleToggleDuelReasonTag = useCallback((tag: DuelReasonTag) => {
    setDuelReasonTags((prev) =>
      prev.includes(tag) ? prev.filter((item) => item !== tag) : [...prev, tag]
    );
  }, []);

  const handleCloseDuel = useCallback(() => {
    generateDuelControllerRef.current?.abort();
    generateDuelControllerRef.current = null;
    nextDuelControllerRef.current?.abort();
    nextDuelControllerRef.current = null;
    prefetchedDuelRef.current = null;
    duelPairOffsetRef.current = 0;
    setIsGeneratingDuel(false);
    setDuelPrefetchState('idle');
    setActiveDuel(null);
  }, []);

  const handleGenerateDuel = useCallback(
    async (offsetOverride = 0) => {
      const pair = resolveDuelPairEntries(
        queueEntries,
        engineState.currentIndex,
        engineState.nextIndex,
        offsetOverride
      );
      if (!pair) {
        setGlobalError('Charge deux morceaux dans la playlist pour lancer un duel A/B.');
        return;
      }

      const [entryA, entryB] = pair;
      generateDuelControllerRef.current?.abort();
      const controller = new AbortController();
      generateDuelControllerRef.current = controller;
      nextDuelControllerRef.current?.abort();
      nextDuelControllerRef.current = null;
      prefetchedDuelRef.current = null;
      duelPairOffsetRef.current = offsetOverride;
      setDuelPrefetchState('idle');
      setIsGeneratingDuel(true);
      setActiveDuel(null);
      setGlobalError(null);
      try {
        const [blobA, blobB] = await Promise.all([
          readAudioBlob(entryA.asset.opfsPath),
          readAudioBlob(entryB.asset.opfsPath),
        ]);
        if (controller.signal.aborted) return;
        if (!blobA || !blobB) {
          throw new Error('Les fichiers audio locaux ne sont plus disponibles.');
        }
        const duel = await audioIntelligenceClient.generateDuel(blobA, blobB, {
          fileNameA: entryA.asset.fileName,
          fileNameB: entryB.asset.fileName,
          minBars: 2,
          maxBars: 64,
          risk: config.transitionRisk,
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setActiveDuel(duel);
      } catch (error) {
        if (
          controller.signal.aborted ||
          (error instanceof DOMException && error.name === 'AbortError') ||
          (error instanceof Error && error.name === 'AbortError')
        ) {
          return;
        }
        setGlobalError(
          error instanceof Error
            ? `Duel A/B indisponible : ${error.message}`
            : 'Duel A/B indisponible.'
        );
      } finally {
        if (generateDuelControllerRef.current === controller) {
          generateDuelControllerRef.current = null;
          setIsGeneratingDuel(false);
        }
      }
    },
    [
      audioIntelligenceClient,
      config.transitionRisk,
      engineState.currentIndex,
      engineState.nextIndex,
      queueEntries,
    ]
  );

  const handleNextDuel = useCallback(async () => {
    const prefetched = prefetchedDuelRef.current;
    if (prefetched) {
      prefetchedDuelRef.current = null;
      duelPairOffsetRef.current = prefetched.offset;
      setDuelPrefetchState('idle');
      setGlobalError(null);
      setActiveDuel(prefetched.duel);
      return;
    }
    await handleGenerateDuel(duelPairOffsetRef.current + 1);
  }, [handleGenerateDuel]);

  useEffect(() => {
    if (!activeDuel) return;
    if (stemsPrepState === 'preparing') {
      if (nextDuelControllerRef.current) {
        nextDuelControllerRef.current.abort();
        nextDuelControllerRef.current = null;
        setDuelPrefetchState('idle');
      }
      return;
    }
    if (prefetchedDuelRef.current !== null || nextDuelControllerRef.current !== null) {
      return;
    }

    const nextOffset = duelPairOffsetRef.current + 1;
    const nextPair = resolveDuelPairEntries(
      queueEntries,
      engineState.currentIndex,
      engineState.nextIndex,
      nextOffset
    );
    if (!nextPair) return;

    const [entryA, entryB] = nextPair;
    const controller = new AbortController();
    nextDuelControllerRef.current = controller;
    setDuelPrefetchState('prefetching');

    void Promise.all([
      readAudioBlob(entryA.asset.opfsPath),
      readAudioBlob(entryB.asset.opfsPath),
    ])
      .then(([blobA, blobB]) => {
        if (controller.signal.aborted || !blobA || !blobB) return null;
        return audioIntelligenceClient.generateDuel(blobA, blobB, {
          fileNameA: entryA.asset.fileName,
          fileNameB: entryB.asset.fileName,
          minBars: 2,
          maxBars: 64,
          risk: config.transitionRisk,
          signal: controller.signal,
        });
      })
      .then((duel) => {
        if (controller.signal.aborted) return;
        nextDuelControllerRef.current = null;
        if (duel) {
          prefetchedDuelRef.current = { duel, offset: nextOffset };
          setDuelPrefetchState('ready');
        } else {
          setDuelPrefetchState('idle');
        }
      })
      .catch(() => {
        if (nextDuelControllerRef.current === controller) {
          nextDuelControllerRef.current = null;
        }
        if (!controller.signal.aborted) {
          setDuelPrefetchState('idle');
        }
      });
  }, [
    activeDuel,
    audioIntelligenceClient,
    config.transitionRisk,
    engineState.currentIndex,
    engineState.nextIndex,
    queueEntries,
    stemsPrepState,
  ]);

  const handleVoteDuel = useCallback(
    async (
      winner: 'a' | 'b' | 'tie' | 'neither',
      rating: number,
      comment: string,
      reasonTags: readonly DuelReasonTag[] = []
    ) => {
      if (!activeDuel || isVotingDuelRef.current) return;
      isVotingDuelRef.current = true;
      setIsVotingDuel(true);
      setGlobalError(null);
      try {
        const status = await audioIntelligenceClient.voteDuel(
          activeDuel,
          winner,
          rating,
          comment,
          reasonTags
        );
        setDuelStatus(status);
        const prefetched = prefetchedDuelRef.current;
        if (prefetched) {
          prefetchedDuelRef.current = null;
          duelPairOffsetRef.current = prefetched.offset;
          setDuelPrefetchState('idle');
          setActiveDuel(prefetched.duel);
        } else {
          setActiveDuel(null);
          if (winner === 'neither') {
            void handleGenerateDuel(duelPairOffsetRef.current + 1);
          }
        }
      } catch (error) {
        setGlobalError(
          error instanceof Error ? `Vote duel refusé : ${error.message}` : 'Vote duel refusé.'
        );
      } finally {
        isVotingDuelRef.current = false;
        setIsVotingDuel(false);
      }
    },
    [activeDuel, audioIntelligenceClient, handleGenerateDuel]
  );

  const duelShortcutContextRef = useRef({
    activeDuel,
    isVotingDuel,
    duelRating,
    duelComment,
    duelReasonTags,
    handleVoteDuel,
  });
  duelShortcutContextRef.current = {
    activeDuel,
    isVotingDuel,
    duelRating,
    duelComment,
    duelReasonTags,
    handleVoteDuel,
  };

  const applySmartOrder = useCallback(
    (playlist: MixPlaylist, assetList: readonly LocalAudioAsset[]) => {
      if (playlist.tracks.length < 2) {
        return { playlist, avgScorePct: 100 };
      }
      const byId = new Map(assetList.map((a) => [a.assetId, a]));
      const toOrderInfo = (track: PlaylistTrackItem): TrackOrderInfo => {
        const a = byId.get(track.assetId);
        return {
          bpm: a?.analysis?.bpm,
          camelotKey: a?.analysis?.camelotKey,
          energy: a?.analysis?.mir?.emotionalEnergy,
          confidence: a?.analysis?.confidence,
          analysisKind: a?.analysis?.analysisKind,
        };
      };
      const liveState = engine.getState();
      const activeItemId =
        playlist.id === activePlaylistId && liveState.currentIndex >= 0
          ? liveState.queue[liveState.currentIndex]?.itemId
          : undefined;
      const anchorIndex = activeItemId
        ? playlist.tracks.findIndex((t) => t.itemId === activeItemId)
        : -1;
      const sortedTracks = sortTracksHarmonically(playlist.tracks, toOrderInfo, {
        anchorIndex,
      });
      const avgScorePct = Math.round(
        computeSmartOrderAverageScore(sortedTracks, toOrderInfo) * 100
      );
      return {
        playlist: { ...playlist, tracks: sortedTracks },
        avgScorePct,
      };
    },
    [activePlaylistId, engine]
  );

  const ingestLocalFiles = useCallback(
    async (files: readonly File[]) => {
      const candidates = files.filter(
        (f) =>
          f.type.startsWith('audio/') ||
          /\.(mp3|m4a|mp4|aac|flac|wav|ogg|oga|opus|webm)$/i.test(f.name)
      );
      const canPlay = browserCanPlayType();
      const rejected: string[] = [];
      const audioFiles = candidates.filter((f) => {
        const ok = fileSupport(f.name, f.type, canPlay) !== 'no';
        if (!ok) rejected.push(f.name);
        return ok;
      });
      if (audioFiles.length === 0) {
        setGlobalError(
          rejected.length > 0
            ? `Format non pris en charge par ce navigateur : ${rejected.join(', ')}`
            : 'Aucun fichier audio compatible détecté.'
        );
        return;
      }

      setGlobalError(
        rejected.length > 0
          ? `Ignorés (format non pris en charge par ce navigateur) : ${rejected.join(', ')}`
          : null
      );
      const nextAssets = [...assets];
      const createdAssets: Array<{ readonly assetId: string; readonly opfsPath: string }> = [];

      try {
        for (let i = 0; i < audioFiles.length; i++) {
          const file = audioFiles[i];
          if (!file) continue;

          setIngestionProgress(
            `Analyse Beatgrid ${i + 1}/${audioFiles.length} : ${file.name}`
          );

          const assetId = createUniqueId('asset');
          const opfsPath = await saveAudioBlob(assetId, file);
          createdAssets.push({ assetId, opfsPath });
          const parsed = parseFileDisplayMeta(file.name);

          const baseAsset: LocalAudioAsset = {
            assetId,
            fileName: file.name,
            mimeType: file.type || 'audio/mpeg',
            sizeBytes: file.size,
            durationSec: 0,
            opfsPath,
            title: parsed.title,
            artist: parsed.artist,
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
        const rawLocalLib = buildLocalLibraryPlaylist(
          nextAssets,
          findLocalLibrary(await getAllPlaylists())
        );
        await savePlaylist(
          autoOrderEnabled ? applySmartOrder(rawLocalLib, nextAssets).playlist : rawLocalLib
        );
        const all = await getAllPlaylists();
        setPlaylistsState({ status: 'success', data: all });
        setActivePlaylistId(LOCAL_LIBRARY_PLAYLIST_ID);
        await refreshQuota();
      } catch (error) {
        await Promise.allSettled(
          createdAssets.flatMap(({ assetId, opfsPath }) => [
            deleteAsset(assetId),
            deleteAudioBlob(opfsPath),
          ])
        );
        setAssets(assets);
        setGlobalError(
          error instanceof Error
            ? `Import interrompu : ${error.message}`
            : 'Import interrompu par une erreur de stockage ou de décodage.'
        );
      } finally {
        setIngestionProgress(null);
      }
    },
    [applySmartOrder, assets, autoOrderEnabled, refreshQuota]
  );

  const handleLoadDemoPack = async () => {
    setIsGeneratingDemo(true);
    setGlobalError(null);
    try {
      const { playlistName, files } = await generateDemoPack();
      const nextAssets = [...assets];
      const demoItems: PlaylistTrackItem[] = [];

      for (let i = 0; i < files.length; i++) {
        const entry = files[i];
        if (!entry) continue;
        setIngestionProgress(`Synthèse piste Club ${i + 1}/${files.length}…`);
        const assetId = createUniqueId('asset');
        const opfsPath = await saveAudioBlob(assetId, entry.file);
        const baseAsset: LocalAudioAsset = {
          assetId,
          fileName: entry.file.name,
          mimeType: entry.file.type,
          sizeBytes: entry.file.size,
          durationSec: 32,
          opfsPath,
          title: entry.meta.title,
          artist: entry.meta.artists[0] ?? 'MixFlow Studio',
        };
        await saveAsset(baseAsset);
        const { durationSec, analysis } = await analyzeAudioBlob(entry.file);
        const analyzed =
          (await updateAssetAnalysis(assetId, analysis, durationSec)) ?? {
            ...baseAsset,
            durationSec,
            analysis,
          };
        nextAssets.push(analyzed);
        demoItems.push({
          itemId: createUniqueId('demo_item'),
          meta: entry.meta,
          assetId: analyzed.assetId,
        });
      }

      const demoPlaylist: MixPlaylist = {
        id: createUniqueId('pl_demo'),
        name: playlistName,
        source: 'demo',
        createdAt: Date.now(),
        tracks: demoItems,
      };
      await savePlaylist(demoPlaylist);
      await savePlaylist(
        buildLocalLibraryPlaylist(nextAssets, findLocalLibrary(await getAllPlaylists()))
      );

      setAssets(nextAssets);
      const all = await getAllPlaylists();
      setPlaylistsState({ status: 'success', data: all });
      setActivePlaylistId(demoPlaylist.id);
      await refreshQuota();
    } catch (err) {
      setGlobalError(
        err instanceof Error ? err.message : 'Erreur création Pack Démo.'
      );
    } finally {
      setIsGeneratingDemo(false);
      setIngestionProgress(null);
    }
  };

  const handleCreatePlaylist = async (
    name: string,
    initialAssetIds: readonly string[] = []
  ) => {
    const assetById = new Map(assets.map((a) => [a.assetId, a]));
    const initialTracks = initialAssetIds
      .map((id) => assetById.get(id))
      .filter((a): a is LocalAudioAsset => Boolean(a))
      .map((asset) => assetToTrackItem(asset, createUniqueId('item')));
    const basePlaylist: MixPlaylist = {
      id: createUniqueId('pl_custom'),
      name,
      source: 'custom',
      createdAt: Date.now(),
      tracks: initialTracks,
    };
    const toSave =
      autoOrderEnabled && basePlaylist.tracks.length >= 2
        ? applySmartOrder(basePlaylist, assets).playlist
        : basePlaylist;
    await savePlaylist(toSave);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
    setActivePlaylistId(toSave.id);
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

  const handleAddTracksToPlaylist = async (
    playlistId: string,
    assetIds: readonly string[]
  ) => {
    if (playlistsState.status !== 'success' || assetIds.length === 0) return;
    const targetPlaylist = playlistsState.data.find((p) => p.id === playlistId);
    if (!targetPlaylist) return;
    const assetById = new Map(assets.map((a) => [a.assetId, a]));
    const added = assetIds
      .map((id) => assetById.get(id))
      .filter((a): a is LocalAudioAsset => Boolean(a))
      .map((asset) => assetToTrackItem(asset, createUniqueId('item')));
    if (added.length === 0) return;

    const updated: MixPlaylist = {
      ...targetPlaylist,
      tracks: [...targetPlaylist.tracks, ...added],
    };
    await savePlaylist(
      autoOrderEnabled ? applySmartOrder(updated, assets).playlist : updated
    );
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
  };

  const handleAddTrackToPlaylist = async (playlistId: string, assetId: string) => {
    await handleAddTracksToPlaylist(playlistId, [assetId]);
  };

  const handleRemoveTracksFromPlaylist = async (
    playlistId: string,
    itemIds: readonly string[]
  ) => {
    if (playlistsState.status !== 'success' || itemIds.length === 0) return;
    const targetPlaylist = playlistsState.data.find((p) => p.id === playlistId);
    if (!targetPlaylist) return;

    const removeSet = new Set(itemIds);
    const updated: MixPlaylist = {
      ...targetPlaylist,
      tracks: targetPlaylist.tracks.filter((t) => !removeSet.has(t.itemId)),
    };
    await savePlaylist(updated);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
  };

  const handleDeleteAssets = async (assetIds: readonly string[]) => {
    const uniqueIds = Array.from(new Set(assetIds));
    if (uniqueIds.length === 0) return;

    const deletedSet = new Set(uniqueIds);
    const snapshot = engine.getState();
    const deckAAsset = snapshot.decks.A.assetId;
    const deckBAsset = snapshot.decks.B.assetId;
    if (
      (deckAAsset && deletedSet.has(deckAAsset)) ||
      (deckBAsset && deletedSet.has(deckBAsset))
    ) {
      engine.stop();
    }

    const targets = assets.filter((a) => deletedSet.has(a.assetId));
    for (const asset of targets) {
      await deleteAudioBlob(asset.opfsPath);
      await deleteAsset(asset.assetId);
    }

    const currentPlaylists =
      playlistsState.status === 'success'
        ? playlistsState.data
        : await getAllPlaylists();
    const pruned = pruneDeletedAssets(assets, currentPlaylists, uniqueIds);

    for (const pl of pruned.playlistsToSave) {
      await savePlaylist(pl);
    }
    for (const plId of pruned.playlistIdsToDelete) {
      await deletePlaylist(plId);
    }

    setAssets(pruned.remainingAssets);
    const all = await getAllPlaylists();
    setPlaylistsState(
      all.length > 0 ? { status: 'success', data: all } : { status: 'empty' }
    );
    if (
      activePlaylistId &&
      pruned.playlistIdsToDelete.includes(activePlaylistId)
    ) {
      setActivePlaylistId(all[0]?.id ?? null);
    }
    await refreshQuota();
  };

  const handlePlayItem = (item: PlaylistTrackItem) => {
    const queueIdx = queueEntries.findIndex((q) => q.itemId === item.itemId);
    if (queueIdx !== -1) {
      void engine.playTrackAt(queueIdx, true);
    }
  };

  const handleMoveTrack = async (
    playlistId: string,
    itemId: string,
    offset: -1 | 1
  ) => {
    if (playlistsState.status !== 'success') return;
    const target = playlistsState.data.find((p) => p.id === playlistId);
    if (!target) return;
    const from = target.tracks.findIndex((t) => t.itemId === itemId);
    if (from === -1) return;
    const tracks = moveItem(target.tracks, from, from + offset);
    if (autoOrderEnabled) {
      updatePlaybackPrefs({ autoOrder: false });
      setAutoOrderEnabled(false);
    }
    // Mise à jour optimiste : l'UI répond immédiatement, IndexedDB suit.
    setPlaylistsState({
      status: 'success',
      data: playlistsState.data.map((p) => (p.id === playlistId ? { ...p, tracks } : p)),
    });
    try {
      await savePlaylist({ ...target, tracks });
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : 'Ordre non enregistré.');
      const all = await getAllPlaylists();
      setPlaylistsState({ status: 'success', data: all });
    }
  };

  const updatePlaybackPrefs = useCallback((patch: Partial<PlaybackPrefs>) => {
    const current = playbackPrefsRef.current ?? loadPlaybackPrefs();
    const next: PlaybackPrefs = { ...current, ...patch };
    playbackPrefsRef.current = next;
    savePlaybackPrefs(next);
    return next;
  }, []);

  const handleVolumeChange = useCallback(
    (volume: number) => {
      const next = updatePlaybackPrefs({ volume: clampVolume(volume) });
      if (next.volume > 0.01) {
        lastNonZeroVolumeRef.current = next.volume;
      }
      engine.setMasterVolume(next.volume);
    },
    [engine, updatePlaybackPrefs]
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const duelCtx = duelShortcutContextRef.current;
      const action = resolveKeyboardShortcut({
        key: event.key,
        code: event.code,
        ctrlKey: event.ctrlKey,
        metaKey: event.metaKey,
        altKey: event.altKey,
        shiftKey: event.shiftKey,
        repeat: event.repeat,
        duelActive: Boolean(
          duelCtx.activeDuel && !duelCtx.isVotingDuel && !isVotingDuelRef.current
        ),
        targetTagName: target?.tagName ?? null,
        targetIsEditable: Boolean(target?.isContentEditable),
      });
      if (!action) return;

      event.preventDefault();
      const snapshot = engine.getState();
      const activeDeck = snapshot.decks[snapshot.activeDeck];

      switch (action.type) {
        case 'togglePlay':
          void engine.togglePlayPause();
          break;
        case 'stop':
          engine.stop();
          break;
        case 'prev':
          void engine.skipPrevious();
          break;
        case 'next':
          void engine.skipNext();
          break;
        case 'seekDelta':
          engine.seekActive(activeDeck.currentTimeSec + action.deltaSec);
          break;
        case 'volumeDelta':
          handleVolumeChange(snapshot.masterVolume + action.delta);
          break;
        case 'toggleMute': {
          const { nextVolume, nextLastNonZero } = computeMuteToggle(
            snapshot.masterVolume,
            lastNonZeroVolumeRef.current
          );
          lastNonZeroVolumeRef.current = nextLastNonZero;
          handleVolumeChange(nextVolume);
          break;
        }
        case 'voteDuel':
          void duelCtx.handleVoteDuel(
            action.winner,
            duelCtx.duelRating,
            duelCtx.duelComment,
            duelCtx.duelReasonTags
          );
          break;
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [engine, handleVolumeChange]);

  useEffect(() => {
    if (!riotBridgeEnabled || !riotStatus?.ok || typeof WebSocket === 'undefined') {
      setRiotLiveConnected(false);
      return;
    }

    let closed = false;
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(riotClient.buildWebSocketUrl());
    } catch {
      setRiotLiveConnected(false);
      return;
    }

    ws.onopen = () => {
      if (!closed) setRiotLiveConnected(true);
    };
    ws.onclose = () => {
      if (!closed) setRiotLiveConnected(false);
    };
    ws.onerror = () => {
      if (!closed) setRiotLiveConnected(false);
    };
    ws.onmessage = (event: MessageEvent<unknown>) => {
      if (typeof event.data !== 'string') return;
      let parsedJson: unknown;
      try {
        parsedJson = JSON.parse(event.data);
      } catch {
        return;
      }
      const bridgeEvent = parseDjBridgeEvent(parsedJson);
      if (!bridgeEvent) return;

      if (bridgeEvent.type === 'tts_duck') {
        const baseVolume = playbackPrefsRef.current?.volume ?? 0.85;
        engine.setMasterVolume(
          bridgeEvent.active ? clampVolume(baseVolume * 0.4) : baseVolume
        );
        return;
      }

      if (bridgeEvent.type === 'gesture') {
        const currentVolume = engine.getState().masterVolume;
        switch (bridgeEvent.gesture) {
          case 'main_ouverte':
            void engine.togglePlayPause();
            break;
          case 'swipe_droite': {
            const st = engine.getState();
            if (st.transition && !st.transition.isActive) {
              void engine.jumpToPlannedTransition(5);
            } else {
              void engine.skipNext();
            }
            break;
          }
          case 'swipe_gauche':
            void engine.skipPrevious();
            break;
          case 'pincement_haut':
            handleVolumeChange(currentVolume + 0.1);
            break;
          case 'pincement_bas':
            handleVolumeChange(currentVolume - 0.1);
            break;
          case 'poing':
            engine.stop();
            break;
        }
      }
    };

    return () => {
      closed = true;
      setRiotLiveConnected(false);
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close();
      }
    };
  }, [engine, handleVolumeChange, riotBridgeEnabled, riotClient, riotStatus]);

  const handleToggleShuffle = () => {
    const enabling = !engineState.shuffle;
    const next = updatePlaybackPrefs({
      shuffle: enabling,
      // Nouvelle graine cryptographique à chaque activation pour varier réellement l'ordre.
      ...(enabling
        ? { shuffleSeed: generateRandomSeed(playbackPrefsRef.current?.shuffleSeed) }
        : {}),
    });
    engine.setPlaybackMode(next);
  };

  const handleCycleRepeat = () => {
    const next = updatePlaybackPrefs({ repeat: nextRepeatMode(engineState.repeat) });
    engine.setPlaybackMode(next);
  };

  const handleSortHarmonic = async (playlistId: string) => {
    if (playlistsState.status !== 'success') return;
    const target = playlistsState.data.find((p) => p.id === playlistId);
    if (!target || target.tracks.length < 2) return;

    const { playlist: orderedPlaylist, avgScorePct } = applySmartOrder(target, assets);
    await savePlaylist(orderedPlaylist);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
    setRiotRationale(
      `Auto-ordre intelligent (BPM + Camelot + énergie) — compatibilité moyenne ${avgScorePct} %.`
    );
  };

  const handleToggleAutoOrder = async (playlistId: string) => {
    const next = !autoOrderEnabled;
    updatePlaybackPrefs({ autoOrder: next });
    setAutoOrderEnabled(next);
    if (next) {
      await handleSortHarmonic(playlistId);
    } else {
      setRiotRationale('Auto-ordre désactivé : réorganisation manuelle ↑/↓ active.');
    }
  };

  const handleCurateWithRiot = async (playlistId: string, prompt: string) => {
    if (playlistsState.status !== 'success') return;
    const target = playlistsState.data.find((p) => p.id === playlistId);
    if (!target || target.tracks.length < 2) return;

    setGlobalError(null);
    setRiotCurating(true);
    const byId = new Map(assets.map((a) => [a.assetId, a]));
    const controller = new AbortController();
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 15000);
    try {
      const result = await riotClient.curateSetlist(
        prompt,
        target.tracks.map((track) => {
          const asset = byId.get(track.assetId);
          return {
            itemId: track.itemId,
            title: track.meta.title,
            artist: track.meta.artists.join(', '),
            bpm: asset?.analysis?.bpm,
            camelotKey: asset?.analysis?.camelotKey,
            energy: asset?.analysis?.mir?.emotionalEnergy,
            vocalRatio: asset?.analysis?.mir?.vocals.overallVocalRatio,
            durationSec: asset?.durationSec,
          };
        }),
        controller.signal
      );

      const trackById = new Map(target.tracks.map((t) => [t.itemId, t]));
      const reordered = result.orderedItemIds
        .map((id) => trackById.get(id))
        .filter((t): t is PlaylistTrackItem => Boolean(t));

      setRiotDirectives(result.pairDirectives);
      setRiotRationale(result.rationale);

      await savePlaylist({ ...target, tracks: reordered });
      const all = await getAllPlaylists();
      setPlaylistsState({ status: 'success', data: all });
    } catch (err) {
      setGlobalError(
        err instanceof Error
          ? `Copilote RIOT indisponible (${err.message}) — tu peux utiliser « ✨ Ordre intelligent » hors-ligne.`
          : 'Copilote RIOT indisponible.'
      );
    } finally {
      globalThis.clearTimeout(timeoutId);
      setRiotCurating(false);
    }
  };

  const handleAutoDjMix = async (playlistId: string) => {
    if (playlistsState.status !== 'success') return;
    const target = playlistsState.data.find((p) => p.id === playlistId);
    if (!target || target.tracks.length < 2) return;

    setGlobalError(null);
    if (!riotStatus?.ok) {
      await handleSortHarmonic(playlistId);
      setRiotRationale('Ordre optimisé localement (BPM & roue de Camelot) sans RIOT.');
      return;
    }

    setRiotCurating(true);
    const byId = new Map(assets.map((a) => [a.assetId, a]));
    const controller = new AbortController();
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 15000);
    try {
      const result = await riotClient.curateSetlist(
        AUTONOMOUS_DJ_PROMPT,
        target.tracks.map((track) => {
          const asset = byId.get(track.assetId);
          return {
            itemId: track.itemId,
            title: track.meta.title,
            artist: track.meta.artists.join(', '),
            bpm: asset?.analysis?.bpm,
            camelotKey: asset?.analysis?.camelotKey,
            energy: asset?.analysis?.mir?.emotionalEnergy,
            vocalRatio: asset?.analysis?.mir?.vocals.overallVocalRatio,
            durationSec: asset?.durationSec,
          };
        }),
        controller.signal
      );

      const trackById = new Map(target.tracks.map((t) => [t.itemId, t]));
      const reordered = result.orderedItemIds
        .map((id) => trackById.get(id))
        .filter((t): t is PlaylistTrackItem => Boolean(t));

      setRiotDirectives(result.pairDirectives);
      setRiotRationale(result.rationale);

      await savePlaylist({ ...target, tracks: reordered });
      const all = await getAllPlaylists();
      setPlaylistsState({ status: 'success', data: all });
    } catch {
      // Pour un non-DJ, zéro erreur bloquante : repli automatique vers le tri harmonique local.
      await handleSortHarmonic(playlistId);
      setRiotRationale('Repli autonome local (BPM & roue de Camelot) appliqué.');
    } finally {
      globalThis.clearTimeout(timeoutId);
      setRiotCurating(false);
    }
  };

  const handleExportPlaylist = (playlistId: string) => {
    if (playlistsState.status !== 'success') return;
    const target = playlistsState.data.find((p) => p.id === playlistId);
    if (!target) return;

    const assetsById = new Map(assets.map((a) => [a.assetId, a]));
    const json = serializePlaylistToJson(target, assetsById);
    const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = buildExportFilename(target.name);
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const handleImportPlaylistFile = async (file: File) => {
    setGlobalError(null);
    try {
      const text = await file.text();
      const parsed = parseImportedPlaylist(text, file.name);
      if (!parsed.ok) {
        setGlobalError(parsed.error);
        return;
      }

      const resolved = resolveImportedTracks(
        parsed.tracks,
        assets,
        (asset, idx) => `${createUniqueId(`imp_${idx}`)}_${asset.assetId}`
      );

      if (resolved.matchedCount === 0 && parsed.tracks.length > 0) {
        setGlobalError(
          `Aucune des ${parsed.tracks.length} pistes de « ${parsed.name} » n’est présente dans la bibliothèque locale. Importe d’abord les fichiers audio.`
        );
        return;
      }

      const importedPlaylist: MixPlaylist = {
        id: createUniqueId('pl_custom'),
        name: parsed.name,
        source: 'custom',
        createdAt: Date.now(),
        tracks: resolved.tracks,
      };
      await savePlaylist(importedPlaylist);
      const all = await getAllPlaylists();
      setPlaylistsState({ status: 'success', data: all });
      setActivePlaylistId(importedPlaylist.id);

      if (resolved.missingLabels.length > 0) {
        setGlobalError(
          `Playlist « ${parsed.name} » importée (${resolved.matchedCount}/${parsed.tracks.length} pistes). Absentes de la bibliothèque : ${resolved.missingLabels.slice(0, 5).join(', ')}${resolved.missingLabels.length > 5 ? '…' : ''}`
        );
      }
    } catch (err) {
      setGlobalError(
        err instanceof Error ? err.message : 'Erreur lors de l’import de la playlist.'
      );
    }
  };

  const handleSearchOnline = useCallback(
    (query: string, provider: OnlineProviderFilter): Promise<OnlineLibrarySearchResult> =>
      onlineLibraryClient.search(query, provider, 12),
    [onlineLibraryClient]
  );

  const handleImportOnlineTrack = useCallback(
    async (
      track: OnlineTrackResult,
      via: 'backend' | 'audius-direct',
      playNow: boolean
    ) => {
      const sourceKey = `online:${track.provider}:${track.trackId}`;
      setGlobalError(null);
      setImportingOnlineKey(sourceKey);

      let createdAsset: { readonly assetId: string; readonly opfsPath: string } | null = null;
      try {
        let targetAsset = assets.find((a) => a.sourceKey === sourceKey);

        if (!targetAsset) {
          setIngestionProgress(`Téléchargement depuis ${track.provider} : ${track.title}…`);
          const { blob, mimeType, fileName } = await onlineLibraryClient.downloadTrackBlob(
            track,
            via
          );

          setIngestionProgress(`Analyse Beatgrid & MIR : ${track.title}`);
          const assetId = createUniqueId('asset');
          const opfsPath = await saveAudioBlob(assetId, blob);
          createdAsset = { assetId, opfsPath };

          const baseAsset: LocalAudioAsset = {
            assetId,
            fileName,
            mimeType,
            sizeBytes: blob.size,
            durationSec: track.durationSec,
            opfsPath,
            title: track.title,
            artist: track.artist,
            sourceKey,
            sourceLicense: track.license,
          };
          await saveAsset(baseAsset);

          const { durationSec, analysis } = await analyzeAudioBlob(blob);
          targetAsset =
            (await updateAssetAnalysis(assetId, analysis, durationSec)) ?? {
              ...baseAsset,
              durationSec,
              analysis,
            };

          const nextAssets = [...assets, targetAsset];
          setAssets(nextAssets);
          const rawLib = buildLocalLibraryPlaylist(
            nextAssets,
            findLocalLibrary(await getAllPlaylists())
          );
          await savePlaylist(
            autoOrderEnabled ? applySmartOrder(rawLib, nextAssets).playlist : rawLib
          );
          await refreshQuota();
        }

        const currentPlaylists = await getAllPlaylists();
        const targetPlaylist =
          currentPlaylists.find((p) => p.id === activePlaylistId) ??
          findLocalLibrary(currentPlaylists) ??
          currentPlaylists[0];

        let playItemId = `local_${targetAsset.assetId}`;
        if (targetPlaylist && targetPlaylist.source === 'custom') {
          const existingCustom = targetPlaylist.tracks.find(
            (t) => t.assetId === targetAsset.assetId
          );
          if (existingCustom) {
            playItemId = existingCustom.itemId;
          } else {
            const newItem = assetToTrackItem(targetAsset, createUniqueId('item'));
            playItemId = newItem.itemId;
            const updatedCustom: MixPlaylist = {
              ...targetPlaylist,
              tracks: [...targetPlaylist.tracks, newItem],
            };
            await savePlaylist(
              autoOrderEnabled ? applySmartOrder(updatedCustom, assets).playlist : updatedCustom
            );
          }
        } else {
          const localLib = findLocalLibrary(currentPlaylists);
          const localItem = localLib?.tracks.find((t) => t.assetId === targetAsset.assetId);
          if (localItem) playItemId = localItem.itemId;
        }

        const refreshed = await getAllPlaylists();
        setPlaylistsState({ status: 'success', data: refreshed });
        if (!activePlaylistId && refreshed[0]) {
          setActivePlaylistId(refreshed[0].id);
        }

        if (playNow) {
          const alreadyInQueue = queueEntries.findIndex((q) => q.itemId === playItemId);
          if (alreadyInQueue !== -1) {
            void engine.playTrackAt(alreadyInQueue, true);
          } else {
            pendingAutoPlayItemIdRef.current = playItemId;
          }
        }
      } catch (err) {
        if (createdAsset) {
          await Promise.allSettled([
            deleteAudioBlob(createdAsset.opfsPath),
            deleteAsset(createdAsset.assetId),
          ]);
        }
        setGlobalError(
          err instanceof Error
            ? `Import en ligne impossible : ${err.message}`
            : 'Import en ligne impossible.'
        );
      } finally {
        setIngestionProgress(null);
        setImportingOnlineKey(null);
      }
    },
    [
      activePlaylistId,
      assets,
      engine,
      onlineLibraryClient,
      queueEntries,
      refreshQuota,
    ]
  );

  const currentPlayingItemId =
    engineState.currentIndex >= 0
      ? (queueEntries[engineState.currentIndex]?.itemId ?? null)
      : null;

  const checkBackendHealth = useCallback(
    async (signal: AbortSignal): Promise<boolean> => {
      try {
        const res = await audioIntelligenceClient.health(signal);
        return res.service === 'ok';
      } catch {
        return false;
      }
    },
    [audioIntelligenceClient]
  );

  const getFrequencyData = useCallback(
    (target: Uint8Array<ArrayBuffer>) => engine.getFrequencyData(target),
    [engine]
  );

  return (
    <div className={`app-shell mobile-tab-${mobileTab}`}>
      <header className="topbar">
        <div className="brand">
          <img src="/icon.svg" alt="MixFlow" className="brand-logo" />
          <div>
            <h1 className="brand-title">MixFlow</h1>
            <p className="brand-sub">
              DJ IA Autonome · Transitions fluides · {formatBytes(storageUsedBytes)}
            </p>
          </div>
        </div>

        <div className="topbar-actions">
          <span className={`status-pill ${isOnline ? 'online' : 'offline'}`}>
            {isOnline ? 'En ligne' : 'Hors-ligne prêt'}
          </span>
          <button
            type="button"
            className={`btn btn-secondary btn-sm mode-toggle ${showSettingsLab ? 'active' : ''}`}
            aria-expanded={showSettingsLab}
            onClick={() => setShowSettingsLab((v) => !v)}
          >
            ⚙️ Paramètres & Lab
          </button>
        </div>
      </header>

      {showSettingsLab && (
        <section className="card settings-lab-panel" aria-label="Paramètres et Studio Lab">
          <div className="card-header">
            <h2 className="card-title">⚙️ Paramètres & Studio Lab</h2>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setShowSettingsLab(false)}
            >
              ✕ Fermer
            </button>
          </div>
          <div className="upload-bar">
            <label className="field-group" style={{ minWidth: 240 }}>
              <span>
                Risque créatif : <strong>{config.transitionRisk}%</strong>
              </span>
              <input
                className="range-input"
                type="range"
                min="0"
                max="100"
                step="1"
                value={config.transitionRisk}
                onChange={(event) =>
                  handleConfigChange({
                    ...config,
                    transitionRisk: Number(event.target.value),
                  })
                }
                aria-label="Risque créatif des transitions IA"
              />
            </label>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => {
                setShowSettingsLab(false);
                setShowTutorial(true);
              }}
            >
              📖 Guide
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={isGeneratingDuel}
              onClick={() => {
                setShowSettingsLab(false);
                void handleGenerateDuel();
              }}
            >
              {isGeneratingDuel ? '⏳ Duel…' : '⚔️ Duel A/B'}
            </button>
            {activePlaylist && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => handleExportPlaylist(activePlaylist.id)}
              >
                ↓ Exporter playlist
              </button>
            )}
          </div>
          <QaDiagnosticsPanel
            activeDeck={engineState.decks[engineState.activeDeck]}
            transition={engineState.transition}
            duelStatus={duelStatus}
            stemsPrepState={stemsPrepState}
            stemsPrepReason={stemsPrepReason}
            onSkipNext={() => void engine.skipNext()}
          />
        </section>
      )}

      {globalError && <div className="error-banner">{globalError}</div>}

      <main className="workspace-grid">
        <DeckPlayer
          engineState={engineState}
          autoMixEnabled={config.enabled}
          onToggleAutoMix={() =>
            handleConfigChange({ ...config, enabled: !config.enabled })
          }
          onTogglePlay={() => void engine.togglePlayPause()}
          onStop={() => engine.stop()}
          onPrev={() => void engine.skipPrevious()}
          onNext={() => void engine.skipNext()}
          onJumpToTransition={() => engine.jumpToPlannedTransition(5)}
          stemsPrepState={stemsPrepState}
          stemsPrepReason={stemsPrepReason}
          onGenerateDuel={() => void handleGenerateDuel()}
          onNextDuel={() => void handleNextDuel()}
          onCloseDuel={handleCloseDuel}
          onVoteDuel={(winner, rating, comment, reasonTags) =>
            void handleVoteDuel(winner, rating, comment, reasonTags)
          }
          activeDuel={activeDuel}
          duelStatus={duelStatus}
          duelRating={duelRating}
          duelComment={duelComment}
          duelReasonTags={duelReasonTags}
          onDuelRatingChange={setDuelRating}
          onDuelCommentChange={setDuelComment}
          onToggleDuelReasonTag={handleToggleDuelReasonTag}
          duelPrefetchState={duelPrefetchState}
          isGeneratingDuel={isGeneratingDuel}
          isVotingDuel={isVotingDuel}
          onSeek={(t) => engine.seekActive(t)}
          onVolumeChange={handleVolumeChange}
          onToggleShuffle={handleToggleShuffle}
          onCycleRepeat={handleCycleRepeat}
          getFrequencyData={getFrequencyData}
        />

        <PlaylistView
          playlistsState={playlistsState}
          activePlaylistId={activePlaylist?.id ?? null}
          assets={assets}
          currentPlayingItemId={currentPlayingItemId}
          ingestionProgress={ingestionProgress}
          isGeneratingDemo={isGeneratingDemo}
          onSelectPlaylist={setActivePlaylistId}
          onCreatePlaylist={(name, assetIds) => void handleCreatePlaylist(name, assetIds)}
          onDeletePlaylist={(id) => void handleDeletePlaylist(id)}
          onAddTrackToPlaylist={(plId, assetId) =>
            void handleAddTrackToPlaylist(plId, assetId)
          }
          onAddTracksToPlaylist={(plId, assetIds) =>
            void handleAddTracksToPlaylist(plId, assetIds)
          }
          onRemoveTracksFromPlaylist={(plId, itemIds) =>
            void handleRemoveTracksFromPlaylist(plId, itemIds)
          }
          onDeleteAssets={(assetIds) => void handleDeleteAssets(assetIds)}
          onFilesSelected={(fileList) =>
            void ingestLocalFiles(Array.from(fileList))
          }
          onLoadDemoPack={() => void handleLoadDemoPack()}
          autoOrderEnabled={autoOrderEnabled}
          onToggleAutoOrder={(plId) => void handleToggleAutoOrder(plId)}
          riotOnline={Boolean(riotStatus?.ok)}
          riotLiveConnected={riotLiveConnected}
          riotBridgeEnabled={riotBridgeEnabled}
          riotCurating={riotCurating}
          riotRationale={riotRationale}
          riotDirectiveCount={riotDirectives.length}
          onToggleRiotBridge={() => setRiotBridgeEnabled((v) => !v)}
          onCurateWithRiot={(plId, prompt) => void handleCurateWithRiot(plId, prompt)}
          onAutoDjMix={(plId) => void handleAutoDjMix(plId)}
          onPlayItem={handlePlayItem}
          onMoveTrack={(plId, itemId, offset) =>
            void handleMoveTrack(plId, itemId, offset)
          }
          onExportPlaylist={handleExportPlaylist}
          onImportPlaylistFile={(file) => void handleImportPlaylistFile(file)}
          isOnline={isOnline}
          importingOnlineKey={importingOnlineKey}
          onSearchOnline={handleSearchOnline}
          onImportOnlineTrack={(track, via, playNow) =>
            void handleImportOnlineTrack(track, via, playNow)
          }
          activeSection={mobileTab === 'explore' ? 'explore' : 'library'}
          onChangeSection={(sec) => setMobileTab(sec === 'explore' ? 'explore' : 'library')}
        />
      </main>

      <nav className="mobile-bottom-nav" aria-label="Navigation principale">
        <button
          type="button"
          className={`mobile-nav-btn ${mobileTab === 'listen' ? 'active' : ''}`}
          onClick={() => setMobileTab('listen')}
        >
          🎧 Écoute
        </button>
        <button
          type="button"
          className={`mobile-nav-btn ${mobileTab === 'library' ? 'active' : ''}`}
          onClick={() => setMobileTab('library')}
        >
          🎵 Biblio
        </button>
        <button
          type="button"
          className={`mobile-nav-btn ${mobileTab === 'explore' ? 'active' : ''}`}
          onClick={() => setMobileTab('explore')}
        >
          🌐 Explorer
        </button>
      </nav>

      <TutorialModal
        open={showTutorial}
        onClose={() => setShowTutorial(false)}
        isOnline={isOnline}
        riotOnline={Boolean(riotStatus?.ok)}
        riotLiveConnected={riotLiveConnected}
        storageUsedLabel={formatBytes(storageUsedBytes)}
        onCheckBackendHealth={checkBackendHealth}
      />
    </div>
  );
}
