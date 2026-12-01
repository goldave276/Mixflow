import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { analyzeAudioBlob } from './audio/audioAnalyzer';
import {
  AudioIntelligenceClient,
  type AudioIntelligencePreview,
  type DuelPair,
  type DuelStatus,
  type TransitionFeedbackStatus,
} from './audio/ai/audioIntelligenceClient';
import { shouldApplyBackendSafetyGuard } from './audio/ai/backendTransitionGuard';
import { toBotTransitionPlan } from './audio/ai/transitionPlanContract';
import { sortTracksHarmonically } from './audio/autoMixBot';
import { generateDemoPack } from './audio/demoSynth';
import {
  DualDeckEngine,
  type EngineState,
  type QueueEntry,
} from './audio/dualDeckEngine';
import {
  appendFeedbackRecord,
  createFeedbackRecord,
  loadFeedbackRecords,
  mergeFeedbackRecords,
  parseFeedbackJsonl,
  saveFeedbackRecords,
  serializeDatasetToJsonl,
  extractTransitionContext,
  isCorrectionRating,
  type DjFeedbackAssessment,
  type CompletedTransitionContext,
  type FeedbackRating,
  type FeedbackTag,
  type TransitionFeedbackRecord,
} from './audio/engine/ai/feedbackDataset';
import { DeckPlayer } from './components/DeckPlayer';
import { PlaylistView } from './components/PlaylistView';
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

function normalizeTrackLabel(value: unknown): string {
  return typeof value === 'string'
    ? value.trim().toLocaleLowerCase().replace(/\s+/g, ' ')
    : '';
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
  const [feedbackRecords, setFeedbackRecords] = useState<
    readonly TransitionFeedbackRecord[]
  >(() => loadFeedbackRecords());
  const [aiPreview, setAiPreview] = useState<AudioIntelligencePreview | null>(null);
  const [aiPreviewContext, setAiPreviewContext] =
    useState<CompletedTransitionContext | null>(null);
  const [isGeneratingAiPreview, setIsGeneratingAiPreview] = useState(false);
  const [activeDuel, setActiveDuel] = useState<DuelPair | null>(null);
  const [duelStatus, setDuelStatus] = useState<DuelStatus | null>(null);
  const [isGeneratingDuel, setIsGeneratingDuel] = useState(false);
  const [isVotingDuel, setIsVotingDuel] = useState(false);
  const [isTrainingBackend, setIsTrainingBackend] = useState(false);
  const [backendModelReady, setBackendModelReady] = useState(false);
  const [backendModelId, setBackendModelId] = useState<string | null>(null);
  const [backendModelQuality, setBackendModelQuality] = useState<Pick<
    TransitionFeedbackStatus,
    'cvRocAuc' | 'cvF1Bad' | 'evaluationFolds'
  > | null>(null);
  const [backendTrainingStatus, setBackendTrainingStatus] = useState<string | null>(null);
  const backendGuardedPairsRef = useRef<Set<string>>(new Set());
  const autoPreviewPairsRef = useRef<Set<string>>(new Set());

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
      .getTransitionFeedbackStatus()
      .then((status) => {
        if (!cancelled) {
          setBackendModelReady(status.status === 'ready' && status.published);
          setBackendModelId(status.modelId);
          setBackendModelQuality({
            cvRocAuc: status.cvRocAuc,
            cvF1Bad: status.cvF1Bad,
            evaluationFolds: status.evaluationFolds,
          });
        }
      })
      .catch(() => {
        // Le mode offline reste fonctionnel lorsque FastAPI n'est pas lancé.
        if (!cancelled) {
          setBackendModelReady(false);
          setBackendModelId(null);
          setBackendModelQuality(null);
        }
      });
    void audioIntelligenceClient
      .getDuelStatus()
      .then((status) => {
        if (!cancelled) setDuelStatus(status);
      })
      .catch(() => {
        if (!cancelled) setDuelStatus(null);
      });
    return () => {
      cancelled = true;
    };
  }, [audioIntelligenceClient]);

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
  }, [engine, queueEntries]);

  useEffect(() => {
    const transition = engineState.transition;
    const currentEntry =
      engineState.currentIndex >= 0 ? queueEntries[engineState.currentIndex] : undefined;
    const nextEntry =
      engineState.nextIndex >= 0 ? queueEntries[engineState.nextIndex] : undefined;

    // Le score distant est un garde-fou, jamais une dépendance au démarrage :
    // le plan TypeScript existe déjà et l'audio peut continuer hors-ligne.
    if (
      !backendModelReady ||
      !transition ||
      !currentEntry ||
      !nextEntry ||
      engineState.nextForceSafe ||
      engineState.nextLockedStrategy
    ) {
      return;
    }

    const pairKey = [currentEntry.asset.assetId, nextEntry.asset.assetId].join(':');
    if (backendGuardedPairsRef.current.has(pairKey)) return;
    backendGuardedPairsRef.current.add(pairKey);

    const controller = new AbortController();
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 1200);
    const context = extractTransitionContext({
      transitionId: ['score', currentEntry.itemId, nextEntry.itemId].join('_'),
      fromLabel: currentEntry.title,
      toLabel: nextEntry.title,
      fromDurationSec: currentEntry.asset.durationSec,
      toDurationSec: nextEntry.asset.durationSec,
      fromAnalysis: currentEntry.asset.analysis,
      toAnalysis: nextEntry.asset.analysis,
      plan: transition,
    });

    void audioIntelligenceClient
      .predictTransitionFeedback(context.features, context.decision, controller.signal)
      .then((prediction) => {
        if (
          shouldApplyBackendSafetyGuard({
            ready: prediction.ready,
            goodProbability: prediction.goodProbability,
            forceSafe: engineState.nextForceSafe,
            lockedStrategy: Boolean(engineState.nextLockedStrategy),
          })
        ) {
          // Le backend ne remplace pas le planificateur local : il peut seulement
          // demander la branche sûre, qui reste déterministe et sans réseau.
          engine.setNextForceSafe(true);
        }
      })
      .catch(() => {
        // Timeout, backend arrêté ou modèle indisponible : le plan local reste actif.
      })
      .finally(() => globalThis.clearTimeout(timeoutId));

    return () => {
      controller.abort();
      globalThis.clearTimeout(timeoutId);
    };
  }, [
    audioIntelligenceClient,
    backendModelReady,
    engine,
    engineState.currentIndex,
    engineState.nextIndex,
    engineState.nextForceSafe,
    engineState.nextLockedStrategy,
    engineState.transition,
    queueEntries,
  ]);

  useEffect(() => {
    const currentEntry =
      engineState.currentIndex >= 0 ? queueEntries[engineState.currentIndex] : undefined;
    const nextEntry =
      engineState.nextIndex >= 0 ? queueEntries[engineState.nextIndex] : undefined;
    if (!config.enabled || !isOnline || !currentEntry || !nextEntry) return;

    const pairKey = [currentEntry.itemId, nextEntry.itemId].join(':');
    if (autoPreviewPairsRef.current.has(pairKey)) return;
    autoPreviewPairsRef.current.add(pairKey);

    const controller = new AbortController();
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 12_000);
    void Promise.all([
      readAudioBlob(currentEntry.asset.opfsPath),
      readAudioBlob(nextEntry.asset.opfsPath),
    ])
      .then(([blobA, blobB]) => {
        if (!blobA || !blobB) {
          throw new Error('Audio local indisponible pour le plan IA.');
        }
        return audioIntelligenceClient.renderPreview(blobA, blobB, {
          fileNameA: currentEntry.asset.fileName,
          fileNameB: nextEntry.asset.fileName,
          bars: 16,
          maxStretch: 0.06,
          signal: controller.signal,
        });
      })
      .then((preview) => {
        if (!preview.transitionPlan) return;
        const liveState = engine.getState();
        const liveCurrent =
          liveState.currentIndex >= 0 ? liveState.queue[liveState.currentIndex] : undefined;
        const liveNext =
          liveState.nextIndex >= 0 ? liveState.queue[liveState.nextIndex] : undefined;
        if (liveCurrent?.itemId !== currentEntry.itemId || liveNext?.itemId !== nextEntry.itemId) {
          return;
        }
        engine.setAuthoritativeAiPlan(
          preview.transitionPlan,
          currentEntry.itemId,
          nextEntry.itemId
        );
      })
      .catch(() => {
        // FastAPI est optionnel : le plan local reste le secours sans bruit UI.
      })
      .finally(() => globalThis.clearTimeout(timeoutId));

    return () => {
      controller.abort();
      globalThis.clearTimeout(timeoutId);
    };
  }, [
    audioIntelligenceClient,
    config.enabled,
    engine,
    engineState.currentIndex,
    engineState.nextIndex,
    isOnline,
    queueEntries,
  ]);

  const handleConfigChange = (next: AutoMixConfig) => {
    setConfig(next);
    engine.setConfig(next);
    void saveAutoMixConfig(next);
  };

  const handleGenerateAiPreview = useCallback(async () => {
    const currentEntry =
      engineState.currentIndex >= 0 ? queueEntries[engineState.currentIndex] : undefined;
    const nextEntry =
      engineState.nextIndex >= 0 ? queueEntries[engineState.nextIndex] : undefined;
    if (!currentEntry || !nextEntry) {
      setGlobalError('Il faut un morceau actif et un morceau suivant pour générer le preview IA.');
      return;
    }
    setIsGeneratingAiPreview(true);
    setGlobalError(null);
    setAiPreview(null);
    setAiPreviewContext(null);
    try {
      const [blobA, blobB] = await Promise.all([
        readAudioBlob(currentEntry.asset.opfsPath),
        readAudioBlob(nextEntry.asset.opfsPath),
      ]);
      if (!blobA || !blobB) {
        throw new Error('Les fichiers audio locaux ne sont plus disponibles.');
      }
      let preferenceGoodProbability: number | undefined;
      const feedbackContext = [...feedbackRecords]
        .reverse()
        .find(
          (record) =>
            normalizeTrackLabel(record.fromLabel) === normalizeTrackLabel(currentEntry.title) &&
            normalizeTrackLabel(record.toLabel) === normalizeTrackLabel(nextEntry.title)
        );
      const previewContext = engineState.transition
        ? extractTransitionContext({
            transitionId: `preview_${currentEntry.itemId}_${nextEntry.itemId}`,
            fromLabel: currentEntry.title,
            toLabel: nextEntry.title,
            fromDurationSec: currentEntry.asset.durationSec,
            toDurationSec: nextEntry.asset.durationSec,
            fromAnalysis: currentEntry.asset.analysis,
            toAnalysis: nextEntry.asset.analysis,
            plan: engineState.transition,
          })
        : null;
      const predictionContext = previewContext ?? feedbackContext;
      if (backendModelReady && predictionContext) {
        try {
          const prediction = await audioIntelligenceClient.predictTransitionFeedback(
            predictionContext.features,
            predictionContext.decision
          );
          if (prediction.ready && prediction.goodProbability !== null) {
            preferenceGoodProbability = prediction.goodProbability;
          }
        } catch {
          // Le renderer garde son audition DSP si le modèle appris est indisponible.
        }
      }
      const preview = await audioIntelligenceClient.renderPreview(blobA, blobB, {
        fileNameA: currentEntry.asset.fileName,
        fileNameB: nextEntry.asset.fileName,
        // Python choisit désormais la transition. `bars` reste une contrainte
        // de durée, pas une décision copiée depuis l'ancien bot TypeScript.
        bars: 8,
        maxStretch: 0.08,
        preferenceGoodProbability,
        useStems: true,
      });
      const authoritativePlan = preview.transitionPlan;
      const previewPlan = authoritativePlan
        ? toBotTransitionPlan(
            authoritativePlan,
            engineState.activeDeck,
            engineState.activeDeck === 'A' ? 'B' : 'A'
          )
        : engineState.transition;
      const authoritativeContext = previewPlan
        ? extractTransitionContext({
            transitionId: `preview_${currentEntry.itemId}_${nextEntry.itemId}`,
            fromLabel: currentEntry.title,
            toLabel: nextEntry.title,
            fromDurationSec: currentEntry.asset.durationSec,
            toDurationSec: nextEntry.asset.durationSec,
            fromAnalysis: currentEntry.asset.analysis,
            toAnalysis: nextEntry.asset.analysis,
            plan: previewPlan,
          })
        : previewContext;
      if (authoritativePlan) {
        engine.setAuthoritativeAiPlan(
          authoritativePlan,
          currentEntry.itemId,
          nextEntry.itemId
        );
      }
      setAiPreview(preview);
      setAiPreviewContext(authoritativeContext);
    } catch (error) {
      setGlobalError(
        error instanceof Error
          ? `Preview IA indisponible : ${error.message}`
          : 'Preview IA indisponible.'
      );
    } finally {
      setIsGeneratingAiPreview(false);
    }
  }, [
    audioIntelligenceClient,
    backendModelReady,
    engineState.currentIndex,
    engineState.nextIndex,
    engineState.activeDeck,
    engineState.transition,
    feedbackRecords,
    queueEntries,
  ]);

  const handleGenerateDuel = useCallback(async () => {
    const currentEntry =
      engineState.currentIndex >= 0 ? queueEntries[engineState.currentIndex] : undefined;
    const nextEntry =
      engineState.nextIndex >= 0 ? queueEntries[engineState.nextIndex] : undefined;
    if (!currentEntry || !nextEntry) {
      setGlobalError('Charge deux morceaux dans la playlist pour lancer un duel A/B.');
      return;
    }

    setIsGeneratingDuel(true);
    setActiveDuel(null);
    setGlobalError(null);
    try {
      const [blobA, blobB] = await Promise.all([
        readAudioBlob(currentEntry.asset.opfsPath),
        readAudioBlob(nextEntry.asset.opfsPath),
      ]);
      if (!blobA || !blobB) {
        throw new Error('Les fichiers audio locaux ne sont plus disponibles.');
      }
      const duel = await audioIntelligenceClient.generateDuel(blobA, blobB, {
        fileNameA: currentEntry.asset.fileName,
        fileNameB: nextEntry.asset.fileName,
        bars: 8,
      });
      setActiveDuel(duel);
    } catch (error) {
      setGlobalError(
        error instanceof Error
          ? `Duel A/B indisponible : ${error.message}`
          : 'Duel A/B indisponible.'
      );
    } finally {
      setIsGeneratingDuel(false);
    }
  }, [audioIntelligenceClient, engineState.currentIndex, engineState.nextIndex, queueEntries]);

  const handleVoteDuel = useCallback(
    async (winner: 'a' | 'b' | 'tie') => {
      if (!activeDuel) return;
      setIsVotingDuel(true);
      setGlobalError(null);
      try {
        const status = await audioIntelligenceClient.voteDuel(activeDuel, winner);
        setDuelStatus(status);
        setActiveDuel(null);
      } catch (error) {
        setGlobalError(
          error instanceof Error ? `Vote duel refusé : ${error.message}` : 'Vote duel refusé.'
        );
      } finally {
        setIsVotingDuel(false);
      }
    },
    [activeDuel, audioIntelligenceClient]
  );

  const handleTrainBackend = useCallback(async () => {
    const badCount = feedbackRecords.filter((record) => isCorrectionRating(record.rating)).length;
    if (feedbackRecords.length < 4 || badCount === 0) {
      setBackendTrainingStatus('Il faut au moins 4 notes, dont au moins une transition à développer ou à éviter.');
      return;
    }

    setIsTrainingBackend(true);
    setBackendTrainingStatus('Envoi des feedbacks src au backend…');
    setGlobalError(null);
    try {
      const directResult = await audioIntelligenceClient.trainTransitionFeedback(feedbackRecords);
      // L'entraînement interactif reste volontairement léger : le backend
      // apprend les décisions à partir des features déjà présentes dans les
      // feedbacks. Le chargement CLAP est retiré de ce bouton : il transformait
      // une simple note en chargement d'un gros modèle audio sur Render.
      const audioModelMessage =
        'apprentissage audio différé (aucun chargement CLAP pendant les notes)';

      setBackendModelReady(directResult.published);
      setBackendModelId(directResult.modelId);
      setBackendModelQuality({
        cvRocAuc: directResult.cvRocAuc,
        cvF1Bad: directResult.cvF1Bad,
        evaluationFolds: directResult.evaluationFolds,
      });
      const learningMode = directResult.mode === 'avoidance'
        ? 'mode évitement (les sorties bad sont pénalisées)'
        : 'mode préférence';
      const publicationMessage = directResult.published
        ? 'modèle publié et actif'
        : 'modèle entraîné en attente du seuil de publication (150 retours / 30 bad / 3 stratégies)';
      setBackendTrainingStatus(
        `Backend : ${directResult.records} feedbacks (${directResult.goodRecords} good / ${directResult.badRecords} bad), ${learningMode}, ${publicationMessage}, modèle ${directResult.modelId ?? 'sans identifiant'}, ${audioModelMessage}.`
      );
    } catch (error) {
      setBackendTrainingStatus(null);
      setGlobalError(
        error instanceof Error
          ? `Entraînement backend impossible : ${error.message}`
          : 'Entraînement backend impossible.'
      );
    } finally {
      setIsTrainingBackend(false);
    }
  }, [audioIntelligenceClient, feedbackRecords]);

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
        await savePlaylist(
          buildLocalLibraryPlaylist(nextAssets, findLocalLibrary(await getAllPlaylists()))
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
    [assets, refreshQuota]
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

  const handleCreatePlaylist = async (name: string) => {
    const newPlaylist: MixPlaylist = {
      id: createUniqueId('pl_custom'),
      name,
      source: 'custom',
      createdAt: Date.now(),
      tracks: [],
    };
    await savePlaylist(newPlaylist);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
    setActivePlaylistId(newPlaylist.id);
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

  const handleAddTrackToPlaylist = async (playlistId: string, assetId: string) => {
    if (playlistsState.status !== 'success') return;
    const targetPlaylist = playlistsState.data.find((p) => p.id === playlistId);
    const asset = assets.find((a) => a.assetId === assetId);
    if (!targetPlaylist || !asset) return;

    const updated: MixPlaylist = {
      ...targetPlaylist,
      tracks: [
        ...targetPlaylist.tracks,
        assetToTrackItem(asset, createUniqueId('item')),
      ],
    };
    await savePlaylist(updated);
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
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
      const action = resolveKeyboardShortcut({
        key: event.key,
        code: event.code,
        ctrlKey: event.ctrlKey,
        metaKey: event.metaKey,
        altKey: event.altKey,
        shiftKey: event.shiftKey,
        repeat: event.repeat,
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
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [engine, handleVolumeChange]);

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

    const byId = new Map(assets.map((a) => [a.assetId, a]));
    const sortedTracks = sortTracksHarmonically(target.tracks, (track) => {
      const a = byId.get(track.assetId);
      return {
        bpm: a?.analysis?.bpm,
        camelotKey: a?.analysis?.camelotKey,
      };
    });

    await savePlaylist({ ...target, tracks: sortedTracks });
    const all = await getAllPlaylists();
    setPlaylistsState({ status: 'success', data: all });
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

  const handleRateTransition = useCallback(
    (
      context: CompletedTransitionContext,
      rating: FeedbackRating,
      tags: readonly FeedbackTag[],
      assessment?: Partial<DjFeedbackAssessment>
    ) => {
      const previous = feedbackRecords.find((record) => record.id === context.transitionId);
      const record = createFeedbackRecord(context, rating, tags, {
        ...previous?.assessment,
        ...assessment,
      });
      setFeedbackRecords((prev) => {
        const next = appendFeedbackRecord(prev, record);
        saveFeedbackRecords(next);
        return next;
      });
    },
    [feedbackRecords]
  );

  const handleExportDataset = useCallback(() => {
    if (feedbackRecords.length === 0) return;
    const jsonl = serializeDatasetToJsonl(feedbackRecords);
    const blob = new Blob([jsonl], { type: 'application/x-ndjson;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `mixflow-ai-dataset-${new Date().toISOString().slice(0, 10)}.jsonl`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }, [feedbackRecords]);

  const handleImportDataset = useCallback(async (files: readonly File[]) => {
    if (files.length === 0) return;
    const imported = (await Promise.all(files.map((file) => file.text())))
      .flatMap((text) => parseFeedbackJsonl(text));
    if (imported.length === 0) {
      setGlobalError('Aucun feedback valide trouvé dans les fichiers JSONL sélectionnés.');
      return;
    }
    setFeedbackRecords((previous) => {
      const merged = mergeFeedbackRecords(previous, imported);
      saveFeedbackRecords(merged);
      return merged;
    });
    setBackendTrainingStatus(
      `${imported.length} feedbacks importés ; dataset local prêt à être entraîné.`
    );
    setGlobalError(null);
  }, []);

  const handleClearDataset = useCallback(() => {
    setFeedbackRecords([]);
    saveFeedbackRecords([]);
  }, []);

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
              AutoMix Hors-Ligne · Cache {formatBytes(storageUsedBytes)}
            </p>
          </div>
        </div>

        <div className="topbar-actions">
          <span className={`status-pill ${isOnline ? 'online' : 'offline'}`}>
            {isOnline ? 'En ligne' : 'Hors-ligne prêt'}
          </span>
        </div>
      </header>

      {globalError && <div className="error-banner">{globalError}</div>}

      <main className="workspace-grid">
        <DeckPlayer
          engineState={engineState}
          autoMixEnabled={config.enabled}
          onToggleAutoMix={() =>
            handleConfigChange({ enabled: !config.enabled })
          }
          onTogglePlay={() => void engine.togglePlayPause()}
          onStop={() => engine.stop()}
          onPrev={() => void engine.skipPrevious()}
          onNext={() => void engine.skipNext()}
          onJumpToTransition={() => engine.jumpToPlannedTransition(5)}
          onGenerateAiPreview={() => void handleGenerateAiPreview()}
          aiPreview={aiPreview}
          aiPreviewContext={aiPreviewContext}
          isGeneratingAiPreview={isGeneratingAiPreview}
          onGenerateDuel={() => void handleGenerateDuel()}
          onVoteDuel={(winner) => void handleVoteDuel(winner)}
          activeDuel={activeDuel}
          duelStatus={duelStatus}
          isGeneratingDuel={isGeneratingDuel}
          isVotingDuel={isVotingDuel}
          onSeek={(t) => engine.seekActive(t)}
          onVolumeChange={handleVolumeChange}
          onToggleShuffle={handleToggleShuffle}
          onCycleRepeat={handleCycleRepeat}
          onFxChange={(patch) => engine.setUserFx(patch)}
          onResetFx={() => engine.resetUserFx()}
          onToggleForceSafe={(enabled) => engine.setNextForceSafe(enabled)}
          onLockNextStrategy={(strategy) => engine.setNextLockedStrategy(strategy)}
          feedbackRecords={feedbackRecords}
          onRateTransition={handleRateTransition}
          onExportDataset={handleExportDataset}
          onImportDataset={handleImportDataset}
          onClearDataset={handleClearDataset}
          onTrainBackend={() => void handleTrainBackend()}
          isTrainingBackend={isTrainingBackend}
          backendTrainingStatus={backendTrainingStatus}
          backendModelReady={backendModelReady}
          backendModelId={backendModelId}
          backendModelQuality={backendModelQuality}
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
          onCreatePlaylist={(name) => void handleCreatePlaylist(name)}
          onDeletePlaylist={(id) => void handleDeletePlaylist(id)}
          onAddTrackToPlaylist={(plId, assetId) =>
            void handleAddTrackToPlaylist(plId, assetId)
          }
          onRemoveTracksFromPlaylist={(plId, itemIds) =>
            void handleRemoveTracksFromPlaylist(plId, itemIds)
          }
          onDeleteAssets={(assetIds) => void handleDeleteAssets(assetIds)}
          onFilesSelected={(fileList) =>
            void ingestLocalFiles(Array.from(fileList))
          }
          onLoadDemoPack={() => void handleLoadDemoPack()}
          onSortHarmonic={(plId) => void handleSortHarmonic(plId)}
          onPlayItem={handlePlayItem}
          onMoveTrack={(plId, itemId, offset) =>
            void handleMoveTrack(plId, itemId, offset)
          }
          onExportPlaylist={handleExportPlaylist}
          onImportPlaylistFile={(file) => void handleImportPlaylistFile(file)}
        />
      </main>
    </div>
  );
}
