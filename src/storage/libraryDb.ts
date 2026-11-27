import type {
  AutoMixConfig,
  LocalAudioAsset,
  MixPlaylist,
  PlaylistTrackItem,
  TrackAnalysis,
  TrackMeta,
  TransitionBars,
  TransitionStyle,
} from '../types/music';
import { parseFileDisplayMeta } from '../utils/fileMeta';

const DB_NAME = 'mixflow-db';
const DB_VERSION = 1;

const STORE_PLAYLISTS = 'playlists';
const STORE_ASSETS = 'assets';
const STORE_AUDIO_BLOBS = 'audioBlobs';
const STORE_SETTINGS = 'settings';
const AUTOMIX_SETTINGS_KEY = 'automix-config';

const VALID_STYLES: readonly TransitionStyle[] = [
  'phrase_16',
  'bass_swap',
  'echo_drop',
  'smooth_fade',
];

const VALID_BARS: readonly TransitionBars[] = [4, 8, 16];

export const DEFAULT_AUTOMIX_CONFIG: AutoMixConfig = {
  enabled: true,
  style: 'phrase_16',
  transitionBars: 16,
  transitionDurationSec: 32,
  beatmatchEnabled: true,
  beatPhaseSync: true,
  harmonicTempoRamp: true,
  maxTempoShiftRatio: 0.08,
  skipDeadIntro: true,
  cutBeforeOutro: true,
};

interface FallbackBlobRecord {
  readonly assetId: string;
  readonly blob: Blob;
}

interface SettingRecord<T> {
  readonly key: string;
  readonly value: T;
}

let dbPromise: Promise<IDBDatabase> | null = null;

function openDb(): Promise<IDBDatabase> {
  if (dbPromise !== null) {
    return dbPromise;
  }

  dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_PLAYLISTS)) {
        db.createObjectStore(STORE_PLAYLISTS, { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains(STORE_ASSETS)) {
        db.createObjectStore(STORE_ASSETS, { keyPath: 'assetId' });
      }
      if (!db.objectStoreNames.contains(STORE_AUDIO_BLOBS)) {
        db.createObjectStore(STORE_AUDIO_BLOBS, { keyPath: 'assetId' });
      }
      if (!db.objectStoreNames.contains(STORE_SETTINGS)) {
        db.createObjectStore(STORE_SETTINGS, { keyPath: 'key' });
      }
    };

    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => {
        db.close();
        dbPromise = null;
      };
      resolve(db);
    };

    request.onerror = () => {
      dbPromise = null;
      reject(request.error ?? new Error('Impossible d’ouvrir IndexedDB mixflow-db'));
    };
  });

  return dbPromise;
}

function wrapRequest<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('Erreur requête IndexedDB'));
  });
}

function runTx<T>(
  storeName: string,
  mode: IDBTransactionMode,
  executor: (store: IDBObjectStore) => IDBRequest<T>
): Promise<T> {
  return openDb().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const tx = db.transaction(storeName, mode);
        const store = tx.objectStore(storeName);
        const req = executor(store);
        let resultValue: T;

        req.onsuccess = () => {
          resultValue = req.result;
        };
        req.onerror = () => {
          reject(req.error ?? new Error(`Échec opération IndexedDB sur ${storeName}`));
        };
        tx.oncomplete = () => {
          resolve(resultValue);
        };
        tx.onerror = () => {
          reject(tx.error ?? new Error(`Échec transaction IndexedDB sur ${storeName}`));
        };
      })
  );
}

interface LegacyTrackItemLike {
  readonly itemId?: string;
  readonly assetId?: string;
  readonly localAssetId?: string;
  readonly meta?: {
    readonly id?: string;
    readonly title?: string;
    readonly artists?: readonly string[];
    readonly album?: string;
    readonly durationMs?: number;
  };
}

interface LegacyPlaylistLike {
  readonly id?: string;
  readonly name?: string;
  readonly source?: string;
  readonly createdAt?: number;
  readonly importedAt?: number;
  readonly tracks?: readonly LegacyTrackItemLike[];
}

interface LegacyAssetLike extends Omit<LocalAudioAsset, 'title' | 'artist'> {
  readonly title?: string;
  readonly artist?: string;
}

function migrateLegacyPlaylist(raw: LegacyPlaylistLike): MixPlaylist | null {
  if (!raw.id || !raw.name || !Array.isArray(raw.tracks)) return null;

  const tracks: PlaylistTrackItem[] = [];
  for (const item of raw.tracks) {
    const assetId = item.assetId ?? item.localAssetId;
    if (!assetId || !item.itemId || !item.meta?.title) continue;

    const meta: TrackMeta = {
      id: item.meta.id ?? assetId,
      title: item.meta.title,
      artists:
        Array.isArray(item.meta.artists) && item.meta.artists.length > 0
          ? item.meta.artists
          : ['Fichier local'],
      album: item.meta.album ?? 'Bibliothèque locale',
      durationMs: item.meta.durationMs ?? 0,
    };
    tracks.push({ itemId: item.itemId, meta, assetId });
  }

  if (tracks.length === 0 && raw.source !== 'custom') {
    return null;
  }

  const source: MixPlaylist['source'] =
    raw.source === 'demo'
      ? 'demo'
      : raw.source === 'custom'
        ? 'custom'
        : 'local_library';

  return {
    id: raw.id,
    name: raw.name,
    source,
    createdAt: raw.createdAt ?? raw.importedAt ?? Date.now(),
    tracks,
  };
}

export async function getAllPlaylists(): Promise<readonly MixPlaylist[]> {
  const list = (await runTx(STORE_PLAYLISTS, 'readonly', (store) =>
    store.getAll()
  )) as LegacyPlaylistLike[];

  const migrated: MixPlaylist[] = [];
  for (const raw of list) {
    const clean = migrateLegacyPlaylist(raw);
    if (clean) migrated.push(clean);
  }
  return migrated.sort((a, b) => b.createdAt - a.createdAt);
}

export async function savePlaylist(playlist: MixPlaylist): Promise<void> {
  await runTx(STORE_PLAYLISTS, 'readwrite', (store) => store.put(playlist));
}

export async function deletePlaylist(id: string): Promise<void> {
  await runTx(STORE_PLAYLISTS, 'readwrite', (store) => store.delete(id));
}

export async function getAllAssets(): Promise<readonly LocalAudioAsset[]> {
  const rawList = (await runTx(STORE_ASSETS, 'readonly', (store) =>
    store.getAll()
  )) as LegacyAssetLike[];

  return rawList.map((raw) => {
    if (typeof raw.title === 'string' && typeof raw.artist === 'string') {
      return raw as LocalAudioAsset;
    }
    const parsed = parseFileDisplayMeta(raw.fileName);
    return {
      ...raw,
      title: raw.title ?? parsed.title,
      artist: raw.artist ?? parsed.artist,
    };
  });
}

export async function getAssetById(assetId: string): Promise<LocalAudioAsset | undefined> {
  return (await runTx(STORE_ASSETS, 'readonly', (store) =>
    store.get(assetId)
  )) as LocalAudioAsset | undefined;
}

export async function saveAsset(asset: LocalAudioAsset): Promise<void> {
  await runTx(STORE_ASSETS, 'readwrite', (store) => store.put(asset));
}

export async function updateAssetAnalysis(
  assetId: string,
  analysis: TrackAnalysis,
  durationSec?: number
): Promise<LocalAudioAsset | null> {
  const db = await openDb();
  return new Promise<LocalAudioAsset | null>((resolve, reject) => {
    const tx = db.transaction(STORE_ASSETS, 'readwrite');
    const store = tx.objectStore(STORE_ASSETS);
    const getReq = store.get(assetId);
    let updated: LocalAudioAsset | null = null;

    getReq.onsuccess = () => {
      const existing = getReq.result as LocalAudioAsset | undefined;
      if (!existing) {
        return;
      }
      updated = {
        ...existing,
        durationSec: durationSec ?? existing.durationSec,
        analysis,
      };
      void wrapRequest(store.put(updated));
    };

    getReq.onerror = () => {
      reject(getReq.error ?? new Error('Lecture asset impossible'));
    };
    tx.oncomplete = () => resolve(updated);
    tx.onerror = () => reject(tx.error ?? new Error('Mise à jour analyse impossible'));
  });
}

export async function deleteAsset(assetId: string): Promise<void> {
  await runTx(STORE_ASSETS, 'readwrite', (store) => store.delete(assetId));
}

export async function saveFallbackBlob(assetId: string, blob: Blob): Promise<void> {
  const record: FallbackBlobRecord = { assetId, blob };
  await runTx(STORE_AUDIO_BLOBS, 'readwrite', (store) => store.put(record));
}

export async function getFallbackBlob(assetId: string): Promise<Blob | null> {
  const record = (await runTx(STORE_AUDIO_BLOBS, 'readonly', (store) =>
    store.get(assetId)
  )) as FallbackBlobRecord | undefined;
  return record ? record.blob : null;
}

export async function deleteFallbackBlob(assetId: string): Promise<void> {
  await runTx(STORE_AUDIO_BLOBS, 'readwrite', (store) => store.delete(assetId));
}

export async function getAutoMixConfig(): Promise<AutoMixConfig> {
  const record = (await runTx(STORE_SETTINGS, 'readonly', (store) =>
    store.get(AUTOMIX_SETTINGS_KEY)
  )) as SettingRecord<Partial<AutoMixConfig>> | undefined;

  if (!record) {
    return DEFAULT_AUTOMIX_CONFIG;
  }

  const candidateStyle = record.value.style;
  const safeStyle: TransitionStyle =
    candidateStyle && VALID_STYLES.includes(candidateStyle)
      ? candidateStyle
      : DEFAULT_AUTOMIX_CONFIG.style;

  const candidateBars = record.value.transitionBars;
  const safeBars: TransitionBars =
    candidateBars && VALID_BARS.includes(candidateBars)
      ? candidateBars
      : DEFAULT_AUTOMIX_CONFIG.transitionBars;

  return {
    ...DEFAULT_AUTOMIX_CONFIG,
    ...record.value,
    style: safeStyle,
    transitionBars: safeBars,
  };
}

export async function saveAutoMixConfig(config: AutoMixConfig): Promise<void> {
  const record: SettingRecord<AutoMixConfig> = {
    key: AUTOMIX_SETTINGS_KEY,
    value: config,
  };
  await runTx(STORE_SETTINGS, 'readwrite', (store) => store.put(record));
}
