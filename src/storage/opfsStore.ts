import {
  deleteFallbackBlob,
  getFallbackBlob,
  saveFallbackBlob,
} from './libraryDb';

const OPFS_PREFIX = 'opfs://';
const IDB_PREFIX = 'idb://';
const OPFS_AUDIO_DIR = 'mixflow-audio';

async function getOpfsAudioDir(): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(OPFS_AUDIO_DIR, { create: true });
  } catch {
    return null;
  }
}

export async function saveAudioBlob(assetId: string, file: Blob): Promise<string> {
  const dir = await getOpfsAudioDir();
  if (dir) {
    try {
      const handle = await dir.getFileHandle(assetId, { create: true });
      const writable = await handle.createWritable();
      await writable.write(file);
      await writable.close();
      return `${OPFS_PREFIX}${assetId}`;
    } catch {
      // Fallback transparent vers IndexedDB si OPFS échoue (navigation privée, quota, etc.)
    }
  }

  await saveFallbackBlob(assetId, file);
  return `${IDB_PREFIX}${assetId}`;
}

export async function readAudioBlob(storagePath: string): Promise<Blob | null> {
  if (storagePath.startsWith(OPFS_PREFIX)) {
    const assetId = storagePath.slice(OPFS_PREFIX.length);
    const dir = await getOpfsAudioDir();
    if (dir) {
      try {
        const handle = await dir.getFileHandle(assetId, { create: false });
        return await handle.getFile();
      } catch {
        // Essaie fallback IDB au cas où
      }
    }
    return await getFallbackBlob(assetId);
  }

  if (storagePath.startsWith(IDB_PREFIX)) {
    const assetId = storagePath.slice(IDB_PREFIX.length);
    return await getFallbackBlob(assetId);
  }

  return null;
}

export async function deleteAudioBlob(storagePath: string): Promise<void> {
  if (storagePath.startsWith(OPFS_PREFIX)) {
    const assetId = storagePath.slice(OPFS_PREFIX.length);
    const dir = await getOpfsAudioDir();
    if (dir) {
      try {
        await dir.removeEntry(assetId);
      } catch {
        // Ignorer si déjà absent
      }
    }
    await deleteFallbackBlob(assetId);
    return;
  }

  if (storagePath.startsWith(IDB_PREFIX)) {
    const assetId = storagePath.slice(IDB_PREFIX.length);
    await deleteFallbackBlob(assetId);
  }
}

export async function getStorageQuota(): Promise<{
  usageBytes: number;
  quotaBytes: number;
}> {
  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) {
    return { usageBytes: 0, quotaBytes: 0 };
  }
  try {
    const estimate = await navigator.storage.estimate();
    return {
      usageBytes: estimate.usage ?? 0,
      quotaBytes: estimate.quota ?? 0,
    };
  } catch {
    return { usageBytes: 0, quotaBytes: 0 };
  }
}
