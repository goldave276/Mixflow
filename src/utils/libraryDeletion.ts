import type { LocalAudioAsset, MixPlaylist } from '../types/music';

export interface PruneAssetsResult {
  readonly remainingAssets: readonly LocalAudioAsset[];
  readonly playlistsToSave: readonly MixPlaylist[];
  readonly playlistIdsToDelete: readonly string[];
}

/**
 * Calcule l'état cohérent des assets et playlists après suppression d'un ou plusieurs sons.
 * - Retire les références aux assets supprimés dans toutes les playlists.
 * - Supprime les playlists `local_library` / `demo` devenues vides, mais conserve les playlists `custom`.
 */
export function pruneDeletedAssets(
  assets: readonly LocalAudioAsset[],
  playlists: readonly MixPlaylist[],
  assetIdsToDelete: readonly string[]
): PruneAssetsResult {
  const deletedSet = new Set(assetIdsToDelete);
  if (deletedSet.size === 0) {
    return {
      remainingAssets: assets,
      playlistsToSave: [],
      playlistIdsToDelete: [],
    };
  }

  const remainingAssets = assets.filter((a) => !deletedSet.has(a.assetId));
  const playlistsToSave: MixPlaylist[] = [];
  const playlistIdsToDelete: string[] = [];

  for (const pl of playlists) {
    const filteredTracks = pl.tracks.filter((t) => !deletedSet.has(t.assetId));
    if (filteredTracks.length === pl.tracks.length) continue;

    if (filteredTracks.length === 0 && pl.source !== 'custom') {
      playlistIdsToDelete.push(pl.id);
    } else {
      playlistsToSave.push({ ...pl, tracks: filteredTracks });
    }
  }

  return {
    remainingAssets,
    playlistsToSave,
    playlistIdsToDelete,
  };
}
