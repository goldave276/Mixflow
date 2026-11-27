import { describe, expect, it } from 'vitest';
import type { LocalAudioAsset, MixPlaylist } from '../../types/music';
import { pruneDeletedAssets } from '../libraryDeletion';

function mkAsset(id: string): LocalAudioAsset {
  return {
    assetId: id,
    fileName: `${id}.mp3`,
    mimeType: 'audio/mpeg',
    sizeBytes: 1000,
    durationSec: 180,
    opfsPath: `opfs://${id}`,
    title: id,
    artist: 'Artist',
  };
}

function mkTrack(itemId: string, assetId: string) {
  return {
    itemId,
    assetId,
    meta: {
      id: assetId,
      title: assetId,
      artists: ['Artist'],
      album: 'Local',
      durationMs: 180000,
    },
  };
}

describe('libraryDeletion — pruneDeletedAssets', () => {
  it('supprime un son unique et nettoie toutes les playlists qui le référencent', () => {
    const assets = [mkAsset('a1'), mkAsset('a2')];
    const playlists: MixPlaylist[] = [
      {
        id: 'pl_local_library',
        name: 'Locaux',
        source: 'local_library',
        createdAt: 1,
        tracks: [mkTrack('i1', 'a1'), mkTrack('i2', 'a2')],
      },
      {
        id: 'pl_custom_1',
        name: 'Soirée',
        source: 'custom',
        createdAt: 2,
        tracks: [mkTrack('c1', 'a1')],
      },
    ];

    const res = pruneDeletedAssets(assets, playlists, ['a1']);
    expect(res.remainingAssets.map((a) => a.assetId)).toEqual(['a2']);
    expect(res.playlistIdsToDelete).toEqual([]);
    expect(res.playlistsToSave).toHaveLength(2);
    expect(res.playlistsToSave[0]?.tracks.map((t) => t.assetId)).toEqual(['a2']);
    // Une playlist custom vide est conservée
    expect(res.playlistsToSave[1]?.tracks).toEqual([]);
  });

  it('supprime plusieurs sons et retire les playlists local_library/demo devenues vides', () => {
    const assets = [mkAsset('a1'), mkAsset('a2')];
    const playlists: MixPlaylist[] = [
      {
        id: 'pl_local_library',
        name: 'Locaux',
        source: 'local_library',
        createdAt: 1,
        tracks: [mkTrack('i1', 'a1'), mkTrack('i2', 'a2')],
      },
      {
        id: 'pl_demo_1',
        name: 'Démo',
        source: 'demo',
        createdAt: 2,
        tracks: [mkTrack('d1', 'a1'), mkTrack('d2', 'a2')],
      },
    ];

    const res = pruneDeletedAssets(assets, playlists, ['a1', 'a2']);
    expect(res.remainingAssets).toEqual([]);
    expect(res.playlistsToSave).toEqual([]);
    expect(res.playlistIdsToDelete).toEqual(['pl_local_library', 'pl_demo_1']);
  });
});
