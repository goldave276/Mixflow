import { describe, expect, it } from 'vitest';
import type { LocalAudioAsset, MixPlaylist } from '../../types/music';
import {
  buildExportFilename,
  parseImportedPlaylist,
  resolveImportedTracks,
  serializePlaylistToJson,
} from '../playlistPortability';

const ASSETS: readonly LocalAudioAsset[] = [
  {
    assetId: 'asset_1',
    fileName: '01 - Midnight Pulse.mp3',
    mimeType: 'audio/mpeg',
    sizeBytes: 1024,
    durationSec: 180,
    opfsPath: 'opfs/1',
    title: 'Midnight Pulse',
    artist: 'MixFlow Studio',
  },
  {
    assetId: 'asset_2',
    fileName: 'Lome_Sunset.flac',
    mimeType: 'audio/flac',
    sizeBytes: 2048,
    durationSec: 210,
    opfsPath: 'opfs/2',
    title: 'Lomé Sunset Groove',
    artist: 'Kofi & Neon',
  },
];

describe('playlistPortability — export / import JSON & M3U', () => {
  it('sérialise puis réimporte une playlist MixFlow en conservant l’ordre', () => {
    const playlist: MixPlaylist = {
      id: 'pl_1',
      name: 'Soirée Afro / Club',
      source: 'custom',
      createdAt: 1000,
      tracks: [
        {
          itemId: 'i2',
          assetId: 'asset_2',
          meta: {
            id: 'asset_2',
            title: 'Lomé Sunset Groove',
            artists: ['Kofi & Neon'],
            album: 'Local',
            durationMs: 210000,
          },
        },
        {
          itemId: 'i1',
          assetId: 'asset_1',
          meta: {
            id: 'asset_1',
            title: 'Midnight Pulse',
            artists: ['MixFlow Studio'],
            album: 'Local',
            durationMs: 180000,
          },
        },
      ],
    };

    const json = serializePlaylistToJson(
      playlist,
      new Map(ASSETS.map((a) => [a.assetId, a]))
    );
    const parsed = parseImportedPlaylist(json, 'export.json');

    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(parsed.name).toBe('Soirée Afro / Club');
    expect(parsed.tracks.map((t) => t.title)).toEqual([
      'Lomé Sunset Groove',
      'Midnight Pulse',
    ]);

    const resolved = resolveImportedTracks(
      parsed.tracks,
      ASSETS,
      (asset, idx) => `imp_${idx}_${asset.assetId}`
    );
    expect(resolved.matchedCount).toBe(2);
    expect(resolved.missingLabels).toEqual([]);
    expect(resolved.tracks.map((t) => t.assetId)).toEqual(['asset_2', 'asset_1']);
  });

  it('résout par fileName ou titre+artiste quand assetId a changé et signale les pistes absentes', () => {
    const resolved = resolveImportedTracks(
      [
        { assetId: 'old_id_a', fileName: 'lome_sunset.flac', title: 'Autre', artist: '' },
        { assetId: 'old_id_b', title: 'Midnight Pulse', artist: 'MixFlow Studio' },
        { title: 'Inconnu', artist: 'Absent' },
      ],
      ASSETS,
      (asset, idx) => `imp_${idx}_${asset.assetId}`
    );

    expect(resolved.matchedCount).toBe(2);
    expect(resolved.tracks.map((t) => t.assetId)).toEqual(['asset_2', 'asset_1']);
    expect(resolved.missingLabels).toEqual(['Absent — Inconnu']);
  });

  it('importe une playlist M3U standard avec #EXTINF', () => {
    const m3u = [
      '#EXTM3U',
      '#EXTINF:180,MixFlow Studio - Midnight Pulse',
      'C:\\Music\\01 - Midnight Pulse.mp3',
      '#EXTINF:210,Kofi & Neon - Lomé Sunset Groove',
      'Lome_Sunset.flac',
    ].join('\n');

    const parsed = parseImportedPlaylist(m3u, 'ClubSet.m3u8');
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(parsed.name).toBe('ClubSet');
    expect(parsed.tracks).toHaveLength(2);
    expect(parsed.tracks[0]?.fileName).toBe('01 - Midnight Pulse.mp3');
  });

  it('rejette un JSON invalide, vide ou d’un autre format', () => {
    expect(parseImportedPlaylist('').ok).toBe(false);
    expect(parseImportedPlaylist('{bad').ok).toBe(false);
    expect(parseImportedPlaylist('{"format":"other","tracks":[]}').ok).toBe(false);
    expect(parseImportedPlaylist('{"format":"mixflow-playlist"}').ok).toBe(false);
  });

  it('sanitise le nom de fichier exporté pour Windows/macOS', () => {
    expect(buildExportFilename('Soirée: Afro/Club *2026*')).toBe(
      'Soirée-_Afro-Club_-2026-.mixflow.json'
    );
    expect(buildExportFilename('   ')).toBe('mixflow-playlist.mixflow.json');
  });
});
