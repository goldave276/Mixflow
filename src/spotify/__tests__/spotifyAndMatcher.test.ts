import { describe, expect, it } from 'vitest';
import { parseExportifyCsv, parseSpotifyJson } from '../playlistParsers';
import { isPlayableSpotifyTrackId } from '../spotifyAuth';
import {
  matchTrackToAssets,
  normalizeText,
  parseFileNameMetadata,
  rematchPlaylist,
} from '../trackMatcher';
import type { LocalAudioAsset, SpotifyTrackMeta } from '../../types/music';

describe('playlistParsers', () => {
  it('parse un CSV Exportify avec guillemets et artistes multiples', () => {
    const csv = `Track Name,Artist Name(s),Album Name,Duration (ms),Track URI
"Midnight Pulse (Club Mix)","MixFlow Studio, Neon",Club Sessions,215000,spotify:track:abc123
"Lomé Sunset",Kofi,Afro House,198000,spotify:track:def456`;

    const playlist = parseExportifyCsv(csv, 'Ma Soirée');
    expect(playlist.name).toBe('Ma Soirée');
    expect(playlist.source).toBe('csv');
    expect(playlist.tracks).toHaveLength(2);
    expect(playlist.tracks[0]?.meta.title).toBe('Midnight Pulse (Club Mix)');
    expect(playlist.tracks[0]?.meta.artists).toEqual(['MixFlow Studio', 'Neon']);
    expect(playlist.tracks[0]?.meta.spotifyId).toBe('abc123');
    expect(playlist.tracks[1]?.meta.durationMs).toBe(198000);
  });

  it('parse un JSON Spotify API imbriqué', () => {
    const json = JSON.stringify({
      name: 'Night Drive',
      items: [
        {
          track: {
            id: 'sp_1',
            name: 'Neon Drift',
            duration_ms: 180000,
            artists: [{ name: 'Pulse Collective' }],
            album: { name: 'Afterhours' },
          },
        },
      ],
    });

    const playlist = parseSpotifyJson(json);
    expect(playlist.name).toBe('Night Drive');
    expect(playlist.tracks).toHaveLength(1);
    expect(playlist.tracks[0]?.meta.title).toBe('Neon Drift');
    expect(playlist.tracks[0]?.meta.artists).toEqual(['Pulse Collective']);
  });

  it('parse le schéma Spotify 2026 imbriqué avec clé item', () => {
    const json = JSON.stringify({
      name: 'Afro rap franglais',
      items: [
        {
          item: {
            id: 'sp_2026',
            name: 'Lomé Sunset Groove',
            duration_ms: 195000,
            artists: [{ name: 'Kofi' }],
            album: { name: 'Studio 228' },
          },
        },
      ],
    });

    const playlist = parseSpotifyJson(json);
    expect(playlist.name).toBe('Afro rap franglais');
    expect(playlist.tracks).toHaveLength(1);
    expect(playlist.tracks[0]?.meta.title).toBe('Lomé Sunset Groove');
    expect(playlist.tracks[0]?.meta.artists).toEqual(['Kofi']);
  });

  it('rejette un CSV vide avec erreur explicite', () => {
    expect(() => parseExportifyCsv('   ')).toThrow(/vide/i);
  });

  it('valide les IDs Spotify 22 caractères jouables par le SDK', () => {
    expect(isPlayableSpotifyTrackId('4iV5W9uYEdYUVa79Axb7Rh')).toBe(true);
    expect(isPlayableSpotifyTrackId('demo_midnight_pulse')).toBe(false);
    expect(isPlayableSpotifyTrackId('csv_track_1')).toBe(false);
  });
});

describe('trackMatcher', () => {
  const assets: readonly LocalAudioAsset[] = [
    {
      assetId: 'a1',
      fileName: '01 - MixFlow Studio - Midnight Pulse.mp3',
      mimeType: 'audio/mpeg',
      sizeBytes: 3_000_000,
      durationSec: 215,
      opfsPath: 'opfs://a1',
      titleNormalized: 'midnight pulse',
      artistNormalized: 'mixflow studio',
    },
    {
      assetId: 'a2',
      fileName: 'Kofi - Lome Sunset Groove (Official Audio).mp3',
      mimeType: 'audio/mpeg',
      sizeBytes: 2_800_000,
      durationSec: 198,
      opfsPath: 'opfs://a2',
      titleNormalized: 'lome sunset groove',
      artistNormalized: 'kofi',
    },
  ];

  it('normalise les accents et suffixes bruités', () => {
    expect(normalizeText('Lomé Sunset (feat. Aya) [Remastered 2024].mp3')).toBe(
      'lome sunset'
    );
  });

  it('extrait artiste et titre depuis un nom de fichier numéroté', () => {
    const parsed = parseFileNameMetadata('02 - Daft Punk - Harder Better.flac');
    expect(parsed.artist).toBe('daft punk');
    expect(parsed.title).toBe('harder better');
  });

  it('associe exactement une piste Spotify correspondante', () => {
    const meta: SpotifyTrackMeta = {
      spotifyId: 'sp1',
      title: 'Midnight Pulse (Remastered)',
      artists: ['MixFlow Studio'],
      album: 'Club',
      durationMs: 215_000,
    };

    const match = matchTrackToAssets(meta, assets);
    expect(match.matchStatus).toBe('matched_exact');
    expect(match.localAssetId).toBe('a1');
    expect(match.matchScore).toBeGreaterThanOrEqual(0.82);
  });

  it('retourne unmatched si aucune piste locale ne correspond', () => {
    const meta: SpotifyTrackMeta = {
      spotifyId: 'sp_none',
      title: 'Symphonie No 9',
      artists: ['Beethoven'],
      album: 'Classique',
      durationMs: 600_000,
    };

    const match = matchTrackToAssets(meta, assets);
    expect(match.matchStatus).toBe('unmatched');
    expect(match.localAssetId).toBeUndefined();
  });

  it('rematche toute une playlist importée', () => {
    const csv = `Track Name,Artist Name(s),Duration (ms)
Midnight Pulse,MixFlow Studio,215000
Inconnu Total,Artiste X,150000`;
    const imported = parseExportifyCsv(csv, 'Test');
    const rematched = rematchPlaylist(imported, assets);

    expect(rematched.tracks[0]?.matchStatus).toBe('matched_exact');
    expect(rematched.tracks[1]?.matchStatus).toBe('unmatched');
  });
});
