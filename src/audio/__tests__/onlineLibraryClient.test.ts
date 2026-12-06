import { describe, expect, it, vi } from 'vitest';
import {
  OnlineLibraryClient,
  parseAudiusDirectPayload,
  parseBackendSearchPayload,
} from '../ai/onlineLibraryClient';

describe('onlineLibraryClient', () => {
  it('parse correctement la réponse du backend MixFlow', () => {
    const parsed = parseBackendSearchPayload({
      query: 'afrobeats',
      providers_enabled: ['audius', 'jamendo'],
      items: [
        {
          provider: 'audius',
          track_id: 'track-1',
          title: 'Lagos Night',
          artist: 'DJ Demo',
          duration_sec: 195,
          genre: 'Afrobeats',
          bpm: 112,
          license: 'Audius Stream',
          stream_url: 'https://node.audius.co/v1/tracks/track-1/stream',
        },
      ],
    });
    expect(parsed.via).toBe('backend');
    expect(parsed.providersEnabled).toEqual(['audius', 'jamendo']);
    expect(parsed.items[0]?.title).toBe('Lagos Night');
  });

  it('bascule en repli direct Audius quand le backend :18080 est hors ligne', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/v1/library/search')) {
        throw new Error('Connection refused');
      }
      if (url === 'https://api.audius.co') {
        return {
          ok: true,
          json: async () => ({ data: ['https://dn1.audius.co'] }),
        } as Response;
      }
      if (url.startsWith('https://dn1.audius.co/v1/tracks/search')) {
        return {
          ok: true,
          json: async () => ({
            data: [
              {
                id: 'aud99',
                title: 'Amapiano Sunset',
                duration: 210,
                genre: 'Electronic',
                permalink: '/artist/amapiano-sunset',
                user: { name: 'Kofi Beats' },
              },
            ],
          }),
        } as Response;
      }
      throw new Error(`Unexpected URL: ${url}`);
    });

    const client = new OnlineLibraryClient('http://127.0.0.1:18080', fetchMock);
    const res = await client.search('amapiano', 'all', 8);

    expect(res.via).toBe('audius-direct');
    expect(res.items).toHaveLength(1);
    expect(res.items[0]?.artist).toBe('Kofi Beats');
    expect(res.items[0]?.streamUrl).toBe(
      'https://dn1.audius.co/v1/tracks/aud99/stream?app_name=MixFlow'
    );
  });

  it('parseAudiusDirectPayload ignore les pistes sans durée valide', () => {
    const res = parseAudiusDirectPayload(
      {
        data: [
          { id: '1', title: 'Bad', duration: 0, user: { name: 'X' } },
          { id: '2', title: 'Good', duration: 180, user: { name: 'Y' } },
        ],
      },
      'house',
      'https://dn1.audius.co',
      10
    );
    expect(res.items).toHaveLength(1);
    expect(res.items[0]?.trackId).toBe('2');
  });
});
