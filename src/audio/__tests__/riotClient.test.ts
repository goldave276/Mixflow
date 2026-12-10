import { describe, expect, it, vi } from 'vitest';
import {
  RiotCopilotClient,
  normalizeRiotIntent,
  parseDjBridgeEvent,
  parseRiotCurateResponse,
} from '../ai/riotClient';

describe('riotClient', () => {
  it('parse et sécurise les itemId et stratégies retournés par RIOT', () => {
    const validIds = new Set(['a', 'b', 'c']);
    const parsed = parseRiotCurateResponse(
      {
        ok: true,
        orderedItemIds: ['c', 'hallucinated-id', 'a'],
        pairDirectives: [
          {
            fromItemId: 'c',
            toItemId: 'a',
            mood: 'club',
            forceSafe: false,
            lockedStrategy: 'eq_transition',
            note: 'montée progressive',
          },
          {
            fromItemId: 'a',
            toItemId: 'b',
            mood: 'safe',
            forceSafe: true,
            lockedStrategy: 'strategie_inventee',
            note: 'éviter clash',
          },
        ],
        rationale: 'Montée progressive sans collision.',
        model: 'Groq',
      },
      validIds
    );

    expect(parsed.orderedItemIds).toEqual(['c', 'a', 'b']);
    expect(parsed.pairDirectives).toHaveLength(2);
    expect(parsed.pairDirectives[0]?.lockedStrategy).toBe('eq_transition');
    expect(parsed.pairDirectives[1]?.lockedStrategy).toBeNull();
    expect(parsed.pairDirectives[1]?.forceSafe).toBe(true);
  });

  it('parse les événements WebSocket de geste et ducking TTS', () => {
    expect(parseDjBridgeEvent({ type: 'gesture', gesture: 'swipe_droite' })).toEqual({
      type: 'gesture',
      gesture: 'swipe_droite',
    });
    expect(parseDjBridgeEvent({ type: 'tts_duck', active: true })).toEqual({
      type: 'tts_duck',
      active: true,
    });
    expect(parseDjBridgeEvent({ type: 'unknown' })).toBeNull();
  });

  it('construit correctement l URL WebSocket et appelle /api/dj/curate', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        ok: true,
        orderedItemIds: ['t2', 't1'],
        pairDirectives: [],
        rationale: 'Ordre optimal',
      }),
    });
    const client = new RiotCopilotClient('http://127.0.0.1:8790/', fetchMock);
    expect(client.buildWebSocketUrl()).toBe('ws://127.0.0.1:8790/ws/dj');

    const res = await client.curateSetlist('Set chill', [
      { itemId: 't1', title: 'One', artist: 'A' },
      { itemId: 't2', title: 'Two', artist: 'B' },
    ]);
    expect(res.orderedItemIds).toEqual(['t2', 't1']);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await client.curateSetlist(
      'Transition paire',
      [
        { itemId: 't1', title: 'One', artist: 'A' },
        { itemId: 't2', title: 'Two', artist: 'B' },
      ],
      undefined,
      { keepOrder: true }
    );
    const secondCallInit = fetchMock.mock.calls[1]?.[1] as RequestInit | undefined;
    expect(JSON.parse(String(secondCallInit?.body))).toMatchObject({ keepOrder: true });
  });

  it('normalise les directives RIOT en intention artistique sans verrouiller la technique', () => {
    expect(normalizeRiotIntent(undefined)).toBe('auto');
    expect(normalizeRiotIntent({ mood: 'club', forceSafe: true })).toBe('breathe_contrast');
    expect(normalizeRiotIntent({ mood: 'club montée peak', forceSafe: false })).toBe('build_peak');
    expect(normalizeRiotIntent({ mood: 'rupture surprise', forceSafe: false })).toBe(
      'surprise_switch'
    );
    expect(normalizeRiotIntent({ mood: 'smooth flow', forceSafe: false })).toBe('keep_momentum');
  });
});
