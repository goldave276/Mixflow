import type { AutoStrategy } from '../../types/music';

export interface RiotDjStatus {
  readonly ok: boolean;
  readonly llmReady: boolean;
  readonly gesturesActive: boolean;
  readonly connectedClients: number;
}

export interface RiotCurateTrackInput {
  readonly itemId: string;
  readonly title: string;
  readonly artist: string;
  readonly bpm?: number;
  readonly camelotKey?: string;
  readonly energy?: number;
  readonly vocalRatio?: number;
  readonly durationSec?: number;
}

export interface RiotPairDirective {
  readonly fromItemId: string;
  readonly toItemId: string;
  readonly mood: string;
  readonly forceSafe: boolean;
  readonly lockedStrategy: AutoStrategy | null;
  readonly note: string;
}

export interface RiotCurateResult {
  readonly orderedItemIds: readonly string[];
  readonly pairDirectives: readonly RiotPairDirective[];
  readonly rationale: string;
  readonly model: string;
}

export type DjBridgeEvent =
  | { readonly type: 'dj_ready'; readonly connectedClients: number }
  | { readonly type: 'pong' }
  | { readonly type: 'gesture'; readonly gesture: string }
  | { readonly type: 'tts_duck'; readonly active: boolean };

const ALLOWED_STRATEGIES = new Set<string>([
  'beatmatch_blend',
  'eq_transition',
  'filter_sweep',
  'echo_out',
  'reverb_tail',
  'loop_transition',
  'wash_out',
  'vinyl_brake',
  'stutter_drop',
  'tempo_bridge',
  'riser_drop',
  'rhythmic_gate',
  'half_time_drop',
  'backspin_cut',
  'sub_swap_sculpt',
  'echo_freeze_throw',
  'crossfade',
  'energy_lift',
  'energy_drop',
  'instant_cut',
  'intro_skip',
  'outro_shorten',
  'silence_removal',
  'no_transition',
]);

function defaultRiotBaseUrl(): string {
  const configured = import.meta.env.VITE_RIOT_URL?.trim();
  if (configured) return configured;
  return 'http://127.0.0.1:8790';
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

export function parseDjBridgeEvent(raw: unknown): DjBridgeEvent | null {
  if (!isRecord(raw) || typeof raw.type !== 'string') return null;
  switch (raw.type) {
    case 'dj_ready':
      return {
        type: 'dj_ready',
        connectedClients:
          typeof raw.connected_clients === 'number' ? raw.connected_clients : 0,
      };
    case 'pong':
      return { type: 'pong' };
    case 'gesture':
      if (typeof raw.gesture !== 'string' || raw.gesture.length === 0) return null;
      return { type: 'gesture', gesture: raw.gesture };
    case 'tts_duck':
      return { type: 'tts_duck', active: raw.active === true };
    default:
      return null;
  }
}

export function parseRiotCurateResponse(
  raw: unknown,
  validItemIds: ReadonlySet<string>
): RiotCurateResult {
  if (!isRecord(raw) || raw.ok !== true) {
    const errMsg =
      isRecord(raw) && typeof raw.erreur === 'string'
        ? raw.erreur
        : 'Réponse RIOT invalide';
    throw new Error(errMsg);
  }

  const ordered: string[] = [];
  const seen = new Set<string>();
  if (Array.isArray(raw.orderedItemIds)) {
    for (const id of raw.orderedItemIds) {
      if (typeof id === 'string' && validItemIds.has(id) && !seen.has(id)) {
        ordered.push(id);
        seen.add(id);
      }
    }
  }
  for (const id of validItemIds) {
    if (!seen.has(id)) {
      ordered.push(id);
      seen.add(id);
    }
  }

  const directives: RiotPairDirective[] = [];
  if (Array.isArray(raw.pairDirectives)) {
    for (const entry of raw.pairDirectives) {
      if (!isRecord(entry)) continue;
      const fromItemId = typeof entry.fromItemId === 'string' ? entry.fromItemId : '';
      const toItemId = typeof entry.toItemId === 'string' ? entry.toItemId : '';
      if (!validItemIds.has(fromItemId) || !validItemIds.has(toItemId) || fromItemId === toItemId) {
        continue;
      }
      const rawStrategy = entry.lockedStrategy;
      const lockedStrategy =
        typeof rawStrategy === 'string' && ALLOWED_STRATEGIES.has(rawStrategy)
          ? (rawStrategy as AutoStrategy)
          : null;
      directives.push({
        fromItemId,
        toItemId,
        mood: typeof entry.mood === 'string' ? entry.mood : 'auto',
        forceSafe: entry.forceSafe === true,
        lockedStrategy,
        note: typeof entry.note === 'string' ? entry.note : '',
      });
    }
  }

  return {
    orderedItemIds: ordered,
    pairDirectives: directives,
    rationale:
      typeof raw.rationale === 'string' && raw.rationale.trim().length > 0
        ? raw.rationale
        : 'Setlist organisée par RIOT.',
    model: typeof raw.model === 'string' ? raw.model : 'RIOT',
  };
}

type FetchFunction = typeof fetch;

export type RiotTransitionIntent =
  | 'auto'
  | 'keep_momentum'
  | 'build_peak'
  | 'breathe_contrast'
  | 'surprise_switch';

/** Traduit une directive RIOT en intention artistique sans brider l'exécution PyTorch. */
export function normalizeRiotIntent(
  directive: Pick<RiotPairDirective, 'mood' | 'forceSafe'> | undefined
): RiotTransitionIntent {
  if (!directive) return 'auto';
  if (directive.forceSafe) return 'breathe_contrast';
  const mood = directive.mood.trim().toLowerCase();
  if (/peak|lift|club|hype|energy|drop|mont/.test(mood)) return 'build_peak';
  if (/chill|breath|safe|soft|calme|respir|down/.test(mood)) return 'breathe_contrast';
  if (/surprise|switch|break|rupture|bold|innov/.test(mood)) return 'surprise_switch';
  if (/flow|momentum|blend|smooth|continu/.test(mood)) return 'keep_momentum';
  return 'auto';
}

export const AUTONOMOUS_DJ_PROMPT =
  'Organise ce set en vagues d’énergie comme un directeur artistique : continuité BPM, compatibilité Camelot, contraste entre moments forts et respirations, et indique une intention (mood) par paire sans imposer de technique rigide.';

export interface RiotCurateOptions {
  readonly keepOrder?: boolean;
}

export class RiotCopilotClient {
  readonly baseUrl: string;
  private readonly fetchImpl: FetchFunction;

  constructor(
    baseUrl = defaultRiotBaseUrl(),
    fetchImpl: FetchFunction = (...args) => globalThis.fetch(...args)
  ) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.fetchImpl = fetchImpl;
  }

  buildWebSocketUrl(): string {
    if (this.baseUrl.startsWith('https://')) {
      return `wss://${this.baseUrl.slice('https://'.length)}/ws/dj`;
    }
    if (this.baseUrl.startsWith('http://')) {
      return `ws://${this.baseUrl.slice('http://'.length)}/ws/dj`;
    }
    return `ws://${this.baseUrl}/ws/dj`;
  }

  async getStatus(signal?: AbortSignal): Promise<RiotDjStatus> {
    const response = await this.fetchImpl(`${this.baseUrl}/api/dj/status`, {
      method: 'GET',
      signal,
    });
    if (!response.ok) {
      throw new Error(`RIOT HTTP ${response.status}`);
    }
    const payload = (await response.json()) as Record<string, unknown>;
    return {
      ok: payload.ok === true,
      llmReady: payload.llm_ready === true,
      gesturesActive: payload.gestures_active === true,
      connectedClients:
        typeof payload.connected_clients === 'number' ? payload.connected_clients : 0,
    };
  }

  async curateSetlist(
    prompt: string,
    tracks: readonly RiotCurateTrackInput[],
    signal?: AbortSignal,
    options?: RiotCurateOptions
  ): Promise<RiotCurateResult> {
    const response = await this.fetchImpl(`${this.baseUrl}/api/dj/curate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        tracks,
        ...(options?.keepOrder ? { keepOrder: true } : {}),
      }),
      signal,
    });
    const payload = (await response.json().catch(() => null)) as unknown;
    if (!response.ok) {
      const detail =
        isRecord(payload) && typeof payload.erreur === 'string'
          ? payload.erreur
          : `RIOT HTTP ${response.status}`;
      throw new Error(detail);
    }
    const validIds = new Set(tracks.map((t) => t.itemId));
    return parseRiotCurateResponse(payload, validIds);
  }
}
