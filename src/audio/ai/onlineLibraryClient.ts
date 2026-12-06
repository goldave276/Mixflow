export type OnlineProvider = 'audius' | 'jamendo' | 'freesound';
export type OnlineProviderFilter = 'all' | OnlineProvider;

export interface OnlineTrackResult {
  readonly provider: OnlineProvider;
  readonly trackId: string;
  readonly title: string;
  readonly artist: string;
  readonly durationSec: number;
  readonly genre: string | null;
  readonly bpm: number | null;
  readonly license: string;
  readonly streamUrl: string;
  readonly artworkUrl: string | null;
  readonly sourceUrl: string | null;
  readonly mimeType: string;
}

export interface OnlineLibrarySearchResult {
  readonly query: string;
  readonly providersEnabled: readonly OnlineProvider[];
  readonly items: readonly OnlineTrackResult[];
  readonly via: 'backend' | 'audius-direct';
}

type FetchFunction = typeof fetch;

const AUDIUS_FALLBACK_HOST = 'https://discoveryprovider.audius.co';

function defaultBackendUrl(): string {
  if (typeof window !== 'undefined') {
    const params = new URLSearchParams(window.location.search);
    if (params.get('engine') === 'local') {
      return 'http://127.0.0.1:18080';
    }
  }
  const configured = import.meta.env.VITE_AUDIO_AI_URL?.trim();
  return configured || 'http://127.0.0.1:18080';
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function sanitizeFileSegment(text: string): string {
  const cleaned = text.replace(/[\\/:*?"<>|]+/g, ' ').replace(/\s+/g, ' ').trim();
  return cleaned.slice(0, 60) || 'piste';
}

export function parseBackendSearchPayload(raw: unknown): OnlineLibrarySearchResult {
  if (!isRecord(raw) || !Array.isArray(raw.items)) {
    throw new Error('Réponse catalogue invalide');
  }
  const items: OnlineTrackResult[] = [];
  for (const row of raw.items) {
    if (!isRecord(row)) continue;
    const provider = row.provider;
    if (provider !== 'audius' && provider !== 'jamendo' && provider !== 'freesound') {
      continue;
    }
    const trackId = typeof row.track_id === 'string' ? row.track_id : '';
    const title = typeof row.title === 'string' ? row.title : '';
    const streamUrl = typeof row.stream_url === 'string' ? row.stream_url : '';
    const durationSec = typeof row.duration_sec === 'number' ? row.duration_sec : 0;
    if (!trackId || !title || !streamUrl || durationSec <= 0) continue;
    items.push({
      provider,
      trackId,
      title,
      artist: typeof row.artist === 'string' && row.artist ? row.artist : 'Artiste inconnu',
      durationSec,
      genre: typeof row.genre === 'string' && row.genre ? row.genre : null,
      bpm: typeof row.bpm === 'number' ? row.bpm : null,
      license: typeof row.license === 'string' ? row.license : 'Stream en ligne',
      streamUrl,
      artworkUrl: typeof row.artwork_url === 'string' ? row.artwork_url : null,
      sourceUrl: typeof row.source_url === 'string' ? row.source_url : null,
      mimeType: typeof row.mime_type === 'string' && row.mime_type ? row.mime_type : 'audio/mpeg',
    });
  }

  const providersEnabled: OnlineProvider[] = Array.isArray(raw.providers_enabled)
    ? raw.providers_enabled.filter(
        (p): p is OnlineProvider => p === 'audius' || p === 'jamendo' || p === 'freesound'
      )
    : ['audius'];

  return {
    query: typeof raw.query === 'string' ? raw.query : '',
    providersEnabled: providersEnabled.length > 0 ? providersEnabled : ['audius'],
    items,
    via: 'backend',
  };
}

export function parseAudiusDirectPayload(
  raw: unknown,
  query: string,
  host: string,
  limit: number
): OnlineLibrarySearchResult {
  if (!isRecord(raw) || !Array.isArray(raw.data)) {
    throw new Error('Réponse Audius invalide');
  }
  const cleanHost = host.replace(/\/+$/, '');
  const items: OnlineTrackResult[] = [];
  for (const row of raw.data) {
    if (!isRecord(row)) continue;
    const trackId = typeof row.id === 'string' ? row.id.trim() : '';
    const title = typeof row.title === 'string' ? row.title.trim() : '';
    const durationSec = typeof row.duration === 'number' ? row.duration : 0;
    if (!trackId || !title || durationSec <= 0) continue;
    const user = isRecord(row.user) ? row.user : {};
    const artist =
      (typeof user.name === 'string' && user.name.trim()) ||
      (typeof user.handle === 'string' && user.handle.trim()) ||
      'Artiste Audius';
    const artwork = isRecord(row.artwork) ? row.artwork : {};
    const artworkUrl =
      typeof artwork['480x480'] === 'string'
        ? artwork['480x480']
        : typeof artwork['150x150'] === 'string'
          ? artwork['150x150']
          : null;
    const permalink = typeof row.permalink === 'string' ? row.permalink : '';
    items.push({
      provider: 'audius',
      trackId,
      title,
      artist,
      durationSec,
      genre: typeof row.genre === 'string' && row.genre ? row.genre : null,
      bpm: null,
      license: 'Audius Stream (Artist Rights)',
      streamUrl: `${cleanHost}/v1/tracks/${encodeURIComponent(trackId)}/stream?app_name=MixFlow`,
      artworkUrl,
      sourceUrl: permalink.startsWith('/') ? `https://audius.co${permalink}` : null,
      mimeType: 'audio/mpeg',
    });
    if (items.length >= limit) break;
  }
  return {
    query,
    providersEnabled: ['audius'],
    items,
    via: 'audius-direct',
  };
}

export class OnlineLibraryClient {
  readonly backendBaseUrl: string;
  private readonly fetchImpl: FetchFunction;
  private cachedAudiusHost: string | null = null;

  constructor(
    backendBaseUrl = defaultBackendUrl(),
    fetchImpl: FetchFunction = (...args) => globalThis.fetch(...args)
  ) {
    this.backendBaseUrl = backendBaseUrl.replace(/\/+$/, '');
    this.fetchImpl = fetchImpl;
  }

  private async resolveAudiusHost(signal?: AbortSignal): Promise<string> {
    if (this.cachedAudiusHost) return this.cachedAudiusHost;
    try {
      const resp = await this.fetchImpl('https://api.audius.co', { signal });
      if (resp.ok) {
        const data = (await resp.json()) as unknown;
        if (isRecord(data) && Array.isArray(data.data)) {
          const valid = data.data.find(
            (h): h is string => typeof h === 'string' && h.startsWith('https://')
          );
          if (valid) {
            this.cachedAudiusHost = valid.replace(/\/+$/, '');
            return this.cachedAudiusHost;
          }
        }
      }
    } catch {
      // Fallback sur le nœud par défaut Audius.
    }
    return AUDIUS_FALLBACK_HOST;
  }

  async search(
    query: string,
    provider: OnlineProviderFilter = 'all',
    limit = 12,
    signal?: AbortSignal
  ): Promise<OnlineLibrarySearchResult> {
    const cleanQuery = query.trim();
    if (!cleanQuery) {
      throw new Error('Entre un titre, un artiste ou un genre à rechercher.');
    }

    const backendAbort = new AbortController();
    const backendTimer = globalThis.setTimeout(() => backendAbort.abort(), 3500);
    const onExternalAbort = () => backendAbort.abort();
    signal?.addEventListener('abort', onExternalAbort, { once: true });

    try {
      const qs = new URLSearchParams({
        q: cleanQuery,
        provider,
        limit: String(limit),
      });
      const resp = await this.fetchImpl(
        `${this.backendBaseUrl}/v1/library/search?${qs.toString()}`,
        { signal: backendAbort.signal }
      );
      if (resp.ok) {
        const payload = (await resp.json()) as unknown;
        return parseBackendSearchPayload(payload);
      }
    } catch {
      // Si le backend :18080 est éteint, bascule directe sur Audius CORS en PWA.
    } finally {
      globalThis.clearTimeout(backendTimer);
      signal?.removeEventListener('abort', onExternalAbort);
    }

    if (signal?.aborted) {
      throw new Error('Recherche annulée.');
    }
    if (provider === 'jamendo' || provider === 'freesound') {
      throw new Error(
        `La source ${provider} nécessite le moteur local MixFlow (:18080) avec sa clé API configurée.`
      );
    }

    const host = await this.resolveAudiusHost(signal);
    const audiusQs = new URLSearchParams({
      query: cleanQuery,
      limit: String(limit),
      app_name: 'MixFlow',
    });
    let directResp: Response;
    try {
      directResp = await this.fetchImpl(
        `${host}/v1/tracks/search?${audiusQs.toString()}`,
        { signal }
      );
    } catch (err) {
      this.cachedAudiusHost = null;
      throw err;
    }
    if (!directResp.ok) {
      this.cachedAudiusHost = null;
      throw new Error(`Catalogue Audius indisponible (HTTP ${directResp.status})`);
    }
    const audiusRaw = (await directResp.json()) as unknown;
    return parseAudiusDirectPayload(audiusRaw, cleanQuery, host, limit);
  }

  async downloadTrackBlob(
    track: OnlineTrackResult,
    via: 'backend' | 'audius-direct',
    signal?: AbortSignal
  ): Promise<{ readonly blob: Blob; readonly mimeType: string; readonly fileName: string }> {
    const url =
      via === 'backend'
        ? `${this.backendBaseUrl}/v1/library/stream/${encodeURIComponent(track.provider)}/${encodeURIComponent(track.trackId)}`
        : track.streamUrl;

    const resp = await this.fetchImpl(url, { signal });
    if (!resp.ok) {
      throw new Error(`Téléchargement audio refusé (HTTP ${resp.status})`);
    }
    const rawBlob = await resp.blob();
    if (rawBlob.size === 0) {
      throw new Error('Flux audio téléchargé vide.');
    }
    const mimeType =
      rawBlob.type && rawBlob.type.startsWith('audio/')
        ? rawBlob.type
        : track.mimeType || 'audio/mpeg';
    const blob =
      rawBlob.type === mimeType ? rawBlob : new Blob([rawBlob], { type: mimeType });
    const ext = mimeType.includes('wav')
      ? 'wav'
      : mimeType.includes('ogg')
        ? 'ogg'
        : mimeType.includes('flac')
          ? 'flac'
          : 'mp3';
    const fileName = `${sanitizeFileSegment(track.artist)} - ${sanitizeFileSegment(track.title)}.${ext}`;
    return { blob, mimeType, fileName };
  }
}
