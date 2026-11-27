import type { SpotifyTrackMeta } from '../types/music';

const STORAGE_CLIENT_ID = 'mixflow_spotify_client_id';
const STORAGE_CODE_VERIFIER = 'mixflow_spotify_pkce_verifier';
const STORAGE_SESSION = 'mixflow_spotify_session';

const SPOTIFY_AUTH_URL = 'https://accounts.spotify.com/authorize';
const SPOTIFY_TOKEN_URL = 'https://accounts.spotify.com/api/token';
const SPOTIFY_API_BASE = 'https://api.spotify.com/v1';

export interface SpotifySession {
  readonly accessToken: string;
  readonly expiresAt: number;
  readonly hasPlaybackScopes: boolean;
}

export interface SpotifyPlaylistSummary {
  readonly id: string;
  readonly name: string;
  readonly trackCount: number;
  readonly ownerName: string;
  readonly imageUrl?: string;
}

interface SpotifyTokenResponse {
  readonly access_token?: string;
  readonly expires_in?: number;
  readonly error?: string;
  readonly error_description?: string;
}

interface SpotifyPlaylistsApiResponse {
  readonly items?: readonly {
    readonly id?: string;
    readonly name?: string;
    readonly items?: { readonly total?: number };
    readonly tracks?: { readonly total?: number };
    readonly owner?: { readonly display_name?: string };
    readonly images?: readonly { readonly url?: string }[];
  }[];
  readonly next?: string | null;
}

interface SpotifyApiTrackObject {
  readonly id?: string | null;
  readonly name?: string;
  readonly duration_ms?: number;
  readonly artists?: readonly { readonly name?: string }[];
  readonly album?: {
    readonly name?: string;
    readonly images?: readonly { readonly url?: string }[];
  };
  readonly external_ids?: { readonly isrc?: string };
}

interface SpotifyTrackApiResponse {
  readonly items?: readonly {
    readonly item?: SpotifyApiTrackObject | null;
    readonly track?: SpotifyApiTrackObject | null;
  }[];
  readonly next?: string | null;
}

export function getRedirectUri(): string {
  return `${window.location.origin}/`;
}

export function isLocalhostOrigin(): boolean {
  return window.location.hostname === 'localhost';
}

export function getLoopbackUrl(): string {
  const url = new URL(window.location.href);
  if (url.hostname === 'localhost') {
    url.hostname = '127.0.0.1';
  }
  return url.toString();
}

export function getStoredSpotifyClientId(): string {
  return localStorage.getItem(STORAGE_CLIENT_ID) ?? '';
}

export function saveSpotifyClientId(clientId: string): void {
  localStorage.setItem(STORAGE_CLIENT_ID, clientId.trim());
}

export function getStoredSpotifySession(): SpotifySession | null {
  const raw = localStorage.getItem(STORAGE_SESSION);
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<SpotifySession>;
    if (
      typeof parsed.accessToken === 'string' &&
      typeof parsed.expiresAt === 'number' &&
      parsed.expiresAt > Date.now() + 15_000
    ) {
      return {
        accessToken: parsed.accessToken,
        expiresAt: parsed.expiresAt,
        hasPlaybackScopes: parsed.hasPlaybackScopes === true,
      };
    }
  } catch {
    // Session corrompue : on nettoie
  }
  localStorage.removeItem(STORAGE_SESSION);
  return null;
}

export function clearSpotifySession(): void {
  localStorage.removeItem(STORAGE_SESSION);
  sessionStorage.removeItem(STORAGE_CODE_VERIFIER);
}

function generateCodeVerifier(length = 64): string {
  const charset = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~';
  const bytes = new Uint8Array(length);
  crypto.getRandomValues(bytes);
  let output = '';
  for (let i = 0; i < bytes.length; i++) {
    const val = bytes[i] ?? 0;
    const ch = charset[val % charset.length] ?? 'A';
    output += ch;
  }
  return output;
}

function toBase64Url(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i] ?? 0);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

async function computeCodeChallenge(verifier: string): Promise<string> {
  const encoded = new TextEncoder().encode(verifier);
  const digest = await crypto.subtle.digest('SHA-256', encoded);
  return toBase64Url(digest);
}

export async function startSpotifyLogin(
  clientId: string,
  forceDialog = false
): Promise<void> {
  if (isLocalhostOrigin()) {
    throw new Error(
      `Spotify refuse "localhost". Ouvre d'abord ${getLoopbackUrl()} avant de te connecter.`
    );
  }
  const trimmed = clientId.trim();
  if (!trimmed) {
    throw new Error('Renseigne ton Spotify Client ID avant de lancer la connexion.');
  }
  saveSpotifyClientId(trimmed);

  const verifier = generateCodeVerifier();
  const challenge = await computeCodeChallenge(verifier);
  sessionStorage.setItem(STORAGE_CODE_VERIFIER, verifier);

  const params = new URLSearchParams({
    client_id: trimmed,
    response_type: 'code',
    redirect_uri: getRedirectUri(),
    code_challenge_method: 'S256',
    code_challenge: challenge,
    scope: [
      'playlist-read-private',
      'playlist-read-collaborative',
      'streaming',
      'user-modify-playback-state',
      'user-read-playback-state',
      'user-read-email',
      'user-read-private',
    ].join(' '),
  });

  if (forceDialog) {
    params.set('show_dialog', 'true');
  }

  window.location.assign(`${SPOTIFY_AUTH_URL}?${params.toString()}`);
}

export async function handleSpotifyCallback(): Promise<SpotifySession | null> {
  const url = new URL(window.location.href);
  const errorParam = url.searchParams.get('error');
  const code = url.searchParams.get('code');

  if (errorParam) {
    window.history.replaceState({}, document.title, url.pathname);
    throw new Error(`Connexion Spotify annulée ou refusée (${errorParam}).`);
  }

  if (!code) {
    return null;
  }

  const clientId = getStoredSpotifyClientId();
  const verifier = sessionStorage.getItem(STORAGE_CODE_VERIFIER);
  window.history.replaceState({}, document.title, url.pathname);

  if (!clientId || !verifier) {
    throw new Error('Session PKCE expirée. Relance la connexion Spotify.');
  }

  const body = new URLSearchParams({
    client_id: clientId,
    grant_type: 'authorization_code',
    code,
    redirect_uri: getRedirectUri(),
    code_verifier: verifier,
  });

  const response = await fetch(SPOTIFY_TOKEN_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: body.toString(),
  });

  const payload = (await response.json()) as SpotifyTokenResponse;
  if (!response.ok || !payload.access_token) {
    throw new Error(
      payload.error_description ??
        payload.error ??
        `Erreur échange token Spotify (${response.status})`
    );
  }

  const expiresInSec = payload.expires_in ?? 3600;
  const session: SpotifySession = {
    accessToken: payload.access_token,
    expiresAt: Date.now() + expiresInSec * 1000,
    hasPlaybackScopes: true,
  };
  localStorage.setItem(STORAGE_SESSION, JSON.stringify(session));
  sessionStorage.removeItem(STORAGE_CODE_VERIFIER);
  return session;
}

export function isPlayableSpotifyTrackId(spotifyId: string): boolean {
  return /^[A-Za-z0-9]{22}$/.test(spotifyId.trim());
}

export async function transferSpotifyPlayback(
  accessToken: string,
  deviceId: string
): Promise<void> {
  try {
    await fetch(`${SPOTIFY_API_BASE}/me/player`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ device_ids: [deviceId], play: false }),
    });
  } catch {
    // Ignorer les erreurs non fatales de pré-transfert
  }
}

export async function startSpotifyPlaybackOnDevice(
  accessToken: string,
  deviceId: string,
  uris: readonly string[],
  positionMs = 0
): Promise<void> {
  if (uris.length === 0) {
    throw new Error('Aucune piste Spotify jouable trouvée dans la file.');
  }

  const safePositionMs = Math.max(0, Math.round(positionMs));
  const sendPlayRequest = () =>
    fetch(
      `${SPOTIFY_API_BASE}/me/player/play?device_id=${encodeURIComponent(deviceId)}`,
      {
        method: 'PUT',
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ uris, position_ms: safePositionMs }),
      }
    );

  let response = await sendPlayRequest();

  if (response.status === 404) {
    await transferSpotifyPlayback(accessToken, deviceId);
    await new Promise<void>((resolve) => setTimeout(resolve, 450));
    response = await sendPlayRequest();
  }

  if (response.status === 401) {
    clearSpotifySession();
    throw new Error('Session Spotify expirée. Reconnecte-toi.');
  }
  if (response.status === 403) {
    throw new Error(
      'Lecture refusée (403) : compte Spotify Premium requis ou autorisation lecture manquante.'
    );
  }
  if (response.status === 404) {
    throw new Error('Lecteur web Spotify non prêt. Réessaie dans 1 seconde.');
  }
  if (!response.ok) {
    let detail = '';
    try {
      const errBody = (await response.json()) as {
        readonly error?: { readonly message?: string };
      };
      if (typeof errBody.error?.message === 'string' && errBody.error.message.trim()) {
        detail = ` : ${errBody.error.message.trim()}`;
      }
    } catch {
      // Ignorer
    }
    throw new Error(`Erreur lecture Spotify (${response.status})${detail}`);
  }
}

async function fetchSpotifyJson<T>(url: string, accessToken: string): Promise<T> {
  const response = await fetch(url, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  if (response.status === 401) {
    clearSpotifySession();
    throw new Error('Session Spotify expirée. Reconnecte-toi.');
  }
  if (!response.ok) {
    let detail = '';
    try {
      const errBody = (await response.json()) as {
        readonly error?: { readonly message?: string };
      };
      if (typeof errBody.error?.message === 'string' && errBody.error.message.trim()) {
        detail = ` : ${errBody.error.message.trim()}`;
      }
    } catch {
      // Corps non-JSON ignoré
    }
    throw new Error(`Erreur API Spotify (${response.status})${detail}`);
  }
  return (await response.json()) as T;
}

export async function fetchUserPlaylists(
  accessToken: string
): Promise<readonly SpotifyPlaylistSummary[]> {
  const playlists: SpotifyPlaylistSummary[] = [];
  let nextUrl: string | null = `${SPOTIFY_API_BASE}/me/playlists?limit=50`;

  while (nextUrl && playlists.length < 200) {
    const data: SpotifyPlaylistsApiResponse = await fetchSpotifyJson<SpotifyPlaylistsApiResponse>(
      nextUrl,
      accessToken
    );
    for (const item of data.items ?? []) {
      if (!item.id || !item.name) continue;
      const firstImage = item.images?.[0]?.url;
      playlists.push({
        id: item.id,
        name: item.name,
        trackCount: item.items?.total ?? item.tracks?.total ?? 0,
        ownerName: item.owner?.display_name ?? 'Spotify',
        imageUrl: firstImage,
      });
    }
    nextUrl = data.next ?? null;
  }

  return playlists;
}

export async function fetchPlaylistTracks(
  accessToken: string,
  playlistId: string
): Promise<readonly SpotifyTrackMeta[]> {
  const tracks: SpotifyTrackMeta[] = [];
  let nextUrl: string | null = `${SPOTIFY_API_BASE}/playlists/${encodeURIComponent(playlistId)}/items?limit=50`;

  while (nextUrl && tracks.length < 500) {
    const data: SpotifyTrackApiResponse = await fetchSpotifyJson<SpotifyTrackApiResponse>(
      nextUrl,
      accessToken
    );
    for (const entry of data.items ?? []) {
      const tr = entry.item ?? entry.track;
      if (!tr || !tr.name) continue;
      const artists = (tr.artists ?? [])
        .map((a) => a.name ?? '')
        .filter((name) => name.length > 0);
      const coverUrl = tr.album?.images?.[0]?.url;
      tracks.push({
        spotifyId: tr.id ?? `sp_${tracks.length + 1}`,
        title: tr.name,
        artists: artists.length > 0 ? artists : ['Artiste inconnu'],
        album: tr.album?.name ?? '',
        durationMs: tr.duration_ms ?? 0,
        isrc: tr.external_ids?.isrc,
        coverUrl,
      });
    }
    nextUrl = data.next ?? null;
  }

  return tracks;
}
