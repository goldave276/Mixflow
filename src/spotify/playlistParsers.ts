import type {
  ImportedPlaylist,
  PlaylistTrackItem,
  SpotifyTrackMeta,
} from '../types/music';

function createId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

function detectDelimiter(headerLine: string): ',' | ';' {
  let commaCount = 0;
  let semiCount = 0;
  let inQuotes = false;

  for (let i = 0; i < headerLine.length; i++) {
    const ch = headerLine[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (!inQuotes) {
      if (ch === ',') commaCount++;
      else if (ch === ';') semiCount++;
    }
  }
  return semiCount > commaCount ? ';' : ',';
}

function parseCsvRows(text: string, delimiter: ',' | ';'): string[][] {
  const rows: string[][] = [];
  let currentRow: string[] = [];
  let currentField = '';
  let inQuotes = false;

  const clean = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    const next = clean[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        currentField += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else if (ch !== undefined) {
        currentField += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      currentRow.push(currentField.trim());
      currentField = '';
    } else if (ch === '\r' && next === '\n') {
      currentRow.push(currentField.trim());
      if (currentRow.some((cell) => cell.length > 0)) {
        rows.push(currentRow);
      }
      currentRow = [];
      currentField = '';
      i++;
    } else if (ch === '\n' || ch === '\r') {
      currentRow.push(currentField.trim());
      if (currentRow.some((cell) => cell.length > 0)) {
        rows.push(currentRow);
      }
      currentRow = [];
      currentField = '';
    } else if (ch !== undefined) {
      currentField += ch;
    }
  }

  currentRow.push(currentField.trim());
  if (currentRow.some((cell) => cell.length > 0)) {
    rows.push(currentRow);
  }

  return rows;
}

function findColumnIndex(headers: readonly string[], candidates: readonly string[]): number {
  const normalized = headers.map((h) => h.toLowerCase().trim());
  for (const candidate of candidates) {
    const idx = normalized.indexOf(candidate);
    if (idx !== -1) return idx;
  }
  for (const candidate of candidates) {
    const idx = normalized.findIndex((h) => h.includes(candidate));
    if (idx !== -1) return idx;
  }
  return -1;
}

function extractSpotifyId(rawUriOrId: string, fallbackIdx: number): string {
  const trimmed = rawUriOrId.trim();
  if (!trimmed) return `csv_track_${fallbackIdx}`;
  const parts = trimmed.split(':');
  const lastPart = parts[parts.length - 1];
  return lastPart && lastPart.length > 0 ? lastPart : trimmed;
}

function toPlaylistItems(tracks: readonly SpotifyTrackMeta[]): readonly PlaylistTrackItem[] {
  return tracks.map((meta, index) => ({
    itemId: `${meta.spotifyId}_${index}_${createId('item')}`,
    meta,
    matchStatus: 'unmatched',
    matchScore: 0,
  }));
}

export function buildPlaylistFromSpotifyTracks(
  name: string,
  source: ImportedPlaylist['source'],
  tracks: readonly SpotifyTrackMeta[]
): ImportedPlaylist {
  return {
    id: createId('pl'),
    name: name.trim() || 'Playlist Spotify',
    source,
    importedAt: Date.now(),
    tracks: toPlaylistItems(tracks),
  };
}

export function parseExportifyCsv(
  csvText: string,
  playlistName = 'Playlist Exportify'
): ImportedPlaylist {
  const trimmed = csvText.trim();
  if (!trimmed) {
    throw new Error('Le fichier CSV est vide.');
  }

  const firstNewline = trimmed.indexOf('\n');
  const firstLine = firstNewline === -1 ? trimmed : trimmed.slice(0, firstNewline);
  const delimiter = detectDelimiter(firstLine);
  const rows = parseCsvRows(trimmed, delimiter);

  const headerRow = rows[0];
  if (!headerRow || rows.length < 2) {
    throw new Error('CSV invalide : au moins une ligne d’en-tête et une piste sont requises.');
  }

  const titleIdx = findColumnIndex(headerRow, [
    'track name',
    'titre',
    'title',
    'name',
    'song',
  ]);
  const artistIdx = findColumnIndex(headerRow, [
    'artist name(s)',
    'artist names',
    'artist name',
    'artist(s)',
    'artiste',
    'artist',
  ]);
  const albumIdx = findColumnIndex(headerRow, ['album name', 'album']);
  const durationIdx = findColumnIndex(headerRow, [
    'duration (ms)',
    'duration_ms',
    'duration',
    'durée',
  ]);
  const uriIdx = findColumnIndex(headerRow, [
    'track uri',
    'spotify id',
    'track id',
    'uri',
    'id',
  ]);
  const isrcIdx = findColumnIndex(headerRow, ['isrc']);

  if (titleIdx === -1) {
    throw new Error(
      'Colonne titre introuvable (attendu : "Track Name", "Titre" ou "Title").'
    );
  }

  const tracks: SpotifyTrackMeta[] = [];
  for (let r = 1; r < rows.length; r++) {
    const row = rows[r];
    if (!row) continue;

    const title = (row[titleIdx] ?? '').trim();
    if (!title) continue;

    const rawArtists = artistIdx !== -1 ? (row[artistIdx] ?? '') : '';
    const artists = rawArtists
      .split(/[,;]|\s+&\s+/)
      .map((a) => a.trim())
      .filter((a) => a.length > 0);

    const rawDuration = durationIdx !== -1 ? (row[durationIdx] ?? '') : '';
    const parsedDuration = Number.parseInt(rawDuration, 10);
    const durationMs = Number.isFinite(parsedDuration) && parsedDuration > 0 ? parsedDuration : 0;

    const rawUri = uriIdx !== -1 ? (row[uriIdx] ?? '') : '';
    const isrcValue = isrcIdx !== -1 ? (row[isrcIdx] ?? '').trim() : '';

    tracks.push({
      spotifyId: extractSpotifyId(rawUri, r),
      title,
      artists: artists.length > 0 ? artists : ['Artiste inconnu'],
      album: albumIdx !== -1 ? (row[albumIdx] ?? '').trim() : '',
      durationMs,
      isrc: isrcValue.length > 0 ? isrcValue : undefined,
    });
  }

  if (tracks.length === 0) {
    throw new Error('Aucune piste valide trouvée dans ce CSV.');
  }

  return buildPlaylistFromSpotifyTracks(playlistName, 'csv', tracks);
}

interface JsonTrackLike {
  readonly id?: unknown;
  readonly spotifyId?: unknown;
  readonly name?: unknown;
  readonly title?: unknown;
  readonly artist?: unknown;
  readonly artists?: unknown;
  readonly album?: unknown;
  readonly duration_ms?: unknown;
  readonly durationMs?: unknown;
  readonly track?: unknown;
  readonly item?: unknown;
}

function normalizeJsonTrack(raw: unknown, index: number): SpotifyTrackMeta | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const obj = raw as JsonTrackLike;
  const target =
    typeof obj.item === 'object' && obj.item !== null
      ? (obj.item as JsonTrackLike)
      : typeof obj.track === 'object' && obj.track !== null
        ? (obj.track as JsonTrackLike)
        : obj;

  const titleRaw =
    typeof target.title === 'string'
      ? target.title
      : typeof target.name === 'string'
        ? target.name
        : '';
  const title = titleRaw.trim();
  if (!title) return null;

  const artists: string[] = [];
  if (Array.isArray(target.artists)) {
    for (const entry of target.artists) {
      if (typeof entry === 'string' && entry.trim()) {
        artists.push(entry.trim());
      } else if (typeof entry === 'object' && entry !== null) {
        const named = entry as { readonly name?: unknown };
        if (typeof named.name === 'string' && named.name.trim()) {
          artists.push(named.name.trim());
        }
      }
    }
  } else if (typeof target.artist === 'string' && target.artist.trim()) {
    artists.push(target.artist.trim());
  }

  let album = '';
  if (typeof target.album === 'string') {
    album = target.album.trim();
  } else if (typeof target.album === 'object' && target.album !== null) {
    const albumObj = target.album as { readonly name?: unknown };
    if (typeof albumObj.name === 'string') {
      album = albumObj.name.trim();
    }
  }

  const durationRaw =
    typeof target.durationMs === 'number'
      ? target.durationMs
      : typeof target.duration_ms === 'number'
        ? target.duration_ms
        : 0;

  const idRaw =
    typeof target.spotifyId === 'string'
      ? target.spotifyId
      : typeof target.id === 'string'
        ? target.id
        : `json_track_${index + 1}`;

  return {
    spotifyId: idRaw,
    title,
    artists: artists.length > 0 ? artists : ['Artiste inconnu'],
    album,
    durationMs: durationRaw > 0 ? durationRaw : 0,
  };
}

export function parseSpotifyJson(
  jsonText: string,
  playlistName = 'Playlist JSON'
): ImportedPlaylist {
  const trimmed = jsonText.trim();
  if (!trimmed) {
    throw new Error('Le JSON est vide.');
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    throw new Error('JSON invalide : impossible de décoder le texte.');
  }

  let detectedName = playlistName;
  let itemsRaw: unknown[] = [];

  if (Array.isArray(parsed)) {
    itemsRaw = parsed;
  } else if (typeof parsed === 'object' && parsed !== null) {
    const root = parsed as {
      readonly name?: unknown;
      readonly items?: unknown;
      readonly tracks?: unknown;
    };
    if (typeof root.name === 'string' && root.name.trim()) {
      detectedName = root.name.trim();
    }
    if (Array.isArray(root.items)) {
      itemsRaw = root.items;
    } else if (Array.isArray(root.tracks)) {
      itemsRaw = root.tracks;
    } else if (
      typeof root.tracks === 'object' &&
      root.tracks !== null &&
      Array.isArray((root.tracks as { readonly items?: unknown }).items)
    ) {
      itemsRaw = (root.tracks as { readonly items: unknown[] }).items;
    }
  }

  const tracks: SpotifyTrackMeta[] = [];
  for (let i = 0; i < itemsRaw.length; i++) {
    const normalized = normalizeJsonTrack(itemsRaw[i], i);
    if (normalized) {
      tracks.push(normalized);
    }
  }

  if (tracks.length === 0) {
    throw new Error('Aucune piste exploitable trouvée dans ce JSON Spotify.');
  }

  return buildPlaylistFromSpotifyTracks(detectedName, 'spotify_json', tracks);
}
