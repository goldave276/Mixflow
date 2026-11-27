import type {
  LocalAudioAsset,
  MixPlaylist,
  PlaylistTrackItem,
} from '../types/music';

export interface ExportedTrackRef {
  readonly assetId?: string;
  readonly fileName?: string;
  readonly title: string;
  readonly artist: string;
  readonly durationSec?: number;
}

export interface ExportedPlaylistFile {
  readonly format: 'mixflow-playlist';
  readonly version: 1;
  readonly exportedAt: string;
  readonly name: string;
  readonly tracks: readonly ExportedTrackRef[];
}

export type ParsePlaylistResult =
  | {
      readonly ok: true;
      readonly name: string;
      readonly tracks: readonly ExportedTrackRef[];
    }
  | {
      readonly ok: false;
      readonly error: string;
    };

export interface ResolvedImportResult {
  readonly tracks: readonly PlaylistTrackItem[];
  readonly matchedCount: number;
  readonly missingLabels: readonly string[];
}

function normalizeText(value: string): string {
  return value.trim().toLowerCase().replace(/\s+/g, ' ');
}

export function buildExportFilename(playlistName: string): string {
  const cleaned = playlistName
    .trim()
    .replace(/[\\/:*?"<>|]+/g, '-')
    .replace(/\s+/g, '_')
    .slice(0, 64);
  return `${cleaned || 'mixflow-playlist'}.mixflow.json`;
}

export function serializePlaylistToJson(
  playlist: MixPlaylist,
  assetsById: ReadonlyMap<string, LocalAudioAsset>
): string {
  const tracks: ExportedTrackRef[] = playlist.tracks.map((item) => {
    const asset = assetsById.get(item.assetId);
    return {
      assetId: item.assetId,
      ...(asset?.fileName ? { fileName: asset.fileName } : {}),
      title: item.meta.title,
      artist: item.meta.artists.join(', ') || asset?.artist || 'Artiste inconnu',
      ...(asset && asset.durationSec > 0
        ? { durationSec: Number(asset.durationSec.toFixed(2)) }
        : {}),
    };
  });

  const payload: ExportedPlaylistFile = {
    format: 'mixflow-playlist',
    version: 1,
    exportedAt: new Date().toISOString(),
    name: playlist.name,
    tracks,
  };

  return JSON.stringify(payload, null, 2);
}

function parseM3uPlaylist(
  rawText: string,
  fallbackName: string
): ParsePlaylistResult {
  const lines = rawText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  const tracks: ExportedTrackRef[] = [];
  let pendingTitle: string | null = null;
  let pendingArtist: string | null = null;

  for (const line of lines) {
    if (line.startsWith('#EXTINF:')) {
      const commaIdx = line.indexOf(',');
      if (commaIdx !== -1) {
        const display = line.slice(commaIdx + 1).trim();
        const sep = display.indexOf(' - ');
        if (sep !== -1) {
          pendingArtist = display.slice(0, sep).trim();
          pendingTitle = display.slice(sep + 3).trim();
        } else if (display) {
          pendingTitle = display;
          pendingArtist = '';
        }
      }
      continue;
    }
    if (line.startsWith('#')) continue;

    const fileName = line.split(/[\\/]/).pop()?.trim() ?? line;
    const baseTitle = fileName.replace(/\.[^.]+$/, '');
    tracks.push({
      fileName,
      title: pendingTitle || baseTitle,
      artist: pendingArtist ?? '',
    });
    pendingTitle = null;
    pendingArtist = null;
  }

  if (tracks.length === 0) {
    return { ok: false, error: 'Aucune piste détectée dans ce fichier M3U.' };
  }

  return { ok: true, name: fallbackName, tracks };
}

export function parseImportedPlaylist(
  rawText: string,
  fileNameHint = 'Playlist importée'
): ParsePlaylistResult {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return { ok: false, error: 'Fichier de playlist vide.' };
  }

  const fallbackName =
    fileNameHint
      .replace(/\.mixflow\.json$/i, '')
      .replace(/\.(json|m3u8?)$/i, '')
      .trim() || 'Playlist importée';

  if (trimmed.startsWith('#EXTM3U') || /\.m3u8?$/i.test(fileNameHint)) {
    return parseM3uPlaylist(trimmed, fallbackName);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return {
      ok: false,
      error: 'Format de playlist invalide (JSON ou M3U attendu).',
    };
  }

  if (typeof parsed !== 'object' || parsed === null) {
    return { ok: false, error: 'Structure JSON de playlist invalide.' };
  }

  const rec = parsed as Record<string, unknown>;
  if (rec.format !== undefined && rec.format !== 'mixflow-playlist') {
    return { ok: false, error: 'Ce fichier JSON n’est pas une playlist MixFlow.' };
  }
  if (!Array.isArray(rec.tracks)) {
    return { ok: false, error: 'Champ « tracks » manquant dans la playlist.' };
  }

  const tracks: ExportedTrackRef[] = [];
  for (const entry of rec.tracks) {
    if (typeof entry !== 'object' || entry === null) continue;
    const t = entry as Record<string, unknown>;
    const title = typeof t.title === 'string' ? t.title.trim() : '';
    const fileName = typeof t.fileName === 'string' ? t.fileName.trim() : undefined;
    if (!title && !fileName) continue;

    tracks.push({
      ...(typeof t.assetId === 'string' && t.assetId.trim()
        ? { assetId: t.assetId.trim() }
        : {}),
      ...(fileName ? { fileName } : {}),
      title: title || (fileName?.replace(/\.[^.]+$/, '') ?? 'Sans titre'),
      artist: typeof t.artist === 'string' ? t.artist.trim() : '',
      ...(typeof t.durationSec === 'number' && Number.isFinite(t.durationSec)
        ? { durationSec: t.durationSec }
        : {}),
    });
  }

  const name =
    typeof rec.name === 'string' && rec.name.trim() ? rec.name.trim() : fallbackName;

  return { ok: true, name, tracks };
}

export function resolveImportedTracks(
  refs: readonly ExportedTrackRef[],
  assets: readonly LocalAudioAsset[],
  createItemId: (asset: LocalAudioAsset, index: number) => string
): ResolvedImportResult {
  const byId = new Map<string, LocalAudioAsset>();
  const byFileName = new Map<string, LocalAudioAsset>();
  const byTitleArtist = new Map<string, LocalAudioAsset>();
  const byTitle = new Map<string, LocalAudioAsset | null>();

  for (const asset of assets) {
    byId.set(asset.assetId, asset);
    byFileName.set(normalizeText(asset.fileName), asset);
    byTitleArtist.set(
      `${normalizeText(asset.title)}::${normalizeText(asset.artist)}`,
      asset
    );
    const titleKey = normalizeText(asset.title);
    byTitle.set(titleKey, byTitle.has(titleKey) ? null : asset);
  }

  const tracks: PlaylistTrackItem[] = [];
  const missingLabels: string[] = [];

  refs.forEach((ref, index) => {
    let matched: LocalAudioAsset | undefined;

    if (ref.assetId) {
      matched = byId.get(ref.assetId);
    }
    if (!matched && ref.fileName) {
      matched = byFileName.get(normalizeText(ref.fileName));
    }
    if (!matched && ref.title && ref.artist) {
      matched = byTitleArtist.get(
        `${normalizeText(ref.title)}::${normalizeText(ref.artist)}`
      );
    }
    if (!matched && ref.title) {
      const uniqueTitleMatch = byTitle.get(normalizeText(ref.title));
      if (uniqueTitleMatch) {
        matched = uniqueTitleMatch;
      }
    }

    if (!matched) {
      missingLabels.push(ref.artist ? `${ref.artist} — ${ref.title}` : ref.title);
      return;
    }

    tracks.push({
      itemId: createItemId(matched, index),
      meta: {
        id: matched.assetId,
        title: matched.title,
        artists: [matched.artist],
        album: 'Bibliothèque hors-ligne',
        durationMs: Math.round(matched.durationSec * 1000),
      },
      assetId: matched.assetId,
    });
  });

  return {
    tracks,
    matchedCount: tracks.length,
    missingLabels,
  };
}
