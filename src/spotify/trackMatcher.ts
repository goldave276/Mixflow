import type {
  ImportedPlaylist,
  LocalAudioAsset,
  MatchStatus,
  PlaylistTrackItem,
  SpotifyTrackMeta,
} from '../types/music';

const AUDIO_EXTENSION_RE = /\.(mp3|m4a|aac|flac|wav|ogg|opus|webm)$/i;
const NOISE_PAREN_RE =
  /\((feat\.?|ft\.?|featuring|official\s*(audio|video|lyric\s*video)|remaster(ed)?(\s*\d{4})?|radio\s*edit|explicit|clean|audio|hd|hq)[^)]*\)/gi;
const NOISE_BRACKET_RE =
  /\[(feat\.?|ft\.?|featuring|official\s*(audio|video|lyric\s*video)|remaster(ed)?(\s*\d{4})?|radio\s*edit|explicit|clean|audio|hd|hq)[^\]]*\]/gi;
const TRACK_PREFIX_RE = /^\d{1,3}[\s._-]+/;

export function normalizeText(input: string): string {
  return input
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(AUDIO_EXTENSION_RE, '')
    .replace(NOISE_PAREN_RE, ' ')
    .replace(NOISE_BRACKET_RE, ' ')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function parseFileNameMetadata(fileName: string): {
  artist: string;
  title: string;
} {
  const withoutExt = fileName.replace(AUDIO_EXTENSION_RE, '').trim();
  const withoutTrackNum = withoutExt.replace(TRACK_PREFIX_RE, '').trim();
  const separatorMatch = withoutTrackNum.split(/\s+-\s+|\s+–\s+|\s+—\s+/);

  if (separatorMatch.length >= 2) {
    const artist = normalizeText(separatorMatch[0] ?? '');
    const title = normalizeText(separatorMatch.slice(1).join(' '));
    if (title.length > 0) {
      return { artist, title };
    }
  }

  return {
    artist: '',
    title: normalizeText(withoutTrackNum),
  };
}

function buildBigrams(value: string): string[] {
  const compact = value.replace(/\s+/g, '');
  if (compact.length < 2) return compact.length === 1 ? [compact] : [];
  const bigrams: string[] = [];
  for (let i = 0; i < compact.length - 1; i++) {
    bigrams.push(compact.slice(i, i + 2));
  }
  return bigrams;
}

function diceSimilarity(a: string, b: string): number {
  if (!a || !b) return 0;
  if (a === b) return 1;

  const bigramsA = buildBigrams(a);
  const bigramsB = buildBigrams(b);
  if (bigramsA.length === 0 || bigramsB.length === 0) return 0;

  const counts = new Map<string, number>();
  for (const bg of bigramsA) {
    counts.set(bg, (counts.get(bg) ?? 0) + 1);
  }

  let matches = 0;
  for (const bg of bigramsB) {
    const count = counts.get(bg) ?? 0;
    if (count > 0) {
      matches++;
      counts.set(bg, count - 1);
    }
  }

  return (2 * matches) / (bigramsA.length + bigramsB.length);
}

function tokenOverlap(a: string, b: string): number {
  const tokensA = new Set(a.split(' ').filter((t) => t.length > 0));
  const tokensB = new Set(b.split(' ').filter((t) => t.length > 0));
  if (tokensA.size === 0 || tokensB.size === 0) return 0;

  let intersection = 0;
  for (const token of tokensA) {
    if (tokensB.has(token)) {
      intersection++;
    }
  }

  const union = new Set([...tokensA, ...tokensB]).size;
  return union === 0 ? 0 : intersection / union;
}

export function computeSimilarity(a: string, b: string): number {
  const normA = normalizeText(a);
  const normB = normalizeText(b);
  if (!normA || !normB) return 0;
  if (normA === normB) return 1;

  const dice = diceSimilarity(normA, normB);
  const jaccard = tokenOverlap(normA, normB);
  return Number((dice * 0.65 + jaccard * 0.35).toFixed(4));
}

export interface TrackMatchResult {
  readonly matchStatus: MatchStatus;
  readonly matchScore: number;
  readonly localAssetId?: string;
}

export function matchTrackToAssets(
  meta: SpotifyTrackMeta,
  assets: readonly LocalAudioAsset[]
): TrackMatchResult {
  if (assets.length === 0) {
    return { matchStatus: 'unmatched', matchScore: 0 };
  }

  const targetTitle = normalizeText(meta.title);
  const targetArtist = normalizeText(meta.artists.join(' '));
  const targetCombined = `${targetArtist} ${targetTitle}`.trim();
  const targetDurationSec = meta.durationMs > 0 ? meta.durationMs / 1000 : 0;

  let bestAsset: LocalAudioAsset | undefined;
  let bestScore = 0;

  for (const asset of assets) {
    const assetTitle = asset.titleNormalized;
    const assetArtist = asset.artistNormalized;
    const assetCombined = `${assetArtist} ${assetTitle}`.trim();

    const directTitleScore = computeSimilarity(targetTitle, assetTitle);
    const combinedScore = computeSimilarity(targetCombined, assetCombined);
    const titleScore = Math.max(directTitleScore, combinedScore);

    let artistScore = 0;
    if (targetArtist && assetArtist) {
      artistScore = computeSimilarity(targetArtist, assetArtist);
    } else if (targetArtist && assetCombined) {
      artistScore = computeSimilarity(targetArtist, assetCombined) * 0.8;
    } else {
      artistScore = directTitleScore >= 0.9 ? 0.8 : 0.4;
    }

    let durationScore = 0.7;
    if (targetDurationSec > 0 && asset.durationSec > 0) {
      const diff = Math.abs(targetDurationSec - asset.durationSec);
      if (diff <= 3) durationScore = 1;
      else if (diff <= 8) durationScore = 0.75;
      else if (diff <= 20) durationScore = 0.35;
      else durationScore = 0;
    }

    const total = titleScore * 0.55 + artistScore * 0.3 + durationScore * 0.15;
    if (total > bestScore) {
      bestScore = total;
      bestAsset = asset;
    }
  }

  const rounded = Number(bestScore.toFixed(3));
  if (!bestAsset || rounded < 0.52) {
    return { matchStatus: 'unmatched', matchScore: rounded };
  }

  return {
    matchStatus: rounded >= 0.82 ? 'matched_exact' : 'matched_fuzzy',
    matchScore: rounded,
    localAssetId: bestAsset.assetId,
  };
}

export function rematchPlaylist(
  playlist: ImportedPlaylist,
  assets: readonly LocalAudioAsset[]
): ImportedPlaylist {
  const assetIds = new Set(assets.map((a) => a.assetId));

  const nextTracks: PlaylistTrackItem[] = playlist.tracks.map((item) => {
    if (item.localAssetId && assetIds.has(item.localAssetId)) {
      return item;
    }
    const result = matchTrackToAssets(item.meta, assets);
    return {
      ...item,
      matchStatus: result.matchStatus,
      matchScore: result.matchScore,
      localAssetId: result.localAssetId,
    };
  });

  return {
    ...playlist,
    tracks: nextTracks,
  };
}
