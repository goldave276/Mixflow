const AUDIO_EXT_RE = /\.(mp3|m4a|aac|flac|wav|ogg|opus|webm)$/i;
const TRACK_PREFIX_RE = /^\d{1,3}[\s._-]+/;

export function parseFileDisplayMeta(fileName: string): {
  readonly title: string;
  readonly artist: string;
} {
  const withoutExt = fileName.replace(AUDIO_EXT_RE, '').trim();
  const cleanName = withoutExt.replace(TRACK_PREFIX_RE, '').trim();
  const parts = cleanName.split(/\s+[-–—]\s+/);

  if (parts.length >= 2 && (parts[0]?.trim().length ?? 0) > 0) {
    const artist = parts[0]?.trim() ?? 'Fichier local';
    const title = parts.slice(1).join(' - ').trim() || cleanName;
    return { title, artist };
  }

  return {
    title: cleanName || fileName,
    artist: 'Fichier local',
  };
}
