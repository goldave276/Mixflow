/**
 * Détection des formats audio réellement décodables par le navigateur courant.
 * Basée sur HTMLMediaElement.canPlayType (API native, aucune dépendance).
 * Le MIME fourni par l'OS est peu fiable (vide, `audio/x-m4a`…) : on teste
 * le MIME canonique déduit de l'extension.
 */

export type FormatSupport = 'probably' | 'maybe' | 'no';

export interface AudioFormatSpec {
  readonly label: string;
  readonly extensions: readonly string[];
  readonly mime: string;
}

export const AUDIO_FORMATS: readonly AudioFormatSpec[] = [
  { label: 'MP3', extensions: ['mp3'], mime: 'audio/mpeg' },
  { label: 'AAC', extensions: ['aac'], mime: 'audio/aac' },
  { label: 'M4A', extensions: ['m4a', 'mp4'], mime: 'audio/mp4; codecs="mp4a.40.2"' },
  { label: 'FLAC', extensions: ['flac'], mime: 'audio/flac' },
  { label: 'WAV', extensions: ['wav'], mime: 'audio/wav' },
  { label: 'OGG', extensions: ['ogg', 'oga'], mime: 'audio/ogg; codecs="vorbis"' },
  { label: 'Opus', extensions: ['opus'], mime: 'audio/ogg; codecs="opus"' },
  { label: 'WebM', extensions: ['webm'], mime: 'audio/webm; codecs="opus"' },
];

export type CanPlayType = (mime: string) => string;

function normalize(result: string): FormatSupport {
  return result === 'probably' || result === 'maybe' ? result : 'no';
}

export function probeFormatSupport(
  canPlay: CanPlayType
): ReadonlyMap<string, FormatSupport> {
  const out = new Map<string, FormatSupport>();
  for (const spec of AUDIO_FORMATS) {
    out.set(spec.label, normalize(canPlay(spec.mime)));
  }
  return out;
}

export function findFormatForFile(fileName: string): AudioFormatSpec | undefined {
  const ext = fileName.split('.').pop()?.toLowerCase() ?? '';
  return AUDIO_FORMATS.find((spec) => spec.extensions.includes(ext));
}

/**
 * Support d'un fichier. `unknown` = extension non référencée : on laisse
 * le décodeur trancher plutôt que de rejeter à tort.
 */
export function fileSupport(
  fileName: string,
  mimeType: string,
  canPlay: CanPlayType
): FormatSupport | 'unknown' {
  const spec = findFormatForFile(fileName);
  if (spec) {
    const canonical = normalize(canPlay(spec.mime));
    if (canonical !== 'no') return canonical;
    return mimeType ? normalize(canPlay(mimeType)) : 'no';
  }
  if (mimeType.startsWith('audio/')) {
    const direct = normalize(canPlay(mimeType));
    return direct === 'no' ? 'unknown' : direct;
  }
  return 'unknown';
}

export function browserCanPlayType(): CanPlayType {
  if (typeof document === 'undefined') return () => '';
  const probe = document.createElement('audio');
  return (mime) => probe.canPlayType(mime);
}
