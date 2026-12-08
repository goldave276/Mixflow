import { isRepeatMode, type RepeatMode } from '../audio/queueOrder';

/**
 * Préférences de lecture légères, lues de façon synchrone au démarrage
 * (localStorage) pour éviter un saut de volume avant hydratation IndexedDB.
 */
export interface PlaybackPrefs {
  readonly volume: number;
  readonly shuffle: boolean;
  readonly repeat: RepeatMode;
  readonly shuffleSeed: number;
  readonly autoOrder: boolean;
}

const STORAGE_KEY = 'mixflow.playback.v1';

export const DEFAULT_PLAYBACK_PREFS: PlaybackPrefs = {
  volume: 0.85,
  shuffle: false,
  repeat: 'off',
  shuffleSeed: 1,
  autoOrder: false,
};

export function clampVolume(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_PLAYBACK_PREFS.volume;
  return Math.min(1, Math.max(0, value));
}

export function parsePlaybackPrefs(raw: string | null): PlaybackPrefs {
  if (!raw) return DEFAULT_PLAYBACK_PREFS;
  try {
    const data: unknown = JSON.parse(raw);
    if (typeof data !== 'object' || data === null) return DEFAULT_PLAYBACK_PREFS;
    const rec = data as Record<string, unknown>;
    return {
      volume:
        typeof rec.volume === 'number'
          ? clampVolume(rec.volume)
          : DEFAULT_PLAYBACK_PREFS.volume,
      shuffle: rec.shuffle === true,
      repeat: isRepeatMode(rec.repeat) ? rec.repeat : DEFAULT_PLAYBACK_PREFS.repeat,
      shuffleSeed:
        typeof rec.shuffleSeed === 'number' && Number.isInteger(rec.shuffleSeed)
          ? rec.shuffleSeed >>> 0
          : DEFAULT_PLAYBACK_PREFS.shuffleSeed,
      autoOrder: rec.autoOrder === true,
    };
  } catch {
    return DEFAULT_PLAYBACK_PREFS;
  }
}

export function loadPlaybackPrefs(): PlaybackPrefs {
  try {
    return parsePlaybackPrefs(globalThis.localStorage?.getItem(STORAGE_KEY) ?? null);
  } catch {
    return DEFAULT_PLAYBACK_PREFS;
  }
}

export function savePlaybackPrefs(prefs: PlaybackPrefs): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Quota plein / navigation privée : préférence non persistée, lecture non impactée.
  }
}
