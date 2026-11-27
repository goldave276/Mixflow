/**
 * Contrats TypeScript stricts (zéro `any`) pour MixFlow PWA.
 * Sépare nettement :
 *  - Les métadonnées importées (Spotify / CSV / JSON)
 *  - Les sources audio locales / offline (OPFS / FileSystem)
 *  - L'état temps réel du moteur Dual-Deck & Bot DJ
 */

export type AsyncState<T, E = string> =
  | { status: 'idle' }
  | { status: 'loading'; progress?: number }
  | { status: 'success'; data: T }
  | { status: 'empty' }
  | { status: 'error'; error: E };

export type DeckId = 'A' | 'B';

export type TransitionStyle =
  | 'club_drop'
  | 'club_eq'
  | 'automix'
  | 'filter_sweep'
  | 'smooth_fade';

export interface AudioCuePoints {
  /** Début réel du signal utile (silence d'intro ignoré), en secondes */
  readonly introStartSec: number;
  /** Point d'entrée énergie / Drop recommandé pour skipper l'intro molle, en secondes */
  readonly dropEntrySec?: number;
  /** Point recommandé pour démarrer l'entrée de la piste suivante, en secondes */
  readonly mixOutSec: number;
  /** Fin réelle du signal utile (silence d'outro ignoré), en secondes */
  readonly outroEndSec: number;
}

export interface TrackAnalysis {
  readonly bpm: number;
  readonly confidence: number;
  readonly cues: AudioCuePoints;
  /** Enveloppe RMS normalisée (0..1) sur 64 points pour affichage waveform léger */
  readonly waveformPeaks: readonly number[];
}

export interface SpotifyTrackMeta {
  readonly spotifyId: string;
  readonly title: string;
  readonly artists: readonly string[];
  readonly album: string;
  readonly durationMs: number;
  readonly isrc?: string;
  readonly coverUrl?: string;
}

export interface ImportedPlaylist {
  readonly id: string;
  readonly name: string;
  readonly source: 'spotify_oauth' | 'spotify_json' | 'csv' | 'local_folder';
  readonly importedAt: number;
  readonly tracks: readonly PlaylistTrackItem[];
}

export interface LocalAudioAsset {
  readonly assetId: string;
  readonly fileName: string;
  readonly mimeType: string;
  readonly sizeBytes: number;
  readonly durationSec: number;
  /** Clé dans OPFS (Origin Private File System) pour lecture offline-first */
  readonly opfsPath: string;
  readonly titleNormalized: string;
  readonly artistNormalized: string;
  readonly analysis?: TrackAnalysis;
}

export type MatchStatus = 'matched_exact' | 'matched_fuzzy' | 'unmatched';

export interface PlaylistTrackItem {
  readonly itemId: string;
  readonly meta: SpotifyTrackMeta;
  readonly matchStatus: MatchStatus;
  readonly matchScore: number;
  readonly localAssetId?: string;
}

export interface DeckSnapshot {
  readonly deckId: DeckId;
  readonly state: 'empty' | 'loading' | 'ready' | 'playing' | 'paused' | 'error';
  readonly assetId?: string;
  readonly title?: string;
  readonly artist?: string;
  readonly currentTimeSec: number;
  readonly durationSec: number;
  readonly playbackRate: number;
  readonly gain: number;
  readonly bpm?: number;
  readonly error?: string;
}

export interface BotTransitionPlan {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly style: TransitionStyle;
  readonly durationSec: number;
  readonly triggerAtSec: number;
  readonly targetPlaybackRate: number;
  readonly isActive: boolean;
  readonly progress: number;
}

export interface AutoMixConfig {
  readonly enabled: boolean;
  readonly style: TransitionStyle;
  readonly transitionDurationSec: number;
  readonly beatmatchEnabled: boolean;
  readonly maxTempoShiftRatio: number;
  readonly skipDeadIntro: boolean;
  readonly cutBeforeOutro: boolean;
}
