/**
 * Contrats TypeScript stricts (zéro `any`) pour MixFlow PWA (100% Local Offline-First).
 */
import type {
  CreativeRecipe,
  DeckId,
  DjAction,
  FullMirProfile,
  TransitionChoreography,
  TransitionPlan,
  TransitionScoreBreakdown,
  TransitionType,
} from '../audio/engine/types';

export type { DeckId };

export type AsyncState<T, E = string> =
  | { status: 'idle' }
  | { status: 'loading'; progress?: number }
  | { status: 'success'; data: T }
  | { status: 'empty' }
  | { status: 'error'; error: E };

export type AutoStrategy = TransitionType;

export interface AudioCuePoints {
  /** Début réel du signal utile (silence d'intro ignoré), en secondes */
  readonly introStartSec: number;
  /** Point d'entrée rythmique propre (avant la voix principale), en secondes */
  readonly mixInSec: number;
  /** Point exact du premier vrai drop basse / log-drum, en secondes */
  readonly dropSec: number;
  /** Point recommandé pour démarrer la transition dans le groove, en secondes */
  readonly mixOutSec: number;
  /** Fin réelle du signal utile (silence d'outro ignoré), en secondes */
  readonly outroEndSec: number;
}

export interface TrackAnalysis {
  readonly analysisVersion?: number;
  /** Provenance du profil : un fallback ne doit jamais piloter un beatmatch créatif. */
  readonly analysisKind?: 'mir' | 'fallback';
  readonly analysisWarnings?: readonly string[];
  readonly bpm: number;
  readonly confidence: number;
  /** Phase du premier temps fort détecté dans [0, beatSec), en secondes */
  readonly firstBeatSec: number;
  /** Durée d'une mesure 4/4 (4 * 60 / bpm), en secondes */
  readonly barSec: number;
  /** Clé harmonique sur la roue Camelot (ex: 2A, 4B, 11A) */
  readonly camelotKey: string;
  /** Nom musical de la tonalité (ex: Eb minor, Ab major) */
  readonly musicalKey: string;
  readonly cues: AudioCuePoints;
  readonly mir?: FullMirProfile;
  /** Enveloppe RMS normalisée (0..1) sur 64 points */
  readonly waveformPeaks: readonly number[];
  /** Bande basses (< 250 Hz, Bleu) sur 64 points */
  readonly lowPeaks: readonly number[];
  /** Bande mid/aigus (> 250 Hz, Orange) sur 64 points */
  readonly highPeaks: readonly number[];
}

export interface TrackMeta {
  readonly id: string;
  readonly title: string;
  readonly artists: readonly string[];
  readonly album: string;
  readonly durationMs: number;
}

export interface LocalAudioAsset {
  readonly assetId: string;
  readonly fileName: string;
  readonly mimeType: string;
  readonly sizeBytes: number;
  readonly durationSec: number;
  /** Clé dans OPFS (Origin Private File System) ou fallback IndexedDB */
  readonly opfsPath: string;
  readonly title: string;
  readonly artist: string;
  readonly sourceKey?: string;
  readonly sourceLicense?: string;
  readonly analysis?: TrackAnalysis;
}

export interface PlaylistTrackItem {
  readonly itemId: string;
  readonly meta: TrackMeta;
  readonly assetId: string;
}

export interface MixPlaylist {
  readonly id: string;
  readonly name: string;
  readonly source: 'local_library' | 'custom' | 'demo';
  readonly createdAt: number;
  readonly tracks: readonly PlaylistTrackItem[];
}

export interface DeckSnapshot {
  readonly deckId: DeckId;
  readonly state: 'empty' | 'loading' | 'ready' | 'playing' | 'paused' | 'stopped' | 'error';
  readonly assetId?: string;
  readonly title?: string;
  readonly artist?: string;
  readonly currentTimeSec: number;
  readonly durationSec: number;
  readonly playbackRate: number;
  readonly gain: number;
  readonly echoSend: number;
  readonly filterHz: number;
  readonly lowDb: number;
  readonly midDb: number;
  readonly highDb: number;
  readonly bpm?: number;
  readonly camelotKey?: string;
  readonly waveformPeaks?: readonly number[];
  readonly lowPeaks?: readonly number[];
  readonly highPeaks?: readonly number[];
  readonly error?: string;
}

export interface BotTransitionPlan {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly strategy: AutoStrategy;
  readonly bars: number;
  readonly durationSec: number;
  readonly triggerAtSec: number;
  readonly entrySec?: number;
  readonly targetPlaybackRate: number;
  readonly echoDelaySec: number;
  readonly loopWindow?: { readonly startSec: number; readonly endSec: number };
  readonly recipe?: CreativeRecipe;
  readonly choreography?: TransitionChoreography;
  readonly plan?: TransitionPlan;
  readonly score?: TransitionScoreBreakdown;
  readonly confidence?: number;
  readonly vocalCollisionProb?: number;
  readonly explanation?: readonly string[];
  /** Actions du plan IA conservées pour l'exécution live ou l'audit. */
  readonly actions?: readonly DjAction[];
  readonly isActive: boolean;
  readonly progress: number;
  readonly reason: string;
}

export interface AutoMixConfig {
  readonly enabled: boolean;
  /** Niveau d'exploration créative des transitions IA (0 = prudent, 100 = risqué). */
  readonly transitionRisk: number;
}
