import {
  isPlayableSpotifyTrackId,
  startSpotifyPlaybackOnDevice,
} from '../spotify/spotifyAuth';
import type { AutoMixConfig, PlaylistTrackItem } from '../types/music';

const SPOTIFY_SDK_URL = 'https://sdk.scdn.co/spotify-player.js';

export type SpotifySdkStatus =
  | 'idle'
  | 'connecting'
  | 'ready'
  | 'premium_required'
  | 'error';

export type SpotifyFadePhase = 'none' | 'fading_out' | 'fading_in';

export interface SpotifyEngineState {
  readonly sdkStatus: SpotifySdkStatus;
  readonly deviceId: string | null;
  readonly isPlaying: boolean;
  readonly currentTrackId: string | null;
  readonly currentItemId: string | null;
  readonly currentIndex: number;
  readonly queueCount: number;
  readonly title?: string;
  readonly artist?: string;
  readonly nextTitle?: string;
  readonly nextArtist?: string;
  readonly positionSec: number;
  readonly durationSec: number;
  readonly volume: number;
  readonly fadePhase: SpotifyFadePhase;
  readonly fadeProgress: number;
  readonly fadeDurationSec: number;
  readonly triggerAtSec: number;
  readonly botStatusLabel: string;
  readonly error: string | null;
}

interface SpotifySdkTrack {
  readonly id?: string | null;
  readonly name?: string;
  readonly artists?: readonly { readonly name?: string }[];
  readonly linked_from?: { readonly id?: string | null };
}

interface SpotifySdkState {
  readonly paused: boolean;
  readonly position: number;
  readonly duration: number;
  readonly track_window?: {
    readonly current_track?: SpotifySdkTrack | null;
    readonly next_tracks?: readonly SpotifySdkTrack[];
  };
}

interface SpotifySdkPlayer {
  connect(): Promise<boolean>;
  disconnect(): void;
  activateElement?: () => Promise<void>;
  togglePlay(): Promise<void>;
  pause(): Promise<void>;
  resume(): Promise<void>;
  seek(positionMs: number): Promise<void>;
  previousTrack(): Promise<void>;
  nextTrack(): Promise<void>;
  setVolume(volume: number): Promise<void>;
  addListener(event: 'ready', cb: (data: { readonly device_id: string }) => void): void;
  addListener(event: 'not_ready', cb: (data: { readonly device_id: string }) => void): void;
  addListener(
    event: 'player_state_changed',
    cb: (state: SpotifySdkState | null) => void
  ): void;
  addListener(
    event: 'initialization_error' | 'authentication_error' | 'account_error' | 'playback_error',
    cb: (data: { readonly message: string }) => void
  ): void;
}

interface SpotifySdkNamespace {
  readonly Player: new (options: {
    readonly name: string;
    readonly getOAuthToken: (cb: (token: string) => void) => void;
    readonly volume?: number;
  }) => SpotifySdkPlayer;
}

interface SpotifyWindow extends Window {
  Spotify?: SpotifySdkNamespace;
  onSpotifyWebPlaybackSDKReady?: () => void;
}

let sdkLoadPromise: Promise<void> | null = null;

function loadSpotifySdkScript(): Promise<void> {
  const win = window as SpotifyWindow;
  if (win.Spotify) {
    return Promise.resolve();
  }
  if (sdkLoadPromise) {
    return sdkLoadPromise;
  }

  sdkLoadPromise = new Promise<void>((resolve, reject) => {
    const previousReady = win.onSpotifyWebPlaybackSDKReady;
    win.onSpotifyWebPlaybackSDKReady = () => {
      previousReady?.();
      resolve();
    };

    const existing = document.querySelector<HTMLScriptElement>(
      `script[src="${SPOTIFY_SDK_URL}"]`
    );
    if (existing) {
      return;
    }

    const script = document.createElement('script');
    script.src = SPOTIFY_SDK_URL;
    script.async = true;
    script.onerror = () => {
      sdkLoadPromise = null;
      reject(new Error('Impossible de charger le SDK Spotify (vérifie ta connexion).'));
    };
    document.body.appendChild(script);
  });

  return sdkLoadPromise;
}

export function computeSpotifyFadeVolume(
  rawProgress: number,
  phase: 'out' | 'in',
  minVolume = 0.06
): number {
  const p = Math.max(0, Math.min(1, rawProgress));
  const floor = Math.max(0, Math.min(0.5, minVolume));
  const curve = 0.5 - 0.5 * Math.cos(p * Math.PI);

  if (phase === 'out') {
    return Number((1 - curve * (1 - floor)).toFixed(4));
  }
  return Number((floor + curve * (1 - floor)).toFixed(4));
}

type SpotifyListener = (state: SpotifyEngineState) => void;

export class SpotifyPlayerEngine {
  private player: SpotifySdkPlayer | null = null;
  private getTokenFn: (() => string | null) | null = null;
  private config: AutoMixConfig;

  private sdkStatus: SpotifySdkStatus = 'idle';
  private deviceId: string | null = null;
  private isPlaying = false;
  private currentTrackId: string | null = null;
  private currentItemId: string | null = null;
  private title: string | undefined;
  private artist: string | undefined;
  private nextTitle: string | undefined;
  private nextArtist: string | undefined;

  private queueItems: readonly PlaylistTrackItem[] = [];
  private currentIndex = -1;

  private positionSec = 0;
  private durationSec = 0;
  private lastSdkSyncMs = 0;
  private volume = 1;

  private fadePhase: SpotifyFadePhase = 'none';
  private fadeProgress = 0;
  private fadeStartMs = 0;
  private fadeDurationMs = 4000;
  private nextFadeInMs = 2500;
  private manualTriggerPending = false;

  private errorMsg: string | null = null;
  private timerId: number | null = null;
  private readonly listeners = new Set<SpotifyListener>();

  constructor(initialConfig: AutoMixConfig) {
    this.config = initialConfig;
  }

  public setConfig(config: AutoMixConfig): void {
    this.config = config;
    this.emit();
  }

  public async connect(getToken: () => string | null): Promise<void> {
    this.getTokenFn = getToken;
    if (this.player && (this.sdkStatus === 'ready' || this.sdkStatus === 'connecting')) {
      return;
    }

    const token = getToken();
    if (!token) return;

    this.sdkStatus = 'connecting';
    this.errorMsg = null;
    this.emit();

    try {
      await loadSpotifySdkScript();
    } catch (err) {
      this.sdkStatus = 'error';
      this.errorMsg = err instanceof Error ? err.message : 'Erreur chargement SDK Spotify.';
      this.emit();
      return;
    }

    const win = window as SpotifyWindow;
    if (!win.Spotify) {
      this.sdkStatus = 'error';
      this.errorMsg = 'Spotify Web Playback SDK indisponible.';
      this.emit();
      return;
    }

    const player = new win.Spotify.Player({
      name: 'MixFlow Club Web',
      getOAuthToken: (cb) => {
        const latest = this.getTokenFn?.();
        if (latest) {
          cb(latest);
        }
      },
      volume: 1,
    });

    player.addListener('ready', ({ device_id }) => {
      this.deviceId = device_id;
      this.sdkStatus = 'ready';
      this.errorMsg = null;
      this.emit();
    });

    player.addListener('not_ready', () => {
      this.deviceId = null;
      this.sdkStatus = 'connecting';
      this.emit();
    });

    player.addListener('initialization_error', ({ message }) => {
      this.sdkStatus = 'error';
      this.errorMsg = `Initialisation Spotify impossible : ${message}`;
      this.emit();
    });

    player.addListener('authentication_error', ({ message }) => {
      this.sdkStatus = 'error';
      this.errorMsg = `Authentification lecture Spotify : ${message}`;
      this.emit();
    });

    player.addListener('account_error', () => {
      this.sdkStatus = 'premium_required';
      this.errorMsg = 'Un compte Spotify Premium est requis pour la lecture directe.';
      this.emit();
    });

    player.addListener('playback_error', ({ message }) => {
      this.errorMsg = `Lecture Spotify interrompue : ${message}`;
      this.emit();
    });

    player.addListener('player_state_changed', (state) => {
      this.handleSdkStateChange(state);
    });

    this.player = player;
    const connected = await player.connect();
    if (!connected) {
      this.sdkStatus = 'error';
      this.errorMsg = 'Connexion au lecteur web Spotify refusée.';
      this.emit();
    }
  }

  private handleSdkStateChange(state: SpotifySdkState | null): void {
    if (!state) return;

    this.isPlaying = !state.paused;
    this.positionSec = Number((state.position / 1000).toFixed(2));
    this.durationSec = Number((state.duration / 1000).toFixed(2));
    this.lastSdkSyncMs = performance.now();

    const current = state.track_window?.current_track;
    const resolvedTrackId = current?.linked_from?.id ?? current?.id ?? null;

    if (resolvedTrackId && resolvedTrackId !== this.currentTrackId && this.fadePhase === 'fading_out') {
      // Le changement de piste vient d'avoir lieu : lancer la remontée douce
      this.fadePhase = 'fading_in';
      this.fadeProgress = 0;
      this.fadeStartMs = performance.now();
      this.fadeDurationMs = this.nextFadeInMs;
      this.manualTriggerPending = false;
    }

    this.currentTrackId = resolvedTrackId;
    this.title = current?.name ?? this.title;
    const artistsList = (current?.artists ?? [])
      .map((a) => a.name ?? '')
      .filter((n) => n.length > 0);
    if (artistsList.length > 0) {
      this.artist = artistsList.join(', ');
    }

    if (resolvedTrackId) {
      const idx = this.queueItems.findIndex(
        (item) => item.meta.spotifyId === resolvedTrackId
      );
      if (idx !== -1) {
        this.currentIndex = idx;
        this.currentItemId = this.queueItems[idx]?.itemId ?? null;
      }
    }

    const nextSdk = state.track_window?.next_tracks?.[0];
    if (nextSdk?.name) {
      this.nextTitle = nextSdk.name;
      this.nextArtist = (nextSdk.artists ?? [])
        .map((a) => a.name ?? '')
        .filter((n) => n.length > 0)
        .join(', ');
    } else if (this.currentIndex >= 0 && this.currentIndex + 1 < this.queueItems.length) {
      const nextQueue = this.queueItems[this.currentIndex + 1];
      this.nextTitle = nextQueue?.meta.title;
      this.nextArtist = nextQueue?.meta.artists.join(', ');
    } else {
      this.nextTitle = undefined;
      this.nextArtist = undefined;
    }

    if (this.isPlaying) {
      this.startTick();
    } else {
      this.stopTick();
    }

    this.emit();
  }

  public async playPlaylistFromIndex(
    items: readonly PlaylistTrackItem[],
    startIndex: number
  ): Promise<void> {
    const token = this.getTokenFn?.();
    if (!token) {
      this.errorMsg = 'Session Spotify expirée. Reconnecte-toi.';
      this.emit();
      return;
    }

    if (!this.deviceId || this.sdkStatus !== 'ready') {
      this.errorMsg =
        this.sdkStatus === 'premium_required'
          ? 'Compte Spotify Premium requis pour lire les pistes directement.'
          : 'Lecteur Spotify en cours de connexion… réessaie dans un instant.';
      this.emit();
      return;
    }

    const playableItems = items.filter((it) =>
      isPlayableSpotifyTrackId(it.meta.spotifyId)
    );
    const targetItem = items[startIndex];
    const startPlayableIdx = targetItem
      ? playableItems.findIndex((it) => it.itemId === targetItem.itemId)
      : 0;
    const safeStart = startPlayableIdx >= 0 ? startPlayableIdx : 0;
    const windowItems = playableItems.slice(safeStart, safeStart + 50);

    if (windowItems.length === 0) {
      this.errorMsg = 'Aucune piste Spotify lisible dans cette sélection.';
      this.emit();
      return;
    }

    this.queueItems = playableItems;
    this.currentIndex = safeStart;
    this.currentItemId = windowItems[0]?.itemId ?? null;
    this.currentTrackId = windowItems[0]?.meta.spotifyId ?? null;
    this.title = windowItems[0]?.meta.title;
    this.artist = windowItems[0]?.meta.artists.join(', ');
    this.fadePhase = 'none';
    this.fadeProgress = 0;
    this.volume = 1;
    this.errorMsg = null;
    this.emit();

    try {
      await this.player?.activateElement?.();
      await this.player?.setVolume(1);
      const uris = windowItems.map((it) => `spotify:track:${it.meta.spotifyId}`);
      await startSpotifyPlaybackOnDevice(token, this.deviceId, uris);
    } catch (err) {
      this.errorMsg = err instanceof Error ? err.message : 'Échec lecture Spotify.';
      this.emit();
    }
  }

  public async togglePlayPause(): Promise<void> {
    if (!this.player) return;
    await this.player.activateElement?.();
    await this.player.togglePlay();
  }

  public async pause(): Promise<void> {
    if (!this.player || !this.isPlaying) return;
    this.stopTick();
    this.fadePhase = 'none';
    this.volume = 1;
    await this.player.setVolume(1);
    await this.player.pause();
  }

  public async seek(timeSec: number): Promise<void> {
    if (!this.player) return;
    const ms = Math.max(0, Math.round(timeSec * 1000));
    await this.player.seek(ms);
    this.positionSec = timeSec;
    this.lastSdkSyncMs = performance.now();
    this.emit();
  }

  public async skipNext(): Promise<void> {
    if (!this.player) return;
    this.fadePhase = 'none';
    this.volume = 1;
    await this.player.setVolume(1);
    await this.player.nextTrack();
  }

  public async skipPrevious(): Promise<void> {
    if (!this.player) return;
    this.fadePhase = 'none';
    this.volume = 1;
    await this.player.setVolume(1);
    await this.player.previousTrack();
  }

  public async triggerTransitionNow(): Promise<void> {
    if (!this.player || !this.isPlaying || this.fadePhase !== 'none') return;
    if (!this.nextTitle) return;

    this.fadePhase = 'fading_out';
    this.fadeProgress = 0;
    this.fadeStartMs = performance.now();
    this.fadeDurationMs = 3000;
    this.nextFadeInMs = 2200;
    this.manualTriggerPending = true;
    this.startTick();
    this.emit();
  }

  private getFadeDurations(): { readonly outSec: number; readonly inSec: number } {
    const outSec = Math.min(6, Math.max(2.5, this.config.transitionDurationSec * 0.45));
    const inSec = Math.min(3.5, Math.max(1.5, this.config.transitionDurationSec * 0.25));
    return { outSec, inSec };
  }

  private startTick(): void {
    if (this.timerId !== null) return;
    this.timerId = window.setInterval(() => {
      this.onTick();
    }, 150);
  }

  private stopTick(): void {
    if (this.timerId !== null) {
      clearInterval(this.timerId);
      this.timerId = null;
    }
  }

  private onTick(): void {
    if (!this.isPlaying) {
      this.stopTick();
      return;
    }

    const now = performance.now();
    if (this.lastSdkSyncMs > 0 && this.durationSec > 0) {
      const delta = (now - this.lastSdkSyncMs) / 1000;
      this.lastSdkSyncMs = now;
      this.positionSec = Math.min(this.durationSec, this.positionSec + delta);
    }

    const { outSec, inSec } = this.getFadeDurations();
    const remaining = Math.max(0, this.durationSec - this.positionSec);

    if (
      this.config.enabled &&
      this.fadePhase === 'none' &&
      this.durationSec > 12 &&
      this.nextTitle &&
      remaining <= outSec &&
      remaining > 0.4
    ) {
      this.fadePhase = 'fading_out';
      this.fadeProgress = 0;
      this.fadeStartMs = now;
      this.fadeDurationMs = outSec * 1000;
      this.nextFadeInMs = inSec * 1000;
      this.manualTriggerPending = false;
    }

    if (this.fadePhase === 'fading_out') {
      const progress = Math.min(1, (now - this.fadeStartMs) / Math.max(500, this.fadeDurationMs));
      this.fadeProgress = Number(progress.toFixed(3));
      const nextVol = computeSpotifyFadeVolume(progress, 'out');
      this.volume = nextVol;
      void this.player?.setVolume(nextVol);

      if (progress >= 1 || (!this.manualTriggerPending && remaining <= 0.35)) {
        this.fadePhase = 'fading_in';
        this.fadeProgress = 0;
        this.fadeStartMs = now;
        this.fadeDurationMs = this.nextFadeInMs;
        this.manualTriggerPending = false;
        void this.player?.nextTrack();
      }
    } else if (this.fadePhase === 'fading_in') {
      const progress = Math.min(1, (now - this.fadeStartMs) / Math.max(500, this.fadeDurationMs));
      this.fadeProgress = Number(progress.toFixed(3));
      const nextVol = computeSpotifyFadeVolume(progress, 'in');
      this.volume = nextVol;
      void this.player?.setVolume(nextVol);

      if (progress >= 1) {
        this.fadePhase = 'none';
        this.fadeProgress = 0;
        this.volume = 1;
        void this.player?.setVolume(1);
      }
    }

    this.emit();
  }

  private buildBotStatusLabel(): string {
    if (this.sdkStatus === 'premium_required') {
      return 'Compte Spotify Premium requis';
    }
    if (this.sdkStatus === 'connecting') {
      return 'Connexion lecteur Spotify Web…';
    }
    if (!this.config.enabled) {
      return 'Spotify Stream · Bot Auto-Fade en pause';
    }
    if (this.fadePhase === 'fading_out') {
      return `Auto-Fade sortie · ${Math.round(this.fadeProgress * 100)}%`;
    }
    if (this.fadePhase === 'fading_in') {
      return `Auto-Fade entrée · ${Math.round(this.fadeProgress * 100)}%`;
    }
    if (this.durationSec > 12 && this.nextTitle) {
      const { outSec } = this.getFadeDurations();
      const triggerAt = Math.max(0, this.durationSec - outSec);
      const remaining = Math.max(0, Math.round(triggerAt - this.positionSec));
      return `Bot Auto-Fade prêt · Fondu dans ${remaining}s`;
    }
    return 'Spotify Stream · Prêt';
  }

  public getState(): SpotifyEngineState {
    const { outSec } = this.getFadeDurations();
    const triggerAtSec =
      this.durationSec > 12 ? Number((this.durationSec - outSec).toFixed(2)) : 0;

    return {
      sdkStatus: this.sdkStatus,
      deviceId: this.deviceId,
      isPlaying: this.isPlaying,
      currentTrackId: this.currentTrackId,
      currentItemId: this.currentItemId,
      currentIndex: this.currentIndex,
      queueCount: this.queueItems.length,
      title: this.title,
      artist: this.artist,
      nextTitle: this.nextTitle,
      nextArtist: this.nextArtist,
      positionSec: Number(this.positionSec.toFixed(2)),
      durationSec: Number(this.durationSec.toFixed(2)),
      volume: this.volume,
      fadePhase: this.fadePhase,
      fadeProgress: this.fadeProgress,
      fadeDurationSec: outSec,
      triggerAtSec,
      botStatusLabel: this.buildBotStatusLabel(),
      error: this.errorMsg,
    };
  }

  public subscribe(listener: SpotifyListener): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const snapshot = this.getState();
    for (const listener of this.listeners) {
      listener(snapshot);
    }
  }

  public disconnect(): void {
    this.stopTick();
    this.player?.disconnect();
    this.player = null;
    this.deviceId = null;
    this.sdkStatus = 'idle';
    this.listeners.clear();
  }
}
