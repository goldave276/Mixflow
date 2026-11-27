import {
  isPlayableSpotifyTrackId,
  startSpotifyPlaybackOnDevice,
  transferSpotifyPlayback,
} from '../spotify/spotifyAuth';
import type { AutoMixConfig, PlaylistTrackItem } from '../types/music';
import {
  ensureFxAudioContext,
  playRiserBuildUp,
  playSubDropImpact,
  playVinylBrake,
} from './djFxSynth';

const SPOTIFY_SDK_URL = 'https://sdk.scdn.co/spotify-player.js';

export type SpotifySdkStatus =
  | 'idle'
  | 'connecting'
  | 'ready'
  | 'premium_required'
  | 'error';

export type SpotifyFadePhase =
  | 'none'
  | 'build_up'
  | 'brake_cut'
  | 'drop_hit'
  | 'fading_out'
  | 'fading_in';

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

export function computeSmartSpotifyCutSec(
  durationSec: number,
  cutBeforeOutro: boolean
): number {
  if (!Number.isFinite(durationSec) || durationSec <= 0) return 0;

  if (!cutBeforeOutro) {
    return Number(Math.max(4, durationSec - 6).toFixed(2));
  }

  if (durationSec >= 75) {
    const rawCut = durationSec * 0.8;
    const minCut = durationSec - 38;
    const maxCut = durationSec - 18;
    const clamped = Math.max(minCut, Math.min(maxCut, rawCut));
    // Aligner sur une grille rythmique approximative de 2s (1 mesure à 120 BPM)
    return Number((Math.round(clamped / 2) * 2).toFixed(2));
  }

  if (durationSec >= 35) {
    return Number((durationSec * 0.78).toFixed(2));
  }

  return Number(Math.max(4, durationSec - 6).toFixed(2));
}

export function computeSpotifyDropEntryMs(
  nextDurationMs: number,
  skipDeadIntro: boolean
): number {
  if (!skipDeadIntro) return 0;
  if (nextDurationMs <= 0 || nextDurationMs >= 90_000) {
    return 15_500;
  }
  if (nextDurationMs >= 45_000) {
    return 8_000;
  }
  return 0;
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
  private connectionGen = 0;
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

    const gen = ++this.connectionGen;
    this.sdkStatus = 'connecting';
    this.errorMsg = null;
    this.emit();

    try {
      await loadSpotifySdkScript();
    } catch (err) {
      if (gen !== this.connectionGen) return;
      this.sdkStatus = 'error';
      this.errorMsg = err instanceof Error ? err.message : 'Erreur chargement SDK Spotify.';
      this.emit();
      return;
    }

    if (gen !== this.connectionGen) return;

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
      if (gen !== this.connectionGen) {
        player.disconnect();
        return;
      }
      this.deviceId = device_id;
      this.sdkStatus = 'ready';
      this.errorMsg = null;
      this.emit();
      const latestToken = this.getTokenFn?.();
      if (latestToken) {
        void transferSpotifyPlayback(latestToken, device_id);
      }
    });

    player.addListener('not_ready', () => {
      if (gen !== this.connectionGen) return;
      this.deviceId = null;
      this.sdkStatus = 'connecting';
      this.emit();
    });

    player.addListener('initialization_error', ({ message }) => {
      if (gen !== this.connectionGen) return;
      this.sdkStatus = 'error';
      this.errorMsg = `Initialisation Spotify impossible : ${message}`;
      this.emit();
    });

    player.addListener('authentication_error', ({ message }) => {
      if (gen !== this.connectionGen) return;
      this.sdkStatus = 'error';
      this.errorMsg = `Authentification lecture Spotify : ${message}`;
      this.emit();
    });

    player.addListener('account_error', () => {
      if (gen !== this.connectionGen) return;
      this.sdkStatus = 'premium_required';
      this.errorMsg = 'Un compte Spotify Premium est requis pour la lecture directe.';
      this.emit();
    });

    player.addListener('playback_error', ({ message }) => {
      if (gen !== this.connectionGen) return;
      this.errorMsg = `Lecture Spotify interrompue : ${message}`;
      this.emit();
    });

    player.addListener('player_state_changed', (state) => {
      if (gen !== this.connectionGen) return;
      this.handleSdkStateChange(state);
    });

    this.player = player;
    const connected = await player.connect();
    if (gen !== this.connectionGen) {
      player.disconnect();
      return;
    }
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
      void ensureFxAudioContext();
      await this.player?.activateElement?.();
      await this.player?.setVolume(1);
      const uris = windowItems.map((it) => `spotify:track:${it.meta.spotifyId}`);
      await startSpotifyPlaybackOnDevice(token, this.deviceId, uris, 0);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Échec lecture Spotify.';
      this.errorMsg = msg;
      if (msg.includes('non prêt') && this.getTokenFn) {
        this.disconnect();
        void this.connect(this.getTokenFn);
      } else {
        this.emit();
      }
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

    void ensureFxAudioContext();
    await this.player.activateElement?.();

    if (this.config.style === 'smooth_fade') {
      this.fadePhase = 'fading_out';
      this.fadeProgress = 0;
      this.fadeStartMs = performance.now();
      this.fadeDurationMs = 2200;
      this.nextFadeInMs = 1400;
      this.manualTriggerPending = true;
    } else {
      this.fadePhase = 'build_up';
      this.fadeProgress = 0;
      this.fadeStartMs = performance.now();
      this.fadeDurationMs = 1600;
      this.manualTriggerPending = true;
      playRiserBuildUp(1.55, 120);
    }
    this.startTick();
    this.emit();
  }

  private async jumpToNextDrop(): Promise<void> {
    const token = this.getTokenFn?.();
    const nextIdx = this.currentIndex + 1;
    const nextWindow =
      nextIdx >= 0 && nextIdx < this.queueItems.length
        ? this.queueItems.slice(nextIdx, nextIdx + 50)
        : [];

    if (token && this.deviceId && nextWindow.length > 0) {
      try {
        const uris = nextWindow.map((it) => `spotify:track:${it.meta.spotifyId}`);
        const dropMs = computeSpotifyDropEntryMs(
          nextWindow[0]?.meta.durationMs ?? 0,
          this.config.skipDeadIntro
        );
        await startSpotifyPlaybackOnDevice(token, this.deviceId, uris, dropMs);
        return;
      } catch {
        // Fallback vers nextTrack si appel direct refusé
      }
    }

    await this.player?.nextTrack();
  }

  private getFadeDurations(): { readonly outSec: number; readonly inSec: number } {
    if (this.config.style === 'smooth_fade') {
      return { outSec: 2.2, inSec: 1.4 };
    }
    return { outSec: 2.3, inSec: 0.45 };
  }

  private startTick(): void {
    if (this.timerId !== null) return;
    this.timerId = window.setInterval(() => {
      this.onTick();
    }, 100);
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

    const isClubStyle = this.config.style !== 'smooth_fade';
    const cutAtSec = isClubStyle
      ? computeSmartSpotifyCutSec(this.durationSec, this.config.cutBeforeOutro)
      : Math.max(4, this.durationSec - 2.2);

    if (
      this.config.enabled &&
      this.fadePhase === 'none' &&
      this.durationSec > 12 &&
      this.nextTitle &&
      this.positionSec >= cutAtSec
    ) {
      this.manualTriggerPending = false;
      this.fadeProgress = 0;
      this.fadeStartMs = now;

      if (isClubStyle) {
        this.fadePhase = 'build_up';
        this.fadeDurationMs = 1900;
        playRiserBuildUp(1.85, 120);
      } else {
        this.fadePhase = 'fading_out';
        this.fadeDurationMs = 2200;
        this.nextFadeInMs = 1400;
      }
    }

    if (this.fadePhase === 'build_up') {
      const progress = Math.min(1, (now - this.fadeStartMs) / Math.max(400, this.fadeDurationMs));
      this.fadeProgress = Number(progress.toFixed(3));
      const energyKeep = progress > 0.85 ? 0.85 : 1;
      if (this.volume !== energyKeep) {
        this.volume = energyKeep;
        void this.player?.setVolume(energyKeep);
      }

      if (progress >= 1) {
        this.fadePhase = 'brake_cut';
        this.fadeProgress = 0;
        this.fadeStartMs = now;
        this.fadeDurationMs = 260;
        this.volume = 0.14;
        void this.player?.setVolume(0.14);
        playVinylBrake(0.26);
        void this.jumpToNextDrop();
      }
    } else if (this.fadePhase === 'brake_cut') {
      const progress = Math.min(1, (now - this.fadeStartMs) / Math.max(150, this.fadeDurationMs));
      this.fadeProgress = Number(progress.toFixed(3));

      if (progress >= 1) {
        this.fadePhase = 'drop_hit';
        this.fadeProgress = 0;
        this.fadeStartMs = now;
        this.fadeDurationMs = 500;
        this.volume = 1;
        this.manualTriggerPending = false;
        void this.player?.setVolume(1);
        playSubDropImpact();
      }
    } else if (this.fadePhase === 'drop_hit') {
      const progress = Math.min(1, (now - this.fadeStartMs) / Math.max(200, this.fadeDurationMs));
      this.fadeProgress = Number(progress.toFixed(3));
      if (progress >= 1) {
        this.fadePhase = 'none';
        this.fadeProgress = 0;
      }
    } else if (this.fadePhase === 'fading_out') {
      const progress = Math.min(1, (now - this.fadeStartMs) / Math.max(500, this.fadeDurationMs));
      this.fadeProgress = Number(progress.toFixed(3));
      const nextVol = computeSpotifyFadeVolume(progress, 'out');
      this.volume = nextVol;
      void this.player?.setVolume(nextVol);

      const remaining = Math.max(0, this.durationSec - this.positionSec);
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
      return 'Spotify Stream · Bot DJ en pause';
    }
    if (this.fadePhase === 'build_up') {
      return `🔥 Build-Up Riser · ${Math.round(this.fadeProgress * 100)}%`;
    }
    if (this.fadePhase === 'brake_cut') {
      return '⚡ Micro-Cut · Wheel-Up !';
    }
    if (this.fadePhase === 'drop_hit') {
      return '💥 DROP 100% !';
    }
    if (this.fadePhase === 'fading_out') {
      return `Fade sortie · ${Math.round(this.fadeProgress * 100)}%`;
    }
    if (this.fadePhase === 'fading_in') {
      return `Fade entrée · ${Math.round(this.fadeProgress * 100)}%`;
    }
    if (this.durationSec > 12 && this.nextTitle) {
      const triggerAt =
        this.config.style !== 'smooth_fade'
          ? computeSmartSpotifyCutSec(this.durationSec, this.config.cutBeforeOutro)
          : Math.max(0, this.durationSec - 2.2);
      const remaining = Math.max(0, Math.round(triggerAt - this.positionSec));
      return `Bot Club prêt · Cut rythmique dans ${remaining}s`;
    }
    return 'Spotify Stream · Prêt';
  }

  public getState(): SpotifyEngineState {
    const { outSec } = this.getFadeDurations();
    const triggerAtSec =
      this.durationSec > 12
        ? this.config.style !== 'smooth_fade'
          ? computeSmartSpotifyCutSec(this.durationSec, this.config.cutBeforeOutro)
          : Number((this.durationSec - outSec).toFixed(2))
        : 0;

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
    this.connectionGen++;
    this.stopTick();
    this.player?.disconnect();
    this.player = null;
    this.deviceId = null;
    this.sdkStatus = 'idle';
    this.emit();
  }
}
