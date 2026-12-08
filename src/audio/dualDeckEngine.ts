import { readAudioBlob } from '../storage/opfsStore';
import type {
  AutoMixConfig,
  AutoStrategy,
  BotTransitionPlan,
  DeckId,
  DeckSnapshot,
  LocalAudioAsset,
} from '../types/music';
import {
  buildTransitionPlan,
  computeBeatAlignedEntrySec,
  computeEchoDelaySec,
  computePhaseLockRate,
  computeTempoBridgeRates,
  computeTempoRampRates,
  computeTransitionCurves,
  getDeferredIncomingStartProgress,
} from './autoMixBot';
import { createStudioReverbBuffer } from './engine/dsp/reverbIr';
import {
  buildPlaybackOrder,
  generateRandomSeed,
  resolveNextIndex,
  resolvePreviousIndex,
  type RepeatMode,
} from './queueOrder';
import {
  clampVolume,
  DEFAULT_PLAYBACK_PREFS,
  type PlaybackPrefs,
} from '../storage/playbackPrefs';
import {
  clampDjFx,
  DEFAULT_DJ_FX,
  resolveFilterFrequencies,
  type DjFxState,
} from './djFx';
import {
  extractTransitionContext,
  type CompletedTransitionContext,
} from './engine/ai/feedbackDataset';
import {
  toBotTransitionPlan,
  type TransitionPlanContract,
} from './ai/transitionPlanContract';

export interface QueueEntry {
  readonly itemId: string;
  readonly title: string;
  readonly artist: string;
  readonly asset: LocalAudioAsset;
}

export interface StemsBridgePayload {
  readonly fromItemId: string;
  readonly toItemId: string;
  readonly wavUrl: string;
  readonly startASec: number;
  readonly resumeBSec: number;
  readonly durationSec: number;
}

export interface EngineState {
  readonly activeDeck: DeckId;
  readonly queue: readonly QueueEntry[];
  readonly currentIndex: number;
  /** Index de queue du vrai morceau suivant (tient compte de Shuffle et Repeat). */
  readonly nextIndex: number;
  /** Index de queue du morceau après `nextIndex` (pour pré-calcul anticipé B -> C). */
  readonly followingIndex: number;
  readonly decks: {
    readonly A: DeckSnapshot;
    readonly B: DeckSnapshot;
  };
  readonly transition: BotTransitionPlan | null;
  readonly botStatusLabel: string;
  readonly isPreloadingNext: boolean;
  readonly error: string | null;
  /** Volume utilisateur linéaire 0..1 (appliqué en loi quadratique). */
  readonly masterVolume: number;
  readonly shuffle: boolean;
  readonly repeat: RepeatMode;
  readonly userFx: DjFxState;
  readonly lastCompletedTransition: CompletedTransitionContext | null;
  readonly nextForceSafe: boolean;
  readonly nextLockedStrategy: AutoStrategy | null;
  readonly stemsBridgeReady: boolean;
}

interface InternalDeck {
  readonly deckId: DeckId;
  audio: HTMLAudioElement;
  sourceNode: MediaElementAudioSourceNode | null;
  trimGain: GainNode | null;
  lowShelf: BiquadFilterNode | null;
  midPeak: BiquadFilterNode | null;
  highShelf: BiquadFilterNode | null;
  sweepFilter: BiquadFilterNode | null;
  lpfFilter: BiquadFilterNode | null;
  gainNode: GainNode | null;
  echoSendGain: GainNode | null;
  delayNode: DelayNode | null;
  echoFeedbackGain: GainNode | null;
  echoLpf: BiquadFilterNode | null;
  echoWetGain: GainNode | null;
  reverbSendGain: GainNode | null;
  objectUrl: string | null;
  entry: QueueEntry | null;
  state: DeckSnapshot['state'];
  error?: string;
}

type EngineListener = (state: EngineState) => void;

interface AudioWithWebkitPitch extends HTMLAudioElement {
  webkitPreservesPitch?: boolean;
}

function setPitchPreservation(audio: HTMLAudioElement, enabled: boolean): void {
  if ('preservesPitch' in audio) {
    audio.preservesPitch = enabled;
  }
  const webkitAudio = audio as AudioWithWebkitPitch;
  if ('webkitPreservesPitch' in webkitAudio) {
    webkitAudio.webkitPreservesPitch = enabled;
  }
}

function emptyDeckSnapshot(deckId: DeckId): DeckSnapshot {
  return {
    deckId,
    state: 'empty',
    currentTimeSec: 0,
    durationSec: 0,
    playbackRate: 1,
    gain: 1,
    echoSend: 0,
    filterHz: 25,
    lowDb: 0,
    midDb: 0,
    highDb: 0,
  };
}

function createInternalDeck(deckId: DeckId): InternalDeck {
  const audio = new Audio();
  audio.crossOrigin = 'anonymous';
  audio.preload = 'auto';
  setPitchPreservation(audio, true);

  return {
    deckId,
    audio,
    sourceNode: null,
    trimGain: null,
    lowShelf: null,
    midPeak: null,
    highShelf: null,
    sweepFilter: null,
    lpfFilter: null,
    gainNode: null,
    echoSendGain: null,
    delayNode: null,
    echoFeedbackGain: null,
    echoLpf: null,
    echoWetGain: null,
    reverbSendGain: null,
    objectUrl: null,
    entry: null,
    state: 'empty',
  };
}

export class DualDeckEngine {
  private ctx: AudioContext | null = null;
  private masterCompressor: DynamicsCompressorNode | null = null;
  private masterLimiter: DynamicsCompressorNode | null = null;
  private masterAnalyser: AnalyserNode | null = null;
  private masterGain: GainNode | null = null;
  private sharedReverbConvolver: ConvolverNode | null = null;
  private sharedNoiseBuffer: AudioBuffer | null = null;
  private riserFilter: BiquadFilterNode | null = null;
  private riserGainNode: GainNode | null = null;
  private activeRiserSource: AudioBufferSourceNode | null = null;
  private subImpactFired = false;

  private masterVolume: number;
  private shuffle: boolean;
  private repeat: RepeatMode;
  private shuffleSeed: number;
  private sessionSeed: number = generateRandomSeed();
  private playbackOrder: readonly number[] = [];
  private transitionToIndex = -1;
  /** Incrémenté à chaque stop/lecture forcée pour invalider les transitions en vol. */
  private playbackEpoch = 0;
  private userFx: DjFxState = DEFAULT_DJ_FX;

  private readonly deckA: InternalDeck = createInternalDeck('A');
  private readonly deckB: InternalDeck = createInternalDeck('B');
  private activeDeckId: DeckId = 'A';

  private queue: readonly QueueEntry[] = [];
  private currentIndex = -1;
  private preloadedNextIndex = -1;
  private isPreloadingNext = false;

  private config: AutoMixConfig;
  private plannedTransition: BotTransitionPlan | null = null;
  private authoritativePlan: {
    readonly fromItemId: string;
    readonly toItemId: string;
    readonly plan: BotTransitionPlan;
  } | null = null;
  private lastCompletedTransition: CompletedTransitionContext | null = null;
  private recentStrategies: AutoStrategy[] = [];
  private recentChoreographies: (readonly number[])[] = [];
  private nextForceSafe = false;
  private nextLockedStrategy: AutoStrategy | null = null;
  private transitionExpectedFromBaseSec = 0;
  private stutterAnchorSec: number | null = null;
  private transitionSeq = 0;
  private transitionStartCtxTime = 0;
  private transitionPausedAtCtxTime: number | null = null;
  private transitionActive = false;
  private transitionIncomingStarted = false;
  private transitionIncomingStarting = false;
  private isStartingTransition = false;
  private preloadPromise: Promise<void> | null = null;
  private errorMsg: string | null = null;
  private stemsBridge: {
    readonly fromItemId: string;
    readonly toItemId: string;
    readonly buffer: AudioBuffer;
    readonly startASec: number;
    readonly resumeBSec: number;
    readonly durationSec: number;
  } | null = null;
  private stemsBridgeSource: AudioBufferSourceNode | null = null;
  private stemsBridgeGain: GainNode | null = null;
  private stemsBridgeActive = false;
  private stemsBridgeHandedOffB = false;
  private stemsBridgePreStartedB = false;
  private stemsBridgeHandoffCtxTime = 0;
  private stemsBridgeRate = 1;
  private postBridgeRateGlide: {
    readonly deckId: DeckId;
    readonly fromRate: number;
    readonly startCtxTime: number;
    readonly durationSec: number;
  } | null = null;

  private rafId: number | null = null;
  private lastEmitMs = 0;
  private readonly listeners = new Set<EngineListener>();

  constructor(
    initialConfig: AutoMixConfig,
    initialPlayback: PlaybackPrefs = DEFAULT_PLAYBACK_PREFS
  ) {
    this.config = initialConfig;
    this.masterVolume = clampVolume(initialPlayback.volume);
    this.shuffle = initialPlayback.shuffle;
    this.repeat = initialPlayback.repeat;
    this.shuffleSeed = initialPlayback.shuffleSeed;
    this.bindDeckEvents(this.deckA);
    this.bindDeckEvents(this.deckB);
    this.setupMediaSessionHandlers();
  }

  private getDeck(deckId: DeckId): InternalDeck {
    return deckId === 'A' ? this.deckA : this.deckB;
  }

  private getOtherDeckId(deckId: DeckId): DeckId {
    return deckId === 'A' ? 'B' : 'A';
  }

  private bindDeckEvents(deck: InternalDeck): void {
    deck.audio.addEventListener('ended', () => {
      if (this.transitionActive && this.plannedTransition?.fromDeck === deck.deckId) {
        return;
      }
      if (
        deck.deckId === this.activeDeckId &&
        !this.transitionActive &&
        !this.isStartingTransition
      ) {
        void this.handleTrackEnded();
      }
    });

    deck.audio.addEventListener('error', () => {
      deck.state = 'error';
      deck.error = 'Impossible de lire ce fichier audio.';
      this.emitState(true);
    });
  }

  private setupMediaSessionHandlers(): void {
    if (typeof navigator === 'undefined' || !('mediaSession' in navigator)) {
      return;
    }
    try {
      navigator.mediaSession.setActionHandler('play', () => {
        void this.togglePlayPause();
      });
      navigator.mediaSession.setActionHandler('pause', () => {
        void this.togglePlayPause();
      });
      navigator.mediaSession.setActionHandler('nexttrack', () => {
        void this.skipNext();
      });
      navigator.mediaSession.setActionHandler('previoustrack', () => {
        void this.skipPrevious();
      });
    } catch {
      // Certains navigateurs mobiles ne supportent pas tous les handlers
    }
  }

  private updateMediaSessionMetadata(entry: QueueEntry | null): void {
    if (typeof navigator === 'undefined' || !('mediaSession' in navigator)) {
      return;
    }
    if (!entry || typeof MediaMetadata === 'undefined') {
      return;
    }
    try {
      navigator.mediaSession.metadata = new MediaMetadata({
        title: entry.title,
        artist: entry.artist,
      });
    } catch {
      // Ignorer
    }
  }

  private async ensureAudioGraph(): Promise<AudioContext> {
    if (this.ctx && this.ctx.state === 'closed') {
      this.ctx = null;
      this.masterCompressor = null;
      this.masterLimiter = null;
      this.masterAnalyser = null;
      this.masterGain = null;
      this.sharedReverbConvolver = null;
      this.sharedNoiseBuffer = null;
      this.riserFilter = null;
      this.riserGainNode = null;
      this.activeRiserSource = null;
      this.subImpactFired = false;
      this.resetDeckAudioNodes(this.deckA);
      this.resetDeckAudioNodes(this.deckB);
    }

    if (!this.ctx) {
      const AudioCtx = window.AudioContext;
      this.ctx = new AudioCtx();

      const compressor = this.ctx.createDynamicsCompressor();
      compressor.threshold.value = -10;
      compressor.knee.value = 18;
      compressor.ratio.value = 4;
      compressor.attack.value = 0.005;
      compressor.release.value = 0.2;

      const limiter = this.ctx.createDynamicsCompressor();
      limiter.threshold.value = -2;
      limiter.knee.value = 3;
      limiter.ratio.value = 12;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.12;

      const analyser = this.ctx.createAnalyser();
      analyser.fftSize = 128;
      analyser.smoothingTimeConstant = 0.8;

      const convolver = this.ctx.createConvolver();
      convolver.buffer = createStudioReverbBuffer(this.ctx, 2.4);
      convolver.connect(compressor);

      // Chaîne légère Noise Riser passe-bande pour les transitions d'impact (zéro fichier externe)
      const noiseLen = Math.max(1024, Math.floor(this.ctx.sampleRate * 2));
      const noiseBuf = this.ctx.createBuffer(1, noiseLen, this.ctx.sampleRate);
      const noiseData = noiseBuf.getChannelData(0);
      let seed = 0x517cc1b7;
      for (let i = 0; i < noiseLen; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        noiseData[i] = (seed / 0xffffffff) * 2 - 1;
      }
      const riserFilter = this.ctx.createBiquadFilter();
      riserFilter.type = 'bandpass';
      riserFilter.frequency.value = 400;
      riserFilter.Q.value = 2.2;
      const riserGain = this.ctx.createGain();
      riserGain.gain.value = 0;
      riserFilter.connect(riserGain);
      riserGain.connect(compressor);

      // Volume utilisateur après l'analyser : le spectre reste lisible même à bas volume.
      const masterGain = this.ctx.createGain();
      masterGain.gain.value = this.masterVolume * this.masterVolume;

      compressor.connect(limiter);
      limiter.connect(analyser);
      analyser.connect(masterGain);
      masterGain.connect(this.ctx.destination);

      this.masterCompressor = compressor;
      this.masterLimiter = limiter;
      this.masterAnalyser = analyser;
      this.masterGain = masterGain;
      this.sharedReverbConvolver = convolver;
      this.sharedNoiseBuffer = noiseBuf;
      this.riserFilter = riserFilter;
      this.riserGainNode = riserGain;

      this.wireDeckNodes(this.deckA, this.ctx, compressor);
      this.wireDeckNodes(this.deckB, this.ctx, compressor);
    }

    if (this.ctx.state === 'suspended') {
      await this.ctx.resume();
    }
    return this.ctx;
  }

  private wireDeckNodes(
    deck: InternalDeck,
    ctx: AudioContext,
    destination: AudioNode
  ): void {
    if (deck.sourceNode) return;

    const source = ctx.createMediaElementSource(deck.audio);
    const trimGain = ctx.createGain();
    trimGain.gain.value = 1;

    const lowShelf = ctx.createBiquadFilter();
    lowShelf.type = 'lowshelf';
    lowShelf.frequency.value = 240;

    const midPeak = ctx.createBiquadFilter();
    midPeak.type = 'peaking';
    midPeak.frequency.value = 1600;
    midPeak.Q.value = 0.8;

    const highShelf = ctx.createBiquadFilter();
    highShelf.type = 'highshelf';
    highShelf.frequency.value = 4200;

    const sweepFilter = ctx.createBiquadFilter();
    sweepFilter.type = 'highpass';
    sweepFilter.frequency.value = 20;
    sweepFilter.Q.value = 0.707;

    const lpfFilter = ctx.createBiquadFilter();
    lpfFilter.type = 'lowpass';
    lpfFilter.frequency.value = 20000;
    lpfFilter.Q.value = 0.707;

    const gainNode = ctx.createGain();
    gainNode.gain.value = deck.deckId === this.activeDeckId ? 1 : 0;

    // Bus Send Echo-Out synchronisé au BPM
    const echoSendGain = ctx.createGain();
    echoSendGain.gain.value = 0;

    const delayNode = ctx.createDelay(1.5);
    delayNode.delayTime.value = 0.25;

    const echoLpf = ctx.createBiquadFilter();
    echoLpf.type = 'lowpass';
    echoLpf.frequency.value = 6500;
    echoLpf.Q.value = 0.7;

    const echoFeedbackGain = ctx.createGain();
    echoFeedbackGain.gain.value = 0.42;

    const echoWetGain = ctx.createGain();
    echoWetGain.gain.value = 1.15;

    // Bus Send Reverb Tail
    const reverbSendGain = ctx.createGain();
    reverbSendGain.gain.value = 0;

    source.connect(trimGain);
    trimGain.connect(lowShelf);
    lowShelf.connect(midPeak);
    midPeak.connect(highShelf);
    highShelf.connect(sweepFilter);
    sweepFilter.connect(lpfFilter);

    // Branche Dry
    lpfFilter.connect(gainNode);
    gainNode.connect(destination);

    // Branche Send Echo-Out
    lpfFilter.connect(echoSendGain);
    echoSendGain.connect(delayNode);
    delayNode.connect(echoLpf);
    echoLpf.connect(echoWetGain);
    echoWetGain.connect(destination);
    echoLpf.connect(echoFeedbackGain);
    echoFeedbackGain.connect(delayNode);

    // Branche Send Reverb Tail
    if (this.sharedReverbConvolver) {
      lpfFilter.connect(reverbSendGain);
      reverbSendGain.connect(this.sharedReverbConvolver);
    }

    deck.sourceNode = source;
    deck.trimGain = trimGain;
    deck.lowShelf = lowShelf;
    deck.midPeak = midPeak;
    deck.highShelf = highShelf;
    deck.sweepFilter = sweepFilter;
    deck.lpfFilter = lpfFilter;
    deck.gainNode = gainNode;
    deck.echoSendGain = echoSendGain;
    deck.delayNode = delayNode;
    deck.echoFeedbackGain = echoFeedbackGain;
    deck.echoLpf = echoLpf;
    deck.echoWetGain = echoWetGain;
    deck.reverbSendGain = reverbSendGain;
  }

  private resetDeckProcessing(deck: InternalDeck, targetGain: number): void {
    const now = this.ctx?.currentTime ?? 0;
    const targetTrim = deck.entry?.asset.analysis?.mir?.loudness.recommendedTrimGain ?? 1;
    if (deck.trimGain && this.ctx) {
      deck.trimGain.gain.setTargetAtTime(targetTrim, now, 0.03);
    }
    if (deck.gainNode && this.ctx) {
      deck.gainNode.gain.setTargetAtTime(targetGain, now, 0.02);
    }
    if (deck.lowShelf && this.ctx) {
      deck.lowShelf.gain.setTargetAtTime(0, now, 0.02);
    }
    if (deck.midPeak && this.ctx) {
      deck.midPeak.gain.setTargetAtTime(0, now, 0.02);
    }
    if (deck.highShelf && this.ctx) {
      deck.highShelf.gain.setTargetAtTime(0, now, 0.02);
    }
    if (deck.sweepFilter && this.ctx) {
      deck.sweepFilter.frequency.setTargetAtTime(20, now, 0.02);
      deck.sweepFilter.Q.setTargetAtTime(0.707, now, 0.02);
    }
    if (deck.lpfFilter && this.ctx) {
      deck.lpfFilter.frequency.setTargetAtTime(20000, now, 0.02);
      deck.lpfFilter.Q.setTargetAtTime(0.707, now, 0.02);
    }
    if (deck.echoSendGain && this.ctx) {
      deck.echoSendGain.gain.setTargetAtTime(0, now, 0.02);
    }
    if (deck.echoFeedbackGain && this.ctx) {
      deck.echoFeedbackGain.gain.setTargetAtTime(0, now, 0.02);
    }
    if (deck.reverbSendGain && this.ctx) {
      deck.reverbSendGain.gain.setTargetAtTime(0, now, 0.02);
    }
    setPitchPreservation(deck.audio, true);
    deck.audio.playbackRate = 1;
    if (deck.deckId === this.activeDeckId && targetGain > 0) {
      this.applyUserFxToDeck(deck);
    }
  }

  private applyUserFxToDeck(deck: InternalDeck): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const { hpfHz, lpfHz } = resolveFilterFrequencies(this.userFx.filterPosition);

    deck.lowShelf?.gain.setTargetAtTime(this.userFx.lowDb, now, 0.02);
    deck.midPeak?.gain.setTargetAtTime(this.userFx.midDb, now, 0.02);
    deck.highShelf?.gain.setTargetAtTime(this.userFx.highDb, now, 0.02);
    deck.sweepFilter?.frequency.setTargetAtTime(hpfHz, now, 0.02);
    deck.lpfFilter?.frequency.setTargetAtTime(lpfHz, now, 0.02);
    deck.echoSendGain?.gain.setTargetAtTime(this.userFx.echoSend, now, 0.02);
    deck.reverbSendGain?.gain.setTargetAtTime(this.userFx.reverbSend, now, 0.02);

    if (this.userFx.echoSend > 0.01) {
      const echoDelay = computeEchoDelaySec(deck.entry?.asset.analysis?.bpm, 0.5);
      deck.delayNode?.delayTime.setTargetAtTime(echoDelay, now, 0.02);
      deck.echoFeedbackGain?.gain.setTargetAtTime(0.38, now, 0.02);
    } else {
      deck.echoFeedbackGain?.gain.setTargetAtTime(0, now, 0.02);
    }
  }

  private resetDeckAudioNodes(deck: InternalDeck): void {
    deck.sourceNode = null;
    deck.trimGain = null;
    deck.lowShelf = null;
    deck.midPeak = null;
    deck.highShelf = null;
    deck.sweepFilter = null;
    deck.lpfFilter = null;
    deck.gainNode = null;
    deck.echoSendGain = null;
    deck.delayNode = null;
    deck.echoFeedbackGain = null;
    deck.echoLpf = null;
    deck.echoWetGain = null;
    deck.reverbSendGain = null;
  }

  private recreateAudioElement(deck: InternalDeck): void {
    this.unloadDeck(deck);
    this.resetDeckAudioNodes(deck);
    const fresh = new Audio();
    fresh.crossOrigin = 'anonymous';
    fresh.preload = 'auto';
    setPitchPreservation(fresh, true);
    deck.audio = fresh;
    this.bindDeckEvents(deck);
  }

  private unloadDeck(deck: InternalDeck): void {
    deck.audio.pause();
    deck.audio.removeAttribute('src');
    if (deck.objectUrl) {
      URL.revokeObjectURL(deck.objectUrl);
      deck.objectUrl = null;
    }
    deck.entry = null;
    deck.state = 'empty';
    deck.error = undefined;
  }

  private async loadEntryIntoDeck(
    deck: InternalDeck,
    entry: QueueEntry,
    expectedEpoch = this.playbackEpoch
  ): Promise<boolean> {
    const blob = await readAudioBlob(entry.asset.opfsPath);
    // Une lecture/précharge peut être devenue obsolète pendant l'I/O OPFS/IDB.
    // Ne mutons jamais le deck avec un résultat qui appartient à une ancienne
    // commande utilisateur.
    if (expectedEpoch !== this.playbackEpoch) return false;
    if (!blob) {
      this.unloadDeck(deck);
      deck.entry = entry;
      deck.state = 'error';
      deck.error = 'Fichier audio introuvable en cache local (OPFS/IDB).';
      this.emitState(true);
      return false;
    }

    this.unloadDeck(deck);
    deck.entry = entry;
    deck.state = 'loading';
    this.emitState(true);

    const typedBlob = blob.type
      ? blob
      : new Blob([blob], { type: entry.asset.mimeType || 'audio/mpeg' });
    const url = URL.createObjectURL(typedBlob);
    deck.objectUrl = url;
    deck.audio.src = url;

    await new Promise<void>((resolve) => {
      if (deck.audio.readyState >= 2) {
        resolve();
        return;
      }
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve();
      };
      const timerId = window.setTimeout(done, 3500);
      const cleanup = () => {
        clearTimeout(timerId);
        deck.audio.removeEventListener('canplay', done);
        deck.audio.removeEventListener('loadeddata', done);
        deck.audio.removeEventListener('loadedmetadata', done);
        deck.audio.removeEventListener('error', done);
      };
      deck.audio.addEventListener('canplay', done);
      deck.audio.addEventListener('loadeddata', done);
      deck.audio.addEventListener('loadedmetadata', done);
      deck.audio.addEventListener('error', done);
      deck.audio.load();
    });

    if (expectedEpoch !== this.playbackEpoch) {
      if (deck.entry?.itemId === entry.itemId) {
        this.unloadDeck(deck);
      }
      return false;
    }

    if (deck.audio.error) {
      deck.state = 'error';
      deck.error = 'Format audio non supporté par ce navigateur.';
      this.emitState(true);
      return false;
    }

    deck.state = 'ready';
    this.emitState(true);
    return true;
  }

  private refreshTransitionPlan(): void {
    const activeDeck = this.getDeck(this.activeDeckId);
    const nextIndex = this.getNextIndex(false);
    const nextEntry = nextIndex >= 0 ? this.queue[nextIndex] : undefined;

    if (!this.config.enabled || !activeDeck.entry || !nextEntry) {
      this.plannedTransition = null;
      return;
    }

    const matchingBridge = this.hasMatchingStemsBridge(activeDeck.entry.itemId, nextEntry.itemId);
    if (
      this.authoritativePlan &&
      this.authoritativePlan.fromItemId === activeDeck.entry.itemId &&
      this.authoritativePlan.toItemId === nextEntry.itemId &&
      (matchingBridge || (!this.nextForceSafe && !this.nextLockedStrategy))
    ) {
      this.plannedTransition =
        this.stemsBridge && matchingBridge
          ? { ...this.authoritativePlan.plan, triggerAtSec: this.stemsBridge.startASec }
          : this.authoritativePlan.plan;
      return;
    }

    const durationSec =
      Number.isFinite(activeDeck.audio.duration) && activeDeck.audio.duration > 0
        ? activeDeck.audio.duration
        : activeDeck.entry.asset.durationSec;

    this.plannedTransition = buildTransitionPlan({
      fromDeck: this.activeDeckId,
      toDeck: this.getOtherDeckId(this.activeDeckId),
      config: this.config,
      fromDurationSec: durationSec,
      toDurationSec: nextEntry.asset.durationSec,
      fromAnalysis: activeDeck.entry.asset.analysis,
      toAnalysis: nextEntry.asset.analysis,
      recentStrategies: this.recentStrategies,
      recentChoreographies: this.recentChoreographies,
      fromTrackId: activeDeck.entry.asset.assetId,
      toTrackId: nextEntry.asset.assetId,
      forceSafe: this.nextForceSafe,
      lockedStrategy: this.nextLockedStrategy,
      seed: (this.sessionSeed + this.transitionSeq + this.shuffleSeed) >>> 0,
    });
    if (
      this.stemsBridge &&
      this.hasMatchingStemsBridge(activeDeck.entry.itemId, nextEntry.itemId)
    ) {
      this.plannedTransition = {
        ...this.plannedTransition,
        triggerAtSec: this.stemsBridge.startASec,
      };
    }
  }

  /**
   * Invente une nouvelle chorégraphie sur-mesure différente pour la prochaine transition
   * (en écartant l'empreinte sonore courante) et recale le deck préchargé si besoin.
   */
  public reInnovatePlannedTransition(): void {
    if (this.transitionActive || this.isStartingTransition) return;
    // Une demande explicite d'innovation doit demander un nouveau plan au
    // cerveau IA ; elle ne doit pas simplement rejouer le plan Python courant.
    this.authoritativePlan = null;
    const prevFp = this.plannedTransition?.choreography?.fingerprint;
    if (prevFp && prevFp.length > 0) {
      this.recentChoreographies = [prevFp, ...this.recentChoreographies].slice(0, 8);
    }
    this.sessionSeed = generateRandomSeed(this.sessionSeed);
    this.nextForceSafe = false;
    this.nextLockedStrategy = null;
    this.refreshTransitionPlan();

    const plan = this.plannedTransition;
    const nextIndex = this.getNextIndex(false);
    const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
    if (
      plan &&
      nextIndex >= 0 &&
      this.preloadedNextIndex === nextIndex &&
      otherDeck.state === 'ready'
    ) {
      const toDuration =
        Number.isFinite(otherDeck.audio.duration) && otherDeck.audio.duration > 0
          ? otherDeck.audio.duration
          : (otherDeck.entry?.asset.durationSec ?? 180);
      const entryCue = plan.entrySec ?? 0;
      if (entryCue >= 0 && entryCue < toDuration - 4) {
        otherDeck.audio.currentTime = entryCue;
      }
    }
    this.emitState(true);
  }

  /**
   * Installe le plan retenu par le Preview IA pour la paire courante.
   * Le moteur garde uniquement l'exécution audio et ne recalcule pas une
   * décision locale concurrente tant que cette paire reste active.
   */
  public setAuthoritativeAiPlan(
    plan: TransitionPlanContract,
    fromItemId: string,
    toItemId: string
  ): void {
    const fromDeck = this.activeDeckId;
    const toDeck = this.getOtherDeckId(fromDeck);
    this.authoritativePlan = {
      fromItemId,
      toItemId,
      plan: toBotTransitionPlan(plan, fromDeck, toDeck),
    };
    if (!this.transitionActive && !this.isStartingTransition) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public clearAuthoritativeAiPlan(): void {
    this.authoritativePlan = null;
    if (!this.transitionActive && !this.isStartingTransition) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public async setStemsBridge(payload: StemsBridgePayload | null): Promise<boolean> {
    if (!payload) {
      this.stemsBridge = null;
      this.emitState(true);
      return false;
    }
    const epoch = this.playbackEpoch;
    try {
      await this.ensureAudioGraph();
      if (!this.ctx || epoch !== this.playbackEpoch) return false;
      const response = await fetch(payload.wavUrl);
      if (!response.ok || epoch !== this.playbackEpoch) return false;
      const bytes = await response.arrayBuffer();
      const buffer = await this.ctx.decodeAudioData(bytes);
      if (epoch !== this.playbackEpoch) return false;

      const activeEntry = this.getDeck(this.activeDeckId).entry;
      const nextIndex = this.getNextIndex(false);
      const nextEntry = nextIndex >= 0 ? this.queue[nextIndex] : undefined;
      if (
        !activeEntry ||
        !nextEntry ||
        activeEntry.itemId !== payload.fromItemId ||
        nextEntry.itemId !== payload.toItemId
      ) {
        return false;
      }

      this.stemsBridge = {
        fromItemId: payload.fromItemId,
        toItemId: payload.toItemId,
        buffer,
        startASec: payload.startASec,
        resumeBSec: payload.resumeBSec,
        durationSec: buffer.duration > 0.5 ? buffer.duration : payload.durationSec,
      };
      if (this.plannedTransition && !this.transitionActive && !this.isStartingTransition) {
        this.plannedTransition = {
          ...this.plannedTransition,
          triggerAtSec: payload.startASec,
        };
        const toDeck = this.getDeck(this.plannedTransition.toDeck);
        if (toDeck.entry?.itemId === payload.toItemId && toDeck.state === 'ready') {
          const toDur =
            Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
              ? toDeck.audio.duration
              : toDeck.entry.asset.durationSec;
          const bridgeRate = Math.max(0.85, Math.min(1.15, this.plannedTransition.targetPlaybackRate || 1));
          const preRollSec = Math.min(0.55, Math.max(0.25, this.stemsBridge.durationSec * 0.04));
          const resumeTarget = Math.max(0, Math.min(Math.max(0, toDur - 2), payload.resumeBSec));
          const preSeekTarget = Math.max(0, resumeTarget - preRollSec * bridgeRate);
          if (Math.abs(toDeck.audio.currentTime - preSeekTarget) > 0.04) {
            toDeck.audio.currentTime = preSeekTarget;
          }
        }
      }
      this.emitState(true);
      return true;
    } catch {
      return false;
    }
  }

  private stopStemsBridge(): void {
    try {
      this.stemsBridgeSource?.stop();
    } catch {
      // Déjà arrêté
    }
    this.stemsBridgeSource?.disconnect();
    this.stemsBridgeGain?.disconnect();
    this.stemsBridgeSource = null;
    this.stemsBridgeGain = null;
    this.stemsBridgeActive = false;
    this.stemsBridgeHandedOffB = false;
    this.stemsBridgePreStartedB = false;
    this.stemsBridgeHandoffCtxTime = 0;
    this.stemsBridgeRate = 1;
  }

  private hasMatchingStemsBridge(fromItemId?: string, toItemId?: string): boolean {
    return Boolean(
      this.stemsBridge &&
        fromItemId &&
        toItemId &&
        this.stemsBridge.fromItemId === fromItemId &&
        this.stemsBridge.toItemId === toItemId
    );
  }

  public setNextForceSafe(enabled: boolean): void {
    this.nextForceSafe = enabled;
    if (enabled) {
      this.nextLockedStrategy = null;
    }
    if (!this.transitionActive && !this.isStartingTransition) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public setNextLockedStrategy(strategy: AutoStrategy | null): void {
    this.nextLockedStrategy = strategy;
    if (strategy !== null) {
      this.nextForceSafe = false;
    }
    if (!this.transitionActive && !this.isStartingTransition) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  /**
   * Annulation d'urgence d'une transition active avec retour propre sur le deck actif
   * et remise à zéro de tous les filtres, gains, boucles et vitesses.
   */
  public cancelActiveTransitionToSafeFallback(): void {
    if (!this.transitionActive && !this.isStartingTransition) return;
    this.playbackEpoch++;
    this.stopRiserAndFx();
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.transitionActive = false;
    this.transitionIncomingStarted = false;
    this.transitionIncomingStarting = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.plannedTransition = null;
    this.transitionToIndex = -1;
    this.preloadedNextIndex = -1;
    const activeDeck = this.getDeck(this.activeDeckId);
    const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
    this.unloadDeck(otherDeck);
    this.resetDeckProcessing(otherDeck, 0);
    this.resetDeckProcessing(activeDeck, 1);
    this.refreshTransitionPlan();
    this.emitState(true);
  }

  public setConfig(config: AutoMixConfig): void {
    const enabledChanged = config.enabled !== this.config.enabled;
    this.config = config;
    if (!this.transitionActive) {
      if (enabledChanged) {
        this.preloadedNextIndex = -1;
      }
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public loadQueue(items: readonly QueueEntry[], startIndex = -1): void {
    this.queue = items;
    if (startIndex >= 0 && startIndex < items.length) {
      this.rebuildPlaybackOrder(startIndex);
      void this.playTrackAt(startIndex);
      return;
    }
    if (items.length === 0) {
      this.currentIndex = -1;
      this.playbackOrder = [];
      this.plannedTransition = null;
      this.transitionActive = false;
      this.isStartingTransition = false;
      this.preloadPromise = null;
      this.isPreloadingNext = false;
      this.preloadedNextIndex = -1;
      this.unloadDeck(this.deckA);
      this.unloadDeck(this.deckB);
    } else {
      // Recalage par identité : la queue peut être réordonnée, filtrée ou remplacée
      // (changement de playlist) sans interrompre la piste en cours.
      const activeDeck = this.getDeck(this.activeDeckId);
      if (activeDeck.entry) {
        const activeItemId = activeDeck.entry.itemId;
        const newIndex = items.findIndex((it) => it.itemId === activeItemId);
        const updatedEntry = newIndex >= 0 ? items[newIndex] : undefined;
        if (updatedEntry) activeDeck.entry = updatedEntry;
        this.currentIndex = newIndex;
      } else if (this.currentIndex >= items.length) {
        this.currentIndex = -1;
      }
      this.rebuildPlaybackOrder(this.currentIndex);
      if (!this.transitionActive) {
        this.preloadedNextIndex = -1;
        this.refreshTransitionPlan();
      }
    }
    this.emitState(true);
  }

  private rebuildPlaybackOrder(anchorIndex: number): void {
    this.playbackOrder = buildPlaybackOrder(
      this.queue.length,
      this.shuffle,
      this.shuffleSeed,
      anchorIndex,
      this.queue.map((entry) => ({
        bpm: entry.asset.analysis?.bpm,
        confidence: entry.asset.analysis?.confidence,
        analysisKind: entry.asset.analysis?.analysisKind,
        camelotKey: entry.asset.analysis?.camelotKey,
        energy: entry.asset.analysis?.mir?.emotionalEnergy,
        durationSec: entry.asset.durationSec,
      }))
    );
  }

  private reshuffleOnCycleEndIfNeeded(): void {
    if (!this.shuffle || this.repeat !== 'all' || this.queue.length < 2) return;
    const pos = this.playbackOrder.indexOf(this.currentIndex);
    if (pos >= 0 && pos === this.playbackOrder.length - 1) {
      this.shuffleSeed = generateRandomSeed(this.shuffleSeed);
      this.rebuildPlaybackOrder(this.currentIndex);
    }
  }

  private getNextIndex(manual: boolean): number {
    if (this.playbackOrder.length !== this.queue.length) {
      this.rebuildPlaybackOrder(this.currentIndex);
    }
    return resolveNextIndex({
      currentIndex: this.currentIndex,
      order: this.playbackOrder,
      repeat: this.repeat,
      manual,
    });
  }

  public setMasterVolume(volume: number): void {
    this.masterVolume = clampVolume(volume);
    if (this.masterGain && this.ctx) {
      // Loi quadratique ≈ perception logarithmique ; lissage anti-zipper.
      this.masterGain.gain.setTargetAtTime(
        this.masterVolume * this.masterVolume,
        this.ctx.currentTime,
        0.015
      );
    }
    this.emitState(true);
  }

  public setPlaybackMode(mode: {
    readonly shuffle: boolean;
    readonly repeat: RepeatMode;
    readonly shuffleSeed: number;
  }): void {
    const orderChanged =
      mode.shuffle !== this.shuffle || mode.shuffleSeed !== this.shuffleSeed;
    this.shuffle = mode.shuffle;
    this.repeat = mode.repeat;
    this.shuffleSeed = mode.shuffleSeed;
    if (orderChanged) this.rebuildPlaybackOrder(this.currentIndex);
    if (!this.transitionActive && !this.isStartingTransition) {
      this.preloadedNextIndex = -1;
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public setUserFx(patch: Partial<DjFxState>): void {
    this.userFx = clampDjFx(patch, this.userFx);
    if (!this.transitionActive) {
      this.applyUserFxToDeck(this.getDeck(this.activeDeckId));
    }
    this.emitState(true);
  }

  public resetUserFx(): void {
    this.userFx = DEFAULT_DJ_FX;
    if (!this.transitionActive) {
      this.applyUserFxToDeck(this.getDeck(this.activeDeckId));
    }
    this.emitState(true);
  }

  private stopRiserAndFx(): void {
    if (this.activeRiserSource) {
      try {
        this.activeRiserSource.stop();
      } catch {
        // Déjà arrêté
      }
      this.activeRiserSource.disconnect();
      this.activeRiserSource = null;
    }
    if (this.riserGainNode && this.ctx) {
      this.riserGainNode.gain.setTargetAtTime(0, this.ctx.currentTime, 0.02);
    }
    this.subImpactFired = false;
  }

  private ensureRiserRunning(): void {
    if (!this.ctx || !this.sharedNoiseBuffer || !this.riserFilter || this.activeRiserSource) {
      return;
    }
    const src = this.ctx.createBufferSource();
    src.buffer = this.sharedNoiseBuffer;
    src.loop = true;
    src.connect(this.riserFilter);
    src.start();
    this.activeRiserSource = src;
  }

  private triggerSubImpact(): void {
    if (!this.ctx || !this.masterCompressor || this.subImpactFired) return;
    this.subImpactFired = true;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(95, now);
    osc.frequency.exponentialRampToValueAtTime(42, now + 0.35);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.42, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + 0.38);
    osc.connect(gain);
    gain.connect(this.masterCompressor);
    osc.onended = () => {
      osc.disconnect();
      gain.disconnect();
    };
    osc.start(now);
    osc.stop(now + 0.4);
  }

  /** Arrêt complet : annule toute transition, décharge le deck entrant, remet à 0. */
  public stop(): void {
    this.playbackEpoch++;
    this.stopLoop();
    this.stopRiserAndFx();
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.postBridgeRateGlide = null;
    this.transitionActive = false;
    this.transitionIncomingStarted = false;
    this.transitionIncomingStarting = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.preloadPromise = null;
    this.isPreloadingNext = false;
    this.preloadedNextIndex = -1;
    this.plannedTransition = null;
    this.transitionToIndex = -1;
    this.errorMsg = null;

    const activeDeck = this.getDeck(this.activeDeckId);
    const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
    this.unloadDeck(otherDeck);
    this.resetDeckProcessing(otherDeck, 0);

    if (activeDeck.entry) {
      activeDeck.audio.pause();
      activeDeck.audio.currentTime = 0;
      this.resetDeckProcessing(activeDeck, 1);
      activeDeck.state = 'stopped';
    }
    this.emitState(true);
  }

  public async playTrackAt(index: number, reshuffle = false): Promise<void> {
    const entry = this.queue[index];
    if (!entry) return;

    if (reshuffle && this.shuffle && this.queue.length > 1) {
      this.shuffleSeed = generateRandomSeed(this.shuffleSeed);
      this.rebuildPlaybackOrder(index);
    }

    this.playbackEpoch++;
    const epoch = this.playbackEpoch;
    this.errorMsg = null;
    this.stopRiserAndFx();
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.postBridgeRateGlide = null;
    this.transitionActive = false;
    this.transitionIncomingStarted = false;
    this.transitionIncomingStarting = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.preloadPromise = null;
    this.isPreloadingNext = false;
    this.plannedTransition = null;
    this.preloadedNextIndex = -1;
    this.transitionToIndex = -1;

    await this.ensureAudioGraph();
    if (epoch !== this.playbackEpoch) return;

    const targetDeckId = this.activeDeckId;
    const otherDeckId = this.getOtherDeckId(targetDeckId);
    const activeDeck = this.getDeck(targetDeckId);
    const otherDeck = this.getDeck(otherDeckId);

    this.unloadDeck(otherDeck);
    this.resetDeckProcessing(otherDeck, 0);

    this.currentIndex = index;
    const loaded = await this.loadEntryIntoDeck(activeDeck, entry, epoch);
    if (epoch !== this.playbackEpoch) return;
    if (!loaded) {
      this.errorMsg = activeDeck.error ?? 'Erreur chargement piste';
      this.emitState(true);
      return;
    }

    this.resetDeckProcessing(activeDeck, 1);
    const introCue = entry.asset.analysis?.cues.introStartSec ?? 0;
    if (introCue > 0.25 && introCue < (activeDeck.audio.duration || 999) - 4) {
      activeDeck.audio.currentTime = introCue;
    }

    try {
      if (epoch !== this.playbackEpoch) return;
      if (this.ctx?.state === 'suspended') {
        await this.ctx.resume();
      }
      if (epoch !== this.playbackEpoch) return;
      await activeDeck.audio.play();
      if (epoch !== this.playbackEpoch) {
        if (activeDeck.entry?.itemId === entry.itemId) activeDeck.audio.pause();
        return;
      }
      activeDeck.state = 'playing';
      this.updateMediaSessionMetadata(entry);
      this.refreshTransitionPlan();
      this.startLoop();
      this.emitState(true);
    } catch {
      if (epoch !== this.playbackEpoch) return;
      activeDeck.state = 'paused';
      this.errorMsg = 'Appuie sur Lecture pour démarrer l’audio sur mobile.';
      this.emitState(true);
    }
  }

  public async togglePlayPause(): Promise<void> {
    const currentDeck = this.getDeck(this.activeDeckId);
    if (!currentDeck.entry || currentDeck.state === 'empty') {
      if (this.queue.length === 0) return;
      if (this.currentIndex < 0 && this.shuffle && this.queue.length > 1) {
        this.shuffleSeed = generateRandomSeed(this.shuffleSeed);
        this.rebuildPlaybackOrder(-1);
      }
      const startIndex =
        this.currentIndex >= 0 ? this.currentIndex : (this.playbackOrder[0] ?? 0);
      await this.playTrackAt(startIndex);
      return;
    }

    await this.ensureAudioGraph();
    const activeDeck = this.getDeck(this.activeDeckId);
    if (activeDeck.state === 'empty') return;

    if (activeDeck.audio.paused) {
      if (
        this.transitionActive &&
        this.ctx &&
        this.transitionPausedAtCtxTime !== null
      ) {
        this.transitionStartCtxTime +=
          this.ctx.currentTime - this.transitionPausedAtCtxTime;
        this.transitionPausedAtCtxTime = null;
      }
      await activeDeck.audio.play();
      activeDeck.state = 'playing';
      if (!this.transitionActive && !this.plannedTransition) {
        this.refreshTransitionPlan();
      }
      if (
        this.transitionActive &&
        this.plannedTransition &&
        this.transitionIncomingStarted
      ) {
        const incoming = this.getDeck(this.plannedTransition.toDeck);
        if (incoming.state !== 'empty' && incoming.audio.paused) {
          await incoming.audio.play();
          incoming.state = 'playing';
        }
      }
      this.startLoop();
    } else {
      if (this.transitionActive && this.ctx && this.transitionPausedAtCtxTime === null) {
        this.transitionPausedAtCtxTime = this.ctx.currentTime;
      }
      activeDeck.audio.pause();
      activeDeck.state = 'paused';
      if (this.transitionActive && this.plannedTransition) {
        const incoming = this.getDeck(this.plannedTransition.toDeck);
        incoming.audio.pause();
        if (incoming.state === 'playing') incoming.state = 'paused';
      }
      this.stopLoop();
    }

    this.emitState(true);
  }

  public seekActive(timeSec: number): void {
    const activeDeck = this.getDeck(this.activeDeckId);
    if (!activeDeck.entry) return;

    // Seek pendant une transition : annuler proprement le deck entrant pour éviter toute désynchro.
    if (this.transitionActive || this.isStartingTransition) {
      this.playbackEpoch++;
      this.stopRiserAndFx();
    this.stopStemsBridge();
    this.stemsBridge = null;
      this.transitionActive = false;
      this.transitionIncomingStarted = false;
      this.transitionIncomingStarting = false;
      this.transitionPausedAtCtxTime = null;
      this.isStartingTransition = false;
      this.plannedTransition = null;
      this.transitionToIndex = -1;
      this.preloadedNextIndex = -1;
      const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
      this.unloadDeck(otherDeck);
      this.resetDeckProcessing(otherDeck, 0);
      this.resetDeckProcessing(activeDeck, 1);
    }

    const maxTime = Number.isFinite(activeDeck.audio.duration)
      ? activeDeck.audio.duration
      : activeDeck.entry.asset.durationSec;
    activeDeck.audio.currentTime = Math.max(0, Math.min(maxTime, timeSec));
    if (!this.transitionActive && !this.plannedTransition) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public async skipNext(): Promise<void> {
    if (this.queue.length === 0) return;
    const nextIndex = this.getNextIndex(true);
    if (nextIndex >= 0) {
      await this.playTrackAt(nextIndex);
    }
  }

  public async skipPrevious(): Promise<void> {
    if (this.queue.length === 0) return;
    const activeDeck = this.getDeck(this.activeDeckId);
    if (activeDeck.audio.currentTime > 4) {
      this.seekActive(0);
      return;
    }
    if (this.playbackOrder.length !== this.queue.length) {
      this.rebuildPlaybackOrder(this.currentIndex);
    }
    const prevIndex = resolvePreviousIndex({
      currentIndex: this.currentIndex,
      order: this.playbackOrder,
      repeat: this.repeat,
    });
    await this.playTrackAt(prevIndex >= 0 ? prevIndex : 0);
  }

  /**
   * Précharge la piste suivante si besoin et place le deck actif `leadSec` secondes
   * avant le point de déclenchement planifié pour écouter la transition immédiatement.
   */
  public async jumpToPlannedTransition(leadSec = 5): Promise<void> {
    if (
      !this.config.enabled ||
      !this.plannedTransition ||
      this.transitionActive ||
      this.isStartingTransition
    ) {
      return;
    }

    const activeDeck = this.getDeck(this.activeDeckId);
    if (!activeDeck.entry) return;

    const epoch = this.playbackEpoch;
    await this.preloadNextTrackIfNeeded(true);

    if (
      epoch !== this.playbackEpoch ||
      !this.config.enabled ||
      !this.plannedTransition ||
      this.transitionActive ||
      this.isStartingTransition
    ) {
      return;
    }

    const plan = this.plannedTransition;
    const maxTime =
      Number.isFinite(activeDeck.audio.duration) && activeDeck.audio.duration > 0
        ? activeDeck.audio.duration
        : activeDeck.entry.asset.durationSec;
    const targetSec = Math.max(
      0,
      Math.min(Math.max(0, maxTime - 1), plan.triggerAtSec - Math.max(1, leadSec))
    );
    activeDeck.audio.currentTime = targetSec;

    if (activeDeck.audio.paused) {
      try {
        await this.ensureAudioGraph();
        if (epoch !== this.playbackEpoch) return;
        if (this.ctx?.state === 'suspended') {
          await this.ctx.resume();
        }
        await activeDeck.audio.play();
        if (epoch !== this.playbackEpoch) return;
        activeDeck.state = 'playing';
      } catch {
        activeDeck.state = 'paused';
      }
    }
    this.startLoop();
    this.emitState(true);
  }

  private preloadNextTrackIfNeeded(force = false): Promise<void> {
    const nextIndex = this.getNextIndex(false);
    if (nextIndex < 0 || nextIndex === this.currentIndex) return Promise.resolve();
    if (this.preloadedNextIndex === nextIndex) return Promise.resolve();
    if (this.preloadPromise) return this.preloadPromise;

    const activeDeck = this.getDeck(this.activeDeckId);
    const duration =
      activeDeck.audio.duration || activeDeck.entry?.asset.durationSec || 0;
    const triggerAt = this.config.enabled
      ? (this.plannedTransition?.triggerAtSec ?? duration * 0.7)
      : duration;
    const preloadLeadSec = this.config.enabled ? 30 : 20;

    if (
      !force &&
      duration >= 40 &&
      activeDeck.audio.currentTime < Math.max(3, triggerAt - preloadLeadSec)
    ) {
      return Promise.resolve();
    }

    const nextEntry = this.queue[nextIndex];
    if (!nextEntry) return Promise.resolve();

    this.isPreloadingNext = true;
    this.emitState(true);

    const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
    let job: Promise<void> | null = null;
    job = (async () => {
      try {
        const epoch = this.playbackEpoch;
        const ok = await this.loadEntryIntoDeck(otherDeck, nextEntry, epoch);
        if (epoch !== this.playbackEpoch) return;
        if (ok) {
          this.preloadedNextIndex = nextIndex;
          // Hors AutoMix : lecture album gapless depuis 0.00 s sans sauter l'intro.
          if (!this.config.enabled) {
            otherDeck.audio.currentTime = 0;
            return;
          }
          const toDuration =
            Number.isFinite(otherDeck.audio.duration) && otherDeck.audio.duration > 0
              ? otherDeck.audio.duration
              : nextEntry.asset.durationSec;
          const plan = this.plannedTransition;
          const strategy = plan?.strategy ?? 'beatmatch_blend';
          const bars = plan?.bars ?? 8;
          const cues = nextEntry.asset.analysis?.cues;
          const toIntro = cues?.introStartSec ?? 0;
          const toDrop = cues?.dropSec ?? toIntro;
          const toBarSec = nextEntry.asset.analysis?.barSec ?? 2;

          const baseCue =
            plan?.entrySec !== undefined
              ? plan.entrySec
              : strategy === 'echo_out' || strategy === 'silence_removal'
                ? toIntro
                : toDrop > toIntro + 1.5
                  ? Math.max(toIntro, toDrop - (bars / 2) * toBarSec)
                  : (cues?.mixInSec ?? toIntro);
          if (baseCue > 0.1 && baseCue < toDuration - 4) {
            otherDeck.audio.currentTime = baseCue;
          }
        }
      } finally {
        if (this.preloadPromise === job) {
          this.isPreloadingNext = false;
          this.preloadPromise = null;
          this.emitState(true);
        }
      }
    })();

    this.preloadPromise = job;
    return job;
  }

  private async beginTransition(): Promise<void> {
    if (
      this.transitionActive ||
      this.isStartingTransition ||
      !this.plannedTransition ||
      !this.ctx
    ) {
      return;
    }
    this.isStartingTransition = true;
    const epoch = this.playbackEpoch;

    try {
      const plan = this.plannedTransition;
      const nextIndex = this.getNextIndex(false);
      const nextEntry = nextIndex >= 0 ? this.queue[nextIndex] : undefined;
      if (!nextEntry) return;

      if (this.preloadPromise) {
        await this.preloadPromise;
      }
      if (epoch !== this.playbackEpoch) return;

      const fromDeck = this.getDeck(plan.fromDeck);
      const toDeck = this.getDeck(plan.toDeck);
      if (toDeck.state === 'empty' || toDeck.entry?.itemId !== nextEntry.itemId) {
        const ok = await this.loadEntryIntoDeck(toDeck, nextEntry, epoch);
        if (!ok) return;
      }

      if (
        this.hasMatchingStemsBridge(fromDeck.entry?.itemId, nextEntry.itemId) &&
        this.stemsBridge &&
        this.ctx &&
        this.masterCompressor
      ) {
        const bridge = this.stemsBridge;
        const bridgeRate = Math.max(0.85, Math.min(1.15, plan.targetPlaybackRate || 1));
        const preRollSec = Math.min(0.55, Math.max(0.25, bridge.durationSec * 0.04));
        const toDur =
          Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
            ? toDeck.audio.duration
            : nextEntry.asset.durationSec;
        const resumeTarget = Math.max(0, Math.min(Math.max(0, toDur - 2), bridge.resumeBSec));
        const preSeekTarget = Math.max(0, resumeTarget - preRollSec * bridgeRate);
        if (Math.abs(toDeck.audio.currentTime - preSeekTarget) > 0.04) {
          await new Promise<void>((resolve) => {
            let settled = false;
            const done = () => {
              if (settled) return;
              settled = true;
              clearTimeout(timerId);
              toDeck.audio.removeEventListener('seeked', done);
              resolve();
            };
            const timerId = window.setTimeout(done, 220);
            toDeck.audio.addEventListener('seeked', done, { once: true });
            toDeck.audio.currentTime = preSeekTarget;
          });
        }
        if (epoch !== this.playbackEpoch) return;

        this.stopStemsBridge();
        const startOffset = Math.max(
          0,
          Math.min(
            Math.max(0, bridge.durationSec - 0.5),
            (fromDeck.audio.currentTime || bridge.startASec) - bridge.startASec
          )
        );
        const source = this.ctx.createBufferSource();
        source.buffer = bridge.buffer;
        const bridgeGain = this.ctx.createGain();
        const now = this.ctx.currentTime;
        bridgeGain.gain.setValueAtTime(0, now);
        bridgeGain.gain.linearRampToValueAtTime(1, now + 0.025);
        source.connect(bridgeGain);
        bridgeGain.connect(this.masterCompressor);
        if (fromDeck.gainNode) {
          fromDeck.gainNode.gain.setValueAtTime(fromDeck.gainNode.gain.value, now);
          fromDeck.gainNode.gain.linearRampToValueAtTime(0, now + 0.025);
        }
        source.start(now, startOffset);

        this.stemsBridgeSource = source;
        this.stemsBridgeGain = bridgeGain;
        this.stemsBridgeActive = true;
        this.stemsBridgeHandedOffB = false;
        this.stemsBridgePreStartedB = false;
        this.stemsBridgeHandoffCtxTime = 0;
        this.stemsBridgeRate = bridgeRate;
        this.transitionToIndex = nextIndex;
        this.transitionStartCtxTime = now - startOffset;
        this.transitionPausedAtCtxTime = null;
        this.transitionActive = true;
        this.transitionIncomingStarted = false;
        this.transitionIncomingStarting = false;
        this.plannedTransition = {
          ...plan,
          durationSec: bridge.durationSec,
        };
        this.startLoop();
        this.emitState(true);
        return;
      }

      const fromDuration =
        Number.isFinite(fromDeck.audio.duration) && fromDeck.audio.duration > 0
          ? fromDeck.audio.duration
          : (fromDeck.entry?.asset.durationSec ?? plan.durationSec);
      const remainingSec = Math.max(
        0,
        fromDuration - (fromDeck.audio.currentTime || 0)
      );
      const effectiveDurationSec =
        remainingSec > 1
          ? Number(
              Math.min(plan.durationSec, Math.max(2, remainingSec - 0.35)).toFixed(2)
            )
          : plan.durationSec;

      const toDuration =
        Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
          ? toDeck.audio.duration
          : nextEntry.asset.durationSec;

      const entryCue = computeBeatAlignedEntrySec({
        deckACurrentTime: fromDeck.audio.currentTime || 0,
        toDurationSec: toDuration,
        fromAnalysis: fromDeck.entry?.asset.analysis,
        toAnalysis: nextEntry.asset.analysis,
        strategy: plan.strategy,
        transitionBars: plan.bars,
        preferredEntrySec: plan.entrySec,
      });
      if (
        entryCue > 0.05 &&
        entryCue < toDuration - 3 &&
        Math.abs(toDeck.audio.currentTime - entryCue) > 0.08
      ) {
        await new Promise<void>((resolve) => {
          let settled = false;
          const done = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timerId);
            toDeck.audio.removeEventListener('seeked', done);
            resolve();
          };
          const timerId = window.setTimeout(done, 220);
          toDeck.audio.addEventListener('seeked', done, { once: true });
          toDeck.audio.currentTime = entryCue;
        });
      }

      // Initialiser les courbes DSP autonomes (LUFS Trim + HPF/LPF + EQ + Voice Ducking + Echo + Reverb)
      const initialCurves = computeTransitionCurves(
        0,
        plan.strategy,
        plan.vocalCollisionProb ?? 0,
        plan.recipe,
        plan.choreography
      );
      const now = this.ctx.currentTime;
      const echoDelay = plan.echoDelaySec || computeEchoDelaySec(fromDeck.entry?.asset.analysis?.bpm, 0.5);
      const toTrim =
        nextEntry.asset.analysis?.mir?.loudness.recommendedTrimGain ?? 1;

      this.subImpactFired = false;
      this.transitionExpectedFromBaseSec = fromDeck.audio.currentTime || 0;
      fromDeck.delayNode?.delayTime.setValueAtTime(echoDelay, now);
      fromDeck.echoFeedbackGain?.gain.cancelScheduledValues(now);
      fromDeck.echoFeedbackGain?.gain.setValueAtTime(initialCurves.outEchoFeedback, now);
      fromDeck.sweepFilter?.Q.cancelScheduledValues(now);
      fromDeck.sweepFilter?.Q.setValueAtTime(initialCurves.outFilterQ, now);
      fromDeck.lpfFilter?.Q.cancelScheduledValues(now);
      fromDeck.lpfFilter?.Q.setValueAtTime(initialCurves.outFilterQ, now);
      this.stutterAnchorSec = plan.loopWindow?.startSec ?? (fromDeck.audio.currentTime || 0);

      toDeck.trimGain?.gain.cancelScheduledValues(now);
      toDeck.trimGain?.gain.setValueAtTime(toTrim, now);
      toDeck.gainNode?.gain.cancelScheduledValues(now);
      toDeck.gainNode?.gain.setValueAtTime(initialCurves.inGain, now);
      toDeck.lowShelf?.gain.cancelScheduledValues(now);
      toDeck.lowShelf?.gain.setValueAtTime(initialCurves.inLowDb, now);
      toDeck.midPeak?.gain.cancelScheduledValues(now);
      toDeck.midPeak?.gain.setValueAtTime(initialCurves.inMidDb, now);
      toDeck.highShelf?.gain.cancelScheduledValues(now);
      toDeck.highShelf?.gain.setValueAtTime(initialCurves.inHighDb, now);
      toDeck.sweepFilter?.frequency.cancelScheduledValues(now);
      toDeck.sweepFilter?.frequency.setValueAtTime(initialCurves.inHpfHz, now);
      toDeck.sweepFilter?.Q.cancelScheduledValues(now);
      toDeck.sweepFilter?.Q.setValueAtTime(initialCurves.inFilterQ, now);
      toDeck.lpfFilter?.frequency.cancelScheduledValues(now);
      toDeck.lpfFilter?.frequency.setValueAtTime(initialCurves.inLpfHz, now);
      toDeck.lpfFilter?.Q.cancelScheduledValues(now);
      toDeck.lpfFilter?.Q.setValueAtTime(initialCurves.inFilterQ, now);
      toDeck.echoSendGain?.gain.cancelScheduledValues(now);
      toDeck.echoSendGain?.gain.setValueAtTime(initialCurves.inEchoSend, now);
      toDeck.reverbSendGain?.gain.cancelScheduledValues(now);
      toDeck.reverbSendGain?.gain.setValueAtTime(initialCurves.inReverbSend, now);
      toDeck.audio.playbackRate = plan.targetPlaybackRate;

      // Stop/lecture forcée pendant les await (chargement/seek) : abandon propre.
      if (epoch !== this.playbackEpoch) return;

      const deferredStartProgress = getDeferredIncomingStartProgress(
        plan.strategy,
        plan.choreography
      );
      try {
        if (deferredStartProgress === 0) {
          await toDeck.audio.play();
          toDeck.state = 'playing';
          this.transitionIncomingStarted = true;
        } else {
          // Pour echo_out / instant_cut : Deck B reste calé à entryCue jusqu'à la bascule
          // pour ne jamais jouer ses premières secondes en silence.
          this.transitionIncomingStarted = false;
        }
        this.transitionIncomingStarting = false;
        this.transitionPausedAtCtxTime = null;
        this.transitionActive = true;
        this.transitionToIndex = nextIndex;
        this.transitionStartCtxTime = this.ctx.currentTime;
        this.plannedTransition = {
          ...plan,
          durationSec: effectiveDurationSec,
          echoDelaySec: echoDelay,
          isActive: true,
          progress: 0,
        };
        this.startLoop();
        this.emitState(true);
      } catch {
        // Une lecture du deck entrant refusée ne doit jamais être convertie en
        // arrêt brutal de A puis lecture sèche de B. On laisse A continuer et
        // le prochain cycle pourra retenter après une vraie interaction audio.
        toDeck.audio.pause();
        this.resetDeckProcessing(toDeck, 0);
        this.transitionIncomingStarted = false;
        this.transitionIncomingStarting = false;
        this.transitionActive = false;
        this.plannedTransition = null;
        this.errorMsg = 'Le deck entrant n’a pas pu démarrer : transition conservée sur A.';
        this.emitState(true);
      }
    } finally {
      this.isStartingTransition = false;
    }
  }

  private async startDeferredIncomingDeck(epoch: number): Promise<void> {
    if (
      !this.transitionActive ||
      !this.plannedTransition ||
      this.transitionIncomingStarted ||
      this.transitionIncomingStarting
    ) {
      return;
    }
    this.transitionIncomingStarting = true;
    const toDeck = this.getDeck(this.plannedTransition.toDeck);
    const targetIndex = this.transitionToIndex;
    try {
      await toDeck.audio.play();
      if (epoch !== this.playbackEpoch || !this.transitionActive) {
        toDeck.audio.pause();
        return;
      }
      toDeck.state = 'playing';
      this.transitionIncomingStarted = true;
      this.emitState(true);
    } catch {
      if (epoch === this.playbackEpoch && targetIndex >= 0) {
        await this.playTrackAt(targetIndex);
      }
    } finally {
      this.transitionIncomingStarting = false;
    }
  }

  private completeTransition(): void {
    if (!this.plannedTransition) return;

    const completedPlan = this.plannedTransition;
    const outgoingDeck = this.getDeck(completedPlan.fromDeck);
    const incomingDeck = this.getDeck(completedPlan.toDeck);

    // Capturer le contexte anonymisé de la transition terminée pour le dataset Phase 8
    if (outgoingDeck.entry && incomingDeck.entry) {
      const fromDur =
        Number.isFinite(outgoingDeck.audio.duration) && outgoingDeck.audio.duration > 0
          ? outgoingDeck.audio.duration
          : outgoingDeck.entry.asset.durationSec;
      const toDur =
        Number.isFinite(incomingDeck.audio.duration) && incomingDeck.audio.duration > 0
          ? incomingDeck.audio.duration
          : incomingDeck.entry.asset.durationSec;
      this.lastCompletedTransition = extractTransitionContext({
        transitionId: `tr_${Date.now()}_${++this.transitionSeq}`,
        fromLabel: outgoingDeck.entry.title,
        toLabel: incomingDeck.entry.title,
        fromDurationSec: fromDur,
        toDurationSec: toDur,
        fromAnalysis: outgoingDeck.entry.asset.analysis,
        toAnalysis: incomingDeck.entry.asset.analysis,
        plan: completedPlan,
      });
    }

    // Basculer activeDeckId avant resetDeckProcessing pour réappliquer userFx sur le nouveau deck actif.
    // Toute correction de tempo est locale à la fenêtre : la sortie doit rendre
    // les deux platines à l'unité avant le prochain morceau.
    const wasStemsBridge = this.stemsBridgeActive;
    const handoffRate = this.stemsBridgeRate;
    outgoingDeck.audio.playbackRate = 1;
    incomingDeck.audio.playbackRate =
      wasStemsBridge && Math.abs(handoffRate - 1) > 0.002 ? handoffRate : 1;
    this.postBridgeRateGlide =
      wasStemsBridge && Math.abs(handoffRate - 1) > 0.002 && this.ctx
        ? {
            deckId: incomingDeck.deckId,
            fromRate: handoffRate,
            startCtxTime: this.ctx.currentTime,
            durationSec: 3.5,
          }
        : null;
    this.stopRiserAndFx();
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.recentStrategies = [completedPlan.strategy, ...this.recentStrategies].slice(0, 10);
    if (completedPlan.choreography?.fingerprint) {
      this.recentChoreographies = [
        completedPlan.choreography.fingerprint,
        ...this.recentChoreographies,
      ].slice(0, 8);
    }
    this.nextForceSafe = false;
    this.nextLockedStrategy = null;
    this.stutterAnchorSec = null;
    this.activeDeckId = incomingDeck.deckId;
    this.unloadDeck(outgoingDeck);
    this.resetDeckProcessing(outgoingDeck, 0);
    this.resetDeckProcessing(incomingDeck, 1);

    this.currentIndex =
      this.transitionToIndex >= 0 ? this.transitionToIndex : this.currentIndex + 1;
    this.reshuffleOnCycleEndIfNeeded();
    this.transitionToIndex = -1;
    this.preloadedNextIndex = -1;
    this.preloadPromise = null;
    this.isPreloadingNext = false;
    this.transitionActive = false;
    this.transitionIncomingStarted = false;
    this.transitionIncomingStarting = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.plannedTransition = null;

    this.updateMediaSessionMetadata(incomingDeck.entry);
    this.refreshTransitionPlan();
    this.emitState(true);
  }

  private async handleTrackEnded(): Promise<void> {
    const epoch = this.playbackEpoch;
    const isWrappingCycle =
      this.shuffle &&
      this.repeat === 'all' &&
      this.queue.length > 1 &&
      this.playbackOrder.indexOf(this.currentIndex) === this.playbackOrder.length - 1;
    const nextIndex = this.getNextIndex(false);
    if (nextIndex < 0) {
      // Fin de queue sans repeat : état stop cohérent (position remise à 0).
      this.stop();
      return;
    }

    const activeDeck = this.getDeck(this.activeDeckId);

    // Repeat 'one' : relance immédiate sur le même deck sans relire OPFS/IDB.
    if (nextIndex === this.currentIndex && activeDeck.entry) {
      try {
        await this.ensureAudioGraph();
        if (epoch !== this.playbackEpoch) return;
        activeDeck.audio.currentTime = 0;
        this.resetDeckProcessing(activeDeck, 1);
        await activeDeck.audio.play();
        activeDeck.state = 'playing';
        this.startLoop();
        this.emitState(true);
        return;
      } catch {
        // Fallback vers playTrackAt si le navigateur refuse la relance directe
      }
    }

    // Handoff gapless instantané si le deck suivant est déjà préchargé en mémoire.
    const nextEntry = this.queue[nextIndex];
    const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
    if (
      nextEntry &&
      this.preloadedNextIndex === nextIndex &&
      otherDeck.state === 'ready' &&
      otherDeck.entry?.itemId === nextEntry.itemId
    ) {
      try {
        await this.ensureAudioGraph();
        if (epoch !== this.playbackEpoch) return;
        this.activeDeckId = otherDeck.deckId;
        this.resetDeckProcessing(otherDeck, 1);
        await otherDeck.audio.play();
        if (epoch !== this.playbackEpoch) {
          otherDeck.audio.pause();
          return;
        }
        otherDeck.state = 'playing';
        this.unloadDeck(activeDeck);
        this.resetDeckProcessing(activeDeck, 0);
        this.currentIndex = nextIndex;
        this.reshuffleOnCycleEndIfNeeded();
        this.preloadedNextIndex = -1;
        this.preloadPromise = null;
        this.isPreloadingNext = false;
        this.updateMediaSessionMetadata(nextEntry);
        this.refreshTransitionPlan();
        this.startLoop();
        this.emitState(true);
        return;
      } catch {
        // Fallback vers chargement complet
      }
    }

    await this.playTrackAt(nextIndex, isWrappingCycle);
  }

  private tick = (): void => {
    const activeDeck = this.getDeck(this.activeDeckId);
    if (activeDeck.state !== 'playing' && !this.transitionActive) {
      this.rafId = null;
      return;
    }

    if (!this.transitionActive && !this.isStartingTransition) {
      // Préchargement systématique (AutoMix ON ou OFF pour handoff gapless)
      void this.preloadNextTrackIfNeeded(false);

      if (
        this.config.enabled &&
        this.plannedTransition &&
        activeDeck.audio.currentTime >= this.plannedTransition.triggerAtSec
      ) {
        void this.beginTransition();
      }
    }

    if (this.postBridgeRateGlide && this.ctx) {
      const glideDeck = this.getDeck(this.postBridgeRateGlide.deckId);
      const t = Math.min(
        1,
        Math.max(0, (this.ctx.currentTime - this.postBridgeRateGlide.startCtxTime) / this.postBridgeRateGlide.durationSec)
      );
      const nextRate = this.postBridgeRateGlide.fromRate + (1 - this.postBridgeRateGlide.fromRate) * t;
      if (Math.abs((glideDeck.audio.playbackRate || 1) - nextRate) > 0.001) {
        glideDeck.audio.playbackRate = Number(nextRate.toFixed(4));
      }
      if (t >= 1) {
        glideDeck.audio.playbackRate = 1;
        this.postBridgeRateGlide = null;
      }
    }

    if (this.transitionActive && this.plannedTransition && this.ctx) {
      const elapsed = this.ctx.currentTime - this.transitionStartCtxTime;

      if (this.stemsBridgeActive && this.stemsBridge) {
        const bridgeDur = this.stemsBridge.durationSec;
        const bridgeRate = this.stemsBridgeRate;
        const preRollSec = Math.min(0.55, Math.max(0.25, bridgeDur * 0.04));
        const toDeck = this.getDeck(this.plannedTransition.toDeck);
        const toDur =
          Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
            ? toDeck.audio.duration
            : (toDeck.entry?.asset.durationSec ?? 180);
        const resumeTarget = Math.max(0, Math.min(Math.max(0, toDur - 2), this.stemsBridge.resumeBSec));

        if (!this.stemsBridgePreStartedB && elapsed >= Math.max(0.1, bridgeDur - preRollSec)) {
          this.stemsBridgePreStartedB = true;
          toDeck.audio.playbackRate = bridgeRate;
          if (toDeck.gainNode) {
            toDeck.gainNode.gain.setValueAtTime(0, this.ctx.currentTime);
          }
          const epoch = this.playbackEpoch;
          void toDeck.audio
            .play()
            .then(() => {
              if (epoch === this.playbackEpoch) {
                toDeck.state = 'playing';
              }
            })
            .catch(() => undefined);
        }

        if (
          !this.stemsBridgeHandedOffB &&
          this.stemsBridgePreStartedB &&
          (toDeck.audio.currentTime >= resumeTarget - 0.06 * bridgeRate ||
            elapsed >= bridgeDur - 0.075)
        ) {
          this.stemsBridgeHandedOffB = true;
          const fromDeck = this.getDeck(this.plannedTransition.fromDeck);
          fromDeck.audio.pause();
          const now = this.ctx.currentTime;
          this.stemsBridgeHandoffCtxTime = now;
          if (this.stemsBridgeGain) {
            this.stemsBridgeGain.gain.setValueAtTime(this.stemsBridgeGain.gain.value, now);
            this.stemsBridgeGain.gain.linearRampToValueAtTime(0, now + 0.06);
          }
          if (toDeck.gainNode) {
            toDeck.gainNode.gain.setValueAtTime(0, now);
            toDeck.gainNode.gain.linearRampToValueAtTime(1, now + 0.06);
          }
        } else if (
          this.stemsBridgeHandedOffB &&
          this.ctx.currentTime - this.stemsBridgeHandoffCtxTime >= 0.068
        ) {
          this.completeTransition();
          return;
        }
        this.emitState(false);
        this.rafId = requestAnimationFrame(this.tick);
        return;
      }

      const fromDeckCheck = this.getDeck(this.plannedTransition.fromDeck);
      const toDeckCheck = this.getDeck(this.plannedTransition.toDeck);
      const strat = this.plannedTransition.strategy;
      const altersTimeline =
        strat === 'loop_transition' ||
        strat === 'stutter_drop' ||
        strat === 'vinyl_brake' ||
        strat === 'half_time_drop' ||
        strat === 'backspin_cut';
      const expectedFromSec =
        this.transitionExpectedFromBaseSec + elapsed * (fromDeckCheck.audio.playbackRate || 1);
      const excessiveDrift =
        !altersTimeline &&
        elapsed > 1 &&
        Math.abs((fromDeckCheck.audio.currentTime || 0) - expectedFromSec) > 4.5;
      if (toDeckCheck.audio.error || excessiveDrift) {
        this.cancelActiveTransitionToSafeFallback();
        return;
      }

      const progress = Math.min(
        1,
        elapsed / Math.max(1, this.plannedTransition.durationSec)
      );

      const curves = computeTransitionCurves(
        progress,
        this.plannedTransition.strategy,
        this.plannedTransition.vocalCollisionProb ?? 0,
        this.plannedTransition.recipe,
        this.plannedTransition.choreography
      );

      // Démarrage différé de Deck B (echo_out / instant_cut) pile sur le point de bascule
      if (!this.transitionIncomingStarted && !this.transitionIncomingStarting) {
        const startAt = getDeferredIncomingStartProgress(
          this.plannedTransition.strategy,
          this.plannedTransition.choreography
        );
        if (progress >= startAt) {
          void this.startDeferredIncomingDeck(this.playbackEpoch);
        }
      }

      const fromDeck = this.getDeck(this.plannedTransition.fromDeck);
      const toDeck = this.getDeck(this.plannedTransition.toDeck);
      const now = this.ctx.currentTime;

      const outGainTau =
        this.plannedTransition.strategy === 'rhythmic_gate' ? 0.006 : 0.025;
      fromDeck.gainNode?.gain.setTargetAtTime(curves.outGain, now, outGainTau);
      toDeck.gainNode?.gain.setTargetAtTime(curves.inGain, now, 0.025);

      fromDeck.lowShelf?.gain.setTargetAtTime(curves.outLowDb, now, 0.025);
      toDeck.lowShelf?.gain.setTargetAtTime(curves.inLowDb, now, 0.025);

      fromDeck.sweepFilter?.frequency.setTargetAtTime(curves.outHpfHz, now, 0.025);
      toDeck.sweepFilter?.frequency.setTargetAtTime(curves.inHpfHz, now, 0.025);
      fromDeck.sweepFilter?.Q.setTargetAtTime(curves.outFilterQ, now, 0.025);
      toDeck.sweepFilter?.Q.setTargetAtTime(curves.inFilterQ, now, 0.025);

      fromDeck.lpfFilter?.frequency.setTargetAtTime(curves.outLpfHz, now, 0.03);
      toDeck.lpfFilter?.frequency.setTargetAtTime(curves.inLpfHz, now, 0.03);
      fromDeck.lpfFilter?.Q.setTargetAtTime(curves.outFilterQ, now, 0.03);
      toDeck.lpfFilter?.Q.setTargetAtTime(curves.inFilterQ, now, 0.03);

      fromDeck.midPeak?.gain.setTargetAtTime(curves.outMidDb, now, 0.025);
      toDeck.midPeak?.gain.setTargetAtTime(curves.inMidDb, now, 0.025);

      fromDeck.highShelf?.gain.setTargetAtTime(curves.outHighDb, now, 0.025);
      toDeck.highShelf?.gain.setTargetAtTime(curves.inHighDb, now, 0.025);

      fromDeck.echoSendGain?.gain.setTargetAtTime(curves.outEchoSend, now, 0.025);
      toDeck.echoSendGain?.gain.setTargetAtTime(curves.inEchoSend, now, 0.025);
      fromDeck.echoFeedbackGain?.gain.setTargetAtTime(curves.outEchoFeedback, now, 0.025);

      fromDeck.reverbSendGain?.gain.setTargetAtTime(curves.outReverbSend, now, 0.03);
      toDeck.reverbSendGain?.gain.setTargetAtTime(curves.inReverbSend, now, 0.03);

      // Synthèse Riser passe-bande & Sub-Bass Impact boom pour les drops d'enchaînement
      if (curves.riserGain > 0.002) {
        this.ensureRiserRunning();
        this.riserFilter?.frequency.setTargetAtTime(curves.riserFreqHz, now, 0.025);
        this.riserGainNode?.gain.setTargetAtTime(curves.riserGain, now, 0.025);
      } else if (this.riserGainNode) {
        this.riserGainNode.gain.setTargetAtTime(0, now, 0.02);
      }
      if (curves.subImpactTrigger && !this.subImpactFired) {
        this.triggerSubImpact();
      }

      // Variation dynamique de vitesse/pitch temps réel (vinyl_brake, half_time_drop, backspin_cut)
      const currentStrategy = this.plannedTransition.strategy;
      if (
        currentStrategy === 'vinyl_brake' ||
        currentStrategy === 'half_time_drop' ||
        currentStrategy === 'backspin_cut'
      ) {
        setPitchPreservation(fromDeck.audio, curves.outPreservesPitch);
        fromDeck.audio.playbackRate = Math.max(
          0.52,
          Math.min(2.45, curves.outRateMultiplier)
        );
      }

      // Boucle rythmique temps réel : stutter_drop (1 -> 1/2 -> 1/4) ou loop_transition
      const loopWin = this.plannedTransition.loopWindow;
      if (curves.stutterDivision > 0) {
        const barSec = fromDeck.entry?.asset.analysis?.barSec ?? 2;
        const sliceLen = Math.max(0.24, barSec / curves.stutterDivision);
        const anchor = this.stutterAnchorSec ?? loopWin?.startSec ?? 0;
        if (fromDeck.audio.currentTime >= anchor + sliceLen) {
          fromDeck.audio.currentTime = anchor;
        }
      } else if (
        curves.loopActive &&
        loopWin &&
        loopWin.endSec > loopWin.startSec + 0.4 &&
        fromDeck.audio.currentTime >= loopWin.endSec
      ) {
        fromDeck.audio.currentTime = loopWin.startSec;
      }

      // Pont de tempo dual-deck (tempo_bridge) ou verrouillage de phase PLL classique
      const strategy = this.plannedTransition.strategy;
      if (strategy === 'tempo_bridge') {
        const { fromRate, toRate } = computeTempoBridgeRates(
          progress,
          this.plannedTransition.targetPlaybackRate
        );
        fromDeck.audio.playbackRate = fromRate;
        if (progress >= 0.35 && progress <= 0.58) {
          const lockedToRate = computePhaseLockRate(
            toRate,
            fromDeck.audio.currentTime || 0,
            toDeck.audio.currentTime || 0,
            fromDeck.entry?.asset.analysis,
            toDeck.entry?.asset.analysis
          );
          if (Math.abs(toDeck.audio.playbackRate - lockedToRate) > 0.002) {
            toDeck.audio.playbackRate = lockedToRate;
          }
        } else {
          toDeck.audio.playbackRate = toRate;
        }
      } else {
        const isBeatmatchedStrategy =
          strategy === 'beatmatch_blend' ||
          strategy === 'eq_transition' ||
          strategy === 'filter_sweep' ||
          strategy === 'intro_skip' ||
          strategy === 'outro_shorten' ||
          strategy === 'energy_lift' ||
          strategy === 'loop_transition' ||
          strategy === 'sub_swap_sculpt' ||
          (this.plannedTransition.choreography?.handoff.mode === 'beatmatched_sculpt' &&
            this.plannedTransition.targetPlaybackRate !== 1);

        if (isBeatmatchedStrategy) {
          const targetRate = this.plannedTransition.targetPlaybackRate;
          if (progress < 0.485) {
            const lockedRate = computePhaseLockRate(
              targetRate,
              fromDeck.audio.currentTime || 0,
              toDeck.audio.currentTime || 0,
              fromDeck.entry?.asset.analysis,
              toDeck.entry?.asset.analysis
            );
            if (Math.abs(toDeck.audio.playbackRate - lockedRate) > 0.002) {
              toDeck.audio.playbackRate = lockedRate;
            }
          } else if (progress < 0.55) {
            const currentToRate = toDeck.audio.playbackRate || 1;
            if (Math.abs(currentToRate - targetRate) > 0.001) {
              toDeck.audio.playbackRate = Number(
                (currentToRate + (targetRate - currentToRate) * 0.25).toFixed(4)
              );
            }
          } else if (targetRate !== 1) {
            const rampProgress = Math.min(
              1,
              0.515 + ((progress - 0.55) / 0.39) * 0.485
            );
            const { fromRate, toRate } = computeTempoRampRates(rampProgress, targetRate);
            toDeck.audio.playbackRate = progress >= 0.94 ? 1 : toRate;
            fromDeck.audio.playbackRate = curves.outGain > 0.04 ? fromRate : 1;
          } else {
            const currentToRate = toDeck.audio.playbackRate || 1;
            if (Math.abs(currentToRate - 1) > 0.0005) {
              const t = Math.min(1, Math.max(0, (progress - 0.55) / 0.39));
              const eased = t * t * (3 - 2 * t);
              toDeck.audio.playbackRate =
                progress >= 0.94
                  ? 1
                  : Number((currentToRate + (1 - currentToRate) * eased).toFixed(4));
            }
          }
        } else {
          const currentToRate = toDeck.audio.playbackRate || 1;
          if (Math.abs(currentToRate - 1) > 0.001 && progress >= 0.55) {
            const t = Math.min(1, Math.max(0, (progress - 0.55) / 0.39));
            const eased = t * t * (3 - 2 * t);
            toDeck.audio.playbackRate =
              progress >= 0.94
                ? 1
                : Number((currentToRate + (1 - currentToRate) * eased).toFixed(4));
          }
        }
      }

      this.plannedTransition = {
        ...this.plannedTransition,
        progress: Number(progress.toFixed(3)),
      };

      if (progress >= 1 || fromDeck.audio.ended) {
        this.completeTransition();
      }
    }

    const nowMs = performance.now();
    if (nowMs - this.lastEmitMs >= 110) {
      this.lastEmitMs = nowMs;
      this.emitState(false);
    }

    this.rafId = requestAnimationFrame(this.tick);
  };

  private startLoop(): void {
    if (this.rafId === null) {
      this.rafId = requestAnimationFrame(this.tick);
    }
  }

  private stopLoop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private toSnapshot(deck: InternalDeck): DeckSnapshot {
    if (deck.state === 'empty' || !deck.entry) {
      return emptyDeckSnapshot(deck.deckId);
    }
    const durationSec =
      Number.isFinite(deck.audio.duration) && deck.audio.duration > 0
        ? deck.audio.duration
        : deck.entry.asset.durationSec;

    return {
      deckId: deck.deckId,
      state: deck.state,
      assetId: deck.entry.asset.assetId,
      title: deck.entry.title,
      artist: deck.entry.artist,
      currentTimeSec: Number((deck.audio.currentTime || 0).toFixed(2)),
      durationSec: Number(durationSec.toFixed(2)),
      playbackRate: Number(deck.audio.playbackRate.toFixed(3)),
      gain: Number((deck.gainNode?.gain.value ?? 1).toFixed(2)),
      echoSend: Number((deck.echoSendGain?.gain.value ?? 0).toFixed(2)),
      filterHz: Math.round(deck.sweepFilter?.frequency.value ?? 20),
      lowDb: Number((deck.lowShelf?.gain.value ?? 0).toFixed(1)),
      midDb: Number((deck.midPeak?.gain.value ?? 0).toFixed(1)),
      highDb: Number((deck.highShelf?.gain.value ?? 0).toFixed(1)),
      bpm: deck.entry.asset.analysis?.bpm,
      camelotKey: deck.entry.asset.analysis?.camelotKey,
      waveformPeaks: deck.entry.asset.analysis?.waveformPeaks,
      lowPeaks: deck.entry.asset.analysis?.lowPeaks,
      highPeaks: deck.entry.asset.analysis?.highPeaks,
      error: deck.error,
    };
  }

  private buildStatusLabel(): string {
    if (!this.config.enabled && !this.transitionActive) {
      return 'AutoMix désactivé';
    }
    if (this.transitionActive && this.stemsBridgeActive) {
      return 'Mix · Stems (Duels)';
    }
    if (this.transitionActive && this.plannedTransition) {
      const fallbackLabel =
        this.plannedTransition.recipe?.signatureLabel ?? this.plannedTransition.strategy;
      return `Mix · Secours (${fallbackLabel})`;
    }
    const activeEntry = this.getDeck(this.activeDeckId).entry;
    const nextIndex = this.getNextIndex(false);
    const nextEntry = nextIndex >= 0 ? this.queue[nextIndex] : undefined;
    if (this.hasMatchingStemsBridge(activeEntry?.itemId, nextEntry?.itemId)) {
      return 'Prochain mix · Stems prêt';
    }
    if (this.isPreloadingNext || this.plannedTransition) {
      return 'Prochain titre prêt';
    }
    return 'AutoMix activé';
  }

  public getState(): EngineState {
    const nextIdx = this.currentIndex >= 0 ? this.getNextIndex(false) : -1;
    const followingIdx =
      nextIdx >= 0 && nextIdx !== this.currentIndex
        ? resolveNextIndex({
            currentIndex: nextIdx,
            order: this.playbackOrder,
            repeat: this.repeat,
            manual: false,
          })
        : -1;
    return {
      activeDeck: this.activeDeckId,
      queue: this.queue,
      currentIndex: this.currentIndex,
      nextIndex: nextIdx,
      followingIndex:
        followingIdx >= 0 && followingIdx !== nextIdx ? followingIdx : -1,
      decks: {
        A: this.toSnapshot(this.deckA),
        B: this.toSnapshot(this.deckB),
      },
      transition: this.plannedTransition,
      botStatusLabel: this.buildStatusLabel(),
      isPreloadingNext: this.isPreloadingNext,
      error: this.errorMsg,
      masterVolume: this.masterVolume,
      shuffle: this.shuffle,
      repeat: this.repeat,
      userFx: this.userFx,
      lastCompletedTransition: this.lastCompletedTransition,
      nextForceSafe: this.nextForceSafe,
      nextLockedStrategy: this.nextLockedStrategy,
      stemsBridgeReady: this.hasMatchingStemsBridge(
        this.getDeck(this.activeDeckId).entry?.itemId,
        nextIdx >= 0 ? this.queue[nextIdx]?.itemId : undefined
      ),
    };
  }

  public getFrequencyData(target: Uint8Array<ArrayBuffer>): boolean {
    if (!this.masterAnalyser) return false;
    this.masterAnalyser.getByteFrequencyData(target);
    return true;
  }

  public subscribe(listener: EngineListener): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emitState(force: boolean): void {
    if (force) {
      this.lastEmitMs = performance.now();
    }
    const snapshot = this.getState();
    for (const listener of this.listeners) {
      listener(snapshot);
    }
  }

  public dispose(): void {
    this.stopLoop();
    this.stopRiserAndFx();
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.isStartingTransition = false;
    this.preloadPromise = null;
    this.recreateAudioElement(this.deckA);
    this.recreateAudioElement(this.deckB);
    this.masterCompressor?.disconnect();
    this.masterLimiter?.disconnect();
    this.masterAnalyser?.disconnect();
    this.masterGain?.disconnect();
    this.sharedReverbConvolver?.disconnect();
    this.riserFilter?.disconnect();
    this.riserGainNode?.disconnect();
    this.masterCompressor = null;
    this.masterLimiter = null;
    this.masterAnalyser = null;
    this.masterGain = null;
    this.sharedReverbConvolver = null;
    this.sharedNoiseBuffer = null;
    this.riserFilter = null;
    this.riserGainNode = null;
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
