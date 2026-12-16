import { readAudioBlob } from '../storage/opfsStore';
import type {
  AutoMixConfig,
  BotTransitionPlan,
  DeckId,
  DeckSnapshot,
  LocalAudioAsset,
} from '../types/music';
import {
  buildFallbackCrossfadePlan,
  computeEchoDelaySec,
  computeEqualPowerCrossfade,
} from './transitionFallback';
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
  toBotTransitionPlan,
  type TransitionPlanContract,
} from './ai/transitionPlanContract';
import type { DjAction } from './engine/types';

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

  private masterVolume: number;
  private shuffle: boolean;
  private repeat: RepeatMode;
  private shuffleSeed: number;
  private playbackOrder: readonly number[] = [];
  private transitionToIndex = -1;
  private transitionTargetItemId: string | null = null;
  private transitionFailureKey: string | null = null;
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
  private transitionExpectedFromBaseSec = 0;
  private transitionStartCtxTime = 0;
  private transitionPausedAtCtxTime: number | null = null;
  private transitionActive = false;
  private isStartingTransition = false;
  private transitionLoops: Partial<
    Record<DeckId, { readonly startSec: number; readonly endSec: number }>
  > = {};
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
  private stemsBridgePausedFromA = false;
  private stemsBridgeHandoffCtxTime = 0;
  private stemsBridgeRate = 1;
  private stemsBridgeFromTrim = 1;
  private stemsBridgeToTrim = 1;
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

  private readTransitionActionValue(
    actions: readonly DjAction[],
    deckId: DeckId,
    type: 'set-gain' | 'set-eq' | 'set-filter' | 'set-playback-rate' | 'set-echo' | 'set-reverb',
    field: string,
    atSec: number,
    filterMode?: 'lowpass' | 'highpass'
  ): number | null {
    const points = actions
      .filter(
        (action) => {
          if (action.deck !== deckId || action.type !== type) return false;
          return (
            type !== 'set-filter' ||
            filterMode === undefined ||
            (action.type === 'set-filter' && action.mode === filterMode)
          );
        }
      )
      .map((action) => {
        const rawValue = (action as unknown as Record<string, unknown>)[field];
        return {
          atSec: action.atSec,
          value: typeof rawValue === 'number' && Number.isFinite(rawValue) ? rawValue : null,
        };
      })
      .filter((point): point is { atSec: number; value: number } => point.value !== null)
      .sort((left, right) => left.atSec - right.atSec);

    const first = points[0];
    if (!first) return null;
    if (atSec <= first.atSec) return first.value;
    const last = points[points.length - 1];
    if (!last) return first.value;
    if (atSec >= last.atSec) return last.value;

    for (let index = 1; index < points.length; index += 1) {
      const right = points[index];
      const left = points[index - 1];
      if (!right || !left || atSec > right.atSec) continue;
      const span = Math.max(0.001, right.atSec - left.atSec);
      const progress = Math.max(0, Math.min(1, (atSec - left.atSec) / span));
      return left.value + (right.value - left.value) * progress;
    }
    return last.value;
  }

  private applyAiTransitionActions(plan: BotTransitionPlan, atSec: number): void {
    const actions = plan.actions;
    if (!actions || actions.length === 0 || !this.ctx) return;
    const now = this.ctx.currentTime;
    const decks = [this.getDeck('A'), this.getDeck('B')];

    for (const deck of decks) {
      const gain = this.readTransitionActionValue(actions, deck.deckId, 'set-gain', 'value', atSec);
      if (gain !== null) {
        deck.gainNode?.gain.setTargetAtTime(Math.max(0, Math.min(1.5, gain)), now, 0.025);
      }

      const lowDb = this.readTransitionActionValue(actions, deck.deckId, 'set-eq', 'lowDb', atSec);
      const midDb = this.readTransitionActionValue(actions, deck.deckId, 'set-eq', 'midDb', atSec);
      const highDb = this.readTransitionActionValue(actions, deck.deckId, 'set-eq', 'highDb', atSec);
      if (lowDb !== null) deck.lowShelf?.gain.setTargetAtTime(lowDb, now, 0.025);
      if (midDb !== null) deck.midPeak?.gain.setTargetAtTime(midDb, now, 0.025);
      if (highDb !== null) deck.highShelf?.gain.setTargetAtTime(highDb, now, 0.025);

      const highpassHz = this.readTransitionActionValue(actions, deck.deckId, 'set-filter', 'hz', atSec, 'highpass');
      const lowpassHz = this.readTransitionActionValue(actions, deck.deckId, 'set-filter', 'hz', atSec, 'lowpass');
      const highpassQ = this.readTransitionActionValue(actions, deck.deckId, 'set-filter', 'q', atSec, 'highpass');
      const lowpassQ = this.readTransitionActionValue(actions, deck.deckId, 'set-filter', 'q', atSec, 'lowpass');
      if (highpassHz !== null) deck.sweepFilter?.frequency.setTargetAtTime(Math.max(20, Math.min(22050, highpassHz)), now, 0.025);
      if (lowpassHz !== null) deck.lpfFilter?.frequency.setTargetAtTime(Math.max(20, Math.min(22050, lowpassHz)), now, 0.025);
      if (highpassQ !== null) deck.sweepFilter?.Q.setTargetAtTime(Math.max(0.1, Math.min(20, highpassQ)), now, 0.025);
      if (lowpassQ !== null) deck.lpfFilter?.Q.setTargetAtTime(Math.max(0.1, Math.min(20, lowpassQ)), now, 0.025);

      const echoSend = this.readTransitionActionValue(actions, deck.deckId, 'set-echo', 'send', atSec);
      const echoDelaySec = this.readTransitionActionValue(actions, deck.deckId, 'set-echo', 'delaySec', atSec);
      if (echoSend !== null) {
        const boundedSend = Math.max(0, Math.min(1, echoSend));
        deck.echoSendGain?.gain.setTargetAtTime(boundedSend, now, 0.025);
        deck.echoFeedbackGain?.gain.setTargetAtTime(boundedSend > 0.01 ? 0.38 : 0, now, 0.025);
      }
      if (echoDelaySec !== null) {
        deck.delayNode?.delayTime.setTargetAtTime(Math.max(0, Math.min(2, echoDelaySec)), now, 0.025);
      }

      const reverbSend = this.readTransitionActionValue(actions, deck.deckId, 'set-reverb', 'send', atSec);
      if (reverbSend !== null) {
        deck.reverbSendGain?.gain.setTargetAtTime(Math.max(0, Math.min(1, reverbSend)), now, 0.025);
      }

      const playbackRate = this.readTransitionActionValue(
        actions,
        deck.deckId,
        'set-playback-rate',
        'value',
        atSec
      );
      if (playbackRate !== null) {
        deck.audio.playbackRate = Math.max(0.5, Math.min(2, playbackRate));
      }

      const loopActions = actions
        .filter(
          (action): action is Extract<DjAction, { type: 'start-loop' }> =>
            action.type === 'start-loop' && action.deck === deck.deckId && action.atSec <= atSec
        )
        .sort((left, right) => right.atSec - left.atSec);
      const loop = loopActions[0];
      if (loop) {
        this.transitionLoops[deck.deckId] = { startSec: loop.startSec, endSec: loop.endSec };
      }

      const hasCut = actions.some(
        (action) => action.type === 'cut-deck' && action.deck === deck.deckId && action.atSec <= atSec
      );
      if (hasCut) deck.gainNode?.gain.setTargetAtTime(0, now, 0.025);

      const activeLoop = this.transitionLoops[deck.deckId];
      if (
        activeLoop &&
        Number.isFinite(deck.audio.currentTime) &&
        deck.audio.currentTime >= activeLoop.endSec
      ) {
        deck.audio.currentTime = activeLoop.startSec;
      }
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

    const pairKey = this.transitionPairKey(activeDeck.entry.itemId, nextEntry.itemId);
    if (pairKey !== this.transitionFailureKey) {
      this.transitionFailureKey = null;
    } else {
      this.plannedTransition = null;
      return;
    }

    const matchingBridge = this.hasMatchingStemsBridge(activeDeck.entry.itemId, nextEntry.itemId);
    if (
      this.authoritativePlan &&
      this.authoritativePlan.fromItemId === activeDeck.entry.itemId &&
      this.authoritativePlan.toItemId === nextEntry.itemId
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

    this.plannedTransition = buildFallbackCrossfadePlan({
      fromDeck: this.activeDeckId,
      toDeck: this.getOtherDeckId(this.activeDeckId),
      fromDurationSec: durationSec,
      fromAnalysis: activeDeck.entry.asset.analysis,
      toAnalysis: nextEntry.asset.analysis,
    });
    if (this.stemsBridge && matchingBridge) {
      this.plannedTransition = {
        ...this.plannedTransition,
        triggerAtSec: this.stemsBridge.startASec,
      };
    }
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
    this.transitionFailureKey = null;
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
    this.transitionFailureKey = null;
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
    if (
      !payload.fromItemId ||
      !payload.toItemId ||
      !payload.wavUrl ||
      !Number.isFinite(payload.startASec) ||
      !Number.isFinite(payload.resumeBSec) ||
      !Number.isFinite(payload.durationSec) ||
      payload.startASec < 0 ||
      payload.resumeBSec < 0 ||
      payload.durationSec <= 0
    ) {
      return false;
    }
    const epoch = this.playbackEpoch;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 30_000);
    try {
      await this.ensureAudioGraph();
      if (!this.ctx || epoch !== this.playbackEpoch) return false;
      const response = await fetch(payload.wavUrl, { signal: controller.signal });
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
    } finally {
      window.clearTimeout(timeoutId);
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
    this.stemsBridgePausedFromA = false;
    this.stemsBridgeHandoffCtxTime = 0;
    this.stemsBridgeRate = 1;
    this.stemsBridgeFromTrim = 1;
    this.stemsBridgeToTrim = 1;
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

  private transitionPairKey(fromItemId?: string, toItemId?: string): string | null {
    if (!fromItemId || !toItemId) return null;
    return `${fromItemId}\u0000${toItemId}`;
  }

  /**
   * Annulation d'urgence d'une transition active avec retour propre sur le deck actif
   * et remise à zéro de tous les filtres, gains et vitesses.
   */
  public cancelActiveTransitionToSafeFallback(): void {
    if (!this.transitionActive && !this.isStartingTransition) return;
    const failedPlan = this.plannedTransition;
    if (failedPlan) {
      this.transitionFailureKey = this.transitionPairKey(
        this.getDeck(failedPlan.fromDeck).entry?.itemId,
        this.getDeck(failedPlan.toDeck).entry?.itemId
      );
    }
    this.playbackEpoch++;
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.transitionActive = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.plannedTransition = null;
    this.transitionToIndex = -1;
    this.transitionTargetItemId = null;
    this.transitionLoops = {};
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
        this.transitionFailureKey = null;
        this.preloadedNextIndex = -1;
        if (!config.enabled) {
          const incoming = this.getDeck(this.getOtherDeckId(this.activeDeckId));
          if (incoming.entry) {
            incoming.audio.pause();
            incoming.audio.currentTime = 0;
            incoming.audio.playbackRate = 1;
            this.resetDeckProcessing(incoming, 0);
          }
        }
      }
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public loadQueue(items: readonly QueueEntry[], startIndex = -1): void {
    const seenIds = new Set<string>();
    for (const item of items) {
      if (!item.itemId || seenIds.has(item.itemId)) {
        this.errorMsg = 'Queue invalide : identifiants de morceaux dupliqués ou vides.';
        this.emitState(true);
        return;
      }
      seenIds.add(item.itemId);
    }

    if (this.transitionActive || this.isStartingTransition) {
      this.playbackEpoch++;
      this.stopStemsBridge();
      this.stemsBridge = null;
      this.postBridgeRateGlide = null;
      this.transitionActive = false;
      this.transitionPausedAtCtxTime = null;
      this.isStartingTransition = false;
      this.preloadPromise = null;
      this.isPreloadingNext = false;
      this.preloadedNextIndex = -1;
      this.transitionToIndex = -1;
      this.transitionTargetItemId = null;
      this.transitionFailureKey = null;
      this.transitionLoops = {};
      this.plannedTransition = null;
      const incoming = this.getDeck(this.getOtherDeckId(this.activeDeckId));
      this.unloadDeck(incoming);
      this.resetDeckProcessing(incoming, 0);
    }

    this.queue = items;
    this.transitionFailureKey = null;
    if (startIndex >= 0 && startIndex < items.length) {
      this.rebuildPlaybackOrder(startIndex);
      void this.playTrackAt(startIndex);
      return;
    }
    if (items.length === 0) {
      this.playbackEpoch++;
      this.stopLoop();
      this.stopStemsBridge();
      this.stemsBridge = null;
      this.postBridgeRateGlide = null;
      this.currentIndex = -1;
      this.playbackOrder = [];
      this.plannedTransition = null;
      this.transitionActive = false;
      this.isStartingTransition = false;
      this.preloadPromise = null;
      this.isPreloadingNext = false;
      this.preloadedNextIndex = -1;
      this.transitionToIndex = -1;
      this.transitionTargetItemId = null;
      this.transitionFailureKey = null;
      this.transitionLoops = {};
      this.authoritativePlan = null;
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

  /** Arrêt complet : annule toute transition, décharge le deck entrant, remet à 0. */
  public stop(): void {
    this.playbackEpoch++;
    this.stopLoop();
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.postBridgeRateGlide = null;
    this.transitionActive = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.preloadPromise = null;
    this.isPreloadingNext = false;
    this.preloadedNextIndex = -1;
    this.plannedTransition = null;
    this.transitionToIndex = -1;
    this.transitionTargetItemId = null;
    this.transitionFailureKey = null;
    this.transitionLoops = {};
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
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.postBridgeRateGlide = null;
    this.transitionActive = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.preloadPromise = null;
    this.isPreloadingNext = false;
    this.plannedTransition = null;
    this.preloadedNextIndex = -1;
    this.transitionToIndex = -1;
    this.transitionTargetItemId = null;
    this.transitionFailureKey = null;
    this.transitionLoops = {};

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
      if (this.transitionActive && this.plannedTransition && !this.stemsBridgeActive) {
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
      this.stopStemsBridge();
      this.stemsBridge = null;
      this.transitionActive = false;
      this.transitionPausedAtCtxTime = null;
      this.isStartingTransition = false;
      this.plannedTransition = null;
      this.transitionToIndex = -1;
      this.transitionTargetItemId = null;
      this.transitionFailureKey = null;
      this.transitionLoops = {};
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
      this.transitionLoops = {};
      const planPairKey = this.transitionPairKey(
        this.getDeck(plan.fromDeck).entry?.itemId,
        nextEntry.itemId
      );
      const isPlanStillCurrent = (): boolean =>
        epoch === this.playbackEpoch &&
        this.plannedTransition?.fromDeck === plan.fromDeck &&
        this.plannedTransition?.toDeck === plan.toDeck &&
        this.getNextIndex(false) === nextIndex &&
        this.transitionPairKey(this.getDeck(plan.fromDeck).entry?.itemId, nextEntry.itemId) ===
          planPairKey;

      if (this.preloadPromise) {
        await this.preloadPromise;
      }
      if (!isPlanStillCurrent()) return;

      const fromDeck = this.getDeck(plan.fromDeck);
      const toDeck = this.getDeck(plan.toDeck);
      if (toDeck.state === 'empty' || toDeck.entry?.itemId !== nextEntry.itemId) {
        const ok = await this.loadEntryIntoDeck(toDeck, nextEntry, epoch);
        if (!ok) {
          this.transitionFailureKey = planPairKey;
          this.plannedTransition = null;
          return;
        }
      }
      if (!isPlanStillCurrent() || toDeck.entry?.itemId !== nextEntry.itemId) return;

      const bridgeNowTime = fromDeck.audio.currentTime || 0;
      const bridgeOffsetCandidate = bridgeNowTime - (this.stemsBridge?.startASec ?? bridgeNowTime);
      if (
        this.hasMatchingStemsBridge(fromDeck.entry?.itemId, nextEntry.itemId) &&
        this.stemsBridge &&
        this.ctx &&
        this.masterCompressor &&
        bridgeOffsetCandidate < this.stemsBridge.durationSec - 2.5
      ) {
        const bridge = this.stemsBridge;
        const bridgeRate = Math.max(0.85, Math.min(1.15, plan.targetPlaybackRate || 1));
        const preRollSec = Math.min(0.85, Math.max(0.35, bridge.durationSec * 0.05));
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
            Math.max(0, bridge.durationSec - 2.0),
            (fromDeck.audio.currentTime || bridge.startASec) - bridge.startASec
          )
        );
        const fromTrim = Math.max(
          0.25,
          Math.min(1.5, fromDeck.entry?.asset.analysis?.mir?.loudness.recommendedTrimGain ?? 1)
        );
        const toTrim = Math.max(
          0.25,
          Math.min(1.5, nextEntry.asset.analysis?.mir?.loudness.recommendedTrimGain ?? 1)
        );
        const source = this.ctx.createBufferSource();
        source.buffer = bridge.buffer;
        const bridgeGain = this.ctx.createGain();
        const now = this.ctx.currentTime;
        const entryFadeSec = 0.12;
        bridgeGain.gain.setValueAtTime(0, now);
        bridgeGain.gain.linearRampToValueAtTime(fromTrim, now + entryFadeSec);
        source.connect(bridgeGain);
        bridgeGain.connect(this.masterCompressor);
        if (fromDeck.gainNode) {
          fromDeck.gainNode.gain.setValueAtTime(fromDeck.gainNode.gain.value, now);
          fromDeck.gainNode.gain.linearRampToValueAtTime(0, now + entryFadeSec);
        }
        source.start(now, startOffset);

        this.stemsBridgeSource = source;
        this.stemsBridgeGain = bridgeGain;
        this.stemsBridgeActive = true;
        this.stemsBridgeHandedOffB = false;
        this.stemsBridgePreStartedB = false;
        this.stemsBridgePausedFromA = false;
        this.stemsBridgeHandoffCtxTime = 0;
        this.stemsBridgeRate = bridgeRate;
        this.stemsBridgeFromTrim = fromTrim;
        this.stemsBridgeToTrim = toTrim;
        this.transitionToIndex = nextIndex;
        this.transitionTargetItemId = nextEntry.itemId;
        this.transitionStartCtxTime = now - startOffset;
        this.transitionPausedAtCtxTime = null;
        this.transitionActive = true;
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

      const toDuration =
        Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
          ? toDeck.audio.duration
          : nextEntry.asset.durationSec;

      const entryCue = Math.max(
        0,
        Math.min(Math.max(0, toDuration - 3), plan.entrySec ?? 0)
      );
      const incomingRemainingSec = Math.max(0, toDuration - entryCue);
      if (incomingRemainingSec < 0.35) {
        throw new Error('La piste entrante est trop courte pour une transition sûre.');
      }
      const outgoingAvailableSec =
        remainingSec > 0.35 ? Math.max(0.1, remainingSec - 0.35) : plan.durationSec;
      const incomingAvailableSec = Math.max(0.1, incomingRemainingSec - 0.1);
      const effectiveDurationSec = Number(
        Math.min(plan.durationSec, outgoingAvailableSec, incomingAvailableSec).toFixed(2)
      );
      if (effectiveDurationSec < 0.1) {
        throw new Error('Durée de transition calculée invalide.');
      }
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

      // Secours hors-ligne : crossfade égal-puissance pur sans pitch warping.
      const now = this.ctx.currentTime;
      const toTrim =
        nextEntry.asset.analysis?.mir?.loudness.recommendedTrimGain ?? 1;

      this.transitionExpectedFromBaseSec = fromDeck.audio.currentTime || 0;
      toDeck.trimGain?.gain.cancelScheduledValues(now);
      toDeck.trimGain?.gain.setValueAtTime(toTrim, now);
      toDeck.gainNode?.gain.cancelScheduledValues(now);
      toDeck.gainNode?.gain.setValueAtTime(0, now);
      toDeck.audio.playbackRate = 1;

      // Stop/lecture forcée pendant les await (chargement/seek) : abandon propre.
      if (!isPlanStillCurrent()) return;

      try {
        await toDeck.audio.play();
        if (!isPlanStillCurrent() || toDeck.entry?.itemId !== nextEntry.itemId) {
          toDeck.audio.pause();
          return;
        }
        toDeck.state = 'playing';
        this.transitionPausedAtCtxTime = null;
        this.transitionActive = true;
        this.transitionToIndex = nextIndex;
        this.transitionTargetItemId = nextEntry.itemId;
        this.transitionStartCtxTime = this.ctx.currentTime;
        this.plannedTransition = {
          ...plan,
          durationSec: effectiveDurationSec,
          isActive: true,
          progress: 0,
        };
        this.startLoop();
        this.emitState(true);
      } catch {
        toDeck.audio.pause();
        this.resetDeckProcessing(toDeck, 0);
        this.transitionActive = false;
        this.plannedTransition = null;
        this.transitionToIndex = -1;
        this.transitionPausedAtCtxTime = null;
        this.preloadedNextIndex = -1;
        this.transitionTargetItemId = null;
        this.transitionFailureKey = planPairKey;
        this.errorMsg = 'Le deck entrant n’a pas pu démarrer : transition conservée sur A.';
        this.emitState(true);
      }
    } catch (error) {
      if (epoch !== this.playbackEpoch) return;
      const currentPlan = this.plannedTransition;
      const pairKey = currentPlan
        ? this.transitionPairKey(
            this.getDeck(currentPlan.fromDeck).entry?.itemId,
            this.getDeck(currentPlan.toDeck).entry?.itemId
          )
        : null;
      this.stopStemsBridge();
      this.stemsBridge = null;
      this.postBridgeRateGlide = null;
      if (currentPlan) {
        const incoming = this.getDeck(currentPlan.toDeck);
        incoming.audio.pause();
        this.unloadDeck(incoming);
        this.resetDeckProcessing(incoming, 0);
      }
      this.transitionFailureKey = pairKey;
      this.transitionActive = false;
      this.transitionPausedAtCtxTime = null;
      this.transitionToIndex = -1;
      this.preloadedNextIndex = -1;
      this.transitionTargetItemId = null;
      this.transitionLoops = {};
      this.plannedTransition = null;
      this.errorMsg =
        error instanceof Error && error.message
          ? error.message
          : 'Transition abandonnée : le deck entrant n’est pas prêt.';
      this.emitState(true);
    } finally {
      this.isStartingTransition = false;
    }
  }

  private completeTransition(): void {
    if (!this.plannedTransition) return;

    const completedPlan = this.plannedTransition;
    const outgoingDeck = this.getDeck(completedPlan.fromDeck);
    const incomingDeck = this.getDeck(completedPlan.toDeck);

    // Basculer activeDeckId avant resetDeckProcessing pour réappliquer userFx sur le nouveau deck actif.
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
    this.stopStemsBridge();
    this.stemsBridge = null;
    this.activeDeckId = incomingDeck.deckId;
    this.unloadDeck(outgoingDeck);
    this.resetDeckProcessing(outgoingDeck, 0);
    this.resetDeckProcessing(incomingDeck, 1);

    const completedItemId = this.transitionTargetItemId ?? incomingDeck.entry?.itemId;
    const resolvedIndex = completedItemId
      ? this.queue.findIndex((entry) => entry.itemId === completedItemId)
      : -1;
    this.currentIndex =
      resolvedIndex >= 0
        ? resolvedIndex
        : this.transitionToIndex >= 0
          ? this.transitionToIndex
          : this.currentIndex + 1;
    this.reshuffleOnCycleEndIfNeeded();
    this.transitionToIndex = -1;
    this.preloadedNextIndex = -1;
    this.preloadPromise = null;
    this.isPreloadingNext = false;
    this.transitionActive = false;
    this.transitionPausedAtCtxTime = null;
    this.isStartingTransition = false;
    this.transitionTargetItemId = null;
    this.transitionFailureKey = null;
    this.transitionLoops = {};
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
        if (epoch !== this.playbackEpoch || activeDeck.entry?.itemId !== this.queue[this.currentIndex]?.itemId) {
          activeDeck.audio.pause();
          return;
        }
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
        const handoffFadeSec = 0.35;
        const preRollSec = Math.min(1.4, Math.max(0.6, bridgeDur * 0.06));
        const fromDeck = this.getDeck(this.plannedTransition.fromDeck);
        const toDeck = this.getDeck(this.plannedTransition.toDeck);
        const toDur =
          Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
            ? toDeck.audio.duration
            : (toDeck.entry?.asset.durationSec ?? 180);
        const resumeTarget = Math.max(0, Math.min(Math.max(0, toDur - 2), this.stemsBridge.resumeBSec));

        if (!this.stemsBridgePausedFromA && elapsed >= 0.16 && !fromDeck.audio.paused) {
          this.stemsBridgePausedFromA = true;
          fromDeck.audio.pause();
        }

        if (!this.stemsBridgeHandedOffB && this.stemsBridgeGain && elapsed >= 0.14) {
          const trimProgress = Math.min(1, Math.max(0, (elapsed / Math.max(1, bridgeDur) - 0.15) / 0.7));
          const targetBridgeTrim =
            this.stemsBridgeFromTrim +
            (this.stemsBridgeToTrim - this.stemsBridgeFromTrim) * trimProgress;
          this.stemsBridgeGain.gain.setTargetAtTime(targetBridgeTrim, this.ctx.currentTime, 0.06);
        }

        if (!this.stemsBridgePreStartedB && elapsed >= Math.max(0.1, bridgeDur - preRollSec)) {
          this.stemsBridgePreStartedB = true;
          const remaining = Math.max(0, bridgeDur - elapsed);
          const preStartPos = Math.max(0, resumeTarget - remaining * bridgeRate);
          toDeck.audio.playbackRate = bridgeRate;
          if (Math.abs((toDeck.audio.currentTime || 0) - preStartPos) > 0.04) {
            toDeck.audio.currentTime = preStartPos;
          }
          if (toDeck.trimGain) {
            toDeck.trimGain.gain.setValueAtTime(this.stemsBridgeToTrim, this.ctx.currentTime);
          }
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

        const toReadyForHandoff =
          toDeck.state === 'playing' &&
          toDeck.audio.currentTime >= resumeTarget - handoffFadeSec * bridgeRate;
        if (
          !this.stemsBridgeHandedOffB &&
          this.stemsBridgePreStartedB &&
          (toReadyForHandoff || elapsed >= bridgeDur - handoffFadeSec)
        ) {
          this.stemsBridgeHandedOffB = true;
          fromDeck.audio.pause();
          const remaining = Math.max(0, bridgeDur - elapsed);
          const expectedBNow = Math.max(0, resumeTarget - remaining * bridgeRate);
          if (toDeck.state === 'playing' && Math.abs((toDeck.audio.currentTime || 0) - expectedBNow) > 0.045) {
            toDeck.audio.currentTime = expectedBNow;
          }
          const now = this.ctx.currentTime;
          this.stemsBridgeHandoffCtxTime = now;
          if (this.stemsBridgeGain) {
            this.stemsBridgeGain.gain.cancelScheduledValues(now);
            this.stemsBridgeGain.gain.setValueAtTime(this.stemsBridgeGain.gain.value, now);
            this.stemsBridgeGain.gain.linearRampToValueAtTime(0, now + handoffFadeSec);
          }
          if (toDeck.gainNode) {
            toDeck.gainNode.gain.cancelScheduledValues(now);
            toDeck.gainNode.gain.setValueAtTime(0, now);
            toDeck.gainNode.gain.linearRampToValueAtTime(1, now + handoffFadeSec);
          }
        } else if (
          this.stemsBridgeHandedOffB &&
          this.ctx.currentTime - this.stemsBridgeHandoffCtxTime >= handoffFadeSec + 0.05
        ) {
          this.completeTransition();
          return;
        }
        const nowMs = performance.now();
        if (nowMs - this.lastEmitMs >= 100) {
          this.lastEmitMs = nowMs;
          this.emitState(false);
        }
        this.rafId = requestAnimationFrame(this.tick);
        return;
      }

      const fromDeckCheck = this.getDeck(this.plannedTransition.fromDeck);
      const toDeckCheck = this.getDeck(this.plannedTransition.toDeck);
      const expectedFromSec =
        this.transitionExpectedFromBaseSec + elapsed * (fromDeckCheck.audio.playbackRate || 1);
      const excessiveDrift =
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

      const fromDeck = this.getDeck(this.plannedTransition.fromDeck);
      const toDeck = this.getDeck(this.plannedTransition.toDeck);
      const now = this.ctx.currentTime;
      const hasGainActions = Boolean(
        this.plannedTransition.actions?.some(
          (action) => action.type === 'set-gain' || action.type === 'cut-deck'
        )
      );
      if (!hasGainActions) {
        const { outGain, inGain } = computeEqualPowerCrossfade(progress);
        fromDeck.gainNode?.gain.setTargetAtTime(outGain, now, 0.025);
        toDeck.gainNode?.gain.setTargetAtTime(inGain, now, 0.025);
      }
      this.applyAiTransitionActions(
        this.plannedTransition,
        fromDeck.audio.currentTime || 0
      );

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

    let currentTimeSec = deck.audio.currentTime || 0;
    if (
      this.transitionActive &&
      this.stemsBridgeActive &&
      this.stemsBridge &&
      this.ctx &&
      deck.deckId === this.activeDeckId
    ) {
      const elapsed = Math.max(0, this.ctx.currentTime - this.transitionStartCtxTime);
      currentTimeSec = Math.min(durationSec, this.stemsBridge.startASec + elapsed);
    }

    return {
      deckId: deck.deckId,
      state: deck.state,
      assetId: deck.entry.asset.assetId,
      title: deck.entry.title,
      artist: deck.entry.artist,
      currentTimeSec: Number(currentTimeSec.toFixed(2)),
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
      return `Mix · Secours (${this.plannedTransition.strategy})`;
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
    this.masterCompressor = null;
    this.masterLimiter = null;
    this.masterAnalyser = null;
    this.masterGain = null;
    this.sharedReverbConvolver = null;
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
