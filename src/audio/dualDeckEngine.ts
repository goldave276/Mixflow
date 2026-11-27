import { readAudioBlob } from '../storage/opfsStore';
import type {
  AutoMixConfig,
  BotTransitionPlan,
  DeckId,
  DeckSnapshot,
  LocalAudioAsset,
  TransitionStyle,
} from '../types/music';
import {
  buildTransitionPlan,
  computeBeatAlignedEntrySec,
  computeEchoDelaySec,
  computeTransitionCurves,
} from './autoMixBot';

export interface QueueEntry {
  readonly itemId: string;
  readonly title: string;
  readonly artist: string;
  readonly asset: LocalAudioAsset;
}

export interface EngineState {
  readonly activeDeck: DeckId;
  readonly queue: readonly QueueEntry[];
  readonly currentIndex: number;
  readonly decks: {
    readonly A: DeckSnapshot;
    readonly B: DeckSnapshot;
  };
  readonly transition: BotTransitionPlan | null;
  readonly botStatusLabel: string;
  readonly isPreloadingNext: boolean;
  readonly error: string | null;
}

interface InternalDeck {
  readonly deckId: DeckId;
  audio: HTMLAudioElement;
  sourceNode: MediaElementAudioSourceNode | null;
  lowShelf: BiquadFilterNode | null;
  midPeak: BiquadFilterNode | null;
  highShelf: BiquadFilterNode | null;
  sweepFilter: BiquadFilterNode | null;
  gainNode: GainNode | null;
  echoSendGain: GainNode | null;
  delayNode: DelayNode | null;
  echoFeedbackGain: GainNode | null;
  echoLpf: BiquadFilterNode | null;
  echoWetGain: GainNode | null;
  objectUrl: string | null;
  entry: QueueEntry | null;
  state: DeckSnapshot['state'];
  error?: string;
}

type EngineListener = (state: EngineState) => void;

function enablePitchPreservation(audio: HTMLAudioElement): void {
  if ('preservesPitch' in audio) {
    audio.preservesPitch = true;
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
  enablePitchPreservation(audio);

  return {
    deckId,
    audio,
    sourceNode: null,
    lowShelf: null,
    midPeak: null,
    highShelf: null,
    sweepFilter: null,
    gainNode: null,
    echoSendGain: null,
    delayNode: null,
    echoFeedbackGain: null,
    echoLpf: null,
    echoWetGain: null,
    objectUrl: null,
    entry: null,
    state: 'empty',
  };
}

export class DualDeckEngine {
  private ctx: AudioContext | null = null;
  private masterCompressor: DynamicsCompressorNode | null = null;
  private masterAnalyser: AnalyserNode | null = null;

  private readonly deckA: InternalDeck = createInternalDeck('A');
  private readonly deckB: InternalDeck = createInternalDeck('B');
  private activeDeckId: DeckId = 'A';

  private queue: readonly QueueEntry[] = [];
  private currentIndex = -1;
  private preloadedNextIndex = -1;
  private isPreloadingNext = false;

  private config: AutoMixConfig;
  private plannedTransition: BotTransitionPlan | null = null;
  private transitionStartCtxTime = 0;
  private transitionActive = false;
  private errorMsg: string | null = null;

  private rafId: number | null = null;
  private lastEmitMs = 0;
  private readonly listeners = new Set<EngineListener>();

  constructor(initialConfig: AutoMixConfig) {
    this.config = initialConfig;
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
      if (deck.deckId === this.activeDeckId && !this.transitionActive) {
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
      this.masterAnalyser = null;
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

      const analyser = this.ctx.createAnalyser();
      analyser.fftSize = 128;
      analyser.smoothingTimeConstant = 0.8;

      compressor.connect(analyser);
      analyser.connect(this.ctx.destination);

      this.masterCompressor = compressor;
      this.masterAnalyser = analyser;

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
    const lowShelf = ctx.createBiquadFilter();
    lowShelf.type = 'lowshelf';
    lowShelf.frequency.value = 240;

    const midPeak = ctx.createBiquadFilter();
    midPeak.type = 'peaking';
    midPeak.frequency.value = 1000;
    midPeak.Q.value = 0.9;

    const highShelf = ctx.createBiquadFilter();
    highShelf.type = 'highshelf';
    highShelf.frequency.value = 4200;

    const sweepFilter = ctx.createBiquadFilter();
    sweepFilter.type = 'highpass';
    sweepFilter.frequency.value = 25;
    sweepFilter.Q.value = 0.7;

    const gainNode = ctx.createGain();
    gainNode.gain.value = deck.deckId === this.activeDeckId ? 1 : 0;

    // Bus Send Echo-Out synchronisé au BPM (Pioneer-style)
    const echoSendGain = ctx.createGain();
    echoSendGain.gain.value = 0;

    const delayNode = ctx.createDelay(1.5);
    delayNode.delayTime.value = 0.25;

    const echoLpf = ctx.createBiquadFilter();
    echoLpf.type = 'lowpass';
    echoLpf.frequency.value = 2600;
    echoLpf.Q.value = 0.7;

    const echoFeedbackGain = ctx.createGain();
    echoFeedbackGain.gain.value = 0.42;

    const echoWetGain = ctx.createGain();
    echoWetGain.gain.value = 0.85;

    source.connect(lowShelf);
    lowShelf.connect(midPeak);
    midPeak.connect(highShelf);
    highShelf.connect(sweepFilter);

    // Branche Dry
    sweepFilter.connect(gainNode);
    gainNode.connect(destination);

    // Branche Send Echo-Out
    sweepFilter.connect(echoSendGain);
    echoSendGain.connect(delayNode);
    delayNode.connect(echoLpf);
    echoLpf.connect(echoWetGain);
    echoWetGain.connect(destination);
    echoLpf.connect(echoFeedbackGain);
    echoFeedbackGain.connect(delayNode);

    deck.sourceNode = source;
    deck.lowShelf = lowShelf;
    deck.midPeak = midPeak;
    deck.highShelf = highShelf;
    deck.sweepFilter = sweepFilter;
    deck.gainNode = gainNode;
    deck.echoSendGain = echoSendGain;
    deck.delayNode = delayNode;
    deck.echoFeedbackGain = echoFeedbackGain;
    deck.echoLpf = echoLpf;
    deck.echoWetGain = echoWetGain;
  }

  private resetDeckProcessing(deck: InternalDeck, targetGain: number): void {
    const now = this.ctx?.currentTime ?? 0;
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
      deck.sweepFilter.frequency.setTargetAtTime(25, now, 0.02);
    }
    if (deck.echoSendGain && this.ctx) {
      deck.echoSendGain.gain.setTargetAtTime(0, now, 0.02);
    }
    if (deck.echoFeedbackGain && this.ctx) {
      deck.echoFeedbackGain.gain.setTargetAtTime(0, now, 0.02);
    }
    deck.audio.playbackRate = 1;
  }

  private resetDeckAudioNodes(deck: InternalDeck): void {
    deck.sourceNode = null;
    deck.lowShelf = null;
    deck.midPeak = null;
    deck.highShelf = null;
    deck.sweepFilter = null;
    deck.gainNode = null;
    deck.echoSendGain = null;
    deck.delayNode = null;
    deck.echoFeedbackGain = null;
    deck.echoLpf = null;
    deck.echoWetGain = null;
  }

  private recreateAudioElement(deck: InternalDeck): void {
    this.unloadDeck(deck);
    this.resetDeckAudioNodes(deck);
    const fresh = new Audio();
    fresh.crossOrigin = 'anonymous';
    fresh.preload = 'auto';
    enablePitchPreservation(fresh);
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
    entry: QueueEntry
  ): Promise<boolean> {
    this.unloadDeck(deck);
    deck.entry = entry;
    deck.state = 'loading';
    this.emitState(true);

    const blob = await readAudioBlob(entry.asset.opfsPath);
    if (!blob) {
      deck.state = 'error';
      deck.error = 'Fichier audio introuvable en cache local (OPFS/IDB).';
      this.emitState(true);
      return false;
    }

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
    const nextIndex = this.currentIndex + 1;
    const nextEntry = nextIndex < this.queue.length ? this.queue[nextIndex] : undefined;

    if (!this.config.enabled || !activeDeck.entry || !nextEntry) {
      this.plannedTransition = null;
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
      fromAnalysis: activeDeck.entry.asset.analysis,
      toAnalysis: nextEntry.asset.analysis,
    });
  }

  public setConfig(config: AutoMixConfig): void {
    this.config = config;
    if (!this.transitionActive) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public loadQueue(items: readonly QueueEntry[], startIndex = -1): void {
    this.queue = items;
    if (startIndex >= 0 && startIndex < items.length) {
      void this.playTrackAt(startIndex);
      return;
    }
    if (items.length === 0) {
      this.currentIndex = -1;
      this.plannedTransition = null;
      this.transitionActive = false;
      this.unloadDeck(this.deckA);
      this.unloadDeck(this.deckB);
    } else if (!this.transitionActive) {
      this.refreshTransitionPlan();
    }
    this.emitState(true);
  }

  public async playTrackAt(index: number): Promise<void> {
    const entry = this.queue[index];
    if (!entry) return;

    this.errorMsg = null;
    this.transitionActive = false;
    this.plannedTransition = null;
    this.preloadedNextIndex = -1;

    await this.ensureAudioGraph();

    const targetDeckId = this.activeDeckId;
    const otherDeckId = this.getOtherDeckId(targetDeckId);
    const activeDeck = this.getDeck(targetDeckId);
    const otherDeck = this.getDeck(otherDeckId);

    this.unloadDeck(otherDeck);
    this.resetDeckProcessing(otherDeck, 0);

    this.currentIndex = index;
    const loaded = await this.loadEntryIntoDeck(activeDeck, entry);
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
      if (this.ctx?.state === 'suspended') {
        await this.ctx.resume();
      }
      await activeDeck.audio.play();
      activeDeck.state = 'playing';
      this.updateMediaSessionMetadata(entry);
      this.refreshTransitionPlan();
      this.startLoop();
      this.emitState(true);
    } catch {
      activeDeck.state = 'paused';
      this.errorMsg = 'Appuie sur Lecture pour démarrer l’audio sur mobile.';
      this.emitState(true);
    }
  }

  public async togglePlayPause(): Promise<void> {
    if (this.currentIndex === -1 && this.queue.length > 0) {
      await this.playTrackAt(0);
      return;
    }

    await this.ensureAudioGraph();
    const activeDeck = this.getDeck(this.activeDeckId);
    if (activeDeck.state === 'empty') return;

    if (activeDeck.audio.paused) {
      await activeDeck.audio.play();
      activeDeck.state = 'playing';
      if (this.transitionActive && this.plannedTransition) {
        const incoming = this.getDeck(this.plannedTransition.toDeck);
        if (incoming.state !== 'empty' && incoming.audio.paused) {
          await incoming.audio.play();
          incoming.state = 'playing';
        }
      }
      this.startLoop();
    } else {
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
    const maxTime = Number.isFinite(activeDeck.audio.duration)
      ? activeDeck.audio.duration
      : activeDeck.entry.asset.durationSec;
    activeDeck.audio.currentTime = Math.max(0, Math.min(maxTime, timeSec));
    this.emitState(true);
  }

  public async skipNext(): Promise<void> {
    if (this.queue.length === 0) return;
    const nextIndex = this.currentIndex + 1;
    if (nextIndex < this.queue.length) {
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
    const prevIndex = Math.max(0, this.currentIndex - 1);
    await this.playTrackAt(prevIndex);
  }

  public async triggerTransitionNow(): Promise<void> {
    if (this.transitionActive) return;
    const nextIndex = this.currentIndex + 1;
    if (nextIndex >= this.queue.length) return;

    await this.ensureAudioGraph();
    if (!this.plannedTransition) {
      this.refreshTransitionPlan();
    }
    if (!this.plannedTransition) return;

    await this.preloadNextTrackIfNeeded(true);
    await this.beginTransition();
  }

  private async preloadNextTrackIfNeeded(force = false): Promise<void> {
    const nextIndex = this.currentIndex + 1;
    if (nextIndex >= this.queue.length) return;
    if (this.preloadedNextIndex === nextIndex || this.isPreloadingNext) return;

    const activeDeck = this.getDeck(this.activeDeckId);
    const duration = activeDeck.audio.duration || activeDeck.entry?.asset.durationSec || 0;
    const triggerAt = this.plannedTransition?.triggerAtSec ?? duration * 0.7;

    if (
      !force &&
      activeDeck.audio.currentTime < duration * 0.5 &&
      activeDeck.audio.currentTime < triggerAt - 16
    ) {
      return;
    }

    const nextEntry = this.queue[nextIndex];
    if (!nextEntry) return;

    this.isPreloadingNext = true;
    this.emitState(true);

    const otherDeck = this.getDeck(this.getOtherDeckId(this.activeDeckId));
    const ok = await this.loadEntryIntoDeck(otherDeck, nextEntry);
    this.isPreloadingNext = false;
    if (ok) {
      this.preloadedNextIndex = nextIndex;
    }
    this.emitState(true);
  }

  private async beginTransition(): Promise<void> {
    if (this.transitionActive || !this.plannedTransition || !this.ctx) return;
    const nextIndex = this.currentIndex + 1;
    const nextEntry = this.queue[nextIndex];
    if (!nextEntry) return;

    const fromDeck = this.getDeck(this.plannedTransition.fromDeck);
    const toDeck = this.getDeck(this.plannedTransition.toDeck);
    if (toDeck.state === 'empty' || toDeck.entry?.itemId !== nextEntry.itemId) {
      const ok = await this.loadEntryIntoDeck(toDeck, nextEntry);
      if (!ok) return;
    }

    const toDuration =
      Number.isFinite(toDeck.audio.duration) && toDeck.audio.duration > 0
        ? toDeck.audio.duration
        : nextEntry.asset.durationSec;

    const entryCue = computeBeatAlignedEntrySec({
      deckACurrentTime: fromDeck.audio.currentTime || 0,
      toDurationSec: toDuration,
      fromAnalysis: fromDeck.entry?.asset.analysis,
      toAnalysis: nextEntry.asset.analysis,
      skipDeadIntro: this.config.skipDeadIntro,
      beatPhaseSync: this.config.beatPhaseSync,
    });
    if (entryCue > 0.05 && entryCue < toDuration - 3) {
      toDeck.audio.currentTime = entryCue;
    }

    // Initialiser les courbes DSP et le Send Echo-Out synchronisé au BPM de Deck A
    const effectiveStyle = this.plannedTransition.style;
    const initialCurves = computeTransitionCurves(0, effectiveStyle);
    const now = this.ctx.currentTime;
    const echoDelay = computeEchoDelaySec(fromDeck.entry?.asset.analysis?.bpm, 0.5);

    fromDeck.delayNode?.delayTime.setValueAtTime(echoDelay, now);
    fromDeck.echoFeedbackGain?.gain.setTargetAtTime(0.42, now, 0.02);

    toDeck.gainNode?.gain.setTargetAtTime(initialCurves.inGain, now, 0.015);
    toDeck.lowShelf?.gain.setTargetAtTime(initialCurves.inLowDb, now, 0.015);
    toDeck.midPeak?.gain.setTargetAtTime(initialCurves.inMidDb, now, 0.015);
    toDeck.highShelf?.gain.setTargetAtTime(initialCurves.inHighDb, now, 0.015);
    toDeck.sweepFilter?.frequency.setTargetAtTime(initialCurves.inFilterHz, now, 0.015);
    toDeck.echoSendGain?.gain.setTargetAtTime(initialCurves.inEchoSend, now, 0.015);
    toDeck.audio.playbackRate = this.plannedTransition.targetPlaybackRate;

    try {
      await toDeck.audio.play();
      toDeck.state = 'playing';
      this.transitionActive = true;
      this.transitionStartCtxTime = this.ctx.currentTime;
      this.plannedTransition = {
        ...this.plannedTransition,
        echoDelaySec: echoDelay,
        isActive: true,
        progress: 0,
      };
      this.startLoop();
      this.emitState(true);
    } catch {
      await this.playTrackAt(nextIndex);
    }
  }

  private completeTransition(): void {
    if (!this.plannedTransition) return;

    const outgoingDeck = this.getDeck(this.plannedTransition.fromDeck);
    const incomingDeck = this.getDeck(this.plannedTransition.toDeck);

    this.unloadDeck(outgoingDeck);
    this.resetDeckProcessing(outgoingDeck, 0);
    this.resetDeckProcessing(incomingDeck, 1);

    this.activeDeckId = incomingDeck.deckId;
    this.currentIndex = this.currentIndex + 1;
    this.preloadedNextIndex = -1;
    this.transitionActive = false;
    this.plannedTransition = null;

    this.updateMediaSessionMetadata(incomingDeck.entry);
    this.refreshTransitionPlan();
    this.emitState(true);
  }

  private async handleTrackEnded(): Promise<void> {
    const nextIndex = this.currentIndex + 1;
    if (nextIndex < this.queue.length) {
      await this.playTrackAt(nextIndex);
      return;
    }
    const activeDeck = this.getDeck(this.activeDeckId);
    activeDeck.state = 'paused';
    this.stopLoop();
    this.emitState(true);
  }

  private tick = (): void => {
    const activeDeck = this.getDeck(this.activeDeckId);
    if (activeDeck.state !== 'playing' && !this.transitionActive) {
      this.rafId = null;
      return;
    }

    if (!this.transitionActive && this.config.enabled && this.plannedTransition) {
      void this.preloadNextTrackIfNeeded(false);

      if (activeDeck.audio.currentTime >= this.plannedTransition.triggerAtSec) {
        void this.beginTransition();
      }
    }

    if (this.transitionActive && this.plannedTransition && this.ctx) {
      const elapsed = this.ctx.currentTime - this.transitionStartCtxTime;
      const progress = Math.min(
        1,
        elapsed / Math.max(1, this.plannedTransition.durationSec)
      );

      const effectiveStyle = this.plannedTransition.style;
      const curves = computeTransitionCurves(progress, effectiveStyle);

      const fromDeck = this.getDeck(this.plannedTransition.fromDeck);
      const toDeck = this.getDeck(this.plannedTransition.toDeck);
      const now = this.ctx.currentTime;

      fromDeck.gainNode?.gain.setTargetAtTime(curves.outGain, now, 0.025);
      toDeck.gainNode?.gain.setTargetAtTime(curves.inGain, now, 0.025);

      fromDeck.lowShelf?.gain.setTargetAtTime(curves.outLowDb, now, 0.025);
      toDeck.lowShelf?.gain.setTargetAtTime(curves.inLowDb, now, 0.025);

      fromDeck.midPeak?.gain.setTargetAtTime(curves.outMidDb, now, 0.025);
      toDeck.midPeak?.gain.setTargetAtTime(curves.inMidDb, now, 0.025);

      fromDeck.highShelf?.gain.setTargetAtTime(curves.outHighDb, now, 0.025);
      toDeck.highShelf?.gain.setTargetAtTime(curves.inHighDb, now, 0.025);

      fromDeck.sweepFilter?.frequency.setTargetAtTime(curves.outFilterHz, now, 0.03);
      toDeck.sweepFilter?.frequency.setTargetAtTime(curves.inFilterHz, now, 0.03);

      fromDeck.echoSendGain?.gain.setTargetAtTime(curves.outEchoSend, now, 0.025);
      toDeck.echoSendGain?.gain.setTargetAtTime(curves.inEchoSend, now, 0.025);

      // Glissement de tempo harmonique après le Bass-Swap (50% -> 100%)
      if (progress > 0.5 && this.plannedTransition.targetPlaybackRate !== 1) {
        const ramp = (progress - 0.5) / 0.5;
        const targetRate = this.plannedTransition.targetPlaybackRate;
        const toRate = targetRate + (1 - targetRate) * ramp;
        toDeck.audio.playbackRate = Number(toRate.toFixed(4));

        if (this.config.harmonicTempoRamp) {
          const fromEndRate = 1 / targetRate;
          const fromRate = 1 + (fromEndRate - 1) * ramp;
          fromDeck.audio.playbackRate = Number(fromRate.toFixed(4));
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
      filterHz: Math.round(deck.sweepFilter?.frequency.value ?? 25),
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
    if (!this.config.enabled) {
      return 'Bot DJ en pause (enchaînement standard)';
    }
    if (this.transitionActive && this.plannedTransition) {
      const pct = Math.round(this.plannedTransition.progress * 100);
      const bars = this.plannedTransition.transitionBars;
      const styleMap: Record<TransitionStyle, string> = {
        phrase_16:
          this.plannedTransition.progress >= 0.52
            ? `💥 ${bars}-Bar · Basses sur B`
            : this.plannedTransition.progress >= 0.48
              ? `⚡ ${bars}-Bar · Bass-Swap !`
              : `🎛️ ${bars}-Bar · Montée Deck B`,
        bass_swap:
          this.plannedTransition.progress >= 0.45 &&
          this.plannedTransition.progress <= 0.55
            ? '⚡ Club Bass-Swap'
            : `🎛️ ${bars}-Bar Bass-Swap`,
        echo_drop:
          this.plannedTransition.progress >= 0.66
            ? '💥 Drop 100% !'
            : this.plannedTransition.progress >= 0.55
              ? '🌊 Echo-Out Cut'
              : '⚡ Tension HPF + Echo',
        smooth_fade: `AutoMix Doux (${bars} bars)`,
      };
      const label = styleMap[this.plannedTransition.style];
      return `${label} · ${pct}%`;
    }
    if (this.isPreloadingNext) {
      return `Pré-chargement Deck ${this.getOtherDeckId(this.activeDeckId)}…`;
    }
    if (this.plannedTransition) {
      const remaining = Math.max(
        0,
        Math.round(
          this.plannedTransition.triggerAtSec -
            this.getDeck(this.activeDeckId).audio.currentTime
        )
      );
      return `Bot prêt · Mix Out dans ${remaining}s`;
    }
    return 'En veille · Fin de file';
  }

  public getState(): EngineState {
    return {
      activeDeck: this.activeDeckId,
      queue: this.queue,
      currentIndex: this.currentIndex,
      decks: {
        A: this.toSnapshot(this.deckA),
        B: this.toSnapshot(this.deckB),
      },
      transition: this.plannedTransition,
      botStatusLabel: this.buildStatusLabel(),
      isPreloadingNext: this.isPreloadingNext,
      error: this.errorMsg,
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
    this.recreateAudioElement(this.deckA);
    this.recreateAudioElement(this.deckB);
    this.masterCompressor?.disconnect();
    this.masterAnalyser?.disconnect();
    this.masterCompressor = null;
    this.masterAnalyser = null;
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
