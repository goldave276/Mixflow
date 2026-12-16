import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ANALYSIS_VERSION, needsReanalysis } from '../analysisVersion';
import { analyzeAudioBlob, MAX_DECODE_BLOB_BYTES } from '../audioAnalyzer';
import { sharedAnalysisCache } from '../engine/cache/analysisCache';
import type {
  AnalyzerWorkerRequest,
  AnalyzerWorkerResponse,
} from '../mirAnalyzer.worker';
import type { TrackAnalysis } from '../../types/music';

function makeWorkerAnalysis(bpm = 126): TrackAnalysis {
  return {
    analysisVersion: ANALYSIS_VERSION,
    analysisKind: 'mir',
    bpm,
    confidence: 0.92,
    firstBeatSec: 0.1,
    barSec: 60 / (bpm / 4),
    camelotKey: '9A',
    musicalKey: 'E minor',
    cues: {
      introStartSec: 0,
      mixInSec: 4,
      dropSec: 16,
      mixOutSec: 160,
      outroEndSec: 180,
    },
    waveformPeaks: new Array<number>(64).fill(0.7),
    lowPeaks: new Array<number>(64).fill(0.5),
    highPeaks: new Array<number>(64).fill(0.4),
  };
}

class MockWorker {
  private readonly messageListeners = new Set<
    (event: MessageEvent<AnalyzerWorkerResponse>) => void
  >();
  private readonly errorListeners = new Set<(event: ErrorEvent) => void>();

  public addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject
  ): void {
    if (typeof listener !== 'function') return;
    if (type === 'message') {
      this.messageListeners.add(
        listener as (event: MessageEvent<AnalyzerWorkerResponse>) => void
      );
    } else if (type === 'error') {
      this.errorListeners.add(listener as (event: ErrorEvent) => void);
    }
  }

  public removeEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject
  ): void {
    if (typeof listener !== 'function') return;
    if (type === 'message') {
      this.messageListeners.delete(
        listener as (event: MessageEvent<AnalyzerWorkerResponse>) => void
      );
    } else if (type === 'error') {
      this.errorListeners.delete(listener as (event: ErrorEvent) => void);
    }
  }

  public postMessage(payload: AnalyzerWorkerRequest): void {
    workerHandler(this, payload);
  }

  public emitMessage(data: AnalyzerWorkerResponse): void {
    const event = { data } as MessageEvent<AnalyzerWorkerResponse>;
    for (const listener of this.messageListeners) {
      listener(event);
    }
  }

  public emitError(message: string): void {
    const event = { message } as ErrorEvent;
    for (const listener of this.errorListeners) {
      listener(event);
    }
  }
}

let workerHandler: (worker: MockWorker, payload: AnalyzerWorkerRequest) => void;
let postMessageSpy: ReturnType<typeof vi.fn>;
let audioContextOptionsSpy: ReturnType<typeof vi.fn>;
let decodeAudioDataMock: ReturnType<typeof vi.fn>;
let closeAudioCtxMock: ReturnType<typeof vi.fn>;
let audioBehavior: { mode: 'metadata'; duration: number } | { mode: 'error' };
let revokeObjectURLMock: ReturnType<typeof vi.fn>;
const NativeURL = globalThis.URL;

function installWindowWithAudioContext(hasAudioContext: boolean): void {
  if (!hasAudioContext) {
    vi.stubGlobal('window', { AudioContext: undefined });
    return;
  }

  class MockAudioContext {
    public constructor(options?: AudioContextOptions) {
      audioContextOptionsSpy(options);
    }
    public decodeAudioData = decodeAudioDataMock;
    public close = closeAudioCtxMock;
  }

  vi.stubGlobal('window', { AudioContext: MockAudioContext });
}

describe('audioAnalyzer — cache mémoire, décodage Worker et fallback navigateur', () => {
  beforeEach(() => {
    sharedAnalysisCache.clear();
    postMessageSpy = vi.fn();
    audioContextOptionsSpy = vi.fn();
    workerHandler = (worker, payload) => {
      postMessageSpy(payload);
      queueMicrotask(() => {
        worker.emitMessage({
          id: payload.id,
          analysis: makeWorkerAnalysis(128),
        });
      });
    };

    class StubWorker extends MockWorker {
      public override postMessage(payload: AnalyzerWorkerRequest): void {
        workerHandler(this, payload);
      }
    }

    vi.stubGlobal('Worker', StubWorker);

    decodeAudioDataMock = vi.fn().mockResolvedValue({
      duration: 180.256,
      numberOfChannels: 2,
      length: 44100,
      sampleRate: 44100,
      getChannelData: () => new Float32Array(44100),
    });
    closeAudioCtxMock = vi.fn().mockResolvedValue(undefined);
    installWindowWithAudioContext(true);

    audioBehavior = { mode: 'metadata', duration: 95.432 };

    class MockAudio {
      public preload = '';
      public duration = 0;
      public onloadedmetadata: (() => void) | null = null;
      public onerror: (() => void) | null = null;
      private _src = '';

      public get src(): string {
        return this._src;
      }

      public set src(value: string) {
        this._src = value;
        if (!value) return;
        queueMicrotask(() => {
          if (audioBehavior.mode === 'metadata') {
            this.duration = audioBehavior.duration;
            this.onloadedmetadata?.();
          } else {
            this.onerror?.();
          }
        });
      }
    }

    vi.stubGlobal('Audio', MockAudio);

    let urlCounter = 0;
    const createObjectURLMock = vi.fn(() => `blob:mock-${++urlCounter}`);
    revokeObjectURLMock = vi.fn();
    class StubURL extends NativeURL {
      public static override createObjectURL = createObjectURLMock;
      public static override revokeObjectURL = revokeObjectURLMock;
    }
    vi.stubGlobal('URL', StubURL);
  });

  afterEach(() => {
    sharedAnalysisCache.clear();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('décode via AudioContext + Worker au 1er appel et sert le cache mémoire ensuite', async () => {
    const blob = new Blob([new Uint8Array([1, 2, 3, 4])], { type: 'audio/mpeg' });

    const first = await analyzeAudioBlob(blob);

    expect(first.durationSec).toBe(180.26);
    expect(first.analysis.analysisVersion).toBe(ANALYSIS_VERSION);
    expect(first.analysis.analysisKind).toBe('mir');
    expect(first.analysis.bpm).toBe(128);
    expect(needsReanalysis(first.analysis)).toBe(false);
    expect(audioContextOptionsSpy).toHaveBeenCalledWith({ sampleRate: 11025 });
    expect(decodeAudioDataMock).toHaveBeenCalledTimes(1);
    expect(postMessageSpy).toHaveBeenCalledTimes(1);
    expect(closeAudioCtxMock).toHaveBeenCalledTimes(1);

    const second = await analyzeAudioBlob(blob);

    expect(second).toEqual(first);
    expect(decodeAudioDataMock).toHaveBeenCalledTimes(1);
    expect(postMessageSpy).toHaveBeenCalledTimes(1);
  });

  it('bascule sur le fallback si window.AudioContext est absent', async () => {
    installWindowWithAudioContext(false);
    audioBehavior = { mode: 'metadata', duration: 95.432 };
    const blob = new Blob([new Uint8Array([5, 6, 7])], { type: 'audio/mp4' });

    const result = await analyzeAudioBlob(blob);

    expect(result.durationSec).toBe(95.432);
    expect(result.analysis.analysisVersion).toBe(ANALYSIS_VERSION);
    expect(result.analysis.analysisKind).toBe('fallback');
    expect(result.analysis.bpm).toBe(120);
    expect(result.analysis.confidence).toBe(0.25);
    expect(result.analysis.waveformPeaks).toHaveLength(64);
    expect(result.analysis.mir).toBeUndefined();
    expect(needsReanalysis(result.analysis)).toBe(false);
    expect(revokeObjectURLMock).toHaveBeenCalledTimes(1);
    expect(postMessageSpy).not.toHaveBeenCalled();
  });

  it('bascule sur le fallback si decodeAudioData rejette sans polluer le cache mémoire', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    decodeAudioDataMock.mockRejectedValueOnce(new Error('EncodingError'));
    audioBehavior = { mode: 'metadata', duration: 64.128 };
    const blob = new Blob([new Uint8Array([8, 9, 10])], { type: 'audio/flac' });

    const fallback = await analyzeAudioBlob(blob);

    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(closeAudioCtxMock).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLMock).toHaveBeenCalledTimes(1);
    expect(fallback.durationSec).toBe(64.13);
    expect(fallback.analysis.analysisVersion).toBe(ANALYSIS_VERSION);
    expect(fallback.analysis.analysisKind).toBe('fallback');
    expect(fallback.analysis.bpm).toBe(120);
    expect(fallback.analysis.mir).toBeUndefined();
    expect(sharedAnalysisCache.size).toBe(0);

    // Un second appel peut retenter le décodage nominal puisque le fallback n'est pas mis en cache
    const retried = await analyzeAudioBlob(blob);
    expect(retried.analysis.bpm).toBe(128);
    expect(decodeAudioDataMock).toHaveBeenCalledTimes(2);
  });

  it('bascule sur le fallback si le Worker émet une erreur', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    workerHandler = (worker, payload) => {
      postMessageSpy(payload);
      queueMicrotask(() => {
        worker.emitError('Worker crash');
      });
    };
    audioBehavior = { mode: 'metadata', duration: 42.5 };
    const blob = new Blob([new Uint8Array([11, 12, 13])], { type: 'audio/ogg' });

    const result = await analyzeAudioBlob(blob);

    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(postMessageSpy).toHaveBeenCalledTimes(1);
    expect(closeAudioCtxMock).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLMock).toHaveBeenCalledTimes(1);
    expect(result.durationSec).toBe(42.5);
    expect(result.analysis.analysisVersion).toBe(ANALYSIS_VERSION);
    expect(result.analysis.analysisKind).toBe('fallback');
    expect(result.analysis.bpm).toBe(120);
    expect(result.analysis.mir).toBeUndefined();
  });

  it('produit un profil valide et révoque l’URL même en erreur totale (decodeAudioData + Audio.onerror)', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    decodeAudioDataMock.mockRejectedValueOnce(new Error('DecodeFailed'));
    audioBehavior = { mode: 'error' };
    const blob = new Blob([new Uint8Array([14, 15])], { type: 'audio/aac' });

    const result = await analyzeAudioBlob(blob);

    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(closeAudioCtxMock).toHaveBeenCalledTimes(1);
    expect(revokeObjectURLMock).toHaveBeenCalledTimes(1);
    expect(result.durationSec).toBe(0);
    expect(result.analysis.analysisVersion).toBe(ANALYSIS_VERSION);
    expect(result.analysis.analysisKind).toBe('fallback');
    expect(result.analysis.cues.outroEndSec).toBeGreaterThanOrEqual(1);
    expect(needsReanalysis(result.analysis)).toBe(false);
  });

  it('court-circuite decodeAudioData sur un fichier dépassant MAX_DECODE_BLOB_BYTES (garde-fou RAM)', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    audioBehavior = { mode: 'metadata', duration: 2400 };
    const oversizedBlob = {
      size: MAX_DECODE_BLOB_BYTES + 1,
      type: 'audio/wav',
      arrayBuffer: vi.fn(),
    } as unknown as Blob;

    const result = await analyzeAudioBlob(oversizedBlob);

    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(decodeAudioDataMock).not.toHaveBeenCalled();
    expect(postMessageSpy).not.toHaveBeenCalled();
    expect(revokeObjectURLMock).toHaveBeenCalledTimes(1);
    expect(result.durationSec).toBe(2400);
    expect(result.analysis.analysisVersion).toBe(ANALYSIS_VERSION);
    expect(result.analysis.analysisKind).toBe('fallback');
    expect(result.analysis.mir).toBeUndefined();
  });

  it('effectue un downmix stéréo direct (L+R)*0.5 quand AudioBuffer est déjà à 11025 Hz', async () => {
    const left = new Float32Array([0.8, -0.4, 0.2, 0.0]);
    const right = new Float32Array([0.2, 0.4, -0.6, -0.8]);
    decodeAudioDataMock.mockResolvedValueOnce({
      duration: 0.00036,
      numberOfChannels: 2,
      length: 4,
      sampleRate: 11025,
      getChannelData: (channel: number) => (channel === 0 ? left : right),
    });

    const blob = new Blob([new Uint8Array([21, 22, 23, 24])], { type: 'audio/mpeg' });
    await analyzeAudioBlob(blob);

    expect(audioContextOptionsSpy).toHaveBeenCalledWith({ sampleRate: 11025 });
    expect(postMessageSpy).toHaveBeenCalledTimes(1);
    const payload = postMessageSpy.mock.calls[0]?.[0] as AnalyzerWorkerRequest;
    expect(payload.sampleRate).toBe(11025);
    expect(payload.samples).toHaveLength(4);
    expect(payload.samples[0]).toBeCloseTo(0.5, 5);
    expect(payload.samples[1]).toBeCloseTo(0.0, 5);
    expect(payload.samples[2]).toBeCloseTo(-0.2, 5);
    expect(payload.samples[3]).toBeCloseTo(-0.4, 5);
    expect(closeAudioCtxMock).toHaveBeenCalledTimes(1);
  });
});
