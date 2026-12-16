import type { TrackAnalysis } from '../types/music';
import { ANALYSIS_VERSION } from './analysisVersion';
import {
  AnalysisMemoryCache,
  sharedAnalysisCache,
} from './engine/cache/analysisCache';
import type {
  AnalyzerWorkerRequest,
  AnalyzerWorkerResponse,
} from './mirAnalyzer.worker';

const TARGET_ANALYSIS_SAMPLE_RATE = 11025;
/**
 * Garde-fou RAM mobile : au-delà de 80 Mo compressés/bruts, decodeAudioData
 * en PCM Float32 stéréo peut saturer la mémoire d'un appareil d'entrée de gamme.
 */
export const MAX_DECODE_BLOB_BYTES = 80 * 1024 * 1024;
export const DURATION_METADATA_TIMEOUT_MS = 5000;

let sharedWorker: Worker | null = null;
let jobSeq = 0;

function getAnalyzerWorker(): Worker {
  if (!sharedWorker) {
    sharedWorker = new Worker(
      new URL('./mirAnalyzer.worker.ts', import.meta.url),
      { type: 'module' }
    );
  }
  return sharedWorker;
}

function buildFallbackAnalysis(durationSec: number): TrackAnalysis {
  const safeDuration = Math.max(1, durationSec);
  const leadOut = Math.min(12, Math.max(6, safeDuration * 0.3));
  return {
    // Version courante volontaire : évite une boucle de re-décodage à chaque boot
    // pour un fichier que le navigateur ne sait pas décoder (profil sans `mir`).
    analysisVersion: ANALYSIS_VERSION,
    analysisKind: 'fallback',
    analysisWarnings: [
      'Analyse MIR indisponible : BPM, tonalité et points de transition sont estimés.',
    ],
    bpm: 120,
    confidence: 0.25,
    firstBeatSec: 0,
    barSec: 2,
    camelotKey: '8A',
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      mixInSec: 0,
      dropSec: 0,
      mixOutSec: Number(Math.max(2, safeDuration - leadOut).toFixed(2)),
      outroEndSec: Number(safeDuration.toFixed(2)),
    },
    waveformPeaks: new Array<number>(64).fill(0.45),
    lowPeaks: new Array<number>(64).fill(0.4),
    highPeaks: new Array<number>(64).fill(0.4),
  };
}

function extractDurationFromElement(blob: Blob): Promise<number> {
  return new Promise<number>((resolve) => {
    const url = URL.createObjectURL(blob);
    const audio = new Audio();
    const cleanup = () => {
      if (timerId !== undefined) globalThis.clearTimeout(timerId);
      audio.src = '';
      URL.revokeObjectURL(url);
    };
    let timerId: number | undefined;
    audio.preload = 'metadata';
    audio.onloadedmetadata = () => {
      const d = Number.isFinite(audio.duration) ? audio.duration : 0;
      cleanup();
      resolve(d);
    };
    audio.onerror = () => {
      cleanup();
      resolve(0);
    };
    timerId = globalThis.setTimeout(() => {
      cleanup();
      resolve(0);
    }, DURATION_METADATA_TIMEOUT_MS);
    audio.src = url;
  });
}

function downsampleBufferToMono(audioBuffer: AudioBuffer): {
  readonly samples: Float32Array;
  readonly sampleRate: number;
} {
  const channels = audioBuffer.numberOfChannels;
  const sourceLength = audioBuffer.length;
  const sourceRate = audioBuffer.sampleRate;

  if (sourceRate === TARGET_ANALYSIS_SAMPLE_RATE) {
    if (channels <= 0) {
      return { samples: new Float32Array(sourceLength), sampleRate: TARGET_ANALYSIS_SAMPLE_RATE };
    }
    if (channels === 1) {
      return {
        samples: new Float32Array(audioBuffer.getChannelData(0)),
        sampleRate: TARGET_ANALYSIS_SAMPLE_RATE,
      };
    }
    if (channels === 2) {
      const left = audioBuffer.getChannelData(0);
      const right = audioBuffer.getChannelData(1);
      const out = new Float32Array(sourceLength);
      for (let i = 0; i < sourceLength; i++) {
        out[i] = ((left[i] ?? 0) + (right[i] ?? 0)) * 0.5;
      }
      return { samples: out, sampleRate: TARGET_ANALYSIS_SAMPLE_RATE };
    }
    const out = new Float32Array(sourceLength);
    const channelData: Float32Array[] = [];
    for (let c = 0; c < channels; c++) {
      channelData.push(audioBuffer.getChannelData(c));
    }
    const invChannels = 1 / channels;
    for (let i = 0; i < sourceLength; i++) {
      let sum = 0;
      for (let c = 0; c < channels; c++) {
        sum += channelData[c]?.[i] ?? 0;
      }
      out[i] = sum * invChannels;
    }
    return { samples: out, sampleRate: TARGET_ANALYSIS_SAMPLE_RATE };
  }

  const step = Math.max(1, Math.floor(sourceRate / TARGET_ANALYSIS_SAMPLE_RATE));
  const outSampleRate = sourceRate / step;
  const outLength = Math.floor(sourceLength / step);
  const out = new Float32Array(outLength);

  const channelData: Float32Array[] = [];
  for (let c = 0; c < channels; c++) {
    channelData.push(audioBuffer.getChannelData(c));
  }

  for (let i = 0; i < outLength; i++) {
    const srcIdx = i * step;
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      sum += channelData[c]?.[srcIdx] ?? 0;
    }
    out[i] = sum / Math.max(1, channels);
  }

  return { samples: out, sampleRate: outSampleRate };
}

function runWorkerAnalysis(
  samples: Float32Array,
  sampleRate: number,
  durationSec: number
): Promise<TrackAnalysis> {
  return new Promise<TrackAnalysis>((resolve, reject) => {
    const worker = getAnalyzerWorker();
    const jobId = `job_${++jobSeq}`;

    const onMessage = (event: MessageEvent<AnalyzerWorkerResponse>) => {
      if (event.data.id !== jobId) return;
      cleanup();
      resolve(event.data.analysis);
    };

    const onError = (err: ErrorEvent) => {
      cleanup();
      reject(new Error(err.message || 'Erreur Worker d’analyse audio'));
    };

    const cleanup = () => {
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
    };

    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', onError);

    const payload: AnalyzerWorkerRequest = {
      id: jobId,
      samples,
      sampleRate,
      durationSec,
    };

    // Transfère le buffer en zero-copy pour libérer la RAM du thread principal immédiatement
    worker.postMessage(payload, [samples.buffer]);
  });
}

export async function analyzeAudioBlob(blob: Blob): Promise<{
  readonly durationSec: number;
  readonly analysis: TrackAnalysis;
}> {
  const cacheSig = AnalysisMemoryCache.buildSignature(blob);
  const cached = sharedAnalysisCache.get(cacheSig);
  if (cached) {
    return cached;
  }

  if (blob.size > MAX_DECODE_BLOB_BYTES) {
    console.warn(
      `[MixFlow] Fichier volumineux (${(blob.size / (1024 * 1024)).toFixed(1)} Mo > ${(MAX_DECODE_BLOB_BYTES / (1024 * 1024)).toFixed(0)} Mo) : analyse fallback pour préserver la RAM.`
    );
    const durationSec = await extractDurationFromElement(blob);
    return {
      durationSec: Number(durationSec.toFixed(2)),
      analysis: buildFallbackAnalysis(durationSec),
    };
  }

  let decodeCtx: AudioContext | null = null;
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const AudioCtx = window.AudioContext;
    if (!AudioCtx) {
      const durationSec = await extractDurationFromElement(blob);
      return { durationSec, analysis: buildFallbackAnalysis(durationSec) };
    }

    decodeCtx = new AudioCtx({ sampleRate: TARGET_ANALYSIS_SAMPLE_RATE });
    const decoded = await decodeCtx.decodeAudioData(arrayBuffer);
    const durationSec = Number(decoded.duration.toFixed(2));
    const { samples, sampleRate } = downsampleBufferToMono(decoded);
    const analysis = await runWorkerAnalysis(samples, sampleRate, durationSec);
    const result = { durationSec, analysis };
    sharedAnalysisCache.set(cacheSig, result);
    return result;
  } catch (err) {
    console.warn('[MixFlow] Fallback analyse audio:', err);
    const durationSec = await extractDurationFromElement(blob);
    return {
      durationSec: Number(durationSec.toFixed(2)),
      analysis: buildFallbackAnalysis(durationSec),
    };
  } finally {
    if (decodeCtx) {
      try {
        await decodeCtx.close();
      } catch {
        // Ignorer la fermeture si déjà fermée
      }
    }
  }
}
