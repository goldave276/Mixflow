export interface AudioIntelligenceSegment {
  readonly index: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly rmsDb: number;
  readonly spectralCentroidHz: number;
  readonly spectralBandwidthHz: number;
  readonly spectralRolloffHz: number;
  readonly zeroCrossingRate: number;
  readonly onsetStrength: number;
  readonly mfccMean: readonly number[];
  readonly chromaMean: readonly number[];
  readonly embedding: readonly number[] | null;
}

export interface AudioIntelligenceResult {
  readonly trackId: string;
  readonly modelId: string | null;
  readonly embeddingDimension: number;
  readonly embedding: readonly number[] | null;
  readonly durationSec: number;
  readonly sampleRate: number;
  readonly rmsDb: number;
  readonly peakDb: number;
  readonly spectralCentroidHz: number;
  readonly spectralBandwidthHz: number;
  readonly spectralRolloffHz: number;
  readonly zeroCrossingRate: number;
  readonly mfccMean: readonly number[];
  readonly chromaMean: readonly number[];
  readonly segments: readonly AudioIntelligenceSegment[];
}

export interface AudioIntelligenceHealth {
  readonly service: 'ok';
  readonly modelId: string;
  readonly modelStatus: 'not_loaded' | 'loading' | 'ready' | 'error';
}

export interface AudioIntelligenceAnalyzeOptions {
  readonly includeEmbedding?: boolean;
  readonly signal?: AbortSignal;
  readonly fileName?: string;
}

export class AudioIntelligenceError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'AudioIntelligenceError';
    this.status = status;
  }
}

type FetchFunction = typeof fetch;
type JsonRecord = Record<string, unknown>;

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null;
}

function requiredString(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`Réponse IA invalide : ${field}`);
  }
  return value;
}

function nullableString(value: unknown, field: string): string | null {
  if (value === null) return null;
  return requiredString(value, field);
}

function requiredNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`Réponse IA invalide : ${field}`);
  }
  return value;
}

function requiredNumberArray(value: unknown, field: string): readonly number[] {
  if (!Array.isArray(value) || value.some((item) => typeof item !== 'number' || !Number.isFinite(item))) {
    throw new Error(`Réponse IA invalide : ${field}`);
  }
  return value;
}

function parseSegment(value: unknown): AudioIntelligenceSegment {
  if (!isRecord(value)) throw new Error('Réponse IA invalide : segment');
  return {
    index: requiredNumber(value.index, 'segments.index'),
    startSec: requiredNumber(value.start_sec, 'segments.start_sec'),
    endSec: requiredNumber(value.end_sec, 'segments.end_sec'),
    rmsDb: requiredNumber(value.rms_db, 'segments.rms_db'),
    spectralCentroidHz: requiredNumber(value.spectral_centroid_hz, 'segments.spectral_centroid_hz'),
    spectralBandwidthHz: requiredNumber(value.spectral_bandwidth_hz, 'segments.spectral_bandwidth_hz'),
    spectralRolloffHz: requiredNumber(value.spectral_rolloff_hz, 'segments.spectral_rolloff_hz'),
    zeroCrossingRate: requiredNumber(value.zero_crossing_rate, 'segments.zero_crossing_rate'),
    onsetStrength: requiredNumber(value.onset_strength, 'segments.onset_strength'),
    mfccMean: requiredNumberArray(value.mfcc_mean, 'segments.mfcc_mean'),
    chromaMean: requiredNumberArray(value.chroma_mean, 'segments.chroma_mean'),
    embedding:
      value.embedding === null
        ? null
        : requiredNumberArray(value.embedding, 'segments.embedding'),
  };
}

function parseAnalyzeResponse(value: unknown): AudioIntelligenceResult {
  if (!isRecord(value) || !isRecord(value.acoustic) || !Array.isArray(value.segments)) {
    throw new Error('Réponse IA invalide');
  }
  const acoustic = value.acoustic;
  return {
    trackId: requiredString(value.track_id, 'track_id'),
    modelId: nullableString(value.model_id, 'model_id'),
    embeddingDimension: requiredNumber(value.embedding_dimension, 'embedding_dimension'),
    embedding:
      value.embedding === null
        ? null
        : requiredNumberArray(value.embedding, 'embedding'),
    durationSec: requiredNumber(acoustic.duration_sec, 'acoustic.duration_sec'),
    sampleRate: requiredNumber(acoustic.sample_rate, 'acoustic.sample_rate'),
    rmsDb: requiredNumber(acoustic.rms_db, 'acoustic.rms_db'),
    peakDb: requiredNumber(acoustic.peak_db, 'acoustic.peak_db'),
    spectralCentroidHz: requiredNumber(acoustic.spectral_centroid_hz, 'acoustic.spectral_centroid_hz'),
    spectralBandwidthHz: requiredNumber(acoustic.spectral_bandwidth_hz, 'acoustic.spectral_bandwidth_hz'),
    spectralRolloffHz: requiredNumber(acoustic.spectral_rolloff_hz, 'acoustic.spectral_rolloff_hz'),
    zeroCrossingRate: requiredNumber(acoustic.zero_crossing_rate, 'acoustic.zero_crossing_rate'),
    mfccMean: requiredNumberArray(acoustic.mfcc_mean, 'acoustic.mfcc_mean'),
    chromaMean: requiredNumberArray(acoustic.chroma_mean, 'acoustic.chroma_mean'),
    segments: value.segments.map(parseSegment),
  };
}

function parseHealthResponse(value: unknown): AudioIntelligenceHealth {
  if (!isRecord(value)) throw new Error('Réponse IA invalide : health');
  const modelStatus = value.model_status;
  if (
    modelStatus !== 'not_loaded' &&
    modelStatus !== 'loading' &&
    modelStatus !== 'ready' &&
    modelStatus !== 'error'
  ) {
    throw new Error('Réponse IA invalide : model_status');
  }
  return {
    service: 'ok',
    modelId: requiredString(value.model_id, 'model_id'),
    modelStatus,
  };
}

function defaultBaseUrl(): string {
  const configured = import.meta.env.VITE_AUDIO_AI_URL;
  return configured?.trim() || 'http://127.0.0.1:8000';
}

export class AudioIntelligenceClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: FetchFunction;

  constructor(baseUrl = defaultBaseUrl(), fetchImpl: FetchFunction = fetch) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.fetchImpl = fetchImpl;
  }

  async health(signal?: AbortSignal): Promise<AudioIntelligenceHealth> {
    const response = await this.fetchImpl(`${this.baseUrl}/health`, { signal });
    return this.parseResponse(response, parseHealthResponse);
  }

  async analyzeBlob(
    blob: Blob,
    options: AudioIntelligenceAnalyzeOptions = {}
  ): Promise<AudioIntelligenceResult> {
    const form = new FormData();
    form.append('file', blob, options.fileName ?? 'track.audio');
    const includeEmbedding = options.includeEmbedding ?? true;
    const query = new URLSearchParams({ include_embedding: String(includeEmbedding) });
    const response = await this.fetchImpl(
      `${this.baseUrl}/v1/analyze?${query.toString()}`,
      {
        method: 'POST',
        body: form,
        signal: options.signal,
      }
    );
    return this.parseResponse(response, parseAnalyzeResponse);
  }

  private async parseResponse<T>(
    response: Response,
    parser: (value: unknown) => T
  ): Promise<T> {
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      throw new AudioIntelligenceError('Réponse IA illisible', response.status);
    }
    if (!response.ok) {
      const detail = isRecord(payload) && typeof payload.detail === 'string'
        ? payload.detail
        : `Erreur du service IA (${response.status})`;
      throw new AudioIntelligenceError(detail, response.status);
    }
    try {
      return parser(payload);
    } catch (error) {
      throw new AudioIntelligenceError(
        error instanceof Error ? error.message : 'Réponse IA invalide',
        response.status
      );
    }
  }
}
