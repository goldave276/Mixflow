import {
  parseTransitionPlanContract,
  type TransitionPlanContract,
} from './transitionPlanContract';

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

export interface AudioIntelligencePreview {
  readonly previewId: string;
  readonly previewUrl: string;
  readonly outputPath: string;
  readonly bpmA: number;
  readonly bpmB: number;
  readonly stretchRateB: number;
  readonly transitionSec: number;
  readonly bars: number;
  readonly startASec: number;
  readonly startBSec: number;
  readonly candidatesEvaluated: number;
  readonly selectedProfile: string;
  readonly planApplied: boolean;
  readonly transitionPlan: TransitionPlanContract | null;
  readonly bridgeStartASec: number | null;
  readonly bridgeResumeBSec: number | null;
  readonly bridgeDurationSec: number | null;
  readonly stemFallbackReason: string | null;
}

export interface AudioIntelligencePreviewOptions {
  readonly bars?: number;
  readonly minBars?: number;
  readonly maxBars?: number;
  readonly risk?: number;
  readonly maxStretch?: number;
  readonly fileNameA?: string;
  readonly fileNameB?: string;
  readonly signal?: AbortSignal;
  readonly preferenceGoodProbability?: number;
  readonly transitionPlan?: TransitionPlanContract;
  readonly useStems?: boolean;
  readonly intent?: string;
  readonly outputFormat?: 'wav' | 'opus';
}

export interface DuelStatus {
  readonly tasteReady: boolean;
  readonly duelCount: number;
  readonly policyReady: boolean;
  readonly experienceCount: number;
  readonly stemsAvailable: boolean;
}

export const DUEL_REASON_TAGS = [
  { id: 'entree_trop_longue', label: 'Entrée trop longue' },
  { id: 'voix_decalee', label: 'Voix décalée' },
  { id: 'drums_decales', label: 'Drums décalés' },
  { id: 'basses_empilees', label: 'Basses empilées' },
  { id: 'trop_de_superposition', label: 'Trop de superposition' },
  { id: 'coupe_brutale', label: 'Coupe brutale' },
  { id: 'artefacts_stems', label: 'Artefacts stems' },
  { id: 'juste_un_crossfade', label: 'Juste un crossfade' },
  { id: 'relais_reussi', label: 'Relais réussi' },
] as const;

export type DuelReasonTag = (typeof DUEL_REASON_TAGS)[number]['id'];

export const DUEL_ARCHETYPE_LABELS: Readonly<Record<string, string>> = {
  bass_swap: 'Bass Swap',
  drum_relay: 'Drum Relay',
  filter_echo_out: 'Filter Echo Out',
  loop_riser: 'Loop Riser',
  break_cut: 'Break Cut',
  stereo_bass_swap: 'Stéréo Bass Swap',
  stereo_crossfade: 'Stéréo Crossfade',
};

export interface DuelPair {
  readonly duelId: string;
  readonly pair: string;
  readonly mode: 'stems' | 'stereo';
  readonly archetypeA: string;
  readonly archetypeB: string;
  readonly bars: number;
  readonly durationSec: number;
  readonly risk: number;
  readonly previewAUrl: string;
  readonly previewBUrl: string;
  readonly scoreA: number;
  readonly scoreB: number;
  readonly vocalOverlapA: number;
  readonly vocalOverlapB: number;
  readonly featuresA: readonly number[];
  readonly featuresB: readonly number[];
}

export interface PairPreferenceExample {
  readonly leftEmbedding: readonly number[];
  readonly rightEmbedding: readonly number[];
  readonly label: 'good' | 'bad';
}

export interface PreferenceTrainingResult {
  readonly status: 'ready';
  readonly examples: number;
  readonly embeddingDimension: number;
}

export interface TransitionFeedbackTrainingResult {
  readonly status: 'ready' | 'pending';
  readonly mode: 'preference' | 'avoidance';
  readonly submittedRecords: number;
  readonly records: number;
  readonly goodRecords: number;
  readonly badRecords: number;
  readonly featureDimension: number;
  readonly datasetRecords: number;
  readonly modelId: string | null;
  readonly modelVersion: 'mixflow.transition-model.v1' | null;
  readonly trainedAt: string | null;
  readonly datasetDigest: string | null;
  readonly published: boolean;
  readonly strategyCount: number;
  readonly cvRocAuc: number | null;
  readonly cvF1Bad: number | null;
  readonly evaluationFolds: number;
}

export interface TransitionFeedbackStatus {
  readonly status: 'ready' | 'not_ready';
  readonly mode: 'preference' | 'avoidance' | null;
  readonly records: number;
  readonly goodRecords: number;
  readonly badRecords: number;
  readonly featureDimension: number;
  readonly modelId: string | null;
  readonly modelVersion: 'mixflow.transition-model.v1' | null;
  readonly trainedAt: string | null;
  readonly datasetDigest: string | null;
  readonly published: boolean;
  readonly strategyCount: number;
  readonly cvRocAuc: number | null;
  readonly cvF1Bad: number | null;
  readonly evaluationFolds: number;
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

function optionalNullableString(value: unknown, field: string): string | null {
  if (value === undefined || value === null) return null;
  return requiredString(value, field);
}

function optionalNumber(value: unknown, field: string): number | null {
  if (value === undefined || value === null) return null;
  return requiredNumber(value, field);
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

function parsePreviewResponse(value: unknown): AudioIntelligencePreview {
  if (!isRecord(value)) throw new Error('Réponse IA invalide : preview');
  return {
    previewId: requiredString(value.preview_id, 'preview_id'),
    previewUrl: requiredString(value.preview_url, 'preview_url'),
    outputPath: requiredString(value.output_path, 'output_path'),
    bpmA: requiredNumber(value.bpm_a, 'bpm_a'),
    bpmB: requiredNumber(value.bpm_b, 'bpm_b'),
    stretchRateB: requiredNumber(value.stretch_rate_b, 'stretch_rate_b'),
    transitionSec: requiredNumber(value.transition_sec, 'transition_sec'),
    bars: requiredNumber(value.bars, 'bars'),
    startASec: requiredNumber(value.start_a_sec, 'start_a_sec'),
    startBSec: requiredNumber(value.start_b_sec, 'start_b_sec'),
    candidatesEvaluated: requiredNumber(value.candidates_evaluated, 'candidates_evaluated'),
    selectedProfile: requiredString(value.selected_profile, 'selected_profile'),
    planApplied: value.plan_applied === true,
    transitionPlan: parseTransitionPlanContract(value.transition_plan),
    bridgeStartASec: optionalNumber(value.bridge_start_a_sec, 'bridge_start_a_sec') ?? null,
    bridgeResumeBSec: optionalNumber(value.bridge_resume_b_sec, 'bridge_resume_b_sec') ?? null,
    bridgeDurationSec: optionalNumber(value.bridge_duration_sec, 'bridge_duration_sec') ?? null,
    stemFallbackReason: typeof value.stem_fallback_reason === 'string' ? value.stem_fallback_reason : null,
  };
}

function writeAscii(view: DataView, offset: number, value: string): void {
  for (let index = 0; index < value.length; index++) {
    view.setUint8(offset + index, value.charCodeAt(index) & 0xff);
  }
}

function encodePcm16Wav(audio: AudioBuffer): Blob {
  const channels = Math.min(2, Math.max(1, audio.numberOfChannels));
  const frameCount = audio.length;
  const bytesPerSample = 2;
  const dataSize = frameCount * channels * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, audio.sampleRate, true);
  view.setUint32(28, audio.sampleRate * channels * bytesPerSample, true);
  view.setUint16(32, channels * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataSize, true);

  const channelData = Array.from({ length: channels }, (_, channel) =>
    audio.getChannelData(channel)
  );
  let offset = 44;
  for (let frame = 0; frame < frameCount; frame++) {
    for (let channel = 0; channel < channels; channel++) {
      const sample = Math.max(-1, Math.min(1, channelData[channel]?.[frame] ?? 0));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += bytesPerSample;
    }
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export const MAX_WAV_REPAIR_BYTES = 15 * 1024 * 1024;

const WAV_REPAIR_OVERSIZE_MESSAGE =
  'Fichier trop volumineux (> 15 Mo) pour le ré-encodage WAV navigateur.';

async function normalizeBlobForPreview(blob: Blob): Promise<Blob> {
  if (blob.size > MAX_WAV_REPAIR_BYTES) {
    throw new Error(WAV_REPAIR_OVERSIZE_MESSAGE);
  }
  if (typeof window === 'undefined' || typeof window.AudioContext !== 'function') {
    throw new Error('Décodage audio navigateur indisponible pour réparer le fichier.');
  }
  const context = new window.AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    return encodePcm16Wav(decoded);
  } finally {
    await context.close().catch(() => undefined);
  }
}

function shouldRetryPreviewAsWav(error: unknown): error is AudioIntelligenceError {
  return (
    error instanceof AudioIntelligenceError &&
    error.status === 422 &&
    /invalid data|consecutive mpeg|opening input|ffmpeg/i.test(error.message)
  );
}

function parseTrainingResponse(value: unknown): PreferenceTrainingResult {
  if (!isRecord(value)) throw new Error('Réponse IA invalide : entraînement audio');
  return {
    status: value.status === 'ready'
      ? value.status
      : (() => { throw new Error('Réponse IA invalide : status'); })(),
    examples: requiredNumber(value.examples, 'examples'),
    embeddingDimension: requiredNumber(value.embedding_dimension, 'embedding_dimension'),
  };
}

function parseFeedbackTrainingResponse(value: unknown): TransitionFeedbackTrainingResult {
  if (!isRecord(value)) throw new Error('Réponse IA invalide : entraînement feedback');
  const mode = value.mode === 'avoidance' || value.mode === 'preference'
    ? value.mode
    : 'preference';
  return {
    status: value.status === 'ready' || value.status === 'pending'
      ? value.status
      : (() => { throw new Error('Réponse IA invalide : status'); })(),
    mode,
    submittedRecords: requiredNumber(value.submitted_records ?? value.records, 'submitted_records'),
    records: requiredNumber(value.records, 'records'),
    goodRecords: requiredNumber(value.good_records, 'good_records'),
    badRecords: requiredNumber(value.bad_records, 'bad_records'),
    featureDimension: requiredNumber(value.feature_dimension, 'feature_dimension'),
    datasetRecords:
      typeof value.dataset_records === 'number'
        ? requiredNumber(value.dataset_records, 'dataset_records')
        : requiredNumber(value.records, 'records'),
    modelId: optionalNullableString(value.model_id, 'model_id'),
    modelVersion:
      value.model_version === undefined || value.model_version === null
        ? null
        : value.model_version === 'mixflow.transition-model.v1'
          ? value.model_version
          : (() => { throw new Error('Réponse IA invalide : model_version'); })(),
    trainedAt: optionalNullableString(value.trained_at, 'trained_at'),
    datasetDigest: optionalNullableString(value.dataset_digest, 'dataset_digest'),
    published: typeof value.published === 'boolean' ? value.published : value.status === 'ready',
    strategyCount: typeof value.strategy_count === 'number'
      ? requiredNumber(value.strategy_count, 'strategy_count')
      : 0,
    cvRocAuc: optionalNumber(value.cv_roc_auc, 'cv_roc_auc'),
    cvF1Bad: optionalNumber(value.cv_f1_bad, 'cv_f1_bad'),
    evaluationFolds: typeof value.evaluation_folds === 'number'
      ? requiredNumber(value.evaluation_folds, 'evaluation_folds')
      : 0,
  };
}

function parseFeedbackStatusResponse(value: unknown): TransitionFeedbackStatus {
  if (!isRecord(value)) throw new Error('Réponse IA invalide : statut feedback');
  const status = value.status === 'ready' || value.status === 'not_ready'
    ? value.status
    : (() => { throw new Error('Réponse IA invalide : feedback.status'); })();
  const mode = value.mode === null || value.mode === undefined
    ? null
    : value.mode === 'preference' || value.mode === 'avoidance'
      ? value.mode
      : (() => { throw new Error('Réponse IA invalide : feedback.mode'); })();
  return {
    status,
    mode,
    records: requiredNumber(value.records, 'records'),
    goodRecords: requiredNumber(value.good_records, 'good_records'),
    badRecords: requiredNumber(value.bad_records, 'bad_records'),
    featureDimension: requiredNumber(value.feature_dimension, 'feature_dimension'),
    modelId: optionalNullableString(value.model_id, 'model_id'),
    modelVersion:
      value.model_version === undefined || value.model_version === null
        ? null
        : value.model_version === 'mixflow.transition-model.v1'
          ? value.model_version
          : (() => { throw new Error('Réponse IA invalide : feedback.model_version'); })(),
    trainedAt: optionalNullableString(value.trained_at, 'trained_at'),
    datasetDigest: optionalNullableString(value.dataset_digest, 'dataset_digest'),
    published: typeof value.published === 'boolean' ? value.published : value.status === 'ready',
    strategyCount: typeof value.strategy_count === 'number'
      ? requiredNumber(value.strategy_count, 'strategy_count')
      : 0,
    cvRocAuc: optionalNumber(value.cv_roc_auc, 'cv_roc_auc'),
    cvF1Bad: optionalNumber(value.cv_f1_bad, 'cv_f1_bad'),
    evaluationFolds: typeof value.evaluation_folds === 'number'
      ? requiredNumber(value.evaluation_folds, 'evaluation_folds')
      : 0,
  };
}

function parseFeedbackPredictionResponse(value: unknown): {
  readonly ready: boolean;
  readonly goodProbability: number | null;
  readonly badProbability: number | null;
  readonly innovationScore: number | null;
} {
  if (!isRecord(value) || typeof value.ready !== 'boolean') {
    throw new Error('Réponse IA invalide : prediction feedback');
  }
  return {
    ready: value.ready,
    goodProbability: value.good_probability === null ? null : requiredNumber(value.good_probability, 'good_probability'),
    badProbability: value.bad_probability === null ? null : requiredNumber(value.bad_probability, 'bad_probability'),
    innovationScore:
      value.innovation_score === undefined || value.innovation_score === null
        ? null
        : requiredNumber(value.innovation_score, 'innovation_score'),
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
  // Une build Vercel peut forcer le moteur local sans être reconstruite :
  // https://.../?engine=local
  if (
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('engine') === 'local'
  ) {
    return 'http://127.0.0.1:18080';
  }
  const configured = import.meta.env.VITE_AUDIO_AI_URL;
  return configured?.trim() || 'http://127.0.0.1:18080';
}

export class AudioIntelligenceClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: FetchFunction;

  constructor(
    baseUrl = defaultBaseUrl(),
    fetchImpl: FetchFunction = globalThis.fetch.bind(globalThis)
  ) {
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

  async renderPreview(
    trackA: Blob,
    trackB: Blob,
    options: AudioIntelligencePreviewOptions = {}
  ): Promise<AudioIntelligencePreview> {
    const query = new URLSearchParams({
      bars: String(options.bars ?? 20),
      max_stretch: String(options.maxStretch ?? 0.08),
    });
    if (options.minBars !== undefined) query.set('min_bars', String(options.minBars));
    if (options.maxBars !== undefined) query.set('max_bars', String(options.maxBars));
    if (options.risk !== undefined) {
      query.set('risk', String(Math.max(0, Math.min(100, options.risk))));
    }
    if (options.preferenceGoodProbability !== undefined) {
      query.set('preference_good_probability', String(options.preferenceGoodProbability));
    }
    if (options.useStems) {
      query.set('use_stems', 'true');
    }
    if (options.intent && options.intent !== 'auto') {
      query.set('intent', options.intent);
    }
    if (options.outputFormat) {
      query.set('output_format', options.outputFormat);
    }
    const request = async (
      sourceA: Blob,
      sourceB: Blob,
      fileNameA: string,
      fileNameB: string
    ): Promise<AudioIntelligencePreview> => {
      const requestForm = new FormData();
      requestForm.append('track_a', sourceA, fileNameA);
      requestForm.append('track_b', sourceB, fileNameB);
      if (options.transitionPlan) {
        requestForm.append('transition_plan', JSON.stringify(options.transitionPlan));
      }
      const response = await this.fetchImpl(
        `${this.baseUrl}/v1/render-preview?${query.toString()}`,
        {
          method: 'POST',
          body: requestForm,
          signal: options.signal,
        }
      );
      return this.parseResponse(response, parsePreviewResponse);
    };

    let preview: AudioIntelligencePreview;
    try {
      preview = await request(
        trackA,
        trackB,
        options.fileNameA ?? 'track-a.audio',
        options.fileNameB ?? 'track-b.audio'
      );
    } catch (error) {
      if (!shouldRetryPreviewAsWav(error)) throw error;
      if (trackA.size > MAX_WAV_REPAIR_BYTES || trackB.size > MAX_WAV_REPAIR_BYTES) {
        throw new Error(WAV_REPAIR_OVERSIZE_MESSAGE);
      }
      const [wavA, wavB] = await Promise.all([
        normalizeBlobForPreview(trackA),
        normalizeBlobForPreview(trackB),
      ]);
      preview = await request(wavA, wavB, 'track-a-repaired.wav', 'track-b-repaired.wav');
    }
    return {
      ...preview,
      previewUrl: this.resolveUrl(preview.previewUrl),
    };
  }

  async trainPreferences(
    examples: readonly PairPreferenceExample[],
    signal?: AbortSignal
  ): Promise<PreferenceTrainingResult> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/preferences/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        examples: examples.map((example) => ({
          left_embedding: example.leftEmbedding,
          right_embedding: example.rightEmbedding,
          label: example.label,
        })),
      }),
      signal,
    });
    return this.parseResponse(response, parseTrainingResponse);
  }

  async predictPreferences(
    leftEmbedding: readonly number[],
    rightEmbedding: readonly number[],
    signal?: AbortSignal
  ): Promise<{ readonly goodProbability: number; readonly badProbability: number }> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/preferences/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        left_embedding: leftEmbedding,
        right_embedding: rightEmbedding,
      }),
      signal,
    });
    const parsed = await this.parseResponse(response, (value) => {
      if (!isRecord(value)) throw new Error('Réponse IA invalide : prediction');
      return {
        goodProbability: requiredNumber(value.good_probability, 'good_probability'),
        badProbability: requiredNumber(value.bad_probability, 'bad_probability'),
      };
    });
    return parsed;
  }

  async trainTransitionFeedback(
    records: readonly unknown[],
    signal?: AbortSignal
  ): Promise<TransitionFeedbackTrainingResult> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/feedback/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ records }),
      signal,
    });
    return this.parseResponse(response, parseFeedbackTrainingResponse);
  }

  async getTransitionFeedbackStatus(
    signal?: AbortSignal
  ): Promise<TransitionFeedbackStatus> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/feedback/status`, { signal });
    return this.parseResponse(response, parseFeedbackStatusResponse);
  }

  async predictTransitionFeedback(
    features: object,
    decision: object,
    signal?: AbortSignal
  ): Promise<{
    readonly ready: boolean;
    readonly goodProbability: number | null;
    readonly badProbability: number | null;
    readonly innovationScore: number | null;
  }> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/feedback/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features, decision }),
      signal,
    });
    const parsed = await this.parseResponse(response, parseFeedbackPredictionResponse);
    return {
      ready: parsed.ready,
      goodProbability: parsed.goodProbability,
      badProbability: parsed.badProbability,
      innovationScore: parsed.innovationScore,
    };
  }

  async getDuelStatus(signal?: AbortSignal): Promise<DuelStatus> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/duels/status`, { signal });
    return this.parseResponse(response, (value) => {
      if (!isRecord(value)) throw new Error('Réponse IA invalide : duel status');
      return {
        tasteReady: Boolean(value.taste_ready),
        duelCount: requiredNumber(value.duel_count, 'duel_count'),
        policyReady: Boolean(value.policy_ready),
        experienceCount: requiredNumber(value.experience_count, 'experience_count'),
        stemsAvailable: Boolean(value.stems_available),
      };
    });
  }

  async generateDuel(
    trackA: Blob,
    trackB: Blob,
    options: Pick<AudioIntelligencePreviewOptions, 'bars' | 'fileNameA' | 'fileNameB' | 'signal'> & {
      readonly minBars?: number;
      readonly maxBars?: number;
      readonly risk?: number;
    } = {}
  ): Promise<DuelPair> {
    const query = new URLSearchParams({
      bars: String(options.bars ?? 0),
      min_bars: String(options.minBars ?? 2),
      max_bars: String(options.maxBars ?? 64),
      risk: String(Math.max(0, Math.min(100, options.risk ?? 50))),
    });
    const request = async (
      sourceA: Blob,
      sourceB: Blob,
      fileNameA: string,
      fileNameB: string
    ): Promise<DuelPair> => {
      const form = new FormData();
      form.append('track_a', sourceA, fileNameA);
      form.append('track_b', sourceB, fileNameB);
      const response = await this.fetchImpl(`${this.baseUrl}/v1/duels/generate?${query.toString()}`, {
        method: 'POST',
        body: form,
        signal: options.signal,
      });
      return this.parseResponse(response, (value) => {
        if (!isRecord(value)) throw new Error('Réponse IA invalide : duel');
        return {
          duelId: requiredString(value.duel_id, 'duel_id'),
          pair: requiredString(value.pair, 'pair'),
          mode: value.mode === 'stems' ? 'stems' : 'stereo',
          archetypeA:
            typeof value.archetype_a === 'string' && value.archetype_a
              ? value.archetype_a
              : 'bass_swap',
          archetypeB:
            typeof value.archetype_b === 'string' && value.archetype_b
              ? value.archetype_b
              : 'drum_relay',
          bars: requiredNumber(value.bars, 'bars'),
          durationSec: requiredNumber(value.duration_sec, 'duration_sec'),
          risk: requiredNumber(value.risk, 'risk'),
          previewAUrl: requiredString(value.preview_a_url, 'preview_a_url'),
          previewBUrl: requiredString(value.preview_b_url, 'preview_b_url'),
          scoreA: requiredNumber(value.score_a, 'score_a'),
          scoreB: requiredNumber(value.score_b, 'score_b'),
          vocalOverlapA: requiredNumber(value.vocal_overlap_a, 'vocal_overlap_a'),
          vocalOverlapB: requiredNumber(value.vocal_overlap_b, 'vocal_overlap_b'),
          featuresA: requiredNumberArray(value.features_a, 'features_a'),
          featuresB: requiredNumberArray(value.features_b, 'features_b'),
        };
      });
    };

    let duel: DuelPair;
    try {
      duel = await request(
        trackA,
        trackB,
        options.fileNameA ?? 'track-a.audio',
        options.fileNameB ?? 'track-b.audio'
      );
    } catch (error) {
      if (!shouldRetryPreviewAsWav(error)) throw error;
      const [wavA, wavB] = await Promise.all([
        normalizeBlobForPreview(trackA),
        normalizeBlobForPreview(trackB),
      ]);
      duel = await request(wavA, wavB, 'track-a-repaired.wav', 'track-b-repaired.wav');
    }
    return {
      ...duel,
      previewAUrl: this.resolveUrl(duel.previewAUrl),
      previewBUrl: this.resolveUrl(duel.previewBUrl),
    };
  }

  async voteDuel(
    duel: DuelPair,
    winner: 'a' | 'b' | 'tie' | 'neither',
    rating = 5,
    comment = '',
    reasonTags: readonly DuelReasonTag[] = [],
    signal?: AbortSignal
  ): Promise<DuelStatus> {
    const response = await this.fetchImpl(`${this.baseUrl}/v1/duels/vote`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pair: duel.pair,
        duel_id: duel.duelId,
        archetype_a: duel.archetypeA,
        archetype_b: duel.archetypeB,
        features_a: duel.featuresA,
        features_b: duel.featuresB,
        winner,
        rating: Math.max(1, Math.min(10, Math.round(rating))),
        comment: comment.slice(0, 4000),
        reason_tags: [...reasonTags],
      }),
      signal,
    });
    return this.parseResponse(response, (value) => {
      if (!isRecord(value)) throw new Error('Réponse IA invalide : duel vote');
      return {
        tasteReady: Boolean(value.taste_ready),
        duelCount: requiredNumber(value.duel_count, 'duel_count'),
        policyReady: Boolean(value.policy_ready),
        experienceCount: requiredNumber(value.experience_count, 'experience_count'),
        stemsAvailable: Boolean(value.stems_available),
      };
    });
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

  private resolveUrl(path: string): string {
    if (/^https?:\/\//i.test(path)) return path;
    return `${this.baseUrl}${path.startsWith('/') ? '' : '/'}${path}`;
  }
}
