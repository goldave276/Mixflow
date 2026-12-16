import { describe, expect, it, vi } from 'vitest';
import {
  AudioIntelligenceClient,
  AudioIntelligenceError,
  DUEL_ARCHETYPE_LABELS,
  DUEL_REASON_TAGS,
  MAX_WAV_REPAIR_BYTES,
} from '../ai/audioIntelligenceClient';

function analyzePayload() {
  return {
    track_id: 'track-123',
    model_id: 'laion/clap-htsat-unfused',
    embedding_dimension: 2,
    embedding: [0.6, 0.8],
    acoustic: {
      duration_sec: 12,
      sample_rate: 48000,
      rms_db: -14,
      peak_db: -1,
      spectral_centroid_hz: 1800,
      spectral_bandwidth_hz: 900,
      spectral_rolloff_hz: 4000,
      zero_crossing_rate: 0.04,
      mfcc_mean: [1, 2],
      chroma_mean: [0.1, 0.2],
    },
    segments: [
      {
        index: 0,
        start_sec: 0,
        end_sec: 10,
        rms_db: -14,
        spectral_centroid_hz: 1800,
        spectral_bandwidth_hz: 900,
        spectral_rolloff_hz: 4000,
        zero_crossing_rate: 0.04,
        onset_strength: 0.8,
        mfcc_mean: [1, 2],
        chroma_mean: [0.1, 0.2],
        embedding: [0.6, 0.8],
      },
    ],
  };
}

function previewPayload() {
  return {
    preview_id: 'preview-123',
    preview_url: '/v1/previews/preview-123',
    output_path: 'backend/data/previews/preview-123.wav',
    bpm_a: 112.3,
    bpm_b: 117.4,
    stretch_rate_b: 0.9565,
    transition_sec: 34.1,
    bars: 16,
    start_a_sec: 138.4,
    start_b_sec: 19.4,
    candidates_evaluated: 32,
    selected_profile: 'loopSrc=0.73; gate=0.37',
    transition_plan: {
      schema: 'mixflow.transition-plan.v1',
      from_deck: 'A',
      to_deck: 'B',
      strategy: 'beatmatch_blend',
      bars: 16,
      duration_sec: 34.1,
      outgoing_start_sec: 138.4,
      incoming_start_sec: 19.4,
      target_playback_rate: 0.9565,
      echo_delay_sec: 0.25,
      confidence: 0.82,
      vocal_collision_probability: null,
      reason: 'python selected gesture',
      actions: [
        { type: 'set-gain', deck: 'A', value: 1, atSec: 138.4 },
      ],
    },
  };
}

describe('AudioIntelligenceClient', () => {
  it('envoie le waveform au backend et normalise le contrat snake_case', async () => {
    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe(
        'http://127.0.0.1:18080/v1/analyze?include_embedding=true'
      );
      expect(init?.method).toBe('POST');
      expect(init?.body).toBeInstanceOf(FormData);
      return new Response(JSON.stringify(analyzePayload()), { status: 200 });
    });
    const client = new AudioIntelligenceClient('http://127.0.0.1:18080/', fetchMock);

    const result = await client.analyzeBlob(
      new Blob([new Uint8Array([1, 2, 3])], { type: 'audio/wav' }),
      { fileName: 'demo.wav' }
    );

    expect(result.trackId).toBe('track-123');
    expect(result.modelId).toBe('laion/clap-htsat-unfused');
    expect(result.embedding).toEqual([0.6, 0.8]);
    expect(result.segments[0]?.startSec).toBe(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('expose une erreur typée quand le backend refuse le fichier', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () =>
      new Response(JSON.stringify({ detail: 'Fichier trop volumineux' }), { status: 413 })
    );
    const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);

    await expect(client.analyzeBlob(new Blob(['audio']))).rejects.toEqual(
      expect.objectContaining<AudioIntelligenceError>({
        name: 'AudioIntelligenceError',
        status: 413,
        message: 'Fichier trop volumineux',
      })
    );
  });

  it('lie fetch au contexte global quand le client est utilisé sans mock', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response(JSON.stringify({
        service: 'ok',
        model_id: 'test-model',
        model_status: 'ready',
      }), { status: 200 })
    );
    try {
      const client = new AudioIntelligenceClient('https://api.example.test');
      const health = await client.health();
      expect(health.modelId).toBe('test-model');
      expect(fetchSpy).toHaveBeenCalledWith(
        'https://api.example.test/health',
        { signal: undefined }
      );
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('lit le statut persistant du modèle de transitions', async () => {
    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe('http://127.0.0.1:18080/v1/feedback/status');
      expect(init?.signal).toBeUndefined();
      return new Response(JSON.stringify({
        status: 'ready',
        mode: 'avoidance',
        records: 18,
        good_records: 0,
        bad_records: 18,
        feature_dimension: 46,
        model_id: 'transition-feedback-abc123',
        model_version: 'mixflow.transition-model.v1',
        trained_at: '2026-11-29T01:00:00+00:00',
        dataset_digest: 'abc123',
        published: true,
        strategy_count: 3,
        cv_roc_auc: 0.72,
        cv_f1_bad: 0.81,
        evaluation_folds: 5,
      }), { status: 200 });
    });
    const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);

    await expect(client.getTransitionFeedbackStatus()).resolves.toEqual({
      status: 'ready',
      mode: 'avoidance',
      records: 18,
      goodRecords: 0,
      badRecords: 18,
      featureDimension: 46,
      modelId: 'transition-feedback-abc123',
      modelVersion: 'mixflow.transition-model.v1',
      trainedAt: '2026-11-29T01:00:00+00:00',
      datasetDigest: 'abc123',
      published: true,
      strategyCount: 3,
      cvRocAuc: 0.72,
      cvF1Bad: 0.81,
      evaluationFolds: 5,
    });
  });

  it('demande un preview AutoMix de deux fichiers et résout son URL audio', async () => {
    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe(
        'http://127.0.0.1:18080/v1/render-preview?bars=20&max_stretch=0.08'
      );
      expect(init?.method).toBe('POST');
      expect(init?.body).toBeInstanceOf(FormData);
      return new Response(JSON.stringify(previewPayload()), { status: 200 });
    });
    const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);

    const result = await client.renderPreview(
      new Blob(['a'], { type: 'audio/mpeg' }),
      new Blob(['b'], { type: 'audio/mpeg' }),
      { fileNameA: 'a.mp3', fileNameB: 'b.mp3' }
    );

    expect(result.previewId).toBe('preview-123');
    expect(result.previewUrl).toBe('http://127.0.0.1:18080/v1/previews/preview-123');
    expect(result.bars).toBe(16);
    expect(result.selectedProfile).toContain('loopSrc=0.73');
    expect(result.transitionPlan?.schema).toBe('mixflow.transition-plan.v1');
    expect(result.transitionPlan?.strategy).toBe('beatmatch_blend');
  });

  it('transmet le plan canonique choisi par src au renderer Python', async () => {
    const plan = {
      schema: 'mixflow.transition-plan.v1',
      from_deck: 'A',
      to_deck: 'B',
      strategy: 'crossfade',
      bars: 8,
      duration_sec: 16,
      outgoing_start_sec: 142,
      incoming_start_sec: 4,
      target_playback_rate: 1.012,
      echo_delay_sec: 0.25,
      confidence: 0.9,
      vocal_collision_probability: 0.04,
      reason: 'plan local',
      actions: [],
    } as const;
    const fetchMock = vi.fn<typeof fetch>(async (_input, init) => {
      expect(init?.body).toBeInstanceOf(FormData);
      const form = init?.body as FormData;
      expect(form.get('transition_plan')).toBe(JSON.stringify(plan));
      return new Response(JSON.stringify(previewPayload()), { status: 200 });
    });
    const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);

    await client.renderPreview(new Blob(['a']), new Blob(['b']), {
      transitionPlan: plan,
    });
  });

  it('transmet la préférence apprise au renderer et entraîne le modèle feedback', async () => {
    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      const url = String(input);
      expect(init?.method).toBe('POST');
      if (url.includes('/v1/feedback/train')) {
        expect(init?.headers).toEqual({ 'Content-Type': 'application/json' });
        expect(JSON.parse(String(init?.body))).toEqual({ records: [{ rating: 'good' }] });
        return new Response(
          JSON.stringify({
            status: 'pending',
            mode: 'preference',
            submitted_records: 1,
            records: 4,
            good_records: 2,
            bad_records: 2,
            feature_dimension: 46,
            dataset_records: 4,
            model_id: 'transition-feedback-abc123',
            model_version: 'mixflow.transition-model.v1',
            trained_at: '2026-11-29T01:00:00+00:00',
            dataset_digest: 'abc123',
            published: false,
            strategy_count: 2,
            cv_roc_auc: null,
            cv_f1_bad: null,
            evaluation_folds: 0,
          }),
          { status: 200 }
        );
      }
      if (url.includes('/v1/feedback/predict')) {
        expect(init?.headers).toEqual({ 'Content-Type': 'application/json' });
        expect(JSON.parse(String(init?.body))).toEqual({
          features: { fromBpm: 110 },
          decision: { strategy: 'echo_out' },
        });
        return new Response(
          JSON.stringify({ ready: true, good_probability: 0.83, bad_probability: 0.17, innovation_score: 0.73 }),
          { status: 200 }
        );
      }
      expect(url).toContain('preference_good_probability=0.83');
      return new Response(JSON.stringify(previewPayload()), { status: 200 });
    });
    const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);

    const trained = await client.trainTransitionFeedback([{ rating: 'good' }]);
    expect(trained.goodRecords).toBe(2);
    expect(trained.submittedRecords).toBe(1);
    expect(trained.records).toBe(4);
    expect(trained.status).toBe('pending');
    expect(trained.published).toBe(false);
    expect(trained.strategyCount).toBe(2);
    expect(trained.cvRocAuc).toBeNull();
    expect(trained.evaluationFolds).toBe(0);
    expect(trained.modelVersion).toBe('mixflow.transition-model.v1');
    const prediction = await client.predictTransitionFeedback(
      { fromBpm: 110 },
      { strategy: 'echo_out' }
    );
    expect(prediction.goodProbability).toBe(0.83);
    expect(prediction.innovationScore).toBe(0.73);
    await client.renderPreview(new Blob(['a']), new Blob(['b']), {
      preferenceGoodProbability: prediction.goodProbability ?? undefined,
    });
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it('répare en WAV via AudioContext lors d’un retry 422 sur petits blobs', async () => {
    const decodeAudioDataMock = vi.fn().mockResolvedValue({
      numberOfChannels: 1,
      length: 2,
      sampleRate: 44100,
      getChannelData: () => new Float32Array([0.25, -0.25]),
    });
    const closeMock = vi.fn().mockResolvedValue(undefined);
    const audioContextCtorSpy = vi.fn();

    class MockAudioContext {
      public constructor() {
        audioContextCtorSpy();
      }
      public decodeAudioData = decodeAudioDataMock;
      public close = closeMock;
    }

    vi.stubGlobal('window', { AudioContext: MockAudioContext });

    try {
      let attempt = 0;
      const fetchMock = vi.fn<typeof fetch>(async (_input, init) => {
        attempt += 1;
        if (attempt === 1) {
          return new Response(
            JSON.stringify({ detail: 'ffmpeg invalid data found when processing input' }),
            { status: 422 }
          );
        }
        const form = init?.body as FormData;
        const repairedA = form.get('track_a') as File | null;
        const repairedB = form.get('track_b') as File | null;
        expect(repairedA?.name).toBe('track-a-repaired.wav');
        expect(repairedB?.name).toBe('track-b-repaired.wav');
        expect(repairedA?.type).toBe('audio/wav');
        return new Response(JSON.stringify(previewPayload()), { status: 200 });
      });

      const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);
      const result = await client.renderPreview(
        new Blob([new Uint8Array([1, 2])], { type: 'audio/mpeg' }),
        new Blob([new Uint8Array([3, 4])], { type: 'audio/mpeg' })
      );

      expect(result.previewId).toBe('preview-123');
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(audioContextCtorSpy).toHaveBeenCalledTimes(2);
      expect(decodeAudioDataMock).toHaveBeenCalledTimes(2);
      expect(closeMock).toHaveBeenCalledTimes(2);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('refuse le retry 422 sans ouvrir AudioContext si un blob dépasse MAX_WAV_REPAIR_BYTES', async () => {
    const audioContextCtorSpy = vi.fn();
    class MockAudioContext {
      public constructor() {
        audioContextCtorSpy();
      }
      public decodeAudioData = vi.fn();
      public close = vi.fn().mockResolvedValue(undefined);
    }
    vi.stubGlobal('window', { AudioContext: MockAudioContext });

    try {
      expect(MAX_WAV_REPAIR_BYTES).toBe(15 * 1024 * 1024);
      const fetchMock = vi.fn<typeof fetch>(async () =>
        new Response(
          JSON.stringify({ detail: 'ffmpeg invalid data found when processing input' }),
          { status: 422 }
        )
      );
      const oversizedBlob = new Blob([new Uint8Array([1, 2])], { type: 'audio/mpeg' });
      Object.defineProperty(oversizedBlob, 'size', { value: MAX_WAV_REPAIR_BYTES + 1 });
      const oversizedArrayBuffer = vi.spyOn(oversizedBlob, 'arrayBuffer');
      const smallBlob = new Blob([new Uint8Array([1, 2])], { type: 'audio/mpeg' });

      const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);
      await expect(client.renderPreview(oversizedBlob, smallBlob)).rejects.toThrow(
        'Fichier trop volumineux (> 15 Mo) pour le ré-encodage WAV navigateur.'
      );
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(audioContextCtorSpy).not.toHaveBeenCalled();
      expect(oversizedArrayBuffer).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('génère un duel avec archetype_a/archetype_b et soumet reason_tags + archétypes au vote', async () => {
    expect(DUEL_REASON_TAGS).toHaveLength(9);
    expect(DUEL_ARCHETYPE_LABELS.filter_echo_out).toBe('Filter Echo Out');

    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      const url = String(input);
      if (url.includes('/v1/duels/generate')) {
        return new Response(
          JSON.stringify({
            duel_id: 'duel-42',
            pair: 'A.mp3 -> B.mp3',
            mode: 'stems',
            archetype_a: 'filter_echo_out',
            archetype_b: 'loop_riser',
            bars: 8,
            duration_sec: 16,
            risk: 50,
            preview_a_url: '/v1/previews/a',
            preview_b_url: '/v1/previews/b',
            score_a: 0.81,
            score_b: 0.77,
            vocal_overlap_a: 0.05,
            vocal_overlap_b: 0.12,
            features_a: [1, 2],
            features_b: [3, 4],
          }),
          { status: 200 }
        );
      }
      expect(url).toBe('http://127.0.0.1:18080/v1/duels/vote');
      expect(JSON.parse(String(init?.body))).toEqual({
        pair: 'A.mp3 -> B.mp3',
        duel_id: 'duel-42',
        archetype_a: 'filter_echo_out',
        archetype_b: 'loop_riser',
        features_a: [1, 2],
        features_b: [3, 4],
        winner: 'a',
        rating: 8,
        comment: 'Transition très propre',
        reason_tags: ['relais_reussi', 'entree_trop_longue'],
      });
      return new Response(
        JSON.stringify({
          taste_ready: true,
          duel_count: 12,
          policy_ready: false,
          experience_count: 12,
          stems_available: true,
        }),
        { status: 200 }
      );
    });

    const client = new AudioIntelligenceClient('http://127.0.0.1:18080', fetchMock);
    const duel = await client.generateDuel(new Blob(['a']), new Blob(['b']));
    expect(duel.archetypeA).toBe('filter_echo_out');
    expect(duel.archetypeB).toBe('loop_riser');
    expect(duel.previewAUrl).toBe('http://127.0.0.1:18080/v1/previews/a');

    const status = await client.voteDuel(
      duel,
      'a',
      8,
      'Transition très propre',
      ['relais_reussi', 'entree_trop_longue']
    );
    expect(status.duelCount).toBe(12);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
