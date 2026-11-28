import { describe, expect, it, vi } from 'vitest';
import {
  AudioIntelligenceClient,
  AudioIntelligenceError,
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

  it('demande un preview AutoMix de deux fichiers et résout son URL audio', async () => {
    const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe(
        'http://127.0.0.1:18080/v1/render-preview?bars=16&max_stretch=0.08'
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
  });
});
