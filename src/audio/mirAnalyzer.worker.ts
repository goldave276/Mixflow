import { analyzeTrackPcm } from './engine/mir/trackAnalyzer';
import { ANALYSIS_VERSION } from './analysisVersion';
import type { TrackAnalysis } from '../types/music';

export interface AnalyzerWorkerRequest {
  readonly id: string;
  readonly samples: Float32Array;
  readonly sampleRate: number;
  readonly durationSec: number;
}

export interface AnalyzerWorkerResponse {
  readonly id: string;
  readonly analysis: TrackAnalysis;
}

self.onmessage = (event: MessageEvent<AnalyzerWorkerRequest>) => {
  const { id, samples, sampleRate, durationSec } = event.data;
  const { mir, waveformPeaks, lowPeaks, highPeaks } = analyzeTrackPcm(
    samples,
    sampleRate,
    durationSec
  );

  const response: AnalyzerWorkerResponse = {
    id,
    analysis: {
      analysisVersion: ANALYSIS_VERSION,
      analysisKind: 'mir',
      bpm: mir.bpm,
      confidence: mir.bpmConfidence,
      firstBeatSec: mir.firstBeatSec,
      barSec: mir.barSec,
      camelotKey: mir.camelotKey,
      musicalKey: mir.key,
      cues: mir.cues,
      mir,
      waveformPeaks,
      lowPeaks,
      highPeaks,
    },
  };

  self.postMessage(response);
};
