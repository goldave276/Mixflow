import { describe, expect, it } from 'vitest';
import { ANALYSIS_VERSION } from '../analysisVersion';
import {
  buildTransitionPlan,
  computePhaseLockRate,
  computeTempoRampRates,
  computeTransitionCurves,
} from '../autoMixBot';
import { AnalysisMemoryCache } from '../engine/cache/analysisCache';
import { analyzeTrackPcm } from '../engine/mir/trackAnalyzer';
import type { TrackAnalysis } from '../../types/music';

const ANALYSIS_SAMPLE_RATE = 11025;
const UTF8_ENCODER = new TextEncoder();

function readHeapUsedBytes(): number {
  const host = globalThis as {
    readonly process?: { readonly memoryUsage?: () => { readonly heapUsed: number } };
  };
  return host.process?.memoryUsage?.().heapUsed ?? 0;
}

function synthesizeTrackPcm(bpm: number, durationSec: number): Float32Array {
  const len = Math.floor(ANALYSIS_SAMPLE_RATE * durationSec);
  const out = new Float32Array(len);
  const beatSec = 60 / bpm;

  for (let t = 0; t < durationSec; t += beatSec) {
    const start = Math.floor(t * ANALYSIS_SAMPLE_RATE);
    const kickLen = Math.min(len - start, Math.floor(ANALYSIS_SAMPLE_RATE * 0.1));
    for (let k = 0; k < kickLen; k++) {
      const env = Math.exp((-k / kickLen) * 4.5);
      out[start + k] =
        0.72 * env * Math.sin((2 * Math.PI * 64 * k) / ANALYSIS_SAMPLE_RATE);
    }
  }
  return out;
}

function toTrackAnalysis(
  pcm: Float32Array,
  durationSec: number
): TrackAnalysis {
  const { mir, waveformPeaks, lowPeaks, highPeaks } = analyzeTrackPcm(
    pcm,
    ANALYSIS_SAMPLE_RATE,
    durationSec
  );
  return {
    analysisVersion: ANALYSIS_VERSION,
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
  };
}

describe('Phase 9 — Profiling CPU, mémoire, latence d’analyse et coût des transitions', () => {
  it('mesure la latence MIR, la mémoire et la taille IndexedDB sur petit (30 s), moyen (3 min) et gros (8 min) fichier', () => {
    const cases = [
      { label: 'Petit (30 s)', durationSec: 30, bpm: 120, maxMs: 1500 },
      { label: 'Moyen (180 s / 3 min)', durationSec: 180, bpm: 122, maxMs: 3000 },
      { label: 'Gros (480 s / 8 min)', durationSec: 480, bpm: 124, maxMs: 5000 },
    ] as const;

    const metrics = cases.map((c) => {
      const pcm = synthesizeTrackPcm(c.bpm, c.durationSec);
      const pcmMb = Number((pcm.byteLength / (1024 * 1024)).toFixed(2));
      const heapBefore = readHeapUsedBytes();
      const t0 = performance.now();
      const analysis = toTrackAnalysis(pcm, c.durationSec);
      const elapsedMs = Number((performance.now() - t0).toFixed(2));
      const heapDeltaMb = Number(
        ((readHeapUsedBytes() - heapBefore) / (1024 * 1024)).toFixed(2)
      );
      const jsonKb = Number(
        (UTF8_ENCODER.encode(JSON.stringify(analysis)).byteLength / 1024).toFixed(2)
      );
      const realtimeFactor = Number(
        ((c.durationSec * 1000) / Math.max(0.1, elapsedMs)).toFixed(1)
      );

      expect(elapsedMs).toBeLessThan(c.maxMs);
      expect(jsonKb).toBeLessThan(25);
      expect(analysis.mir?.beatGridSec.length ?? 0).toBeLessThanOrEqual(256);
      expect(analysis.mir?.barsSec.length ?? 0).toBeLessThanOrEqual(128);
      expect(analysis.mir?.onsetsSec.length ?? 0).toBeLessThanOrEqual(128);

      return {
        label: c.label,
        durationSec: c.durationSec,
        pcmMb,
        elapsedMs,
        realtimeFactor,
        heapDeltaMb,
        jsonKb,
        beats: analysis.mir?.beatGridSec.length ?? 0,
        bars: analysis.mir?.barsSec.length ?? 0,
        bpm: analysis.bpm,
      };
    });

    expect(metrics).toHaveLength(3);
  });

  it('mesure le coût du cache mémoire, des décisions DJ Brain et des ticks DSP 60 Hz', () => {
    const pcmA = synthesizeTrackPcm(120, 60);
    const pcmB = synthesizeTrackPcm(122, 60);
    const analysisA = toTrackAnalysis(pcmA, 60);
    const analysisB = toTrackAnalysis(pcmB, 60);

    // 1. Cache mémoire chaud (1 000 lectures)
    const cache = new AnalysisMemoryCache(250);
    cache.set('trackA', { durationSec: 60, analysis: analysisA });
    const tCache0 = performance.now();
    for (let i = 0; i < 1000; i++) {
      cache.get('trackA');
    }
    const cacheAvgUs = Number((((performance.now() - tCache0) * 1000) / 1000).toFixed(2));

    // 2. Décisions DJ Brain (200 plans complets)
    const tDec0 = performance.now();
    for (let i = 0; i < 200; i++) {
      buildTransitionPlan({
        fromDeck: 'A',
        toDeck: 'B',
        config: { enabled: true },
        fromDurationSec: 180,
        toDurationSec: 180,
        fromAnalysis: analysisA,
        toAnalysis: analysisB,
      });
    }
    const decisionAvgMs = Number(((performance.now() - tDec0) / 200).toFixed(3));

    // 3. Ticks DSP temps réel 60 Hz (1 000 frames)
    const tTick0 = performance.now();
    for (let i = 0; i < 1000; i++) {
      const p = i / 1000;
      computeTransitionCurves(p, 'beatmatch_blend');
      if (p < 0.485) {
        computePhaseLockRate(0.9836, 150 + p * 16, 12 + p * 15.7, analysisA, analysisB);
      } else if (p >= 0.515) {
        computeTempoRampRates(p, 0.9836);
      }
    }
    const tickAvgUs = Number((((performance.now() - tTick0) * 1000) / 1000).toFixed(2));

    expect(cacheAvgUs).toBeLessThan(1000); // < 1 ms
    expect(decisionAvgMs).toBeLessThan(5); // < 5 ms
    expect(tickAvgUs).toBeLessThan(500); // < 0.5 ms vs 16 667 µs budget 60 fps
  });
});
