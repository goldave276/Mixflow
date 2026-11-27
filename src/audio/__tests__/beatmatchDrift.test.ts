import { describe, expect, it } from 'vitest';
import { ANALYSIS_VERSION } from '../analysisVersion';
import {
  computeBeatAlignedEntrySec,
  computeOctaveFoldedMatch,
  computePhaseLockRate,
  computeTargetPlaybackRate,
  computeTempoRampRates,
} from '../autoMixBot';
import { analyzeTrackPcm } from '../engine/mir/trackAnalyzer';
import type { TrackAnalysis } from '../../types/music';

interface TrackPairSpec {
  readonly label: string;
  readonly fromBpm: number;
  readonly toBpm: number;
  readonly fromFirstBeatSec: number;
  readonly toFirstBeatSec: number;
  readonly withinBudget: boolean;
}

interface DriftSimulationMetrics {
  readonly label: string;
  readonly fromBpm: number;
  readonly toBpm: number;
  readonly octaveScale: 0.5 | 1 | 2;
  readonly targetRate: number;
  readonly initialPhaseErrMs: number;
  readonly maxLockDriftMs: number;
  readonly avgLockDriftMs: number;
  readonly finalLockDriftMs: number;
}

function makeSyntheticAnalysis(
  bpm: number,
  firstBeatSec: number,
  durationSec = 180
): TrackAnalysis {
  const barSec = (60 / bpm) * 4;
  return {
    analysisVersion: ANALYSIS_VERSION,
    bpm,
    confidence: 0.95,
    firstBeatSec,
    barSec,
    camelotKey: '8A',
    musicalKey: 'A minor',
    cues: {
      introStartSec: 0,
      mixInSec: 4 * barSec,
      dropSec: 8 * barSec,
      mixOutSec: durationSec - 12 * barSec,
      outroEndSec: durationSec - 2,
    },
    waveformPeaks: new Array<number>(64).fill(0.6),
    lowPeaks: new Array<number>(64).fill(0.5),
    highPeaks: new Array<number>(64).fill(0.4),
  };
}

function synthesizeKickTrack(
  bpm: number,
  durationSec: number,
  firstBeatOffsetSec: number,
  sampleRate = 11025
): Float32Array {
  const len = Math.floor(sampleRate * durationSec);
  const out = new Float32Array(len);
  const beatSec = 60 / bpm;

  for (let t = firstBeatOffsetSec; t < durationSec; t += beatSec) {
    const start = Math.floor(t * sampleRate);
    if (start < 0 || start >= len) continue;
    const kickLen = Math.min(len - start, Math.floor(sampleRate * 0.12));
    for (let k = 0; k < kickLen; k++) {
      const env = Math.exp((-k / kickLen) * 4.5);
      out[start + k] = (out[start + k] ?? 0) + 0.78 * env * Math.sin((2 * Math.PI * 62 * k) / sampleRate);
    }

    const hatStart = Math.floor((t + beatSec * 0.5) * sampleRate);
    if (hatStart >= 0 && hatStart < len) {
      const hatLen = Math.min(len - hatStart, Math.floor(sampleRate * 0.04));
      for (let k = 0; k < hatLen; k++) {
        const env = Math.exp((-k / hatLen) * 6);
        out[hatStart + k] =
          (out[hatStart + k] ?? 0) + 0.16 * env * Math.sin((2 * Math.PI * 3200 * k) / sampleRate);
      }
    }
  }
  return out;
}

function buildAnalyzedTrack(
  bpm: number,
  firstBeatOffsetSec: number,
  durationSec = 24
): TrackAnalysis {
  const sampleRate = 11025;
  const pcm = synthesizeKickTrack(bpm, durationSec, firstBeatOffsetSec, sampleRate);
  const { mir, waveformPeaks, lowPeaks, highPeaks } = analyzeTrackPcm(
    pcm,
    sampleRate,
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

function measurePhaseDriftMs(
  timeA: number,
  timeB: number,
  fromAnalysis: TrackAnalysis,
  toAnalysis: TrackAnalysis
): number {
  const { octaveScale } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  const beatSecA = 60 / Math.min(220, Math.max(60, fromAnalysis.bpm * octaveScale));
  const beatSecB = 60 / Math.min(220, Math.max(60, toAnalysis.bpm));

  const relA = timeA - fromAnalysis.firstBeatSec;
  const relB = timeB - toAnalysis.firstBeatSec;
  const phaseA = (((relA % beatSecA) + beatSecA) % beatSecA) / beatSecA;
  const phaseB = (((relB % beatSecB) + beatSecB) % beatSecB) / beatSecB;

  let err = phaseA - phaseB;
  if (err > 0.5) err -= 1;
  if (err < -0.5) err += 1;
  return Math.abs(err) * beatSecA * 1000;
}

function simulatePllTransition(
  label: string,
  fromAnalysis: TrackAnalysis,
  toAnalysis: TrackAnalysis,
  options: {
    readonly toDurationSec?: number;
    readonly transitionDurationSec?: number;
    readonly initialSeekJitterSec?: number;
  } = {}
): DriftSimulationMetrics {
  const toDurationSec = options.toDurationSec ?? 180;
  const transitionDurationSec = options.transitionDurationSec ?? 16;
  const initialSeekJitterSec = options.initialSeekJitterSec ?? 0;

  const { octaveScale } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  const targetRate = computeTargetPlaybackRate(fromAnalysis.bpm, toAnalysis.bpm, true);

  let timeA = fromAnalysis.cues.mixOutSec;
  const entrySec = computeBeatAlignedEntrySec({
    deckACurrentTime: timeA,
    toDurationSec,
    fromAnalysis,
    toAnalysis,
    strategy: 'beatmatch_blend',
    transitionBars: 8,
  });
  let timeB = Math.max(0, entrySec + initialSeekJitterSec);
  let rateB = targetRate;

  const dt = 1 / 60;
  const lockEndProgress = 0.485;
  const initialPhaseErrMs = measurePhaseDriftMs(timeA, timeB, fromAnalysis, toAnalysis);

  let maxLockDriftMs = initialPhaseErrMs;
  let sumLockDriftMs = 0;
  let frames = 0;
  let finalLockDriftMs = initialPhaseErrMs;

  for (let elapsed = 0; elapsed / transitionDurationSec < lockEndProgress; elapsed += dt) {
    const lockedRate = computePhaseLockRate(
      targetRate,
      timeA,
      timeB,
      fromAnalysis,
      toAnalysis
    );
    if (Math.abs(rateB - lockedRate) > 0.002) {
      rateB = lockedRate;
    }

    const driftMs = measurePhaseDriftMs(timeA, timeB, fromAnalysis, toAnalysis);
    maxLockDriftMs = Math.max(maxLockDriftMs, driftMs);
    sumLockDriftMs += driftMs;
    finalLockDriftMs = driftMs;
    frames++;

    timeA += dt;
    timeB += dt * rateB;
  }

  return {
    label,
    fromBpm: fromAnalysis.bpm,
    toBpm: toAnalysis.bpm,
    octaveScale,
    targetRate,
    initialPhaseErrMs: Number(initialPhaseErrMs.toFixed(2)),
    maxLockDriftMs: Number(maxLockDriftMs.toFixed(2)),
    avgLockDriftMs: Number((sumLockDriftMs / Math.max(1, frames)).toFixed(2)),
    finalLockDriftMs: Number(finalLockDriftMs.toFixed(2)),
  };
}

const BENCHMARK_PAIRS: readonly TrackPairSpec[] = [
  { label: '01. Identique 120→120', fromBpm: 120, toBpm: 120, fromFirstBeatSec: 0, toFirstBeatSec: 0.12, withinBudget: true },
  { label: '02. House 120→122 (+1.7%)', fromBpm: 120, toBpm: 122, fromFirstBeatSec: 0.05, toFirstBeatSec: 0.18, withinBudget: true },
  { label: '03. Deep House 124→121 (-2.4%)', fromBpm: 124, toBpm: 121, fromFirstBeatSec: 0.21, toFirstBeatSec: 0.04, withinBudget: true },
  { label: '04. Tech House 128→125 (-2.3%)', fromBpm: 128, toBpm: 125, fromFirstBeatSec: 0.09, toFirstBeatSec: 0.31, withinBudget: true },
  { label: '05. Afrobeats 100→103 (+3.0%)', fromBpm: 100, toBpm: 103, fromFirstBeatSec: 0.15, toFirstBeatSec: 0.07, withinBudget: true },
  { label: '06. Amapiano 114→117 (+2.6%)', fromBpm: 114, toBpm: 117, fromFirstBeatSec: 0.26, toFirstBeatSec: 0.11, withinBudget: true },
  { label: '07. Hip-Hop 92→95 (+3.3%)', fromBpm: 92, toBpm: 95, fromFirstBeatSec: 0.03, toFirstBeatSec: 0.42, withinBudget: true },
  { label: '08. Borne +6% 120→127 (+5.8%)', fromBpm: 120, toBpm: 127, fromFirstBeatSec: 0.14, toFirstBeatSec: 0.22, withinBudget: true },
  { label: '09. Borne -6% 120→113 (-5.8%)', fromBpm: 120, toBpm: 113, fromFirstBeatSec: 0.33, toFirstBeatSec: 0.08, withinBudget: true },
  { label: '10. Octave double/half 140→72', fromBpm: 140, toBpm: 72, fromFirstBeatSec: 0.06, toFirstBeatSec: 0.19, withinBudget: true },
  { label: '11. Octave half/double 70→138', fromBpm: 70, toBpm: 138, fromFirstBeatSec: 0.24, toFirstBeatSec: 0.02, withinBudget: true },
  { label: '12. Hors borne ±6% 120→132 (+10%)', fromBpm: 120, toBpm: 132, fromFirstBeatSec: 0, toFirstBeatSec: 0, withinBudget: false },
];

describe('Beat matching — mesure de dérive sur 12 paires et cas limites', () => {
  it('maintient la dérive sous 20 ms sur les 11 paires dans la plage ±6 % (dont octave-folding)', () => {
    const results = BENCHMARK_PAIRS.map((pair) => {
      const from = makeSyntheticAnalysis(pair.fromBpm, pair.fromFirstBeatSec);
      const to = makeSyntheticAnalysis(pair.toBpm, pair.toFirstBeatSec);
      return { pair, metrics: simulatePllTransition(pair.label, from, to) };
    });

    const inBudget = results.filter((r) => r.pair.withinBudget);
    expect(inBudget).toHaveLength(11);
    for (const { metrics } of inBudget) {
      expect(metrics.targetRate).toBeGreaterThanOrEqual(0.94);
      expect(metrics.targetRate).toBeLessThanOrEqual(1.06);
      expect(metrics.avgLockDriftMs).toBeLessThan(20);
      expect(metrics.finalLockDriftMs).toBeLessThan(20);
    }

    expect(results[9]?.metrics.octaveScale).toBe(0.5);
    expect(results[10]?.metrics.octaveScale).toBe(2);
  });

  it('converge sous 15 ms après une latence de seek navigateur de 35 ms', () => {
    const from = makeSyntheticAnalysis(122, 0.08);
    const to = makeSyntheticAnalysis(125, 0.14);

    const metrics = simulatePllTransition('Seek jitter 35ms', from, to, {
      initialSeekJitterSec: 0.035,
    });

    expect(metrics.initialPhaseErrMs).toBeGreaterThan(30);
    expect(metrics.finalLockDriftMs).toBeLessThan(15);
    expect(metrics.finalLockDriftMs).toBeLessThan(metrics.initialPhaseErrMs);
  });

  it('documente le cas limite > ±6 % : plafonnement à 1.06 et dérive croissante', () => {
    const outOfRange = BENCHMARK_PAIRS[11];
    expect(outOfRange).toBeDefined();
    if (!outOfRange) return;

    const from = makeSyntheticAnalysis(outOfRange.fromBpm, outOfRange.fromFirstBeatSec);
    const to = makeSyntheticAnalysis(outOfRange.toBpm, outOfRange.toFirstBeatSec);
    const metrics = simulatePllTransition(outOfRange.label, from, to);

    // 120 / 132 = 0.9091, mais plafonné à 0.94 (6 %) ; inversement 132 / 120 = 1.10 -> 1.06
    expect(metrics.targetRate).toBe(0.94);
    expect(metrics.maxLockDriftMs).toBeGreaterThan(50);
  });

  it('valide bout-en-bout (analyzeTrackPcm + alignement + PLL) sur 4 paires PCM synthétiques', () => {
    const pcmPairs = [
      { label: 'PCM 120→122', fromBpm: 120, toBpm: 122, offA: 0.04, offB: 0.15 },
      { label: 'PCM 124→121', fromBpm: 124, toBpm: 121, offA: 0.12, offB: 0.03 },
      { label: 'PCM 120→126', fromBpm: 120, toBpm: 126, offA: 0.0, offB: 0.2 },
      { label: 'PCM 100→103', fromBpm: 100, toBpm: 103, offA: 0.08, offB: 0.17 },
    ] as const;

    const e2eResults = pcmPairs.map((p) => {
      const from = buildAnalyzedTrack(p.fromBpm, p.offA);
      const to = buildAnalyzedTrack(p.toBpm, p.offB);
      expect(Math.abs(from.bpm - p.fromBpm)).toBeLessThanOrEqual(0.6);
      expect(Math.abs(to.bpm - p.toBpm)).toBeLessThanOrEqual(0.6);
      return simulatePllTransition(p.label, from, to, {
        toDurationSec: 24,
        transitionDurationSec: 8,
      });
    });

    for (const metrics of e2eResults) {
      expect(metrics.finalLockDriftMs).toBeLessThan(25);
      expect(metrics.avgLockDriftMs).toBeLessThan(25);
    }
  });

  it('applique une courbe ease-in-out douce sur le glissement de tempo post-bass-swap', () => {
    const targetRate = 1.05;
    const start = computeTempoRampRates(0.515, targetRate);
    const early = computeTempoRampRates(0.515 + 0.485 * 0.1, targetRate);
    const mid = computeTempoRampRates(0.515 + 0.485 * 0.5, targetRate);
    const late = computeTempoRampRates(0.515 + 0.485 * 0.9, targetRate);
    const end = computeTempoRampRates(1.0, targetRate);

    expect(start).toEqual({ fromRate: 1, toRate: 1.05 });
    expect(end).toEqual({ fromRate: Number((1 / targetRate).toFixed(4)), toRate: 1 });

    // Monotonie décroissante sur toRate et fromRate
    expect(start.toRate).toBeGreaterThan(early.toRate);
    expect(early.toRate).toBeGreaterThan(mid.toRate);
    expect(mid.toRate).toBeGreaterThan(late.toRate);
    expect(late.toRate).toBeGreaterThan(end.toRate);

    // Pente aux bornes plus douce qu'une rampe linéaire (à t=0.1, linéaire = 1.045, eased = 1.049)
    expect(early.toRate).toBeGreaterThan(1.045);
    expect(late.toRate).toBeLessThan(1.005);

    // Ratio relatif toRate / fromRate maintenu proche de targetRate pendant toute la rampe
    for (const pt of [start, early, mid, late, end]) {
      expect(Math.abs(pt.toRate / pt.fromRate - targetRate)).toBeLessThan(0.002);
    }
  });
});
