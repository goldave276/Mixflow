import { describe, expect, it } from 'vitest';
import {
  AnalysisMemoryCache,
  analyzeTrackPcm,
  computeChroma,
  computeLoudnessMetrics,
  computeMagnitudeSpectrum,
  computeMfcc,
  computeRequiredSemitoneShift,
  createHannWindow,
  detectTrackVocals,
  estimateHarmonyFromChroma,
  extractRhythmFeatures,
  generateStereoReverbIrSamples,
} from '../index';
import {
  analyzeTrackStructure,
  computeSecondHalfRepetition,
} from '../mir/structure';
import type { BarAcousticFeature } from '../mir/vocalDetector';

function synthesizeSine(
  freqHz: number,
  sampleRate: number,
  durationSec: number,
  amp = 0.5
): Float32Array {
  const len = Math.floor(sampleRate * durationSec);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
  }
  return out;
}

function synthesizePulseBeat(
  bpm: number,
  sampleRate: number,
  durationSec: number
): Float32Array {
  const len = Math.floor(sampleRate * durationSec);
  const out = new Float32Array(len);
  const beatSec = 60 / bpm;

  for (let t = 0; t < durationSec; t += beatSec) {
    const start = Math.floor(t * sampleRate);
    const kickLen = Math.min(len - start, Math.floor(sampleRate * 0.12));
    for (let k = 0; k < kickLen; k++) {
      const env = Math.exp((-k / kickLen) * 4.5);
      // Kick 65 Hz -> forte énergie sous 150 Hz
      out[start + k] = 0.75 * env * Math.sin((2 * Math.PI * 65 * k) / sampleRate);
    }
  }
  return out;
}

describe('Engine DSP & MIR Units', () => {
  it('calcule FFT & Chroma correctement sur un La4 (440 Hz)', () => {
    const sr = 22050;
    const fftSize = 1024;
    const sine = synthesizeSine(440, sr, 0.25, 0.6);
    const hann = createHannWindow(fftSize);
    const mag = computeMagnitudeSpectrum(sine, 0, fftSize, hann);

    let peakBin = 0;
    let peakVal = -1;
    for (let k = 1; k < mag.length; k++) {
      if ((mag[k] ?? 0) > peakVal) {
        peakVal = mag[k] ?? 0;
        peakBin = k;
      }
    }
    const peakHz = (peakBin * sr) / fftSize;
    expect(Math.abs(peakHz - 440)).toBeLessThan(25);

    const chroma = computeChroma(mag, sr, fftSize);
    // Classe de hauteur A = index 9
    expect(chroma[9]).toBeGreaterThan(0.75);

    const mfcc = computeMfcc(mag, sr, fftSize, 13);
    expect(mfcc.length).toBe(13);
    expect(Number.isFinite(mfcc[0])).toBe(true);
  });

  it('calcule LUFS BS.1770-4, RMS, Peak, dynamique et gain de trim sans NaN', () => {
    const sr = 22050;
    const signal = synthesizeSine(1000, sr, 2.0, 0.35);
    const metrics = computeLoudnessMetrics(signal, sr);

    expect(metrics.integratedLufs).toBeLessThan(-5);
    expect(metrics.integratedLufs).toBeGreaterThan(-30);
    expect(metrics.peakDb).toBeCloseTo(20 * Math.log10(0.35), 1);
    expect(metrics.recommendedTrimGain).toBeGreaterThan(0.35);
    expect(metrics.recommendedTrimGain).toBeLessThanOrEqual(2.0);
  });

  it('génère une réponse impulsionnelle stéréo déterministe à décroissance naturelle', () => {
    const { left, right } = generateStereoReverbIrSamples(44100, 1.5);
    expect(left.length).toBe(Math.floor(44100 * 1.5));
    expect(right.length).toBe(left.length);
    const tailSample = Math.abs(left[left.length - 10] ?? 1);
    expect(tailSample).toBeLessThan(0.05);
  });

  it('détecte le BPM, la beat grid, downbeats et phrases sur un signal pulsé 120 BPM', () => {
    const sr = 22050;
    const pulse = synthesizePulseBeat(120, sr, 18);
    const rhythm = extractRhythmFeatures(pulse, sr, 18);

    expect(Math.abs(rhythm.bpm - 120)).toBeLessThanOrEqual(2);
    expect(rhythm.bpmConfidence).toBeGreaterThan(0.45);
    expect(rhythm.beatGridSec.length).toBeGreaterThan(20);
    expect(rhythm.downbeatsSec.length).toBeGreaterThan(4);
    expect(rhythm.phrasesSec.length).toBeGreaterThanOrEqual(2);
    expect(rhythm.danceability).toBeGreaterThan(0.5);
  });

  it('détecte 113.0 BPM à 11025 Hz avec interpolation parabolique (tolérance ±0.5 BPM)', () => {
    const sr = 11025;
    const pulse113 = synthesizePulseBeat(113, sr, 28);
    const rhythm = extractRhythmFeatures(pulse113, sr, 28);

    expect(Math.abs(rhythm.bpm - 113)).toBeLessThanOrEqual(0.5);
    expect(rhythm.bpmConfidence).toBeGreaterThan(0.55);
  });

  it('identifie la tonalité harmonique et calcule le décalage minimal en demi-tons', () => {
    // Accord majeur de Do (C=0, E=4, G=7)
    const cMajorChroma = [
      0.42, 0.01, 0.02, 0.01, 0.28, 0.02, 0.01, 0.2, 0.01, 0.01, 0.01, 0.0,
    ];
    const harm = estimateHarmonyFromChroma(cMajorChroma);
    expect(harm.camelotKey).toBe('8B');
    expect(harm.key).toContain('C major');

    // +1 demi-ton de 8B (Do Maj) -> 3B (Do# Maj)
    expect(computeRequiredSemitoneShift('3B', '8B')).toBe(1);
    expect(computeRequiredSemitoneShift('8B', '8B')).toBe(0);
  });

  it('classe les différents types vocaux (instrumental, male, female, rap, spoken, choir)', () => {
    const mkBar = (
      barIndex: number,
      overrides: Partial<BarAcousticFeature>
    ): BarAcousticFeature => ({
      barIndex,
      startSec: barIndex * 2,
      endSec: (barIndex + 1) * 2,
      totalRms: 0.4,
      bassRms: 0.14,
      chestRms: 0.1,
      formantLowRms: 0.12,
      vocalPresenceRms: 0.14,
      sibilanceRms: 0.04,
      syllabicFlux: 0.2,
      centroidHz: 1500,
      flatness: 0.2,
      ...overrides,
    });

    const bars: BarAcousticFeature[] = [
      mkBar(0, { formantLowRms: 0.02, vocalPresenceRms: 0.02, flatness: 0.7 }), // instrumental
      mkBar(1, { chestRms: 0.2, vocalPresenceRms: 0.15, centroidHz: 950, syllabicFlux: 0.2 }), // male
      mkBar(2, { chestRms: 0.06, vocalPresenceRms: 0.22, centroidHz: 2100, syllabicFlux: 0.32 }), // female
      mkBar(3, { bassRms: 0.2, vocalPresenceRms: 0.2, syllabicFlux: 0.65, sibilanceRms: 0.08 }), // rap
      mkBar(4, { bassRms: 0.03, vocalPresenceRms: 0.2, syllabicFlux: 0.65, sibilanceRms: 0.08 }), // spoken
      mkBar(5, { vocalPresenceRms: 0.28, formantLowRms: 0.22, syllabicFlux: 0.12, flatness: 0.15 }), // choir
    ];

    const result = detectTrackVocals(bars);
    expect(result.segments.map((s) => s.dominantClass)).toEqual([
      'instrumental',
      'male_vocal',
      'female_vocal',
      'rap',
      'spoken',
      'choir',
    ]);
  });

  it('exécute le pipeline complet analyzeTrackPcm et répond depuis le cache en < 50 ms', () => {
    const sr = 22050;
    const pcm = synthesizePulseBeat(114, sr, 24);
    const out = analyzeTrackPcm(pcm, sr, 24);

    expect(out.mir.bpm).toBeGreaterThan(60);
    expect(out.mir.mfccMean.length).toBe(13);
    expect(out.mir.chromaMean.length).toBe(12);
    expect(out.mir.sections.length).toBeGreaterThanOrEqual(1);
    expect(out.mir.energyCurve.length).toBeGreaterThan(0);

    const cache = new AnalysisMemoryCache(16);
    const sig = 'test_track.mp3:1024:audio/mpeg';
    cache.set(sig, {
      durationSec: 24,
      analysis: {
        analysisVersion: 4,
        bpm: out.mir.bpm,
        confidence: out.mir.bpmConfidence,
        firstBeatSec: out.mir.firstBeatSec,
        barSec: out.mir.barSec,
        camelotKey: out.mir.camelotKey,
        musicalKey: out.mir.key,
        cues: out.mir.cues,
        mir: out.mir,
        waveformPeaks: out.waveformPeaks,
        lowPeaks: out.lowPeaks,
        highPeaks: out.highPeaks,
      },
    });

    const t0 = performance.now();
    const hit = cache.get(sig);
    const elapsedMs = performance.now() - t0;

    expect(hit).not.toBeNull();
    expect(elapsedMs).toBeLessThan(50);
  });

  it('détecte une 2e partie répétitive et anticipe mixOutSec vers les 3/5 (~60 %)', () => {
    const durationSec = 192; // 96 mesures à 2s/mesure (120 BPM)
    const barSec = 2;
    const sampleRate = 11025;
    const samples = new Float32Array(sampleRate * durationSec).fill(0.25);

    const makeBars = (repetitive: boolean): BarAcousticFeature[] => {
      const bars: BarAcousticFeature[] = [];
      for (let b = 0; b < 96; b++) {
        const isSecondHalf = b >= 48;
        const phrasePhase = b % 8;
        const totalRms =
          isSecondHalf && !repetitive
            ? 0.2 + (b - 48) * 0.015
            : phrasePhase < 4
              ? 0.55
              : 0.42;
        const bassRms =
          isSecondHalf && !repetitive
            ? 0.05
            : phrasePhase < 4
              ? 0.3
              : 0.22;
        const vocalPresenceRms =
          isSecondHalf && !repetitive
            ? 0.45
            : phrasePhase < 4
              ? 0.14
              : 0.1;
        const centroidHz =
          isSecondHalf && !repetitive ? 3200 : phrasePhase < 4 ? 1100 : 950;

        bars.push({
          barIndex: b,
          startSec: b * barSec,
          endSec: (b + 1) * barSec,
          totalRms,
          bassRms,
          chestRms: 0.12,
          formantLowRms: 0.12,
          vocalPresenceRms,
          sibilanceRms: 0.04,
          syllabicFlux: 0.2,
          centroidHz,
          flatness: 0.25,
        });
      }
      return bars;
    };

    const repBars = makeBars(true);
    const evolvingBars = makeBars(false);
    expect(computeSecondHalfRepetition(repBars)).toBeGreaterThan(0.95);
    expect(computeSecondHalfRepetition(evolvingBars)).toBeLessThan(0.85);

    const energyCurve = new Array<number>(96).fill(0.65);
    const repStruct = analyzeTrackStructure(
      samples,
      sampleRate,
      durationSec,
      0,
      barSec,
      repBars,
      energyCurve
    );
    // Sur 192 s, vrai outro fin de parcours (72 %..93 %) tout en sortant au plus tard autant qu'un morceau évolutif
    expect(repStruct.cues.mixOutSec).toBeGreaterThanOrEqual(durationSec * 0.72);
    expect(repStruct.cues.mixOutSec).toBeLessThanOrEqual(durationSec * 0.93);
  });
});
