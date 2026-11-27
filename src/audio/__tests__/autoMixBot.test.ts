import { describe, expect, it } from 'vitest';
import {
  buildTransitionPlan,
  computeTargetPlaybackRate,
  computeTransitionCurves,
  resolveEffectiveStyle,
} from '../autoMixBot';
import { computeSpotifyFadeVolume } from '../spotifyPlayerEngine';
import type { AutoMixConfig } from '../../types/music';

describe('autoMixBot', () => {
  const clubConfig: AutoMixConfig = {
    enabled: true,
    style: 'club_eq',
    transitionDurationSec: 12,
    beatmatchEnabled: true,
    maxTempoShiftRatio: 0.08,
  };

  it('résout le style effectif en mode AutoMix IA selon l’écart BPM', () => {
    expect(resolveEffectiveStyle('automix', 120, 124)).toBe('club_eq');
    expect(resolveEffectiveStyle('automix', 100, 130)).toBe('filter_sweep');
    expect(resolveEffectiveStyle('automix', undefined, 120)).toBe('smooth_fade');
    expect(resolveEffectiveStyle('club_eq', 90, 140)).toBe('club_eq');
  });

  it('borne le ratio de beatmatch à ±maxTempoShiftRatio', () => {
    expect(computeTargetPlaybackRate(120, 120, true, 0.08)).toBe(1);
    expect(computeTargetPlaybackRate(124, 120, true, 0.08)).toBeCloseTo(1.0333, 3);
    expect(computeTargetPlaybackRate(160, 100, true, 0.08)).toBe(1.08);
    expect(computeTargetPlaybackRate(80, 140, true, 0.08)).toBe(0.92);
    expect(computeTargetPlaybackRate(124, 120, false, 0.08)).toBe(1);
  });

  it('construit un plan de transition borné à la durée du morceau', () => {
    const plan = buildTransitionPlan({
      fromDeck: 'A',
      toDeck: 'B',
      config: clubConfig,
      fromDurationSec: 32,
      fromAnalysis: {
        bpm: 120,
        confidence: 0.9,
        cues: { introStartSec: 0, mixOutSec: 20, outroEndSec: 31 },
        waveformPeaks: [],
      },
      toAnalysis: {
        bpm: 122,
        confidence: 0.9,
        cues: { introStartSec: 0, mixOutSec: 20, outroEndSec: 31 },
        waveformPeaks: [],
      },
    });

    expect(plan.style).toBe('club_eq');
    expect(plan.durationSec).toBeLessThanOrEqual(32 * 0.42);
    expect(plan.triggerAtSec).toBeGreaterThanOrEqual(8);
    expect(plan.targetPlaybackRate).toBeCloseTo(120 / 122, 3);
  });

  it('exécute un Bass-Swap DJ propre en mode club_eq', () => {
    const early = computeTransitionCurves(0.2, 'club_eq');
    expect(early.outLowDb).toBe(0);
    expect(early.inLowDb).toBe(-20);
    expect(early.outGain).toBeGreaterThan(early.inGain);

    const mid = computeTransitionCurves(0.5, 'club_eq');
    expect(mid.outLowDb).toBeCloseTo(-10, 1);
    expect(mid.inLowDb).toBeCloseTo(-10, 1);
    expect(mid.outGain).toBeCloseTo(mid.inGain, 3);

    const late = computeTransitionCurves(0.8, 'club_eq');
    expect(late.outLowDb).toBe(-20);
    expect(late.inLowDb).toBe(0);
    expect(late.inGain).toBeGreaterThan(late.outGain);
    expect(late.outFilterHz).toBeGreaterThan(100);
  });

  it('applique un balayage passe-haut progressif en mode filter_sweep', () => {
    const start = computeTransitionCurves(0.1, 'filter_sweep');
    const end = computeTransitionCurves(0.9, 'filter_sweep');
    expect(end.outFilterHz).toBeGreaterThan(start.outFilterHz);
    expect(end.outFilterHz).toBeGreaterThan(1000);
  });

  it('maintient un EQ neutre en mode smooth_fade', () => {
    const mid = computeTransitionCurves(0.5, 'smooth_fade');
    expect(mid.outLowDb).toBe(0);
    expect(mid.inLowDb).toBe(0);
    expect(mid.outGain).toBeCloseTo(Math.SQRT1_2, 3);
    expect(mid.inGain).toBeCloseTo(Math.SQRT1_2, 3);
  });

  it('calcule des courbes cosinus propres pour le Bot Spotify Auto-Fade', () => {
    expect(computeSpotifyFadeVolume(0, 'out')).toBe(1);
    expect(computeSpotifyFadeVolume(0.5, 'out')).toBeCloseTo(0.53, 2);
    expect(computeSpotifyFadeVolume(1, 'out')).toBe(0.06);

    expect(computeSpotifyFadeVolume(0, 'in')).toBe(0.06);
    expect(computeSpotifyFadeVolume(0.5, 'in')).toBeCloseTo(0.53, 2);
    expect(computeSpotifyFadeVolume(1, 'in')).toBe(1);
  });
});
