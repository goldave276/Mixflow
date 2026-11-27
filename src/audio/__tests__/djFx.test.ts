import { describe, expect, it } from 'vitest';
import {
  DEFAULT_DJ_FX,
  DJ_FX_LIMITS,
  clampDjFx,
  isDjFxActive,
  resolveFilterFrequencies,
} from '../djFx';

describe('djFx — clampDjFx', () => {
  it('borne chaque paramètre dans les limites anti-clipping', () => {
    const clamped = clampDjFx({
      lowDb: -40,
      midDb: 20,
      highDb: 6.5,
      filterPosition: -5,
      echoSend: 2,
      reverbSend: -1,
    });
    expect(clamped).toEqual({
      lowDb: DJ_FX_LIMITS.eqMinDb,
      midDb: DJ_FX_LIMITS.eqMaxDb,
      highDb: DJ_FX_LIMITS.eqMaxDb,
      filterPosition: DJ_FX_LIMITS.filterMin,
      echoSend: DJ_FX_LIMITS.sendMax,
      reverbSend: DJ_FX_LIMITS.sendMin,
    });
  });

  it('remplace NaN/Infinity par les valeurs de base et préserve les champs non patchés', () => {
    const base = {
      lowDb: -4,
      midDb: 2,
      highDb: -1,
      filterPosition: 0.4,
      echoSend: 0.25,
      reverbSend: 0.15,
    };
    const next = clampDjFx(
      { lowDb: Number.NaN, echoSend: Number.POSITIVE_INFINITY, highDb: 3 },
      base
    );
    expect(next).toEqual({
      ...base,
      highDb: 3,
    });
  });
});

describe('djFx — resolveFilterFrequencies', () => {
  it('retourne neutre (20 Hz / 20000 Hz) dans la zone morte autour de 0', () => {
    expect(resolveFilterFrequencies(0)).toEqual({ hpfHz: 20, lpfHz: 20000 });
    expect(resolveFilterFrequencies(0.029)).toEqual({ hpfHz: 20, lpfHz: 20000 });
    expect(resolveFilterFrequencies(-0.029)).toEqual({ hpfHz: 20, lpfHz: 20000 });
  });

  it('applique LPF à -1 (20 / 220) et HPF à +1 (3800 / 20000)', () => {
    expect(resolveFilterFrequencies(-1)).toEqual({ hpfHz: 20, lpfHz: 220 });
    expect(resolveFilterFrequencies(1)).toEqual({ hpfHz: 3800, lpfHz: 20000 });
  });

  it('suit une courbe logarithmique monotone sur LPF et HPF', () => {
    const lpfMild = resolveFilterFrequencies(-0.25);
    const lpfMid = resolveFilterFrequencies(-0.5);
    const lpfDeep = resolveFilterFrequencies(-0.85);
    expect(lpfMild.lpfHz).toBeGreaterThan(lpfMid.lpfHz);
    expect(lpfMid.lpfHz).toBeGreaterThan(lpfDeep.lpfHz);
    expect(lpfMild.hpfHz).toBe(20);

    const hpfMild = resolveFilterFrequencies(0.25);
    const hpfMid = resolveFilterFrequencies(0.5);
    const hpfDeep = resolveFilterFrequencies(0.85);
    expect(hpfMild.hpfHz).toBeLessThan(hpfMid.hpfHz);
    expect(hpfMid.hpfHz).toBeLessThan(hpfDeep.hpfHz);
    expect(hpfDeep.lpfHz).toBe(20000);
  });
});

describe('djFx — isDjFxActive', () => {
  it('est faux par défaut et vrai dès qu’un paramètre s’écarte', () => {
    expect(isDjFxActive(DEFAULT_DJ_FX)).toBe(false);
    expect(isDjFxActive({ ...DEFAULT_DJ_FX, lowDb: -0.5 })).toBe(true);
    expect(isDjFxActive({ ...DEFAULT_DJ_FX, midDb: 1 })).toBe(true);
    expect(isDjFxActive({ ...DEFAULT_DJ_FX, highDb: -2 })).toBe(true);
    expect(isDjFxActive({ ...DEFAULT_DJ_FX, filterPosition: 0.2 })).toBe(true);
    expect(isDjFxActive({ ...DEFAULT_DJ_FX, echoSend: 0.1 })).toBe(true);
    expect(isDjFxActive({ ...DEFAULT_DJ_FX, reverbSend: 0.3 })).toBe(true);
  });
});
