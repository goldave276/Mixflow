/**
 * Logique pure des effets DJ utilisateur (EQ 3 bandes, filtre bipolaire LPF/HPF,
 * sends Echo et Reverb). Aucune dépendance DOM.
 */

export interface DjFxState {
  readonly lowDb: number;
  readonly midDb: number;
  readonly highDb: number;
  /** Position bipolaire dans [-1, 1] : < 0 = LPF, 0 = neutre, > 0 = HPF. */
  readonly filterPosition: number;
  readonly echoSend: number;
  readonly reverbSend: number;
}

export const DJ_FX_LIMITS = {
  eqMinDb: -12,
  eqMaxDb: 6,
  filterMin: -1,
  filterMax: 1,
  sendMin: 0,
  sendMax: 0.75,
  filterDeadzone: 0.03,
  hpfMinHz: 20,
  hpfMaxHz: 3800,
  lpfMinHz: 220,
  lpfMaxHz: 20000,
} as const;

export const DEFAULT_DJ_FX: DjFxState = {
  lowDb: 0,
  midDb: 0,
  highDb: 0,
  filterPosition: 0,
  echoSend: 0,
  reverbSend: 0,
};

function clampFinite(value: number | undefined, fallback: number, min: number, max: number): number {
  if (value === undefined || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

export function clampDjFx(
  patch: Partial<DjFxState>,
  base: DjFxState = DEFAULT_DJ_FX
): DjFxState {
  return {
    lowDb: clampFinite(patch.lowDb, base.lowDb, DJ_FX_LIMITS.eqMinDb, DJ_FX_LIMITS.eqMaxDb),
    midDb: clampFinite(patch.midDb, base.midDb, DJ_FX_LIMITS.eqMinDb, DJ_FX_LIMITS.eqMaxDb),
    highDb: clampFinite(patch.highDb, base.highDb, DJ_FX_LIMITS.eqMinDb, DJ_FX_LIMITS.eqMaxDb),
    filterPosition: clampFinite(
      patch.filterPosition,
      base.filterPosition,
      DJ_FX_LIMITS.filterMin,
      DJ_FX_LIMITS.filterMax
    ),
    echoSend: clampFinite(
      patch.echoSend,
      base.echoSend,
      DJ_FX_LIMITS.sendMin,
      DJ_FX_LIMITS.sendMax
    ),
    reverbSend: clampFinite(
      patch.reverbSend,
      base.reverbSend,
      DJ_FX_LIMITS.sendMin,
      DJ_FX_LIMITS.sendMax
    ),
  };
}

export function resolveFilterFrequencies(filterPosition: number): {
  readonly hpfHz: number;
  readonly lpfHz: number;
} {
  const pos = clampFinite(
    filterPosition,
    0,
    DJ_FX_LIMITS.filterMin,
    DJ_FX_LIMITS.filterMax
  );
  const absPos = Math.abs(pos);
  if (absPos < DJ_FX_LIMITS.filterDeadzone) {
    return { hpfHz: DJ_FX_LIMITS.hpfMinHz, lpfHz: DJ_FX_LIMITS.lpfMaxHz };
  }

  const t = (absPos - DJ_FX_LIMITS.filterDeadzone) / (1 - DJ_FX_LIMITS.filterDeadzone);
  if (pos < 0) {
    const lpfHz = Math.round(
      DJ_FX_LIMITS.lpfMaxHz *
        Math.pow(DJ_FX_LIMITS.lpfMinHz / DJ_FX_LIMITS.lpfMaxHz, t)
    );
    return { hpfHz: DJ_FX_LIMITS.hpfMinHz, lpfHz };
  }

  const hpfHz = Math.round(
    DJ_FX_LIMITS.hpfMinHz *
      Math.pow(DJ_FX_LIMITS.hpfMaxHz / DJ_FX_LIMITS.hpfMinHz, t)
  );
  return { hpfHz, lpfHz: DJ_FX_LIMITS.lpfMaxHz };
}

export function isDjFxActive(fx: DjFxState): boolean {
  const eps = 0.01;
  return (
    Math.abs(fx.lowDb - DEFAULT_DJ_FX.lowDb) >= eps ||
    Math.abs(fx.midDb - DEFAULT_DJ_FX.midDb) >= eps ||
    Math.abs(fx.highDb - DEFAULT_DJ_FX.highDb) >= eps ||
    Math.abs(fx.filterPosition - DEFAULT_DJ_FX.filterPosition) >= eps ||
    Math.abs(fx.echoSend - DEFAULT_DJ_FX.echoSend) >= eps ||
    Math.abs(fx.reverbSend - DEFAULT_DJ_FX.reverbSend) >= eps
  );
}
