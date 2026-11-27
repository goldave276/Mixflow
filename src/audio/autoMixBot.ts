import type {
  AutoMixConfig,
  BotTransitionPlan,
  DeckId,
  TrackAnalysis,
  TransitionStyle,
} from '../types/music';

export type EffectiveTransitionStyle = Exclude<TransitionStyle, 'automix'>;

export interface TransitionCurvePoint {
  readonly outGain: number;
  readonly inGain: number;
  readonly outLowDb: number;
  readonly inLowDb: number;
  readonly outFilterHz: number;
  readonly inFilterHz: number;
}

export interface BuildTransitionPlanParams {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly config: AutoMixConfig;
  readonly fromDurationSec: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function smoothStep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

export function resolveEffectiveStyle(
  requested: TransitionStyle,
  fromBpm?: number,
  toBpm?: number
): EffectiveTransitionStyle {
  if (requested !== 'automix') {
    return requested;
  }

  if (
    fromBpm !== undefined &&
    toBpm !== undefined &&
    fromBpm > 0 &&
    toBpm > 0
  ) {
    const diffRatio = Math.abs(fromBpm - toBpm) / fromBpm;
    return diffRatio <= 0.06 ? 'club_eq' : 'club_drop';
  }

  return 'club_drop';
}

export function computeTargetPlaybackRate(
  fromBpm: number | undefined,
  toBpm: number | undefined,
  beatmatchEnabled: boolean,
  maxShiftRatio: number
): number {
  if (
    !beatmatchEnabled ||
    fromBpm === undefined ||
    toBpm === undefined ||
    fromBpm <= 0 ||
    toBpm <= 0
  ) {
    return 1;
  }

  const ratio = fromBpm / toBpm;
  const boundedShift = clamp(maxShiftRatio, 0, 0.12);
  return Number(clamp(ratio, 1 - boundedShift, 1 + boundedShift).toFixed(4));
}

export function buildTransitionPlan(
  params: BuildTransitionPlanParams
): BotTransitionPlan {
  const {
    fromDeck,
    toDeck,
    config,
    fromDurationSec,
    fromAnalysis,
    toAnalysis,
  } = params;

  const safeDuration = Math.max(2, fromDurationSec);
  const maxTransition = safeDuration * 0.42;
  const effectiveDuration = Number(
    clamp(config.transitionDurationSec, 2, Math.max(2, maxTransition)).toFixed(2)
  );

  const outroEnd = fromAnalysis?.cues.outroEndSec ?? safeDuration;
  const suggestedMixOut =
    fromAnalysis?.cues.mixOutSec ?? Math.max(0, safeDuration - effectiveDuration);

  const triggerAtSec = Number(
    clamp(
      Math.min(suggestedMixOut, outroEnd - effectiveDuration * 0.75),
      Math.max(1, safeDuration * 0.25),
      Math.max(1, safeDuration - effectiveDuration * 0.5)
    ).toFixed(2)
  );

  const effectiveStyle = resolveEffectiveStyle(
    config.style,
    fromAnalysis?.bpm,
    toAnalysis?.bpm
  );

  const targetPlaybackRate = computeTargetPlaybackRate(
    fromAnalysis?.bpm,
    toAnalysis?.bpm,
    config.beatmatchEnabled,
    config.maxTempoShiftRatio
  );

  return {
    fromDeck,
    toDeck,
    style: effectiveStyle,
    durationSec: effectiveDuration,
    triggerAtSec,
    targetPlaybackRate,
    isActive: false,
    progress: 0,
  };
}

export function computeTransitionCurves(
  rawProgress: number,
  style: EffectiveTransitionStyle
): TransitionCurvePoint {
  const p = clamp(rawProgress, 0, 1);

  if (style === 'club_drop') {
    if (p < 0.72) {
      // Build-Up : Deck A garde sa présence avec filtre passe-haut de tension
      const rise = smoothStep(p / 0.72);
      return {
        outGain: Number((1 - rise * 0.14).toFixed(4)),
        inGain: Number((rise * 0.24).toFixed(4)),
        outLowDb: Number((-10 * rise).toFixed(2)),
        inLowDb: -24,
        outFilterHz: Number((30 + rise * 1070).toFixed(1)),
        inFilterHz: 260,
      };
    }

    if (p < 0.8) {
      // Micro-Cut sec (silence dramatique avant le temps 1)
      return {
        outGain: 0.05,
        inGain: 0.08,
        outLowDb: -24,
        inLowDb: -24,
        outFilterHz: 1800,
        inFilterHz: 180,
      };
    }

    // EXPLOSION DROP : Deck B à 100%, Deck A coupé net
    return {
      outGain: 0,
      inGain: 1,
      outLowDb: -24,
      inLowDb: 0,
      outFilterHz: 2400,
      inFilterHz: 25,
    };
  }

  const s = smoothStep(p);

  // Courbe equal-power pour éviter le creux de volume au milieu du crossfade
  const outGain = Number(Math.cos(s * Math.PI * 0.5).toFixed(4));
  const inGain = Number(Math.sin(s * Math.PI * 0.5).toFixed(4));

  if (style === 'club_eq') {
    let outLowDb = 0;
    let inLowDb = -20;

    if (p < 0.45) {
      outLowDb = 0;
      inLowDb = -20;
    } else if (p <= 0.55) {
      const swapRatio = (p - 0.45) / 0.1;
      outLowDb = -20 * swapRatio;
      inLowDb = -20 * (1 - swapRatio);
    } else {
      outLowDb = -20;
      inLowDb = 0;
    }

    const outFilterHz =
      p > 0.55 ? 30 + ((p - 0.55) / 0.45) * 390 : 30;

    return {
      outGain,
      inGain,
      outLowDb: Number(outLowDb.toFixed(2)),
      inLowDb: Number(inLowDb.toFixed(2)),
      outFilterHz: Number(outFilterHz.toFixed(1)),
      inFilterHz: 25,
    };
  }

  if (style === 'filter_sweep') {
    const sweepRatio = smoothStep(p);
    const outFilterHz = 30 * Math.pow(80, sweepRatio); // 30 Hz -> 2400 Hz exponentiel
    return {
      outGain,
      inGain,
      outLowDb: -6 * sweepRatio,
      inLowDb: 0,
      outFilterHz: Number(Math.min(2400, outFilterHz).toFixed(1)),
      inFilterHz: 25,
    };
  }

  // 'smooth_fade'
  return {
    outGain,
    inGain,
    outLowDb: 0,
    inLowDb: 0,
    outFilterHz: 25,
    inFilterHz: 25,
  };
}
