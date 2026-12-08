import type {
  BotTransitionPlan,
  DeckId,
  TrackAnalysis,
} from '../types/music';

export interface FallbackCrossfadeParams {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly fromDurationSec: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
}

const DEFAULT_CROSSFADE_SEC = 4;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/** Délai d'écho synchronisé au tempo (en secondes) pour les FX utilisateur. */
export function computeEchoDelaySec(
  bpm: number | undefined,
  division: 0.5 | 0.75 = 0.5
): number {
  const safeBpm = clamp(bpm ?? 120, 64, 172);
  const rawDelay = (60 / safeBpm) * division;
  return Number(clamp(rawDelay, 0.15, 0.75).toFixed(4));
}

/** Courbe de fondu égal-puissance pur (cos/sin) pour le repli hors-ligne. */
export function computeEqualPowerCrossfade(
  progress: number
): { readonly outGain: number; readonly inGain: number } {
  const p = clamp(progress, 0, 1);
  const angle = p * (Math.PI * 0.5);
  return {
    outGain: Number(Math.cos(angle).toFixed(4)),
    inGain: Number(Math.sin(angle).toFixed(4)),
  };
}

/** Plan minimal de secours hors-ligne : crossfade égal-puissance de 4 s sans pitch warping. */
export function buildFallbackCrossfadePlan(
  params: FallbackCrossfadeParams
): BotTransitionPlan {
  const safeFromDur = Math.max(4, params.fromDurationSec);
  const durationSec = Number(
    Math.min(DEFAULT_CROSSFADE_SEC, Math.max(1.5, safeFromDur * 0.25)).toFixed(2)
  );
  const outroEnd = Math.min(
    safeFromDur,
    params.fromAnalysis?.cues.outroEndSec ?? safeFromDur
  );
  const defaultTrigger = Math.max(1, outroEnd - durationSec - 0.3);
  const mixOut = params.fromAnalysis?.cues.mixOutSec;
  const triggerAtSec = Number(
    clamp(
      mixOut !== undefined && mixOut > 0.5 && mixOut < outroEnd - 1.5
        ? Math.min(mixOut, outroEnd - durationSec - 0.2)
        : defaultTrigger,
      0.5,
      Math.max(0.5, safeFromDur - durationSec - 0.15)
    ).toFixed(2)
  );
  const entrySec = Number(
    Math.max(
      0,
      params.toAnalysis?.cues.mixInSec ?? params.toAnalysis?.cues.introStartSec ?? 0
    ).toFixed(2)
  );

  return {
    fromDeck: params.fromDeck,
    toDeck: params.toDeck,
    strategy: 'crossfade',
    bars: 2,
    durationSec,
    triggerAtSec,
    entrySec,
    targetPlaybackRate: 1,
    echoDelaySec: computeEchoDelaySec(params.fromAnalysis?.bpm, 0.5),
    confidence: 0.75,
    vocalCollisionProb: 0,
    isActive: false,
    progress: 0,
    reason: 'Crossfade neutre hors-ligne (4 s)',
  };
}
