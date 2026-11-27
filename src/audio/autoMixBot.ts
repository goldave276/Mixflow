import type {
  AutoMixConfig,
  BotTransitionPlan,
  DeckId,
  TrackAnalysis,
  TransitionStyle,
} from '../types/music';

export interface TransitionCurvePoint {
  readonly outGain: number;
  readonly inGain: number;
  readonly outLowDb: number;
  readonly inLowDb: number;
  readonly outFilterHz: number;
  readonly inFilterHz: number;
  readonly outEchoSend: number;
  readonly inEchoSend: number;
}

export interface BuildTransitionPlanParams {
  readonly fromDeck: DeckId;
  readonly toDeck: DeckId;
  readonly config: AutoMixConfig;
  readonly fromDurationSec: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
}

export interface BeatAlignedEntryParams {
  readonly deckACurrentTime: number;
  readonly toDurationSec: number;
  readonly fromAnalysis?: TrackAnalysis;
  readonly toAnalysis?: TrackAnalysis;
  readonly skipDeadIntro: boolean;
  readonly beatPhaseSync: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function smoothStep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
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

export function computeEchoDelaySec(
  bpm: number | undefined,
  division: 0.5 | 0.75 = 0.5
): number {
  const safeBpm = clamp(bpm ?? 120, 78, 162);
  const rawDelay = (60 / safeBpm) * division;
  return Number(clamp(rawDelay, 0.15, 0.75).toFixed(4));
}

export function computeBeatAlignedEntrySec(params: BeatAlignedEntryParams): number {
  const {
    deckACurrentTime,
    toDurationSec,
    fromAnalysis,
    toAnalysis,
    skipDeadIntro,
    beatPhaseSync,
  } = params;

  const baseEntry = skipDeadIntro
    ? (toAnalysis?.cues.dropEntrySec ?? toAnalysis?.cues.introStartSec ?? 0)
    : (toAnalysis?.cues.introStartSec ?? 0);

  const maxSafeEntry = Math.max(0, toDurationSec - 4);
  if (!beatPhaseSync || !fromAnalysis || !toAnalysis) {
    return Number(clamp(baseEntry, 0, maxSafeEntry).toFixed(3));
  }

  const beatSecA = 60 / clamp(fromAnalysis.bpm, 78, 162);
  const beatSecB = 60 / clamp(toAnalysis.bpm, 78, 162);

  // Position normalisée [0, 1) de Deck A à l'intérieur de son temps actuel
  const relA = Math.max(0, deckACurrentTime - fromAnalysis.firstBeatSec);
  const phaseA = (relA % beatSecA) / beatSecA;

  // Aligner baseEntry sur le temps fort de Deck B le plus proche + phaseA
  const k = Math.round((baseEntry - toAnalysis.firstBeatSec) / beatSecB);
  const aligned = toAnalysis.firstBeatSec + (k + phaseA) * beatSecB;
  const safeAligned = aligned < 0 ? aligned + beatSecB : aligned;

  return Number(clamp(safeAligned, 0, maxSafeEntry).toFixed(3));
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
  const suggestedMixOut = config.cutBeforeOutro
    ? (fromAnalysis?.cues.mixOutSec ?? Math.max(0, safeDuration - effectiveDuration))
    : Math.max(1, outroEnd - effectiveDuration * 0.85);

  const triggerAtSec = Number(
    clamp(
      Math.min(suggestedMixOut, outroEnd - effectiveDuration * 0.65),
      Math.max(1, safeDuration * 0.25),
      Math.max(1, safeDuration - effectiveDuration * 0.4)
    ).toFixed(2)
  );

  const targetPlaybackRate = computeTargetPlaybackRate(
    fromAnalysis?.bpm,
    toAnalysis?.bpm,
    config.beatmatchEnabled,
    config.maxTempoShiftRatio
  );

  const echoDelaySec = computeEchoDelaySec(fromAnalysis?.bpm, 0.5);

  return {
    fromDeck,
    toDeck,
    style: config.style,
    durationSec: effectiveDuration,
    triggerAtSec,
    targetPlaybackRate,
    echoDelaySec,
    isActive: false,
    progress: 0,
  };
}

export function computeTransitionCurves(
  rawProgress: number,
  style: TransitionStyle
): TransitionCurvePoint {
  const p = clamp(rawProgress, 0, 1);

  if (style === 'cultur_loop') {
    if (p < 0.65) {
      const r = smoothStep(p / 0.65);
      return {
        outGain: Number((1 - r * 0.15).toFixed(4)),
        inGain: Number((r * 0.82).toFixed(4)),
        outLowDb: Number((-8 * r).toFixed(2)),
        inLowDb: -24,
        outFilterHz: Number((30 + r * 750).toFixed(1)),
        inFilterHz: 25,
        outEchoSend: Number((r * 0.55).toFixed(3)),
        inEchoSend: 0,
      };
    }

    if (p < 0.74) {
      // Echo-Out Wash : Deck A coupe sec pendant que son écho 1/2 temps résonne
      const w = (p - 0.65) / 0.09;
      return {
        outGain: Number((0.85 * (1 - w) + 0.04 * w).toFixed(4)),
        inGain: Number((0.82 + w * 0.08).toFixed(4)),
        outLowDb: -18,
        inLowDb: -24,
        outFilterHz: Number((780 + w * 620).toFixed(1)),
        inFilterHz: 25,
        outEchoSend: Number((0.55 + w * 0.23).toFixed(3)),
        inEchoSend: 0,
      };
    }

    // DROP BASSES DE B À 100% + extinction progressive du send écho
    const tail = (p - 0.74) / 0.26;
    return {
      outGain: 0,
      inGain: 1,
      outLowDb: -24,
      inLowDb: 0,
      outFilterHz: 1800,
      inFilterHz: 25,
      outEchoSend: Number((0.78 * (1 - tail)).toFixed(3)),
      inEchoSend: 0,
    };
  }

  if (style === 'echo_drop') {
    if (p < 0.55) {
      const r = smoothStep(p / 0.55);
      return {
        outGain: Number((1 - r * 0.1).toFixed(4)),
        inGain: Number((r * 0.25).toFixed(4)),
        outLowDb: Number((-12 * r).toFixed(2)),
        inLowDb: -24,
        outFilterHz: Number((30 + r * 1420).toFixed(1)),
        inFilterHz: 180,
        outEchoSend: Number((r * 0.8).toFixed(3)),
        inEchoSend: 0,
      };
    }

    if (p < 0.66) {
      // Coupe sèche de Deck A : l'écho 1/2 temps seul porte la transition
      return {
        outGain: 0,
        inGain: 0.25,
        outLowDb: -24,
        inLowDb: -24,
        outFilterHz: 1800,
        inFilterHz: 140,
        outEchoSend: 0.8,
        inEchoSend: 0,
      };
    }

    return {
      outGain: 0,
      inGain: 1,
      outLowDb: -24,
      inLowDb: 0,
      outFilterHz: 2200,
      inFilterHz: 25,
      outEchoSend: 0,
      inEchoSend: 0,
    };
  }

  const s = smoothStep(p);
  const outGain = Number(Math.cos(s * Math.PI * 0.5).toFixed(4));
  const inGain = Number(Math.sin(s * Math.PI * 0.5).toFixed(4));

  if (style === 'club_eq') {
    let outLowDb = 0;
    let inLowDb = -22;

    if (p < 0.45) {
      outLowDb = 0;
      inLowDb = -22;
    } else if (p <= 0.55) {
      const swapRatio = (p - 0.45) / 0.1;
      outLowDb = -22 * swapRatio;
      inLowDb = -22 * (1 - swapRatio);
    } else {
      outLowDb = -22;
      inLowDb = 0;
    }

    const outFilterHz =
      p > 0.55 ? 30 + ((p - 0.55) / 0.45) * 420 : 30;
    const outEchoSend =
      p >= 0.7 && p <= 0.9 ? 0.25 : 0;

    return {
      outGain,
      inGain,
      outLowDb: Number(outLowDb.toFixed(2)),
      inLowDb: Number(inLowDb.toFixed(2)),
      outFilterHz: Number(outFilterHz.toFixed(1)),
      inFilterHz: 25,
      outEchoSend,
      inEchoSend: 0,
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
    outEchoSend: 0,
    inEchoSend: 0,
  };
}
