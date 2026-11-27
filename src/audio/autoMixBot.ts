import type {
  AutoMixConfig,
  BotTransitionPlan,
  DeckId,
  TrackAnalysis,
  TransitionBars,
  TransitionStyle,
} from '../types/music';

export interface TransitionCurvePoint {
  readonly outGain: number;
  readonly inGain: number;
  readonly outLowDb: number;
  readonly inLowDb: number;
  readonly outMidDb: number;
  readonly inMidDb: number;
  readonly outHighDb: number;
  readonly inHighDb: number;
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

export function parseCamelotKey(
  key: string | undefined
): { readonly num: number; readonly mode: 'A' | 'B' } | null {
  if (!key) return null;
  const match = /^(\d{1,2})([AB])$/i.exec(key.trim());
  if (!match) return null;
  const num = Number.parseInt(match[1] ?? '', 10);
  const modeRaw = (match[2] ?? '').toUpperCase();
  if (!Number.isFinite(num) || num < 1 || num > 12) return null;
  if (modeRaw !== 'A' && modeRaw !== 'B') return null;
  return { num, mode: modeRaw };
}

export function computeHarmonicCompatibility(
  keyA: string | undefined,
  keyB: string | undefined
): number {
  const a = parseCamelotKey(keyA);
  const b = parseCamelotKey(keyB);
  if (!a || !b) return 0.5;

  const rawDiff = Math.abs(a.num - b.num);
  const circularDist = Math.min(rawDiff, 12 - rawDiff);

  if (a.mode === b.mode) {
    if (circularDist === 0) return 1;
    if (circularDist === 1) return 0.9;
    if (circularDist === 2) return 0.65;
    return 0.25;
  }

  // Relatif majeur/mineur (ex. 4B <-> 4A)
  if (circularDist === 0) return 0.9;
  if (circularDist === 1) return 0.55;
  return 0.2;
}

export function sortTracksHarmonically<T>(
  items: readonly T[],
  getInfo: (item: T) => { readonly bpm?: number; readonly camelotKey?: string }
): readonly T[] {
  if (items.length <= 2) return [...items];

  const remaining = items.map((item, idx) => ({
    item,
    idx,
    info: getInfo(item),
  }));

  // Démarrer par la piste avec le BPM médian/plus bas pour une montée progressive
  remaining.sort((a, b) => (a.info.bpm ?? 120) - (b.info.bpm ?? 120));
  const first = remaining.shift();
  if (!first) return [];

  const ordered = [first];
  while (remaining.length > 0) {
    const current = ordered[ordered.length - 1];
    if (!current) break;

    let bestIdx = 0;
    let bestCost = Infinity;
    const curBpm = current.info.bpm ?? 120;

    for (let i = 0; i < remaining.length; i++) {
      const candidate = remaining[i];
      if (!candidate) continue;
      const candBpm = candidate.info.bpm ?? 120;
      const bpmDiffRatio = Math.abs(curBpm - candBpm) / Math.max(60, curBpm);
      const harmonicCompat = computeHarmonicCompatibility(
        current.info.camelotKey,
        candidate.info.camelotKey
      );
      const cost = bpmDiffRatio * 4 + (1 - harmonicCompat) * 1.6;
      if (cost < bestCost) {
        bestCost = cost;
        bestIdx = i;
      }
    }

    const picked = remaining.splice(bestIdx, 1)[0];
    if (picked) ordered.push(picked);
  }

  return ordered.map((entry) => entry.item);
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

export function computeTransitionDurationFromBars(
  requestedBars: TransitionBars,
  fromDurationSec: number,
  fromAnalysis?: TrackAnalysis
): { readonly effectiveBars: TransitionBars; readonly durationSec: number } {
  const safeDuration = Math.max(4, fromDurationSec);
  const barSec =
    fromAnalysis?.barSec ?? (60 / clamp(fromAnalysis?.bpm ?? 120, 78, 162)) * 4;
  const maxAllowedSec = safeDuration * 0.45;

  const candidates: readonly TransitionBars[] =
    requestedBars === 16
      ? [16, 8, 4]
      : requestedBars === 8
        ? [8, 4]
        : [4];

  for (const bars of candidates) {
    const raw = bars * barSec;
    if (raw <= maxAllowedSec) {
      return {
        effectiveBars: bars,
        durationSec: Number(clamp(raw, 2, maxAllowedSec).toFixed(2)),
      };
    }
  }

  return {
    effectiveBars: 4,
    durationSec: Number(clamp(4 * barSec, 2, maxAllowedSec).toFixed(2)),
  };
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

  const relA = Math.max(0, deckACurrentTime - fromAnalysis.firstBeatSec);
  const phaseA = (relA % beatSecA) / beatSecA;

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

  const safeDuration = Math.max(4, fromDurationSec);
  const { effectiveBars, durationSec } = computeTransitionDurationFromBars(
    config.transitionBars,
    safeDuration,
    fromAnalysis
  );

  const outroEnd = fromAnalysis?.cues.outroEndSec ?? safeDuration;
  const suggestedMixOut = config.cutBeforeOutro
    ? (fromAnalysis?.cues.mixOutSec ?? Math.max(1, safeDuration - durationSec))
    : Math.max(1, outroEnd - durationSec * 0.9);

  const triggerAtSec = Number(
    clamp(
      Math.min(suggestedMixOut, outroEnd - durationSec * 0.72),
      Math.max(1, safeDuration * 0.18),
      Math.max(1, safeDuration - durationSec * 0.45)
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
    transitionBars: effectiveBars,
    durationSec,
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

  if (style === 'phrase_16') {
    // Courbes 16-Bar Blend fidèles aux automations Jaune / Cyan / Rose :
    // - Volume B (Jaune) : 0 -> 100% sur 0..48%
    // - Volume A (Jaune) : reste à 100% jusqu'à 75%, puis sort 75%..100%
    // - Bass Swap (Cyan) : bascule verticale à 48%..52% (-26 dB <-> 0 dB)
    // - Mid/High (Rose) : clarté B progressive + effacement doux de A sur la fin
    const inGain = p < 0.48 ? Number((p / 0.48).toFixed(4)) : 1;
    const outGain = p <= 0.75 ? 1 : Number((1 - smoothStep((p - 0.75) / 0.25)).toFixed(4));

    let outLowDb = 0;
    let inLowDb = -26;
    if (p < 0.48) {
      outLowDb = 0;
      inLowDb = -26;
    } else if (p <= 0.52) {
      const swap = (p - 0.48) / 0.04;
      outLowDb = Number((-26 * swap).toFixed(2));
      inLowDb = Number((-26 * (1 - swap)).toFixed(2));
    } else {
      outLowDb = -26;
      inLowDb = 0;
    }

    const inHighDb = p < 0.35 ? Number((-6 * (1 - p / 0.35)).toFixed(2)) : 0;
    const outMidDb =
      p > 0.6 ? Number((-10 * ((p - 0.6) / 0.4)).toFixed(2)) : 0;
    const outHighDb =
      p > 0.75 ? Number((-8 * ((p - 0.75) / 0.25)).toFixed(2)) : 0;

    const outFilterHz =
      p > 0.52 ? Number((180 + ((p - 0.52) / 0.48) * 400).toFixed(1)) : 25;
    const outEchoSend = p >= 0.84 && p <= 0.97 ? 0.24 : 0;

    return {
      outGain,
      inGain,
      outLowDb,
      inLowDb,
      outMidDb,
      inMidDb: 0,
      outHighDb,
      inHighDb,
      outFilterHz,
      inFilterHz: 25,
      outEchoSend,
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
        inLowDb: -26,
        outMidDb: 0,
        inMidDb: 0,
        outHighDb: 0,
        inHighDb: -4,
        outFilterHz: Number((30 + r * 1400).toFixed(1)),
        inFilterHz: 180,
        outEchoSend: Number((r * 0.8).toFixed(3)),
        inEchoSend: 0,
      };
    }

    if (p < 0.66) {
      return {
        outGain: 0,
        inGain: 0.25,
        outLowDb: -26,
        inLowDb: -26,
        outMidDb: -8,
        inMidDb: 0,
        outHighDb: -6,
        inHighDb: 0,
        outFilterHz: 1800,
        inFilterHz: 140,
        outEchoSend: 0.8,
        inEchoSend: 0,
      };
    }

    return {
      outGain: 0,
      inGain: 1,
      outLowDb: -26,
      inLowDb: 0,
      outMidDb: -12,
      inMidDb: 0,
      outHighDb: -12,
      inHighDb: 0,
      outFilterHz: 2200,
      inFilterHz: 25,
      outEchoSend: 0,
      inEchoSend: 0,
    };
  }

  const s = smoothStep(p);
  const outGain = Number(Math.cos(s * Math.PI * 0.5).toFixed(4));
  const inGain = Number(Math.sin(s * Math.PI * 0.5).toFixed(4));

  if (style === 'bass_swap') {
    let outLowDb = 0;
    let inLowDb = -24;

    if (p < 0.45) {
      outLowDb = 0;
      inLowDb = -24;
    } else if (p <= 0.55) {
      const swapRatio = (p - 0.45) / 0.1;
      outLowDb = Number((-24 * swapRatio).toFixed(2));
      inLowDb = Number((-24 * (1 - swapRatio)).toFixed(2));
    } else {
      outLowDb = -24;
      inLowDb = 0;
    }

    const outFilterHz = p > 0.55 ? 30 + ((p - 0.55) / 0.45) * 420 : 30;
    const outEchoSend = p >= 0.72 && p <= 0.92 ? 0.25 : 0;

    return {
      outGain,
      inGain,
      outLowDb,
      inLowDb,
      outMidDb: 0,
      inMidDb: 0,
      outHighDb: 0,
      inHighDb: 0,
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
    outMidDb: 0,
    inMidDb: 0,
    outHighDb: 0,
    inHighDb: 0,
    outFilterHz: 25,
    inFilterHz: 25,
    outEchoSend: 0,
    inEchoSend: 0,
  };
}
