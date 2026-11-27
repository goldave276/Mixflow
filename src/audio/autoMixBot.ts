import type {
  AutoMixConfig,
  AutoStrategy,
  BotTransitionPlan,
  DeckId,
  TrackAnalysis,
} from '../types/music';

export interface TransitionCurvePoint {
  readonly outGain: number;
  readonly inGain: number;
  readonly outBassCutHz: number;
  readonly inBassCutHz: number;
  readonly outVocalMidDb: number;
  readonly inVocalMidDb: number;
  readonly outHighDb: number;
  readonly inHighDb: number;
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
  readonly strategy: AutoStrategy;
  readonly transitionBars: number;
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

export function computeOctaveFoldedMatch(
  fromBpm: number | undefined,
  toBpm: number | undefined
): {
  readonly ratio: number;
  readonly diffRatio: number;
  readonly octaveScale: 0.5 | 1 | 2;
} {
  if (
    fromBpm === undefined ||
    toBpm === undefined ||
    fromBpm <= 0 ||
    toBpm <= 0
  ) {
    return { ratio: 1, diffRatio: 0, octaveScale: 1 };
  }

  const scales: readonly (0.5 | 1 | 2)[] = [0.5, 1, 2];
  let bestScale: 0.5 | 1 | 2 = 1;
  let bestRatio = fromBpm / toBpm;
  let bestDiff = Math.abs(bestRatio - 1);

  for (const scale of scales) {
    const candidateRatio = (fromBpm * scale) / toBpm;
    const diff = Math.abs(candidateRatio - 1);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestRatio = candidateRatio;
      bestScale = scale;
    }
  }

  return {
    ratio: Number(bestRatio.toFixed(4)),
    diffRatio: Number(bestDiff.toFixed(4)),
    octaveScale: bestScale,
  };
}

export function computeTargetPlaybackRate(
  fromBpm: number | undefined,
  toBpm: number | undefined,
  beatmatchEnabled: boolean,
  maxShiftRatio = 0.085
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

  const { ratio } = computeOctaveFoldedMatch(fromBpm, toBpm);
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

export function chooseAutonomousStrategy(
  fromAnalysis?: TrackAnalysis,
  toAnalysis?: TrackAnalysis,
  fromDurationSec = 180
): {
  readonly strategy: AutoStrategy;
  readonly bars: number;
  readonly reason: string;
} {
  const safeDuration = Math.max(4, fromDurationSec);
  const fromBarSec =
    fromAnalysis?.barSec ?? (60 / clamp(fromAnalysis?.bpm ?? 120, 78, 162)) * 4;

  if (
    !fromAnalysis ||
    !toAnalysis ||
    fromAnalysis.confidence < 0.28 ||
    toAnalysis.confidence < 0.28
  ) {
    return {
      strategy: 'echo_cut',
      bars: 2,
      reason: 'Écho-cut sur rythme libre',
    };
  }

  const { diffRatio } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  if (diffRatio > 0.085) {
    return {
      strategy: 'echo_cut',
      bars: 2,
      reason: 'Écho-cut sur changement de tempo',
    };
  }

  const toBarSec =
    toAnalysis.barSec || (60 / clamp(toAnalysis.bpm, 78, 162)) * 4;
  const toIntro = toAnalysis.cues.introStartSec ?? 0;
  const toDrop = toAnalysis.cues.dropSec ?? toIntro;
  const toDropLeadBars = (toDrop - toIntro) / Math.max(0.5, toBarSec);

  if (
    safeDuration >= 90 &&
    16 * fromBarSec <= safeDuration * 0.42 &&
    toDropLeadBars >= 6.5
  ) {
    return {
      strategy: 'club_blend_16',
      bars: 16,
      reason: 'Enchaînement 16 mesures sur le drop',
    };
  }

  const maxAffordableBars = Math.floor((safeDuration * 0.45) / Math.max(0.5, fromBarSec));
  const effectiveBars = 8 <= maxAffordableBars ? 8 : 4;

  return {
    strategy: 'club_blend_8',
    bars: effectiveBars,
    reason: 'Enchaînement 8 mesures sur le tempo',
  };
}

export function computePhaseLockRate(
  baseRate: number,
  deckATime: number,
  deckBTime: number,
  fromAnalysis?: TrackAnalysis,
  toAnalysis?: TrackAnalysis
): number {
  if (!fromAnalysis || !toAnalysis) {
    return Number(clamp(baseRate, 0.9, 1.12).toFixed(4));
  }

  const { octaveScale } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  const beatSecA = 60 / clamp(fromAnalysis.bpm * octaveScale, 60, 220);
  const beatSecB = 60 / clamp(toAnalysis.bpm, 60, 220);

  const relA = deckATime - fromAnalysis.firstBeatSec;
  const relB = deckBTime - toAnalysis.firstBeatSec;

  const phaseA = (((relA % beatSecA) + beatSecA) % beatSecA) / beatSecA;
  const phaseB = (((relB % beatSecB) + beatSecB) % beatSecB) / beatSecB;

  let err = phaseA - phaseB;
  if (err > 0.5) err -= 1;
  if (err < -0.5) err += 1;

  if (Math.abs(err) < 0.018) {
    return Number(clamp(baseRate, 0.9, 1.12).toFixed(4));
  }

  const nudge = clamp(err * 0.22, -0.05, 0.05);
  return Number(clamp(baseRate * (1 + nudge), 0.9, 1.12).toFixed(4));
}

export function computeBeatAlignedEntrySec(params: BeatAlignedEntryParams): number {
  const {
    deckACurrentTime,
    toDurationSec,
    fromAnalysis,
    toAnalysis,
    strategy,
    transitionBars,
  } = params;

  const toIntro = toAnalysis?.cues.introStartSec ?? 0;
  const maxSafeEntry = Math.max(0, toDurationSec - 4);

  if (strategy === 'echo_cut') {
    return Number(clamp(toIntro, 0, maxSafeEntry).toFixed(3));
  }

  const toBarSec =
    toAnalysis?.barSec ?? (60 / clamp(toAnalysis?.bpm ?? 120, 78, 162)) * 4;
  const toDrop = toAnalysis?.cues.dropSec ?? toIntro;
  const halfBars = transitionBars / 2;

  const baseEntry =
    toDrop > toIntro + 1.5
      ? Math.max(toIntro, toDrop - halfBars * toBarSec)
      : (toAnalysis?.cues.mixInSec ?? toIntro);

  if (!fromAnalysis || !toAnalysis) {
    return Number(clamp(baseEntry, 0, maxSafeEntry).toFixed(3));
  }

  const { octaveScale } = computeOctaveFoldedMatch(fromAnalysis.bpm, toAnalysis.bpm);
  const beatSecA = 60 / clamp(fromAnalysis.bpm * octaveScale, 60, 220);
  const beatSecB = 60 / clamp(toAnalysis.bpm, 60, 220);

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
  const { strategy, bars, reason } = chooseAutonomousStrategy(
    fromAnalysis,
    toAnalysis,
    safeDuration
  );

  const barSec =
    fromAnalysis?.barSec ?? (60 / clamp(fromAnalysis?.bpm ?? 120, 78, 162)) * 4;
  const maxAllowedSec = Math.max(2, safeDuration * 0.45);
  const durationSec = Number(clamp(bars * barSec, 2, maxAllowedSec).toFixed(2));

  const outroEnd = fromAnalysis?.cues.outroEndSec ?? safeDuration;
  const latestSafeTrigger = Math.max(1, outroEnd - durationSec - 0.5);
  const minTrigger = Math.min(latestSafeTrigger, Math.max(1, safeDuration * 0.2));
  const suggestedMixOut =
    fromAnalysis?.cues.mixOutSec ?? Math.max(1, outroEnd - durationSec - 1);

  const rawTrigger = clamp(
    Math.min(suggestedMixOut, latestSafeTrigger),
    minTrigger,
    latestSafeTrigger
  );

  let triggerAtSec = rawTrigger;
  if (fromAnalysis) {
    const beatSec = 60 / clamp(fromAnalysis.bpm, 78, 162);
    const k = Math.round((rawTrigger - fromAnalysis.firstBeatSec) / beatSec);
    let aligned = fromAnalysis.firstBeatSec + k * beatSec;
    if (aligned > latestSafeTrigger) {
      aligned -= beatSec;
    }
    triggerAtSec = clamp(aligned, minTrigger, latestSafeTrigger);
  }
  triggerAtSec = Number(triggerAtSec.toFixed(2));

  const targetPlaybackRate =
    strategy === 'echo_cut' || !config.enabled
      ? 1
      : computeTargetPlaybackRate(fromAnalysis?.bpm, toAnalysis?.bpm, true, 0.085);

  const echoDelaySec = computeEchoDelaySec(fromAnalysis?.bpm, 0.5);

  return {
    fromDeck,
    toDeck,
    strategy,
    bars,
    durationSec,
    triggerAtSec,
    targetPlaybackRate,
    echoDelaySec,
    isActive: false,
    progress: 0,
    reason,
  };
}

export function computeTransitionCurves(
  rawProgress: number,
  strategy: AutoStrategy
): TransitionCurvePoint {
  const p = clamp(rawProgress, 0, 1);

  if (strategy === 'club_blend_16' || strategy === 'club_blend_8') {
    // Courbes exactes des transitions Club / Amapiano :
    // 0 .. 48.5% : montée de Deck B avec Bass-Kill strict (260 Hz)
    // 48.5% .. 51.5% : Bass-Swap VERTICAL au moment où le Drop de B explose
    // 51.5% .. 78% : Mashup Ride (voix de A à 0.88 sur le nouveau drop de B)
    // 78% .. 100% : sortie douce de A avec filtre HPF + queue Echo-Out
    if (p < 0.485) {
      const r = p / 0.485;
      return {
        outGain: 1,
        inGain: Number(smoothStep(r).toFixed(4)),
        outBassCutHz: 20,
        inBassCutHz: 260,
        outVocalMidDb: 0,
        inVocalMidDb: -4,
        outHighDb: 0,
        inHighDb: p < 0.35 ? Number((-3 * (1 - p / 0.35)).toFixed(2)) : 0,
        outEchoSend: 0,
        inEchoSend: 0,
      };
    }

    if (p <= 0.515) {
      const swap = (p - 0.485) / 0.03;
      return {
        outGain: 1,
        inGain: 1,
        outBassCutHz: Number((20 + swap * 260).toFixed(1)),
        inBassCutHz: Number((260 - swap * 240).toFixed(1)),
        outVocalMidDb: Number((-2 * swap).toFixed(2)),
        inVocalMidDb: Number((-4 * (1 - swap)).toFixed(2)),
        outHighDb: 0,
        inHighDb: 0,
        outEchoSend: 0,
        inEchoSend: 0,
      };
    }

    if (p <= 0.78) {
      const rideRatio = (p - 0.515) / (0.78 - 0.515);
      return {
        outGain: Number((1 - rideRatio * 0.12).toFixed(4)),
        inGain: 1,
        outBassCutHz: 280,
        inBassCutHz: 20,
        outVocalMidDb: -2,
        inVocalMidDb: 0,
        outHighDb: 0,
        inHighDb: 0,
        outEchoSend: 0,
        inEchoSend: 0,
      };
    }

    const r = (p - 0.78) / 0.22;
    return {
      outGain: Number((0.88 * (1 - smoothStep(r))).toFixed(4)),
      inGain: 1,
      outBassCutHz: Number((280 + r * 440).toFixed(1)),
      inBassCutHz: 20,
      outVocalMidDb: Number((-2 - r * 5).toFixed(2)),
      inVocalMidDb: 0,
      outHighDb: Number((-6 * r).toFixed(2)),
      inHighDb: 0,
      outEchoSend: p >= 0.82 && p <= 0.96 ? 0.22 : 0,
      inEchoSend: 0,
    };
  }

  // 'echo_cut' (2 mesures, zéro superposition rythmique)
  if (p < 0.48) {
    const r = smoothStep(p / 0.48);
    return {
      outGain: Number((1 - r * 0.1).toFixed(4)),
      inGain: 0,
      outBassCutHz: Number((20 + r * 1380).toFixed(1)),
      inBassCutHz: 250,
      outVocalMidDb: Number((-3 * r).toFixed(2)),
      inVocalMidDb: 0,
      outHighDb: 0,
      inHighDb: 0,
      outEchoSend: Number((r * 0.8).toFixed(3)),
      inEchoSend: 0,
    };
  }

  if (p < 0.52) {
    const r = (p - 0.48) / 0.04;
    return {
      outGain: Number((0.9 * (1 - r)).toFixed(4)),
      inGain: Number(smoothStep(r).toFixed(4)),
      outBassCutHz: 1600,
      inBassCutHz: Number((250 - r * 230).toFixed(1)),
      outVocalMidDb: -8,
      inVocalMidDb: 0,
      outHighDb: -6,
      inHighDb: 0,
      outEchoSend: Number((0.8 * (1 - r)).toFixed(3)),
      inEchoSend: 0,
    };
  }

  return {
    outGain: 0,
    inGain: 1,
    outBassCutHz: 2000,
    inBassCutHz: 20,
    outVocalMidDb: -10,
    inVocalMidDb: 0,
    outHighDb: -10,
    inHighDb: 0,
    outEchoSend: 0,
    inEchoSend: 0,
  };
}
