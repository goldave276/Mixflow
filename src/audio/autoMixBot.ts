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
  const barSec =
    fromAnalysis?.barSec ?? (60 / clamp(fromAnalysis?.bpm ?? 120, 78, 162)) * 4;

  const capBars = (desiredBars: number, minBars: number): number => {
    const maxAffordable = Math.floor((safeDuration * 0.45) / Math.max(0.5, barSec));
    return Math.max(minBars, Math.min(desiredBars, Math.max(minBars, maxAffordable)));
  };

  if (
    !fromAnalysis ||
    !toAnalysis ||
    fromAnalysis.confidence < 0.35 ||
    toAnalysis.confidence < 0.35
  ) {
    return {
      strategy: 'echo_cut',
      bars: capBars(2, 2),
      reason: 'Écho-cut sur rythme libre',
    };
  }

  const bpmA = clamp(fromAnalysis.bpm, 78, 162);
  const bpmB = clamp(toAnalysis.bpm, 78, 162);
  const bpmDiffRatio = Math.abs(bpmA - bpmB) / Math.max(bpmA, bpmB);

  if (bpmDiffRatio > 0.075) {
    return {
      strategy: 'echo_cut',
      bars: 2,
      reason: 'Écho-cut sur changement de tempo',
    };
  }

  const harmonicScore = computeHarmonicCompatibility(
    fromAnalysis.camelotKey,
    toAnalysis.camelotKey
  );

  if (harmonicScore >= 0.7 && bpmDiffRatio <= 0.05 && safeDuration >= 55) {
    return {
      strategy: 'harmonic_blend',
      bars: capBars(8, 4),
      reason: 'Fondu harmonique calé au tempo',
    };
  }

  return {
    strategy: 'tight_swap',
    bars: capBars(4, 2),
    reason: 'Bascule rythmique rapide',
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

  const beatSecA = 60 / clamp(fromAnalysis.bpm, 78, 162);
  const beatSecB = 60 / clamp(toAnalysis.bpm, 78, 162);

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
  } = params;

  const baseEntry =
    strategy === 'echo_cut'
      ? (toAnalysis?.cues.introStartSec ?? 0)
      : (toAnalysis?.cues.mixInSec ?? toAnalysis?.cues.introStartSec ?? 0);

  const maxSafeEntry = Math.max(0, toDurationSec - 4);
  if (strategy === 'echo_cut' || !fromAnalysis || !toAnalysis) {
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
      : computeTargetPlaybackRate(fromAnalysis?.bpm, toAnalysis?.bpm, true, 0.075);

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

  if (strategy === 'harmonic_blend') {
    // Fondu harmonique 8 mesures avec Bass-Kill HPF (250 Hz) et creux vocal (-7 dB à 1600 Hz)
    const inGain = p < 0.42 ? Number(smoothStep(p / 0.42).toFixed(4)) : 1;
    const outGain =
      p <= 0.58
        ? 1
        : Number((1 - smoothStep((p - 0.58) / 0.42)).toFixed(4));

    let outBassCutHz = 20;
    let inBassCutHz = 250;
    let outVocalMidDb = 0;
    let inVocalMidDb = -7;

    if (p < 0.42) {
      outBassCutHz = 20;
      inBassCutHz = 250;
      outVocalMidDb = 0;
      inVocalMidDb = -7;
    } else if (p <= 0.58) {
      const swap = smoothStep((p - 0.42) / 0.16);
      outBassCutHz = Number((20 + swap * 230).toFixed(1));
      inBassCutHz = Number((250 - swap * 230).toFixed(1));
      outVocalMidDb = Number((-7 * swap).toFixed(2));
      inVocalMidDb = Number((-7 * (1 - swap)).toFixed(2));
    } else {
      const exitRatio = (p - 0.58) / 0.42;
      outBassCutHz = Number((250 + exitRatio * 340).toFixed(1));
      inBassCutHz = 20;
      outVocalMidDb = -7;
      inVocalMidDb = 0;
    }

    const inHighDb = p < 0.32 ? Number((-4 * (1 - p / 0.32)).toFixed(2)) : 0;
    const outHighDb = p > 0.68 ? Number((-6 * ((p - 0.68) / 0.32)).toFixed(2)) : 0;
    const outEchoSend = p >= 0.72 && p <= 0.94 ? 0.24 : 0;

    return {
      outGain,
      inGain,
      outBassCutHz,
      inBassCutHz,
      outVocalMidDb,
      inVocalMidDb,
      outHighDb,
      inHighDb,
      outEchoSend,
      inEchoSend: 0,
    };
  }

  if (strategy === 'tight_swap') {
    // Bascule rapide 4 mesures : entrée courte, swap basses vertical, sortie franche
    const inGain = p < 0.35 ? Number(smoothStep(p / 0.35).toFixed(4)) : 1;
    const outGain =
      p <= 0.52
        ? 1
        : Number((1 - smoothStep((p - 0.52) / 0.48)).toFixed(4));

    let outBassCutHz = 20;
    let inBassCutHz = 250;
    let outVocalMidDb = 0;
    let inVocalMidDb = -7;

    if (p < 0.35) {
      outBassCutHz = 20;
      inBassCutHz = 250;
      outVocalMidDb = 0;
      inVocalMidDb = -7;
    } else if (p <= 0.52) {
      const swap = smoothStep((p - 0.35) / 0.17);
      outBassCutHz = Number((20 + swap * 230).toFixed(1));
      inBassCutHz = Number((250 - swap * 230).toFixed(1));
      outVocalMidDb = Number((-7 * swap).toFixed(2));
      inVocalMidDb = Number((-7 * (1 - swap)).toFixed(2));
    } else {
      const exitRatio = (p - 0.52) / 0.48;
      outBassCutHz = Number((250 + exitRatio * 420).toFixed(1));
      inBassCutHz = 20;
      outVocalMidDb = -7;
      inVocalMidDb = 0;
    }

    const outHighDb = p > 0.6 ? Number((-6 * ((p - 0.6) / 0.4)).toFixed(2)) : 0;
    const outEchoSend = p >= 0.65 && p <= 0.9 ? 0.28 : 0;

    return {
      outGain,
      inGain,
      outBassCutHz,
      inBassCutHz,
      outVocalMidDb,
      inVocalMidDb,
      outHighDb,
      inHighDb: 0,
      outEchoSend,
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
