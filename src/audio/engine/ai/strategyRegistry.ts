import {
  buildScheduledDjActions,
  type BuildScheduledDjActionsParams,
} from '../djCommands';
import type { DjAction, TransitionType } from '../types';

export type StrategyFamily =
  | 'clean'
  | 'energy'
  | 'filter'
  | 'repetition'
  | 'effects'
  | 'cut'
  | 'safety';

export type StrategyEffectTag =
  | 'gain'
  | 'eq'
  | 'filter'
  | 'echo'
  | 'reverb'
  | 'loop'
  | 'rate'
  | 'riser';

export interface StrategyPreconditionContext {
  readonly diffRatio: number;
  readonly vocalRisk: number;
  readonly energyDelta: number;
  readonly acousticAvg: number;
  readonly danceAvg: number;
  readonly dynamicAvg: number;
  readonly camelotCompat: number;
  readonly fromDurationSec: number;
  readonly hasCleanLoop: boolean;
}

export interface StrategySpec {
  readonly name: TransitionType;
  readonly family: StrategyFamily;
  readonly label: string;
  readonly minBars: number;
  readonly maxBars: number;
  readonly maxVocalRisk: number;
  readonly energyBias: 'lift' | 'drop' | 'neutral';
  readonly safetyScore: number;
  readonly effects: readonly StrategyEffectTag[];
  readonly requiresBeatmatch: boolean;
  readonly isCleanCut: boolean;
  readonly maxBpmDiffRatio: number;
  readonly preconditions: (ctx: StrategyPreconditionContext) => boolean;
  readonly buildActions: (
    params: Omit<BuildScheduledDjActionsParams, 'strategy'>
  ) => readonly DjAction[];
}

function spec(
  config: Omit<StrategySpec, 'buildActions'>
): StrategySpec {
  return {
    ...config,
    buildActions: (params) =>
      buildScheduledDjActions({
        ...params,
        strategy: config.name,
      }),
  };
}

export const STRATEGY_REGISTRY: Readonly<Record<TransitionType, StrategySpec>> = {
  crossfade: spec({
    name: 'crossfade',
    family: 'clean',
    label: 'Equal-Power Crossfade',
    minBars: 4,
    maxBars: 12,
    maxVocalRisk: 0.45,
    energyBias: 'neutral',
    safetyScore: 0.94,
    effects: ['gain', 'eq'],
    requiresBeatmatch: false,
    isCleanCut: false,
    maxBpmDiffRatio: 1,
    preconditions: (c) => c.vocalRisk <= 0.45,
  }),
  eq_transition: spec({
    name: 'eq_transition',
    family: 'clean',
    label: '3-Band EQ Transition',
    minBars: 4,
    maxBars: 12,
    maxVocalRisk: 0.55,
    energyBias: 'neutral',
    safetyScore: 0.96,
    effects: ['gain', 'eq', 'filter'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) => c.diffRatio <= 0.06 && c.vocalRisk <= 0.55,
  }),
  beatmatch_blend: spec({
    name: 'beatmatch_blend',
    family: 'clean',
    label: 'Harmonic Beatmatch Blend',
    minBars: 8,
    maxBars: 16,
    maxVocalRisk: 0.35,
    energyBias: 'neutral',
    safetyScore: 0.9,
    effects: ['gain', 'eq', 'filter', 'rate', 'echo'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) =>
      c.diffRatio <= 0.06 && c.camelotCompat >= 0.65 && c.vocalRisk <= 0.35,
  }),
  tempo_bridge: spec({
    name: 'tempo_bridge',
    family: 'clean',
    label: 'Dual-Deck Tempo Bridge',
    minBars: 8,
    maxBars: 16,
    maxVocalRisk: 0.5,
    energyBias: 'neutral',
    safetyScore: 0.85,
    effects: ['gain', 'eq', 'filter', 'rate', 'echo'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.12,
    preconditions: (c) =>
      c.diffRatio > 0.06 &&
      c.diffRatio <= 0.12 &&
      c.vocalRisk <= 0.5 &&
      c.danceAvg >= 0.45 &&
      c.acousticAvg < 0.5,
  }),

  energy_lift: spec({
    name: 'energy_lift',
    family: 'energy',
    label: 'Energy Lift Drop',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.42,
    energyBias: 'lift',
    safetyScore: 0.84,
    effects: ['gain', 'eq', 'filter', 'echo'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) => c.diffRatio <= 0.06 && c.energyDelta >= 0.18,
  }),
  energy_drop: spec({
    name: 'energy_drop',
    family: 'energy',
    label: 'Deep Filter Energy Drop',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.55,
    energyBias: 'drop',
    safetyScore: 0.86,
    effects: ['gain', 'filter', 'reverb'],
    requiresBeatmatch: false,
    isCleanCut: false,
    maxBpmDiffRatio: 1,
    preconditions: (c) => c.energyDelta <= -0.1,
  }),
  riser_drop: spec({
    name: 'riser_drop',
    family: 'energy',
    label: 'Riser + Sub-Bass Drop',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.9,
    energyBias: 'lift',
    safetyScore: 0.82,
    effects: ['gain', 'filter', 'echo', 'reverb', 'riser'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.energyDelta >= 0.12 &&
      c.danceAvg >= 0.58 &&
      c.acousticAvg < 0.5 &&
      c.fromDurationSec >= 30,
  }),
  half_time_drop: spec({
    name: 'half_time_drop',
    family: 'energy',
    label: 'Half-Time Slow Dive',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.55,
    energyBias: 'drop',
    safetyScore: 0.78,
    effects: ['gain', 'filter', 'reverb', 'rate'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.acousticAvg < 0.5 &&
      c.danceAvg >= 0.58 &&
      c.vocalRisk <= 0.55 &&
      c.fromDurationSec >= 30,
  }),

  filter_sweep: spec({
    name: 'filter_sweep',
    family: 'filter',
    label: 'Resonant Filter Sweep',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.45,
    energyBias: 'neutral',
    safetyScore: 0.88,
    effects: ['gain', 'eq', 'filter', 'echo', 'reverb'],
    requiresBeatmatch: false,
    isCleanCut: false,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.vocalRisk <= 0.45 &&
      c.acousticAvg < 0.65 &&
      (c.diffRatio <= 0.06 || c.camelotCompat >= 0.5),
  }),
  wash_out: spec({
    name: 'wash_out',
    family: 'filter',
    label: 'Wash-Out Dub Sweep',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.92,
    energyBias: 'neutral',
    safetyScore: 0.86,
    effects: ['gain', 'eq', 'filter', 'echo', 'reverb'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) => c.acousticAvg < 0.65 && c.fromDurationSec >= 24,
  }),
  sub_swap_sculpt: spec({
    name: 'sub_swap_sculpt',
    family: 'filter',
    label: 'Radio Teaser + Sub Swap',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.42,
    energyBias: 'neutral',
    safetyScore: 0.84,
    effects: ['gain', 'eq', 'filter', 'echo'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) =>
      c.diffRatio <= 0.06 && c.camelotCompat >= 0.65 && c.vocalRisk <= 0.42,
  }),

  loop_transition: spec({
    name: 'loop_transition',
    family: 'repetition',
    label: 'Instrumental Loop Filter',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.85,
    energyBias: 'neutral',
    safetyScore: 0.88,
    effects: ['gain', 'eq', 'filter', 'loop', 'echo', 'reverb'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) => c.diffRatio <= 0.06 && c.hasCleanLoop,
  }),
  stutter_drop: spec({
    name: 'stutter_drop',
    family: 'repetition',
    label: 'Beat-Roll Stutter Drop',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.55,
    energyBias: 'lift',
    safetyScore: 0.76,
    effects: ['gain', 'filter', 'loop', 'echo', 'reverb'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.energyDelta >= 0.12 &&
      c.acousticAvg < 0.5 &&
      c.danceAvg >= 0.58 &&
      c.vocalRisk <= 0.55 &&
      c.fromDurationSec >= 30,
  }),
  rhythmic_gate: spec({
    name: 'rhythmic_gate',
    family: 'repetition',
    label: 'Beat-Chopper Sidechain Gate',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.5,
    energyBias: 'neutral',
    safetyScore: 0.8,
    effects: ['gain', 'filter', 'echo'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.acousticAvg < 0.5 &&
      c.danceAvg >= 0.55 &&
      c.vocalRisk <= 0.5 &&
      c.fromDurationSec >= 30,
  }),

  echo_out: spec({
    name: 'echo_out',
    family: 'effects',
    label: 'Beat-Synced Echo-Out',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.9,
    energyBias: 'neutral',
    safetyScore: 0.92,
    effects: ['gain', 'filter', 'echo'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: () => true,
  }),
  echo_freeze_throw: spec({
    name: 'echo_freeze_throw',
    family: 'effects',
    label: 'Dotted Dub Freeze Throw',
    minBars: 4,
    maxBars: 6,
    maxVocalRisk: 0.95,
    energyBias: 'neutral',
    safetyScore: 0.86,
    effects: ['gain', 'filter', 'echo', 'reverb'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) => c.fromDurationSec >= 24,
  }),
  reverb_tail: spec({
    name: 'reverb_tail',
    family: 'effects',
    label: 'Velvet Reverb Tail',
    minBars: 3,
    maxBars: 6,
    maxVocalRisk: 0.45,
    energyBias: 'drop',
    safetyScore: 0.92,
    effects: ['gain', 'eq', 'filter', 'reverb'],
    requiresBeatmatch: false,
    isCleanCut: false,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.vocalRisk <= 0.45 &&
      (c.camelotCompat >= 0.72 || c.acousticAvg >= 0.45 || c.dynamicAvg >= 10),
  }),

  instant_cut: spec({
    name: 'instant_cut',
    family: 'cut',
    label: 'Downbeat Snap Cut',
    minBars: 1,
    maxBars: 2,
    maxVocalRisk: 1,
    energyBias: 'neutral',
    safetyScore: 0.72,
    effects: ['gain'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: () => true,
  }),
  backspin_cut: spec({
    name: 'backspin_cut',
    family: 'cut',
    label: 'Turntable Backspin Whip',
    minBars: 3,
    maxBars: 4,
    maxVocalRisk: 0.95,
    energyBias: 'lift',
    safetyScore: 0.74,
    effects: ['gain', 'filter', 'echo', 'rate'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.energyDelta >= 0.12 &&
      c.acousticAvg < 0.45 &&
      c.danceAvg >= 0.65 &&
      c.fromDurationSec >= 24,
  }),
  vinyl_brake: spec({
    name: 'vinyl_brake',
    family: 'cut',
    label: 'Vinyl Brake Slam',
    minBars: 3,
    maxBars: 4,
    maxVocalRisk: 0.95,
    energyBias: 'drop',
    safetyScore: 0.77,
    effects: ['gain', 'filter', 'reverb', 'rate'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) =>
      c.energyDelta <= -0.08 &&
      c.acousticAvg < 0.45 &&
      c.danceAvg >= 0.65 &&
      c.fromDurationSec >= 24,
  }),

  intro_skip: spec({
    name: 'intro_skip',
    family: 'safety',
    label: 'Intro Skip Beatmatch',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.42,
    energyBias: 'neutral',
    safetyScore: 0.88,
    effects: ['gain', 'eq', 'filter'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) => c.diffRatio <= 0.06 && c.camelotCompat >= 0.5,
  }),
  outro_shorten: spec({
    name: 'outro_shorten',
    family: 'safety',
    label: 'Tight Outro Shorten',
    minBars: 4,
    maxBars: 8,
    maxVocalRisk: 0.45,
    energyBias: 'neutral',
    safetyScore: 0.9,
    effects: ['gain', 'eq', 'filter'],
    requiresBeatmatch: true,
    isCleanCut: false,
    maxBpmDiffRatio: 0.06,
    preconditions: (c) => c.diffRatio <= 0.06,
  }),
  silence_removal: spec({
    name: 'silence_removal',
    family: 'safety',
    label: 'Gap Silence Trim',
    minBars: 1,
    maxBars: 2,
    maxVocalRisk: 1,
    energyBias: 'neutral',
    safetyScore: 0.98,
    effects: ['gain'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: () => true,
  }),
  no_transition: spec({
    name: 'no_transition',
    family: 'safety',
    label: 'Natural Classical Segue',
    minBars: 1,
    maxBars: 1,
    maxVocalRisk: 1,
    energyBias: 'neutral',
    safetyScore: 0.99,
    effects: ['gain'],
    requiresBeatmatch: false,
    isCleanCut: true,
    maxBpmDiffRatio: 1,
    preconditions: (c) => c.acousticAvg >= 0.68 && c.dynamicAvg >= 11,
  }),
};

export const ALL_REGISTERED_STRATEGIES: readonly StrategySpec[] = Object.values(
  STRATEGY_REGISTRY
);

export function getStrategySpec(type: TransitionType): StrategySpec {
  return STRATEGY_REGISTRY[type];
}

export function getEligibleStrategies(
  ctx: StrategyPreconditionContext
): readonly StrategySpec[] {
  return ALL_REGISTERED_STRATEGIES.filter((specEntry) =>
    specEntry.preconditions(ctx)
  );
}
