export type DeckId = 'A' | 'B';

export type TransitionType =
  | 'beatmatch_blend'
  | 'eq_transition'
  | 'filter_sweep'
  | 'echo_out'
  | 'reverb_tail'
  | 'loop_transition'
  | 'wash_out'
  | 'vinyl_brake'
  | 'stutter_drop'
  | 'tempo_bridge'
  | 'riser_drop'
  | 'rhythmic_gate'
  | 'half_time_drop'
  | 'backspin_cut'
  | 'sub_swap_sculpt'
  | 'echo_freeze_throw'
  | 'crossfade'
  | 'energy_lift'
  | 'energy_drop'
  | 'instant_cut'
  | 'intro_skip'
  | 'outro_shorten'
  | 'silence_removal'
  | 'no_transition';

export type SectionLabel = 'intro' | 'verse' | 'chorus' | 'bridge' | 'outro';

export interface TrackSection {
  readonly label: SectionLabel;
  readonly startSec: number;
  readonly endSec: number;
  readonly avgEnergy: number;
  readonly vocalDensity: number;
}

export type VocalClass =
  | 'instrumental'
  | 'male_vocal'
  | 'female_vocal'
  | 'rap'
  | 'spoken'
  | 'choir';

export interface VocalSegment {
  readonly barIndex: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly vocalProb: number;
  readonly dominantClass: VocalClass;
}

export interface TrackVocalsSummary {
  readonly segments: readonly VocalSegment[];
  readonly overallVocalRatio: number;
  readonly dominantVocalClass: VocalClass;
}

export interface SilenceRegion {
  readonly startSec: number;
  readonly endSec: number;
  readonly durationSec: number;
}

export interface LoudnessMetrics {
  readonly integratedLufs: number;
  readonly rmsDb: number;
  readonly peakDb: number;
  readonly dynamicRangeDb: number;
  readonly recommendedTrimGain: number;
}

export interface CuePointsV4 {
  readonly introStartSec: number;
  readonly mixInSec: number;
  readonly dropSec: number;
  readonly mixOutSec: number;
  readonly outroEndSec: number;
}

export interface FullMirProfile {
  readonly bpm: number;
  readonly bpmConfidence: number;
  readonly firstBeatSec: number;
  readonly barSec: number;
  readonly beatGridSec: readonly number[];
  readonly downbeatsSec: readonly number[];
  readonly barsSec: readonly number[];
  readonly phrasesSec: readonly number[];
  readonly sections: readonly TrackSection[];
  readonly vocals: TrackVocalsSummary;
  readonly loudness: LoudnessMetrics;
  readonly key: string;
  readonly camelotKey: string;
  readonly keyConfidence: number;
  readonly spectralCentroidHz: number;
  readonly mfccMean: readonly number[];
  readonly chromaMean: readonly number[];
  readonly onsetsSec: readonly number[];
  readonly silenceRegions: readonly SilenceRegion[];
  readonly energyCurve: readonly number[];
  readonly emotionalEnergy: number;
  readonly danceability: number;
  readonly acousticness: number;
  readonly endingQuality: number;
  readonly beginningQuality: number;
  readonly cues: CuePointsV4;
}

export interface TransitionScoreBreakdown {
  readonly tempoCompatibility: number;
  readonly keyCompatibility: number;
  readonly phraseCompatibility: number;
  readonly vocalOverlapScore: number;
  readonly energyEvolution: number;
  readonly endingQuality: number;
  readonly beginningQuality: number;
  readonly transitionConfidence: number;
  readonly noveltyScore?: number;
  readonly totalScore: number;
}

export interface MlTransitionPrediction {
  readonly bestMixOutSec: number;
  readonly bestMixInSec: number;
  readonly preferredType: TransitionType;
  readonly predictedQuality: number;
  readonly confidence: number;
}

export interface LoopWindow {
  readonly startSec: number;
  readonly endSec: number;
}

export interface CreativeRecipe {
  readonly filterStyle: 'hpf_sweep' | 'lpf_dive' | 'bandpass_radio' | 'dual_scissor';
  readonly echoDivision: 0.25 | 0.375 | 0.5 | 0.75;
  readonly resonanceIntensity: number;
  readonly airPocketWidth: 0 | 0.05 | 0.08;
  readonly riserIntensity: number;
  readonly gateBeats: 0.25 | 0.5;
  readonly entryFlavor: 'groove_slam' | 'radio_tease' | 'filter_bloom' | 'sub_impact';
  readonly signatureLabel: string;
}

export type VocalKind = 'lead' | 'backing' | 'rap' | 'spoken' | 'choir';

export interface VocalActivity {
  readonly startSec: number;
  readonly endSec: number;
  readonly intensity: number;
  readonly kind: VocalKind;
}

export interface VocalCollisionWindow {
  readonly startSec: number;
  readonly endSec: number;
  readonly fromStartSec: number;
  readonly toStartSec: number;
  readonly fromKind: VocalKind;
  readonly toKind: VocalKind;
  readonly intensity: number;
}

export interface VocalCollisionReport {
  readonly probability: number;
  readonly verdict: 'safe' | 'ducking_required' | 'rejected';
  readonly windows: readonly VocalCollisionWindow[];
  readonly explanation: string;
}

export interface DjEffectSummary {
  readonly fromEqLowDb: number;
  readonly toEqLowDb: number;
  readonly fromFilterHz: number;
  readonly toFilterHz: number;
  readonly echoSend: number;
  readonly reverbSend: number;
}

export type DjAction =
  | { readonly type: 'set-gain'; readonly deck: DeckId; readonly value: number; readonly atSec: number }
  | { readonly type: 'set-eq'; readonly deck: DeckId; readonly lowDb: number; readonly midDb: number; readonly highDb: number; readonly atSec: number }
  | { readonly type: 'set-filter'; readonly deck: DeckId; readonly mode: 'lowpass' | 'highpass'; readonly hz: number; readonly q: number; readonly atSec: number }
  | { readonly type: 'set-playback-rate'; readonly deck: DeckId; readonly value: number; readonly atSec: number }
  | { readonly type: 'set-echo'; readonly deck: DeckId; readonly send: number; readonly delaySec: number; readonly atSec: number }
  | { readonly type: 'set-reverb'; readonly deck: DeckId; readonly send: number; readonly atSec: number }
  | { readonly type: 'start-loop'; readonly deck: DeckId; readonly startSec: number; readonly endSec: number; readonly atSec: number }
  | { readonly type: 'start-deck'; readonly deck: DeckId; readonly atSec: number }
  | { readonly type: 'cut-deck'; readonly deck: DeckId; readonly atSec: number };

export interface TransitionCandidate {
  readonly outgoingStartSec: number;
  readonly outgoingEndSec: number;
  readonly incomingStartSec: number;
  readonly incomingEndSec: number;
  readonly bars: number;
  readonly durationSec: number;
  readonly strategy: TransitionType;
  readonly targetPlaybackRate: number;
  readonly pitchLock: boolean;
  readonly score: TransitionScoreBreakdown;
  readonly vocalCollisionProbability: number;
  readonly vocalReport?: VocalCollisionReport;
  readonly explanation: readonly string[];
}

export type ChoreographyHandoffMode =
  | 'beatmatched_sculpt'
  | 'tempo_bridge_morph'
  | 'space_handoff'
  | 'air_pocket_drop'
  | 'clean_phrase_handover';

export type ExitFilterKind = 'none' | 'hpf_rise' | 'lpf_dive' | 'bandpass_thin';
export type ExitRhythmMod = 'none' | 'clean_loop' | 'stutter_roll' | 'pulse_gate';
export type ExitPitchMod = 'locked' | 'tempo_bridge' | 'soft_brake';
export type EntryFilterKind = 'open' | 'lpf_bloom' | 'hpf_settle' | 'radio_unveil';

export interface ChoreographySimulationAudit {
  readonly beatClashScore: number;
  readonly vocalClearanceScore: number;
  readonly bassCleanScore: number;
  readonly harmonicCleanScore: number;
  readonly energyFlowScore: number;
  readonly windowRealismScore: number;
  readonly creativityScore: number;
  readonly noveltyScore: number;
  readonly empiricalScore: number;
  readonly totalScore: number;
}

export interface ChoreographyAlternativeSummary {
  readonly label: string;
  readonly totalScore: number;
  readonly durationSec: number;
  readonly mode: ChoreographyHandoffMode;
}

export interface TransitionChoreography {
  readonly id: string;
  readonly label: string;
  readonly closestLegacyStrategy: TransitionType;
  readonly handoff: {
    readonly mode: ChoreographyHandoffMode;
    readonly swapPoint: number;
    readonly inStartProgress: number;
    readonly crossWidth: number;
    readonly airPocketWidth: number;
  };
  readonly exitDeckA: {
    readonly filterKind: ExitFilterKind;
    readonly filterPeakHz: number;
    readonly filterQ: number;
    readonly lowCutDb: number;
    readonly midCarveDb: number;
    readonly highRollDb: number;
    readonly echoPeakSend: number;
    readonly echoFeedback: number;
    readonly echoDivision: 0.25 | 0.375 | 0.5 | 0.75;
    readonly reverbPeakSend: number;
    readonly rhythmMod: ExitRhythmMod;
    readonly gateBeats: 0.25 | 0.5;
    readonly pitchMod: ExitPitchMod;
  };
  readonly entryDeckB: {
    readonly filterKind: EntryFilterKind;
    readonly filterStartHz: number;
    readonly filterQ: number;
    readonly lowIntroDb: number;
    readonly midIntroDb: number;
    readonly reverbBloomSend: number;
    readonly riserIntensity: number;
    readonly subImpactOnSwap: boolean;
  };
  readonly fingerprint: readonly number[];
  readonly candidatesEvaluated: number;
  readonly audit: ChoreographySimulationAudit;
  readonly topAlternatives: readonly ChoreographyAlternativeSummary[];
}

export interface TransitionPlan extends TransitionCandidate {
  readonly fromTrackId: string;
  readonly toTrackId: string;
  readonly startAtSec: number;
  readonly confidence: number;
  readonly effects: DjEffectSummary;
  readonly reason: string;
  readonly choreography?: TransitionChoreography;
  readonly actions: readonly DjAction[];
}

export interface AutoMixDecision {
  readonly transitionType: TransitionType;
  readonly bars: number;
  readonly durationSec: number;
  readonly triggerAtSec: number;
  readonly entrySec: number;
  readonly targetPlaybackRate: number;
  readonly octaveScale: 0.5 | 1 | 2;
  readonly semitoneShift: -1 | 0 | 1;
  readonly echoDelaySec: number;
  readonly loopWindow?: LoopWindow;
  readonly recipe?: CreativeRecipe;
  readonly choreography?: TransitionChoreography;
  readonly plan?: TransitionPlan;
  readonly score: TransitionScoreBreakdown;
  readonly vocalCollisionProb: number;
  readonly confidence: number;
  readonly reason: string;
  readonly explanation: readonly string[];
}

export interface DspAutomationPoint {
  readonly outGain: number;
  readonly inGain: number;
  readonly outHpfHz: number;
  readonly inHpfHz: number;
  readonly outLpfHz: number;
  readonly inLpfHz: number;
  readonly outFilterQ: number;
  readonly inFilterQ: number;
  readonly outLowDb: number;
  readonly inLowDb: number;
  readonly outMidDb: number;
  readonly inMidDb: number;
  readonly outHighDb: number;
  readonly inHighDb: number;
  readonly outEchoSend: number;
  readonly inEchoSend: number;
  readonly outEchoFeedback: number;
  readonly outReverbSend: number;
  readonly inReverbSend: number;
  readonly outRateMultiplier: number;
  readonly outPreservesPitch: boolean;
  readonly loopActive: boolean;
  readonly stutterDivision: 0 | 1 | 2 | 4;
  readonly riserGain: number;
  readonly riserFreqHz: number;
  readonly subImpactTrigger: boolean;
}
