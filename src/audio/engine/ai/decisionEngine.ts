import {
  computeCamelotCompatibility,
  computeRequiredSemitoneShift,
} from '../mir/harmony';
import { estimateVocalCollisionProbability } from '../mir/vocalDetector';
import type {
  AutoMixDecision,
  FullMirProfile,
  LoopWindow,
  TransitionType,
} from '../types';
import { predictBestTransition } from './mlPredictor';
import { computeOctaveFoldedMatch, scoreTransition } from './transitionScorer';

/** Limite stricte de variation de tempo sans artefact audible (±6 %) */
export const MAX_BEATMATCH_RATIO = 0.06;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function getSectionEnergyAt(mir: FullMirProfile, sec: number): number {
  for (const s of mir.sections) {
    if (sec >= s.startSec && sec <= s.endSec) return s.avgEnergy;
  }
  return mir.emotionalEnergy;
}

function findBestInstrumentalEntryWindow(
  mir: FullMirProfile,
  toDurationSec: number
): number | null {
  const maxAllowed = Math.max(0, toDurationSec - 8);
  for (const seg of mir.vocals.segments) {
    if (seg.startSec > maxAllowed || seg.startSec > 35) break;
    if (seg.vocalProb < 0.34 && seg.endSec > mir.cues.introStartSec) {
      const candidate = Math.max(seg.startSec, mir.cues.introStartSec);
      if (candidate <= maxAllowed && candidate <= 35) {
        return Number(candidate.toFixed(2));
      }
    }
  }
  return null;
}

export function decideAutoMixTransition(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  fromDurationSec: number,
  toDurationSec: number
): AutoMixDecision {
  const safeFromDuration = Math.max(6, fromDurationSec);
  const safeToDuration = Math.max(6, toDurationSec);
  const fromBarSec =
    fromMir.barSec > 0.4
      ? fromMir.barSec
      : (60 / clamp(fromMir.bpm, 60, 175)) * 4;
  const toBarSec =
    toMir.barSec > 0.4 ? toMir.barSec : (60 / clamp(toMir.bpm, 60, 175)) * 4;

  const { ratio: rawRatio, diffRatio, octaveScale } = computeOctaveFoldedMatch(
    fromMir.bpm,
    toMir.bpm
  );
  const bpmBeatmatchCompatible =
    diffRatio <= MAX_BEATMATCH_RATIO &&
    fromMir.bpmConfidence >= 0.62 &&
    toMir.bpmConfidence >= 0.62;

  const camelotCompat = computeCamelotCompatibility(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const rawShift = computeRequiredSemitoneShift(
    fromMir.camelotKey,
    toMir.camelotKey
  );
  const semitoneShift: -1 | 0 | 1 = rawShift ?? 0;

  const ml = predictBestTransition(
    fromMir,
    toMir,
    safeFromDuration,
    safeToDuration
  );

  const outroEnd = Math.min(safeFromDuration, fromMir.cues.outroEndSec || safeFromDuration);
  const toIntro = toMir.cues.introStartSec;
  const toDrop = toMir.cues.dropSec;
  const toDropLeadBars = (toDrop - toIntro) / Math.max(0.5, toBarSec);

  const rawEnergyDelta =
    getSectionEnergyAt(toMir, ml.bestMixInSec) -
    getSectionEnergyAt(fromMir, ml.bestMixOutSec);
  const acousticAvg = (fromMir.acousticness + toMir.acousticness) / 2;
  const dynamicAvg =
    (fromMir.loudness.dynamicRangeDb + toMir.loudness.dynamicRangeDb) / 2;

  const candidateOverlapSec = Math.min(16, Math.max(4, 4 * fromBarSec));
  let vocalCollisionProb = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    ml.bestMixOutSec,
    ml.bestMixInSec,
    candidateOverlapSec
  );

  let transitionType: TransitionType = ml.preferredType;
  let bars = 8;
  let entrySec = ml.bestMixInSec;
  let reason = 'Transition adaptative AutoMix';
  let loopWindow: LoopWindow | undefined;
  const explanation: string[] = [];

  // 1. Classique / acoustique très dynamique : respecter les respirations sans fondu forcé
  if (acousticAvg >= 0.72 && dynamicAvg >= 12 && !bpmBeatmatchCompatible) {
    if (toIntro >= 1.2) {
      transitionType = 'silence_removal';
      bars = 1;
      entrySec = toIntro;
      reason = 'Suppression de silence entre œuvres acoustiques';
    } else {
      transitionType = 'no_transition';
      bars = 1;
      entrySec = toIntro;
      reason = 'Enchaînement naturel sans superposition (dynamique classique)';
    }
  } else if (toIntro >= 2.2 && !bpmBeatmatchCompatible && diffRatio > 0.1) {
    transitionType = 'silence_removal';
    bars = 2;
    entrySec = toIntro;
    reason = 'Coupe des silences d’intro/outro';
  } else if (bpmBeatmatchCompatible) {
    // 2. Cas rythmique beatmatchable (écart <= ±6 %)
    const can16Bars =
      safeFromDuration >= 90 &&
      16 * fromBarSec <= safeFromDuration * 0.42 &&
      toDropLeadBars >= 6.5;
    bars = can16Bars ? 16 : 8 * fromBarSec <= safeFromDuration * 0.45 ? 8 : 4;

    const candidateEntry =
      toDrop > toIntro + 1.5
        ? Math.max(toIntro, toDrop - (bars / 2) * toBarSec)
        : toMir.cues.mixInSec;
    entrySec = clamp(candidateEntry, 0, Math.max(0, safeToDuration - 4));

    vocalCollisionProb = estimateVocalCollisionProbability(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      entrySec,
      bars * fromBarSec
    );

    if (vocalCollisionProb > 0.45) {
      // Éviter deux chanteurs/rappeurs simultanés : chercher une fenêtre instrumentale sur B
      const instEntry = findBestInstrumentalEntryWindow(toMir, safeToDuration);
      if (instEntry !== null) {
        const instRisk = estimateVocalCollisionProbability(
          fromMir,
          toMir,
          ml.bestMixOutSec,
          instEntry,
          Math.min(8, 4 * fromBarSec)
        );
        if (instRisk <= 0.42) {
          entrySec = instEntry;
          vocalCollisionProb = instRisk;
        }
      }

      if (vocalCollisionProb > 0.45) {
        if (
          fromMir.vocals.dominantVocalClass === 'rap' ||
          toMir.vocals.dominantVocalClass === 'rap'
        ) {
          transitionType = 'loop_transition';
          bars = 4;
          const loopEnd = clamp(ml.bestMixOutSec + fromBarSec, 2, outroEnd - 0.5);
          loopWindow = {
            startSec: Number(Math.max(0, loopEnd - fromBarSec).toFixed(2)),
            endSec: Number(loopEnd.toFixed(2)),
          };
          reason = 'Boucle rythmique anti-collision vocale';
        } else {
          transitionType = 'echo_out';
          bars = 2;
          entrySec = toIntro;
          reason = 'Écho-Out sans superposition de voix';
        }
      } else if (toMir.cues.mixInSec > toIntro + 3) {
        transitionType = 'intro_skip';
        bars = Math.min(bars, 8);
        reason = 'Saut d’intro + entrée instrumentale calée au tempo';
      } else {
        transitionType = 'eq_transition';
        bars = Math.min(bars, 8);
        reason = 'Bascule EQ 3 bandes sans collision vocale';
      }
    } else if (rawEnergyDelta >= 0.25) {
      transitionType = 'energy_lift';
      bars = Math.min(bars, 8);
      reason = 'Montée progressive vers morceau plus énergique';
    } else if (rawEnergyDelta <= -0.28) {
      transitionType = 'energy_drop';
      bars = Math.min(bars, 8);
      reason = 'Transition filtrée vers ambiance plus calme';
    } else if (
      diffRatio <= 0.05 &&
      camelotCompat >= 0.65 &&
      vocalCollisionProb <= 0.42
    ) {
      transitionType = 'beatmatch_blend';
      reason = can16Bars
        ? 'Mix 16 mesures calé sur le Drop'
        : 'Mix harmonique calé au tempo (±5 %)';
    } else if (fromMir.endingQuality < 0.45) {
      transitionType = 'outro_shorten';
      bars = 4;
      reason = 'Raccourcissement d’outro mou + bascule rythmique';
    } else {
      bars = Math.min(bars, 8);
      transitionType =
        ml.preferredType === 'filter_sweep' ? 'filter_sweep' : 'eq_transition';
      reason =
        transitionType === 'filter_sweep'
          ? 'Balayage filtre passe-haut en phase'
          : 'Échange basses & médiums sans collision';
    }
  } else {
    // 3. Tempos éloignés (> ±6 %) ou confiance rythmique insuffisante : zéro superposition boueuse
    bars = 2;
    entrySec = toIntro;
    if (acousticAvg >= 0.55 || dynamicAvg >= 10) {
      transitionType = 'reverb_tail';
      bars = 4;
      reason = 'Queue de réverbération chaleureuse (tempos indépendants)';
    } else if (diffRatio > 0.16 && fromMir.bpmConfidence < 0.4) {
      transitionType = 'instant_cut';
      bars = 1;
      reason = 'Coupe franche sur contraste rythmique';
    } else if (rawEnergyDelta <= -0.26) {
      transitionType = 'energy_drop';
      bars = 4;
      reason = 'Descente filtrée vers tempo plus lent';
    } else {
      transitionType = 'echo_out';
      bars = 2;
      reason = 'Écho-Out net (zéro superposition)';
    }
  }

  // Durée en secondes bornée pour tenir strictement avant outroEnd
  const maxAllowedSec = Math.max(1.2, safeFromDuration * 0.45);
  const rawDuration =
    transitionType === 'no_transition'
      ? 0.4
      : transitionType === 'instant_cut'
        ? 0.8
        : transitionType === 'silence_removal'
          ? 1.5
          : bars * fromBarSec;
  const durationSec = Number(clamp(rawDuration, 0.4, maxAllowedSec).toFixed(2));

  const latestSafeTrigger = Math.max(1, outroEnd - durationSec - 0.35);
  const minTrigger = Math.min(latestSafeTrigger, Math.max(1, safeFromDuration * 0.2));
  const rawTrigger = clamp(
    Math.min(ml.bestMixOutSec, latestSafeTrigger),
    minTrigger,
    latestSafeTrigger
  );

  // Aligner triggerAtSec sur la grille rythmique de Deck A
  const beatSec = 60 / clamp(fromMir.bpm, 60, 175);
  const k = Math.round((rawTrigger - fromMir.firstBeatSec) / beatSec);
  let alignedTrigger = fromMir.firstBeatSec + k * beatSec;
  if (alignedTrigger > latestSafeTrigger) {
    alignedTrigger -= beatSec;
  }
  const triggerAtSec = Number(
    clamp(alignedTrigger, minTrigger, latestSafeTrigger).toFixed(2)
  );

  const isBeatmatchedType =
    transitionType === 'beatmatch_blend' ||
    transitionType === 'eq_transition' ||
    transitionType === 'filter_sweep' ||
    transitionType === 'intro_skip' ||
    transitionType === 'outro_shorten' ||
    transitionType === 'energy_lift' ||
    transitionType === 'loop_transition';

  const targetPlaybackRate = isBeatmatchedType
    ? Number(
        clamp(rawRatio, 1 - MAX_BEATMATCH_RATIO, 1 + MAX_BEATMATCH_RATIO).toFixed(4)
      )
    : 1;

  const echoDelaySec = Number(
    clamp((60 / clamp(fromMir.bpm, 64, 172)) * 0.5, 0.15, 0.75).toFixed(4)
  );

  const finalScore = scoreTransition(
    fromMir,
    toMir,
    triggerAtSec,
    entrySec,
    durationSec
  );

  explanation.push(
    `Score AutoMix ${finalScore.totalScore}/100 (Tempo ${finalScore.tempoCompatibility}, Clé ${fromMir.camelotKey}→${toMir.camelotKey} ${finalScore.keyCompatibility}, Vocal ${finalScore.vocalOverlapScore}).`,
    `Risque de collision vocale estimé à ${Math.round(vocalCollisionProb * 100)} % (${fromMir.vocals.dominantVocalClass} → ${toMir.vocals.dominantVocalClass}).`,
    bpmBeatmatchCompatible
      ? `Beatmatch calé à ×${targetPlaybackRate} (échelle ${octaveScale}×, variation max ±6 %).`
      : `Tempos indépendants (écart ${(diffRatio * 100).toFixed(1)} % > 6 %), préservation complète du pitch natif.`,
    `Stratégie retenue : ${transitionType} à ${triggerAtSec}s sur ${durationSec}s (${reason}).`
  );

  return {
    transitionType,
    bars,
    durationSec,
    triggerAtSec,
    entrySec: Number(clamp(entrySec, 0, Math.max(0, safeToDuration - 3)).toFixed(3)),
    targetPlaybackRate,
    octaveScale,
    semitoneShift,
    echoDelaySec,
    loopWindow,
    score: finalScore,
    vocalCollisionProb,
    confidence: ml.confidence,
    reason,
    explanation,
  };
}
