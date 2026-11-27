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

/**
 * Cherche la meilleure boucle instrumentale (1 mesure alignée sur la grille)
 * autour de `anchorSec` sur Deck A, en évitant strictement les segments chantés.
 */
export function findBestInstrumentalLoopWindow(
  fromMir: FullMirProfile,
  anchorSec: number,
  fromBarSec: number,
  outroEndSec: number
): LoopWindow | undefined {
  const safeBar = Math.max(1.2, Math.min(3.5, fromBarSec));
  const minStart = Math.max(fromMir.firstBeatSec, anchorSec - 2 * safeBar);
  const maxEnd = Math.min(outroEndSec - 0.5, anchorSec + 3 * safeBar);

  for (const seg of fromMir.vocals.segments) {
    if (seg.vocalProb >= 0.38) continue;
    const overlapStart = Math.max(seg.startSec, minStart);
    const overlapEnd = Math.min(seg.endSec, maxEnd);
    if (overlapEnd - overlapStart < safeBar * 0.92) continue;

    // Aligner la boucle sur la grille de mesures de Deck A
    const k = Math.ceil((overlapStart - fromMir.firstBeatSec) / safeBar);
    const startSec = fromMir.firstBeatSec + k * safeBar;
    const endSec = startSec + safeBar;
    if (endSec <= overlapEnd + 0.15 && endSec <= outroEndSec - 0.3) {
      return {
        startSec: Number(Math.max(0, startSec).toFixed(2)),
        endSec: Number(endSec.toFixed(2)),
      };
    }
  }
  return undefined;
}

/**
 * Évalue plusieurs points d'entrée musicaux sur Deck B (début réel, entrée groove,
 * pré-drop, fenêtre instrumentale) pour choisir celui qui minimise la collision vocale
 * tout en maximisant le score global d'enchaînement.
 */
function pickOptimalEntryPoint(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  mixOutSec: number,
  toDurationSec: number,
  bars: number,
  toBarSec: number,
  overlapSec: number,
  preferDropLead: boolean
): { readonly entrySec: number; readonly vocalCollisionProb: number } {
  const maxSafe = Math.max(0, toDurationSec - 4);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxSafe);
  const toDrop = toMir.cues.dropSec;

  const candidates = new Set<number>([toIntro]);
  if (toMir.cues.mixInSec >= toIntro && toMir.cues.mixInSec <= maxSafe) {
    candidates.add(Number(toMir.cues.mixInSec.toFixed(2)));
  }
  if (preferDropLead && toDrop > toIntro + 1.5) {
    const dropLead = clamp(
      Math.max(toIntro, toDrop - (bars / 2) * toBarSec),
      0,
      maxSafe
    );
    candidates.add(Number(dropLead.toFixed(2)));
  }
  const instEntry = findBestInstrumentalEntryWindow(toMir, toDurationSec);
  if (instEntry !== null && instEntry <= maxSafe) {
    candidates.add(instEntry);
  }

  let bestEntry = toIntro;
  let bestRisk = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    mixOutSec,
    toIntro,
    overlapSec
  );
  let bestRank = -Infinity;

  for (const cand of candidates) {
    const risk = estimateVocalCollisionProbability(
      fromMir,
      toMir,
      mixOutSec,
      cand,
      overlapSec
    );
    const score = scoreTransition(fromMir, toMir, mixOutSec, cand, overlapSec).totalScore;
    // Priorité forte à l'absence de mélange de voix + bonus si entrée proche du pré-drop demandé
    const dropBonus =
      preferDropLead &&
      toDrop > toIntro + 1.5 &&
      Math.abs(cand - Math.max(toIntro, toDrop - (bars / 2) * toBarSec)) < 1.5
        ? 6
        : 0;
    const rank = score - risk * 45 + dropBonus;
    if (rank > bestRank) {
      bestRank = rank;
      bestEntry = cand;
      bestRisk = risk;
    }
  }

  return { entrySec: bestEntry, vocalCollisionProb: bestRisk };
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
  const minBpmConf = diffRatio <= 0.03 ? 0.3 : 0.42;
  const bpmBeatmatchCompatible =
    diffRatio <= MAX_BEATMATCH_RATIO &&
    fromMir.bpmConfidence >= minBpmConf &&
    toMir.bpmConfidence >= minBpmConf;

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
  } else if (toIntro >= 4.0 && !bpmBeatmatchCompatible && diffRatio > 0.1) {
    transitionType = 'silence_removal';
    bars = 2;
    entrySec = toIntro;
    reason = 'Coupe d’un long silence d’intro (> 4 s)';
  } else if (bpmBeatmatchCompatible) {
    // 2. Cas rythmique beatmatchable (écart <= ±6 %)
    const can16Bars =
      safeFromDuration >= 90 &&
      16 * fromBarSec <= safeFromDuration * 0.42 &&
      toDropLeadBars >= 6.5;
    bars = can16Bars ? 16 : 8 * fromBarSec <= safeFromDuration * 0.45 ? 8 : 4;

    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bars,
      toBarSec,
      bars * fromBarSec,
      true
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (vocalCollisionProb > 0.45) {
      // Collision vocale persistante : tenter une boucle instrumentale propre sur Deck A
      // (jamais de boucle sur une voix), sinon Écho-Out progressif.
      const cleanLoop = findBestInstrumentalLoopWindow(
        fromMir,
        ml.bestMixOutSec,
        fromBarSec,
        outroEnd
      );
      if (
        cleanLoop &&
        (fromMir.vocals.dominantVocalClass === 'rap' ||
          toMir.vocals.dominantVocalClass === 'rap' ||
          fromMir.danceability >= 0.72)
      ) {
        transitionType = 'loop_transition';
        bars = 4;
        loopWindow = cleanLoop;
        reason = 'Boucle instrumentale filtrée anti-collision vocale';
      } else {
        transitionType = 'echo_out';
        bars = 4;
        entrySec = optimal.entrySec;
        reason = 'Écho-Out progressif sans superposition de voix';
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
    } else if (entrySec > toIntro + 3 && camelotCompat >= 0.5) {
      transitionType = 'intro_skip';
      bars = Math.min(bars, 8);
      reason = 'Saut d’intro + entrée instrumentale calée au tempo';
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
    // 3. Tempos éloignés (> ±6 %) ou confiance rythmique insuffisante :
    // choisir aussi le meilleur point d'entrée sur B (évite les intros chantées/vides)
    // et privilégier des transitions douces (4 mesures ~7–10 s).
    const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
    bars = 4;
    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bars,
      toBarSec,
      Math.max(6, bars * fromBarSec),
      false
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (acousticAvg >= 0.5 || (dynamicAvg >= 12 && danceAvg < 0.5)) {
      transitionType = 'reverb_tail';
      reason = 'Fondu égal-puissance avec réverbération chaleureuse (tempos indépendants)';
    } else if (rawEnergyDelta <= -0.24) {
      transitionType = 'energy_drop';
      reason = 'Descente filtrée progressive vers ambiance plus calme';
    } else if (vocalCollisionProb > 0.52) {
      transitionType = 'echo_out';
      reason = 'Écho-Out progressif pour éviter la collision vocale';
    } else if (danceAvg >= 0.72) {
      transitionType = 'filter_sweep';
      reason = 'Balayage filtre doux + échange de basses (tempos indépendants)';
    } else {
      transitionType = 'crossfade';
      reason = 'Fondu égal-puissance progressif avec échange de basses';
    }
  }

  // Durée en secondes bornée pour rester musicale (plancher 6 s sur titres >= 60 s) et tenir avant outroEnd
  const maxAllowedSec = Math.max(1.2, safeFromDuration * 0.45);
  const rawDuration =
    transitionType === 'no_transition'
      ? 0.4
      : transitionType === 'silence_removal'
        ? 2.2
        : bars * fromBarSec;
  const minMusicalSec =
    transitionType === 'no_transition' || transitionType === 'silence_removal'
      ? 0.4
      : safeFromDuration >= 60
        ? 6
        : 3.5;
  const durationSec = Number(
    clamp(rawDuration, minMusicalSec, maxAllowedSec).toFixed(2)
  );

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
    `Stratégie retenue : ${transitionType} à ${triggerAtSec}s sur ${durationSec}s (${reason}).`,
    ...(safeFromDuration >= 90 && triggerAtSec <= safeFromDuration * 0.66
      ? [
          `Sortie anticipée au ~${Math.round((triggerAtSec / safeFromDuration) * 100)} % (~3/5) : 2ᵉ partie répétitive détectée.`,
        ]
      : [])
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
