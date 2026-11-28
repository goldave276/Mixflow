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

function pickMusicalBars(
  barSec: number,
  targetMinSec: number,
  targetMaxSec: number,
  allowedBars: readonly number[]
): number {
  const safeBar = Math.max(0.5, barSec);
  const targetMid = (targetMinSec + targetMaxSec) / 2;
  let bestBars = allowedBars[0] ?? 4;
  let bestDist = Infinity;

  for (const b of allowedBars) {
    const dur = b * safeBar;
    if (dur >= targetMinSec && dur <= targetMaxSec) {
      return b;
    }
    const dist = Math.abs(dur - targetMid);
    if (dist < bestDist) {
      bestDist = dist;
      bestBars = b;
    }
  }
  return bestBars;
}

function getSectionEnergyAt(mir: FullMirProfile, sec: number): number {
  for (const s of mir.sections) {
    if (sec >= s.startSec && sec <= s.endSec) return s.avgEnergy;
  }
  return mir.emotionalEnergy;
}

function findBestInstrumentalEntryWindow(
  mir: FullMirProfile,
  toDurationSec: number,
  maxSkipSec = 16
): number | null {
  const maxAllowed = Math.min(maxSkipSec, Math.max(0, toDurationSec - 8));
  for (const seg of mir.vocals.segments) {
    if (seg.startSec > maxAllowed) break;
    if (seg.vocalProb < 0.34 && seg.endSec > mir.cues.introStartSec) {
      const candidate = Math.max(seg.startSec, mir.cues.introStartSec);
      if (candidate > maxAllowed) continue;
      const checkEnd = candidate + 6;
      const hitsImmediateVocal = mir.vocals.segments.some(
        (s) => s.endSec > candidate && s.startSec < checkEnd && s.vocalProb >= 0.36
      );
      if (!hitsImmediateVocal) {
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
  const minStart = Math.max(fromMir.firstBeatSec, anchorSec - 4 * safeBar);
  const maxEnd = Math.min(outroEndSec - 0.5, anchorSec + 4 * safeBar);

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
 * pré-drop, fenêtre instrumentale) dans une borne stricte `maxSkipSec`
 * pour éviter tout saut profond dans le chant de B.
 */
function pickOptimalEntryPoint(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  mixOutSec: number,
  toDurationSec: number,
  bars: number,
  toBarSec: number,
  overlapSec: number,
  preferDropLead: boolean,
  maxSkipSec: number
): { readonly entrySec: number; readonly vocalCollisionProb: number } {
  const maxSafe = Math.max(0, toDurationSec - 4);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxSafe);
  const maxCand = Math.max(toIntro, Math.min(maxSafe, maxSkipSec));
  const toDrop = toMir.cues.dropSec;
  const dropLeadTarget =
    preferDropLead && toDrop > toIntro + 1.5 && toDrop <= 44
      ? clamp(Math.max(toIntro, toDrop - (bars / 2) * toBarSec), toIntro, maxCand)
      : null;

  const candidates = new Set<number>([toIntro]);
  if (toMir.cues.mixInSec >= toIntro && toMir.cues.mixInSec <= maxCand) {
    candidates.add(Number(toMir.cues.mixInSec.toFixed(2)));
  }
  if (dropLeadTarget !== null) {
    candidates.add(Number(dropLeadTarget.toFixed(2)));
  }
  const instEntry = findBestInstrumentalEntryWindow(toMir, toDurationSec, maxCand);
  if (instEntry !== null && instEntry >= toIntro && instEntry <= maxCand) {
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
    const isDropLead =
      dropLeadTarget !== null && Math.abs(cand - dropLeadTarget) < 1.5 && risk < 0.25;
    const dropBonus = isDropLead ? 11 : 0;
    const skipPenalty = Math.max(0, cand - toIntro) * 0.3;
    const rank = score - risk * 50 + dropBonus - skipPenalty;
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
  const minBpmConf = diffRatio <= 0.025 ? 0.18 : 0.32;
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

  const globalEnergyDelta = toMir.emotionalEnergy - fromMir.emotionalEnergy;
  const localEnergyDelta =
    getSectionEnergyAt(toMir, ml.bestMixInSec) -
    getSectionEnergyAt(fromMir, ml.bestMixOutSec);
  const effectiveEnergyDelta = globalEnergyDelta * 0.7 + localEnergyDelta * 0.3;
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
    const maxBeatmatchSkip = Math.min(20, safeToDuration * 0.14);
    const probe16Entry =
      toDrop > toIntro + 1.5 && toDrop <= 44
        ? clamp(Math.max(toIntro, toDrop - 8 * toBarSec), toIntro, maxBeatmatchSkip)
        : toIntro;
    const probe16Risk = estimateVocalCollisionProbability(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      probe16Entry,
      16 * fromBarSec
    );
    const can16Bars =
      safeFromDuration >= 90 &&
      16 * fromBarSec <= safeFromDuration * 0.42 &&
      toDropLeadBars >= 6.5 &&
      toDrop <= 44 &&
      probe16Risk <= 0.18;
    const adaptiveBars = pickMusicalBars(fromBarSec, 13.5, 20, [4, 6, 8, 12]);
    bars = can16Bars
      ? 16
      : adaptiveBars * fromBarSec <= safeFromDuration * 0.42
        ? adaptiveBars
        : 4;

    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bars,
      toBarSec,
      bars * fromBarSec,
      true,
      maxBeatmatchSkip
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (vocalCollisionProb > 0.34) {
      // Collision vocale détectée : boucle instrumentale propre sur Deck A, sinon Écho-Out ou EQ avec ducking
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
          fromMir.danceability >= 0.52 ||
          vocalCollisionProb > 0.42)
      ) {
        transitionType = 'loop_transition';
        bars = pickMusicalBars(fromBarSec, 10.5, 14, [4, 6, 8]);
        loopWindow = cleanLoop;
        reason = 'Boucle instrumentale filtrée anti-collision vocale';
      } else if (vocalCollisionProb > 0.42) {
        transitionType = 'echo_out';
        bars = pickMusicalBars(fromBarSec, 11, 14.5, [4, 6, 8]);
        entrySec = optimal.entrySec;
        reason = 'Écho-Out progressif sans superposition de voix';
      } else {
        transitionType = 'eq_transition';
        bars = pickMusicalBars(fromBarSec, 11, 16, [4, 6, 8]);
        reason = 'Échange EQ avec creusement vocal anti-collision';
      }
    } else if (effectiveEnergyDelta >= 0.24 && globalEnergyDelta >= 0.18) {
      transitionType = 'energy_lift';
      bars = Math.min(bars, 8);
      reason = 'Montée progressive vers morceau plus énergique';
    } else if (effectiveEnergyDelta <= -0.24 && globalEnergyDelta <= -0.18) {
      transitionType = 'energy_drop';
      bars = Math.min(bars, 8);
      reason = 'Transition filtrée vers ambiance plus calme';
    } else if (
      diffRatio <= 0.05 &&
      camelotCompat >= 0.65 &&
      vocalCollisionProb <= 0.34
    ) {
      transitionType = 'beatmatch_blend';
      reason = can16Bars
        ? 'Mix 16 mesures calé sur le Drop'
        : 'Mix harmonique calé au tempo (±5 %)';
    } else if (fromMir.endingQuality < 0.45) {
      transitionType = 'outro_shorten';
      bars = pickMusicalBars(fromBarSec, 10.5, 14, [4, 6, 8]);
      reason = 'Raccourcissement d’outro mou + bascule rythmique';
    } else if (entrySec > toIntro + 3 && entrySec <= 18 && camelotCompat >= 0.5) {
      transitionType = 'intro_skip';
      bars = Math.min(bars, 8);
      reason = 'Saut d’intro + entrée instrumentale calée au tempo';
    } else {
      bars = pickMusicalBars(fromBarSec, 11.5, 16, [4, 6, 8]);
      transitionType =
        ml.preferredType === 'filter_sweep' ? 'filter_sweep' : 'eq_transition';
      reason =
        transitionType === 'filter_sweep'
          ? 'Balayage filtre passe-haut en phase'
          : 'Échange basses & médiums sans collision';
    }
  } else {
    // 3. Tempos éloignés (> ±6 %) ou confiance rythmique insuffisante :
    // fenêtre calibrée >= 10.5 s sur titres >= 90 s pour éviter les coupures trop brusques.
    const danceAvg = (fromMir.danceability + toMir.danceability) / 2;
    bars =
      safeFromDuration >= 90
        ? pickMusicalBars(fromBarSec, 10.5, 14, [4, 6, 8])
        : 4;
    const optimal = pickOptimalEntryPoint(
      fromMir,
      toMir,
      ml.bestMixOutSec,
      safeToDuration,
      bars,
      toBarSec,
      Math.max(8, bars * fromBarSec),
      false,
      Math.min(toIntro + 10, 12)
    );
    entrySec = optimal.entrySec;
    vocalCollisionProb = optimal.vocalCollisionProb;

    if (acousticAvg >= 0.5 || (dynamicAvg >= 12 && danceAvg < 0.5)) {
      transitionType = 'reverb_tail';
      reason = 'Fondu égal-puissance avec réverbération chaleureuse (tempos indépendants)';
    } else if (vocalCollisionProb > 0.38) {
      transitionType = 'echo_out';
      bars =
        safeFromDuration >= 90
          ? pickMusicalBars(fromBarSec, 11, 14.5, [4, 6, 8])
          : 4;
      reason = 'Écho-Out progressif pour éviter la collision vocale';
    } else if (effectiveEnergyDelta <= -0.24 && globalEnergyDelta <= -0.18) {
      transitionType = 'energy_drop';
      reason = 'Descente filtrée progressive vers ambiance plus calme';
    } else if (camelotCompat < 0.5 && diffRatio > 0.12) {
      transitionType = 'echo_out';
      reason = 'Écho-Out harmonique sur tempos et tonalités éloignés';
    } else if (danceAvg >= 0.72) {
      transitionType = 'filter_sweep';
      reason = 'Balayage filtre doux + échange de basses (tempos indépendants)';
    } else {
      transitionType = 'crossfade';
      reason = 'Fondu égal-puissance progressif avec échange de basses';
    }
  }

  // Durée en secondes bornée pour rester musicale (plancher 10 s sur titres >= 90 s) et tenir avant outroEnd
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
      : safeFromDuration >= 90
        ? 10
        : safeFromDuration >= 60
          ? 7
          : 3.5;
  const durationSec = Number(
    clamp(rawDuration, minMusicalSec, maxAllowedSec).toFixed(2)
  );

  const latestSafeTrigger = Math.max(1, outroEnd - durationSec - 0.35);
  const maxTrigger =
    outroEnd >= 90
      ? Math.min(latestSafeTrigger, outroEnd * 0.82)
      : outroEnd >= 60
        ? Math.min(latestSafeTrigger, outroEnd * 0.84)
        : latestSafeTrigger;
  const minTrigger =
    outroEnd >= 90
      ? Math.min(maxTrigger, outroEnd * 0.6)
      : outroEnd >= 60
        ? Math.min(maxTrigger, outroEnd * 0.55)
        : Math.min(maxTrigger, Math.max(1, safeFromDuration * 0.2));
  const rawTrigger = clamp(ml.bestMixOutSec, minTrigger, maxTrigger);

  // Aligner triggerAtSec sur la grille rythmique de Deck A
  const beatSec = 60 / clamp(fromMir.bpm, 60, 175);
  const k = Math.round((rawTrigger - fromMir.firstBeatSec) / beatSec);
  let alignedTrigger = fromMir.firstBeatSec + k * beatSec;
  if (alignedTrigger > maxTrigger) {
    alignedTrigger -= beatSec;
  }
  const triggerAtSec = Number(
    clamp(alignedTrigger, minTrigger, maxTrigger).toFixed(2)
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

  const clampedEntrySec = Number(
    clamp(entrySec, 0, Math.max(0, safeToDuration - 3)).toFixed(3)
  );
  vocalCollisionProb = estimateVocalCollisionProbability(
    fromMir,
    toMir,
    triggerAtSec,
    clampedEntrySec,
    durationSec
  );

  const finalScore = scoreTransition(
    fromMir,
    toMir,
    triggerAtSec,
    clampedEntrySec,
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
    entrySec: clampedEntrySec,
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
