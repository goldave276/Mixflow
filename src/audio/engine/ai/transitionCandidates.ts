import { computeOctaveFoldedMatch } from './transitionScorer';
import type { FullMirProfile } from '../types';

export interface OutgoingCandidate {
  readonly startSec: number;
  readonly kind:
    | 'phrase_end'
    | 'bar_grid'
    | 'outro_start'
    | 'energy_drop'
    | 'post_vocal'
    | 'impact_cut';
}

export interface IncomingCandidate {
  readonly startSec: number;
  readonly kind:
    | 'mix_in'
    | 'instrumental_phrase'
    | 'pre_drop'
    | 'drop_downbeat'
    | 'chorus_start'
    | 'safe_loop'
    | 'post_silence';
}

export interface AlignedPairCandidate {
  readonly outgoingStartSec: number;
  readonly outgoingEndSec: number;
  readonly incomingStartSec: number;
  readonly incomingEndSec: number;
  readonly bars: number;
  readonly durationSec: number;
  readonly octaveScale: 0.5 | 1 | 2;
  readonly targetPlaybackRate: number;
  readonly outgoingKind: OutgoingCandidate['kind'];
  readonly incomingKind: IncomingCandidate['kind'];
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function snapToBarGrid(mir: FullMirProfile, timeSec: number, durationSec: number): number {
  const barSec = mir.barSec > 0.4 ? mir.barSec : (60 / clamp(mir.bpm, 60, 175)) * 4;
  const k = Math.max(0, Math.round((timeSec - mir.firstBeatSec) / barSec));
  const snapped = mir.firstBeatSec + k * barSec;
  return Number(clamp(snapped, 0, Math.max(0, durationSec - 2)).toFixed(2));
}

function isInsideHeavyVocal(mir: FullMirProfile, timeSec: number): boolean {
  for (const seg of mir.vocals.segments) {
    if (
      seg.vocalProb >= 0.65 &&
      timeSec > seg.startSec + 0.8 &&
      timeSec < seg.endSec - 0.8
    ) {
      return true;
    }
  }
  return false;
}

function isInsideSilence(mir: FullMirProfile, timeSec: number): boolean {
  for (const s of mir.silenceRegions) {
    if (timeSec >= s.startSec && timeSec <= s.endSec) return true;
  }
  return false;
}

/**
 * Génère plusieurs points de sortie musicaux candidats sur Deck A (alignés sur mesures/phrases)
 * en excluant les zones trop précoces, hors limites, silencieuses ou en pleine phrase chantée.
 */
export function generateOutgoingCandidates(
  fromMir: FullMirProfile,
  fromDurationSec: number
): readonly OutgoingCandidate[] {
  const safeDur = Math.max(8, fromDurationSec);
  const outroEnd = Math.min(safeDur, fromMir.cues.outroEndSec || safeDur);
  const barSec =
    fromMir.barSec > 0.4 ? fromMir.barSec : (60 / clamp(fromMir.bpm, 60, 175)) * 4;
  const maxOut =
    safeDur >= 90
      ? Math.min(
          Math.max(4, outroEnd - 6),
          Math.max(
            safeDur * 0.76,
            Math.min(outroEnd * 0.88, outroEnd - Math.max(14, barSec * 4))
          )
        )
      : Math.max(4, outroEnd - Math.min(8, Math.max(3, barSec * 2)));
  const minOut =
    safeDur >= 90
      ? Math.min(
          maxOut,
          Math.max(
            safeDur * 0.74,
            outroEnd * 0.74,
            outroEnd - Math.max(56, outroEnd * 0.18)
          )
        )
      : Math.min(
          maxOut,
          Math.max(4, safeDur >= 45 ? safeDur * 0.28 : safeDur * 0.25)
        );

  const raw: OutgoingCandidate[] = [];
  const push = (t: number, kind: OutgoingCandidate['kind']) => {
    const snapped = snapToBarGrid(fromMir, t, safeDur);
    if (snapped < minOut || snapped > maxOut) return;
    if (isInsideSilence(fromMir, snapped)) return;
    raw.push({ startSec: snapped, kind });
  };

  // 1. Repère mixOut principal et impact cut
  push(fromMir.cues.mixOutSec, 'impact_cut');

  // 2. Fins de phrases musicales dans la fenêtre autorisée
  for (const pSec of fromMir.phrasesSec) {
    if (pSec >= minOut && pSec <= maxOut) {
      push(pSec, 'phrase_end');
    }
  }

  // 3. Grille 4 / 8 / 16 mesures en remontant depuis outroEnd
  for (const barsBack of [16, 12, 8, 4]) {
    const t = outroEnd - barsBack * barSec;
    if (t >= minOut && t <= maxOut) {
      push(t, 'bar_grid');
    }
  }

  // 4. Début de section outro
  for (const sec of fromMir.sections) {
    if (sec.label === 'outro') {
      push(sec.startSec, 'outro_start');
    }
  }

  // 5. Baisse d'énergie dans la courbe
  const curve = fromMir.energyCurve;
  for (let i = 2; i < curve.length; i++) {
    const prev = curve[i - 1] ?? 0.5;
    const curr = curve[i] ?? 0.5;
    if (prev - curr >= 0.14) {
      push(fromMir.firstBeatSec + i * barSec, 'energy_drop');
    }
  }

  // 6. Fin de la dernière phrase vocale majeure avant outro
  for (const seg of fromMir.vocals.segments) {
    if (seg.vocalProb >= 0.45 && seg.endSec >= minOut && seg.endSec <= maxOut) {
      push(seg.endSec, 'post_vocal');
    }
  }

  // Exclure le milieu des phrases vocales intenses si des alternatives propres existent
  const nonVocal = raw.filter((c) => !isInsideHeavyVocal(fromMir, c.startSec));
  const filtered = nonVocal.length > 0 ? nonVocal : raw;

  const seen = new Set<number>();
  const unique: OutgoingCandidate[] = [];
  for (const c of filtered) {
    if (!seen.has(c.startSec)) {
      seen.add(c.startSec);
      unique.push(c);
    }
  }

  if (unique.length === 0) {
    const fallbackTarget = safeDur >= 90 ? outroEnd * 0.82 : outroEnd * 0.7;
    return [
      {
        startSec: snapToBarGrid(
          fromMir,
          clamp(fallbackTarget, minOut, Math.max(minOut, maxOut)),
          safeDur
        ),
        kind: 'bar_grid',
      },
    ];
  }

  return unique.sort((a, b) => a.startSec - b.startSec).slice(0, 12);
}

/**
 * Génère plusieurs points d'entrée musicaux candidats sur Deck B (alignés sur la grille)
 * sans imposer 0:00 lorsqu'une entrée groove/instrumentale/pré-drop est disponible.
 */
export function generateIncomingCandidates(
  toMir: FullMirProfile,
  toDurationSec: number,
  bars = 8
): readonly IncomingCandidate[] {
  const safeDur = Math.max(6, toDurationSec);
  const maxAllowed = Math.max(0, safeDur - 4);
  const toIntro = clamp(toMir.cues.introStartSec, 0, maxAllowed);
  const barSec =
    toMir.barSec > 0.4 ? toMir.barSec : (60 / clamp(toMir.bpm, 60, 175)) * 4;
  const maxEntryWindow = Math.min(
    maxAllowed,
    Math.max(24, Math.min(36, safeDur * 0.22))
  );

  const raw: IncomingCandidate[] = [];
  const push = (t: number, kind: IncomingCandidate['kind']) => {
    const snapped = snapToBarGrid(toMir, t, safeDur);
    if (snapped < toIntro || snapped > maxEntryWindow || snapped > maxAllowed) return;
    if (isInsideSilence(toMir, snapped)) return;
    raw.push({ startSec: snapped, kind });
  };

  if (toMir.cues.mixInSec > toIntro + 0.5) {
    push(toMir.cues.mixInSec, 'mix_in');
  } else {
    const introSec = toMir.sections[0];
    if (
      introSec &&
      introSec.label === 'intro' &&
      introSec.endSec > toIntro + 2 &&
      introSec.endSec <= maxEntryWindow
    ) {
      push(introSec.endSec, 'mix_in');
    } else if (toMir.energyCurve.length >= 6 && barSec > 0.4) {
      const lo = Math.floor(toMir.energyCurve.length * 0.2);
      const hi = Math.max(lo + 1, Math.floor(toMir.energyCurve.length * 0.75));
      let bodySum = 0;
      for (let i = lo; i < hi; i++) bodySum += toMir.energyCurve[i] ?? 0.5;
      const bodyAvg = bodySum / Math.max(1, hi - lo);
      const startAvg =
        ((toMir.energyCurve[0] ?? bodyAvg) + (toMir.energyCurve[1] ?? bodyAvg)) / 2;
      if (startAvg < bodyAvg * 0.9) {
        for (let i = 1; i < toMir.energyCurve.length; i++) {
          const sec = toMir.firstBeatSec + i * barSec;
          if (sec > maxEntryWindow) break;
          if (sec >= toIntro + 2 && (toMir.energyCurve[i] ?? 0) >= bodyAvg * 0.75) {
            push(sec, 'mix_in');
            break;
          }
        }
      }
    }
  }

  // Première phrase instrumentale
  for (const seg of toMir.vocals.segments) {
    if (seg.startSec > maxEntryWindow) break;
    if (seg.vocalProb < 0.34 && seg.endSec - seg.startSec >= barSec * 0.8) {
      const target = Math.max(toIntro, seg.startSec);
      push(target, target > toIntro + 0.5 ? 'safe_loop' : 'instrumental_phrase');
      break;
    }
  }

  // Pré-drop et Drop / 1er downbeat fort
  if (toMir.cues.dropSec > toIntro + 1.5 && toMir.cues.dropSec <= 44) {
    const preDrop = Math.max(toIntro, toMir.cues.dropSec - (bars / 2) * barSec);
    push(preDrop, 'pre_drop');
    if (toMir.cues.dropSec <= 28) {
      push(toMir.cues.dropSec, 'drop_downbeat');
    }
  }

  // Début de chorus précoce
  for (const sec of toMir.sections) {
    if (sec.label === 'chorus' && sec.startSec <= 32) {
      push(sec.startSec, 'chorus_start');
      break;
    }
  }

  // Entrée après silence initial
  push(toIntro, 'post_silence');

  const seen = new Set<number>();
  const unique: IncomingCandidate[] = [];
  for (const c of raw) {
    if (!seen.has(c.startSec)) {
      seen.add(c.startSec);
      unique.push(c);
    }
  }

  if (unique.length === 0) {
    return [{ startSec: Number(toIntro.toFixed(2)), kind: 'post_silence' }];
  }

  return unique.slice(0, 8);
}

/**
 * Aligne les couples de candidats (A × B) sur des longueurs de mesures musicales (4, 8, 16, 32)
 * avec octave-folding, limite stricte ±6 % de playbackRate, et rejet des fenêtres hors limites.
 */
export function generateAlignedPairCandidates(
  fromMir: FullMirProfile,
  toMir: FullMirProfile,
  fromDurationSec: number,
  toDurationSec: number,
  allowedBars: readonly number[] = [4, 8, 16, 32]
): readonly AlignedPairCandidate[] {
  const safeFromDur = Math.max(6, fromDurationSec);
  const safeToDur = Math.max(6, toDurationSec);
  const fromBarSec =
    fromMir.barSec > 0.4 ? fromMir.barSec : (60 / clamp(fromMir.bpm, 60, 175)) * 4;
  const outroEnd = Math.min(safeFromDur, fromMir.cues.outroEndSec || safeFromDur);

  const { ratio, diffRatio, octaveScale } = computeOctaveFoldedMatch(
    fromMir.bpm,
    toMir.bpm
  );
  const targetPlaybackRate =
    diffRatio <= 0.06
      ? Number(clamp(ratio, 0.94, 1.06).toFixed(4))
      : diffRatio <= 0.14
        ? Number(clamp(Math.sqrt(ratio), 0.94, 1.06).toFixed(4))
        : 1;

  const outgoingList = generateOutgoingCandidates(fromMir, safeFromDur);
  const pairCandidates: AlignedPairCandidate[] = [];
  const seen = new Set<string>();

  for (const bars of allowedBars) {
    const durationSec = Number((bars * fromBarSec).toFixed(2));
    if (durationSec > outroEnd * 0.45 || durationSec < 2) continue;

    const incomingList = generateIncomingCandidates(toMir, safeToDur, bars);
    for (const outC of outgoingList) {
      const outEnd = Number((outC.startSec + durationSec).toFixed(2));
      if (outEnd > outroEnd - 0.25) continue;

      for (const inC of incomingList) {
        const inEnd = Number((inC.startSec + durationSec).toFixed(2));
        if (inEnd > safeToDur - 1) continue;

        const key = `${outC.startSec}:${inC.startSec}:${bars}`;
        if (seen.has(key)) continue;
        seen.add(key);

        pairCandidates.push({
          outgoingStartSec: outC.startSec,
          outgoingEndSec: outEnd,
          incomingStartSec: inC.startSec,
          incomingEndSec: inEnd,
          bars,
          durationSec,
          octaveScale,
          targetPlaybackRate,
          outgoingKind: outC.kind,
          incomingKind: inC.kind,
        });
      }
    }
  }

  return pairCandidates;
}
