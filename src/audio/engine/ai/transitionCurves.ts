import type { CreativeRecipe, DspAutomationPoint, TransitionType } from '../types';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function smoothStep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

function applyRecipeMorph(
  pt: DspAutomationPoint,
  p: number,
  transitionType: TransitionType,
  recipe?: CreativeRecipe
): DspAutomationPoint {
  if (!recipe) return pt;

  const isContinuousBlend =
    transitionType === 'beatmatch_blend' ||
    transitionType === 'eq_transition' ||
    transitionType === 'filter_sweep' ||
    transitionType === 'tempo_bridge' ||
    transitionType === 'energy_lift';

  let outFilterQ = pt.outFilterQ;
  let inLpfHz = pt.inLpfHz;
  let riserGain = pt.riserGain;
  let riserFreqHz = pt.riserFreqHz;
  let outGain = pt.outGain;
  let inGain = pt.inGain;

  // Modulation de résonance procédurale selon l'ADN de la transition (résonance musicale maîtrisée)
  if (outFilterQ > 0.75) {
    const maxQ =
      transitionType === 'wash_out' ||
      transitionType === 'filter_sweep' ||
      transitionType === 'echo_freeze_throw'
        ? 3.4
        : 5.8;
    outFilterQ = Number(
      clamp(0.707 + (outFilterQ - 0.707) * recipe.resonanceIntensity, 0.707, maxQ).toFixed(2)
    );
  }

  // Radio teaser sur l'entrée des transitions continues si la recette l'active
  if (isContinuousBlend && recipe.entryFlavor === 'radio_tease' && p < 0.36) {
    const tease = smoothStep(p / 0.36);
    inLpfHz = Math.min(inLpfHz, Number((2400 + tease * 17600).toFixed(1)));
  }

  // Poche d'air dramatique avant bascule sur transitions à impact quand la recette le prévoit
  if (
    recipe.airPocketWidth > 0 &&
    transitionType === 'wash_out' &&
    p >= 0.45 &&
    p < 0.45 + recipe.airPocketWidth
  ) {
    outGain = 0;
    inGain = 0;
  }

  // Subtil noise riser harmonisé sur les transitions créatives à montée d'énergie
  if (
    riserGain === 0 &&
    recipe.riserIntensity > 0 &&
    (transitionType === 'wash_out' ||
      transitionType === 'stutter_drop' ||
      transitionType === 'energy_lift' ||
      transitionType === 'sub_swap_sculpt') &&
    p >= 0.12 &&
    p < 0.56
  ) {
    const r = smoothStep((p - 0.12) / 0.44);
    riserGain = Number(clamp(0.28 * recipe.riserIntensity * r, 0, 0.28).toFixed(4));
    riserFreqHz = Number((420 + r * 5400).toFixed(1));
  }

  return {
    ...pt,
    outGain,
    inGain,
    outFilterQ,
    inLpfHz,
    riserGain,
    riserFreqHz,
  };
}

/**
 * Génère les automations DSP sans clic et sans clipping (gains bornés [0, 1])
 * pour les 24 types de transitions AutoMix, modulés par Voice Ducking EQ et `CreativeRecipe`.
 */
export function computeDspAutomation(
  rawProgress: number,
  transitionType: TransitionType,
  vocalCollisionProb = 0,
  recipe?: CreativeRecipe
): DspAutomationPoint {
  const p = clamp(rawProgress, 0, 1);
  const vocalRisk = clamp(vocalCollisionProb, 0, 1);
  // Creux additionnel sur la bande vocale (1.6 kHz) pour la piste en second plan
  // dès que le risque de collision vocale dépasse 16 % (0 -> -10 dB max).
  const vocalDuckDb =
    vocalRisk > 0.16
      ? Number((-10 * clamp((vocalRisk - 0.16) / 0.44, 0, 1)).toFixed(2))
      : 0;

  const applyVoiceDucking = (pt: DspAutomationPoint): DspAutomationPoint => {
    if (vocalDuckDb === 0) return pt;
    const swap = p < 0.38 ? 0 : p > 0.62 ? 1 : smoothStep((p - 0.38) / 0.24);
    // Avant le swap : on creuse les médiums de B ; après le swap : on creuse les médiums de A.
    const extraInMid = vocalDuckDb * (1 - swap);
    const extraOutMid = vocalDuckDb * swap;
    return {
      ...pt,
      inMidDb: Number(clamp(pt.inMidDb + extraInMid, -16, 0).toFixed(2)),
      outMidDb: Number(clamp(pt.outMidDb + extraOutMid, -16, 0).toFixed(2)),
    };
  };

  const flatBase: DspAutomationPoint = {
    outGain: 1,
    inGain: 0,
    outHpfHz: 20,
    inHpfHz: 20,
    outLpfHz: 20000,
    inLpfHz: 20000,
    outFilterQ: 0.707,
    inFilterQ: 0.707,
    outLowDb: 0,
    inLowDb: 0,
    outMidDb: 0,
    inMidDb: 0,
    outHighDb: 0,
    inHighDb: 0,
    outEchoSend: 0,
    inEchoSend: 0,
    outEchoFeedback: 0.42,
    outReverbSend: 0,
    inReverbSend: 0,
    outRateMultiplier: 1,
    outPreservesPitch: true,
    loopActive: false,
    stutterDivision: 0,
    riserGain: 0,
    riserFreqHz: 400,
    subImpactTrigger: false,
  };

  const computeBase = (): DspAutomationPoint => {
    switch (transitionType) {
    case 'beatmatch_blend':
    case 'intro_skip': {
      // Mix progressif sans superposition boueuse :
      // 0..38% : A devant (1.0), B s'installe filtré (HPF 320 Hz, Mid -8 dB, gain <= 0.68)
      // 38..62% : bascule veloutée (24% de la fenêtre, smoothStep) basses + médiums + niveau
      // 62..100% : B devant (1.0), A recule doucement (0.58 -> 0, HPF 340 -> 950 Hz, Mid -9 -> -14 dB)
      if (p < 0.38) {
        return applyVoiceDucking({
          ...flatBase,
          outGain: 1,
          inGain: Number((0.68 * smoothStep(p / 0.38)).toFixed(4)),
          inHpfHz: 320,
          inMidDb: -8,
          inHighDb: p < 0.28 ? Number((-3 * (1 - p / 0.28)).toFixed(2)) : 0,
        });
      }
      if (p <= 0.62) {
        const swap = smoothStep((p - 0.38) / 0.24);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((1 - 0.42 * swap).toFixed(4)),
          inGain: Number((0.68 + 0.32 * swap).toFixed(4)),
          outHpfHz: Number((20 + swap * 320).toFixed(1)),
          inHpfHz: Number((320 - swap * 300).toFixed(1)),
          outMidDb: Number((-9 * swap).toFixed(2)),
          inMidDb: Number((-8 * (1 - swap)).toFixed(2)),
        });
      }
      const r = (p - 0.62) / 0.38;
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((0.58 * (1 - smoothStep(r))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((340 + r * 520).toFixed(1)),
        outFilterQ: Number((0.707 + 0.9 * Math.sin(r * Math.PI)).toFixed(2)),
        outMidDb: Number((-9 - r * 5).toFixed(2)),
        outHighDb: Number((-7 * r).toFixed(2)),
        outEchoSend: p >= 0.72 && p <= 0.88 ? 0.25 : 0,
        outEchoFeedback: 0.45,
        outReverbSend: p >= 0.72 ? Number((0.2 * (1 - r)).toFixed(3)) : 0,
      });
    }

    case 'eq_transition':
    case 'outro_shorten': {
      // Échange 3 bandes musclé : B coupé à -14 dB, bascule basse verticale centrée, sweep HPF 1400 Hz & écho sortie
      if (p < 0.35) {
        return applyVoiceDucking({
          ...flatBase,
          outGain: 1,
          inGain: Number((0.68 * smoothStep(p / 0.35)).toFixed(4)),
          inHpfHz: 320,
          inMidDb: -9,
          inLowDb: -14,
        });
      }
      if (p <= 0.65) {
        const s = smoothStep((p - 0.35) / 0.3);
        const bassSwap = p < 0.45 ? 0 : p > 0.55 ? 1 : smoothStep((p - 0.45) / 0.1);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((1 - 0.44 * s).toFixed(4)),
          inGain: Number((0.68 + 0.32 * s).toFixed(4)),
          outHpfHz: Number((20 + s * 680).toFixed(1)),
          inHpfHz: Number((320 - s * 300).toFixed(1)),
          outFilterQ: Number((0.707 + 1.693 * s).toFixed(2)),
          outMidDb: Number((-10 * s).toFixed(2)),
          inMidDb: Number((-9 * (1 - s)).toFixed(2)),
          outLowDb: Number((-14 * bassSwap).toFixed(2)),
          inLowDb: Number((-14 * (1 - bassSwap)).toFixed(2)),
          outEchoSend: Number((0.24 * s).toFixed(3)),
          outEchoFeedback: 0.52,
        });
      }
      const r = (p - 0.65) / 0.35;
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((0.56 * (1 - smoothStep(r))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((700 + r * 700).toFixed(1)),
        outFilterQ: Number((2.4 - 1.2 * r).toFixed(2)),
        outMidDb: -10,
        outLowDb: -14,
        outEchoSend: p <= 0.9 ? Number((0.36 * (1 - r)).toFixed(3)) : 0,
        outEchoFeedback: 0.52,
        outReverbSend: p >= 0.72 ? Number((0.2 * (1 - r)).toFixed(3)) : 0,
      });
    }

    case 'filter_sweep': {
      const s = smoothStep(p);
      // Bass-swap progressif centré à 50% pour éviter le cumul de sous-basses A + B + Q résonant club
      const bassSwap = p < 0.45 ? 0 : p > 0.55 ? 1 : smoothStep((p - 0.45) / 0.1);
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number(Math.cos(s * Math.PI * 0.5).toFixed(4)),
        inGain: Number(Math.sin(s * Math.PI * 0.5).toFixed(4)),
        outHpfHz: Number((20 + Math.pow(p, 1.5) * 1800).toFixed(1)),
        inLpfHz: Number((900 + s * 19100).toFixed(1)),
        outFilterQ: Number((0.707 + 3.3 * Math.sin(p * Math.PI)).toFixed(2)),
        inFilterQ: Number((0.707 + 2.4 * (1 - s)).toFixed(2)),
        outLowDb: Number((-10 * bassSwap).toFixed(2)),
        inLowDb: Number((-10 * (1 - bassSwap)).toFixed(2)),
        outMidDb: Number((-5 * s).toFixed(2)),
        outEchoSend: Number((0.26 * Math.sin(p * Math.PI)).toFixed(3)),
        outEchoFeedback: 0.54,
        outReverbSend: Number((0.22 * Math.sin(p * Math.PI)).toFixed(3)),
      });
    }

    case 'echo_out': {
      // Écho-Out progressif : 0..38% montée d'écho résonante sur A, 38..62% croisement égal-puissance doux,
      // 62..100% queue d'écho naturelle au-dessus du vrai début de B.
      if (p < 0.38) {
        const r = smoothStep(p / 0.38);
        return {
          ...flatBase,
          outGain: Number((1 - r * 0.1).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((20 + r * 880).toFixed(1)),
          inHpfHz: 180,
          outFilterQ: Number((0.707 + r * 1.5).toFixed(2)),
          outMidDb: Number((-3 * r).toFixed(2)),
          outEchoSend: Number((r * 0.58).toFixed(3)),
          outEchoFeedback: 0.58,
        };
      }
      if (p <= 0.62) {
        const r = smoothStep((p - 0.38) / 0.24);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((0.9 * Math.cos(r * Math.PI * 0.5)).toFixed(4)),
          inGain: Number(Math.sin(r * Math.PI * 0.5).toFixed(4)),
          outHpfHz: Number((900 + r * 800).toFixed(1)),
          inHpfHz: Number((180 - r * 160).toFixed(1)),
          inLpfHz: Number((2200 + r * 14500).toFixed(1)),
          outFilterQ: 2.2,
          outMidDb: Number((-3 - r * 6).toFixed(2)),
          outHighDb: Number((-5 * r).toFixed(2)),
          outEchoSend: Number((0.58 * (1 - r)).toFixed(3)),
          outEchoFeedback: 0.52,
        });
      }
      const tail = clamp((p - 0.62) / 0.34, 0, 1);
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        inLpfHz: Number(clamp(16700 + tail * 3300, 16700, 20000).toFixed(1)),
        outHpfHz: 1800,
        outMidDb: -10,
        outHighDb: -8,
        outEchoFeedback: Number((0.45 * (1 - smoothStep(tail))).toFixed(3)),
      };
    }

    case 'reverb_tail': {
      // Fondu sculpté LPF chaleureux + écho doux + bloom HPF entrant sans coupure finale
      const s = smoothStep(p);
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number(Math.cos(s * Math.PI * 0.5).toFixed(4)),
        inGain: Number(Math.sin(s * Math.PI * 0.5).toFixed(4)),
        outLpfHz: Number((20000 - Math.pow(s, 0.75) * 17400).toFixed(1)),
        inHpfHz: Number((220 - 200 * smoothStep(p / 0.65)).toFixed(1)),
        outFilterQ: Number((0.707 + 1.2 * Math.sin(p * Math.PI)).toFixed(2)),
        outReverbSend: Number((0.68 * Math.sin(p * Math.PI)).toFixed(3)),
        inReverbSend: Number((0.18 * (1 - s)).toFixed(3)),
        outEchoSend: Number((0.28 * Math.sin(p * Math.PI)).toFixed(3)),
        outEchoFeedback: 0.44,
        outHpfHz: Number((20 + s * 260).toFixed(1)),
        outLowDb: Number((-9 * s).toFixed(2)),
        inLowDb: Number((-9 * (1 - s)).toFixed(2)),
      });
    }

    case 'loop_transition': {
      // Boucle instrumentale filtrée résonante sur A + bascule douce des basses/médiums + écho fin de boucle
      const swap = p < 0.36 ? 0 : p > 0.64 ? 1 : smoothStep((p - 0.36) / 0.28);
      const tail = p > 0.55 ? smoothStep((p - 0.55) / 0.45) : 0;
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((1 - tail).toFixed(4)),
        inGain: Number((p < 0.52 ? 0.72 * smoothStep(p / 0.52) : 0.72 + 0.28 * smoothStep((p - 0.52) / 0.22)).toFixed(4)),
        outHpfHz: Number((20 + swap * 420 + tail * 650).toFixed(1)),
        inHpfHz: Number((260 * (1 - swap) + 20 * swap).toFixed(1)),
        outFilterQ: Number((0.707 + 2.8 * swap).toFixed(2)),
        outLowDb: Number((-10 * swap).toFixed(2)),
        inLowDb: Number((-10 * (1 - swap)).toFixed(2)),
        outMidDb: Number((-8 * swap).toFixed(2)),
        inMidDb: Number((-6 * (1 - swap)).toFixed(2)),
        outEchoSend: p >= 0.65 ? Number((0.36 * (1 - tail * 0.5)).toFixed(3)) : 0,
        outEchoFeedback: 0.58,
        outReverbSend: p >= 0.55 ? Number((0.24 * (1 - tail)).toFixed(3)) : 0,
        loopActive: p < 0.85,
      });
    }

    case 'wash_out': {
      // Dub Echo Freeze + HPF résonant + Reverb Swell -> coupure nette de A à 48 % + entrée B dans le nuage
      if (p < 0.48) {
        const r = smoothStep(p / 0.48);
        return {
          ...flatBase,
          outGain: Number((1 - 0.18 * r).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((20 + r * 1630).toFixed(1)),
          inHpfHz: 220,
          outFilterQ: Number((0.707 + r * 3.9).toFixed(2)),
          inFilterQ: 2.2,
          outLowDb: Number((-10 * r).toFixed(2)),
          outMidDb: Number((-4 * r).toFixed(2)),
          outEchoSend: Number((0.7 * r).toFixed(3)),
          outEchoFeedback: Number((0.42 + 0.3 * r).toFixed(3)),
          outReverbSend: Number((0.72 * r).toFixed(3)),
        };
      }
      if (p <= 0.58) {
        const s = smoothStep((p - 0.48) / 0.1);
        return {
          ...flatBase,
          outGain: Number((0.82 * (1 - s)).toFixed(4)),
          inGain: Number(s.toFixed(4)),
          outHpfHz: Number((1650 + s * 1150).toFixed(1)),
          inHpfHz: Number((220 - 200 * s).toFixed(1)),
          outFilterQ: Number((4.6 - s * 2).toFixed(2)),
          inFilterQ: Number((2.2 - 1.493 * s).toFixed(2)),
          outLowDb: -10,
          outMidDb: Number((-4 - 8 * s).toFixed(2)),
          outEchoSend: Number((0.7 * (1 - s)).toFixed(3)),
          outEchoFeedback: Number((0.72 - 0.1 * s).toFixed(3)),
          outReverbSend: Number((0.72 - 0.47 * s).toFixed(3)),
        };
      }
      const t = (p - 0.58) / 0.42;
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outHpfHz: 2800,
        outFilterQ: 1.2,
        outLowDb: -10,
        outMidDb: -12,
        outEchoSend: 0,
        outEchoFeedback: Number((0.62 * (1 - t * 0.68)).toFixed(3)),
        outReverbSend: Number((0.25 * (1 - t)).toFixed(3)),
      };
    }

    case 'vinyl_brake': {
      // Frein platine vinyle nerveux (amorce 0..22 %, frein 22..56 %, slam percutant B à 52 %)
      if (p < 0.22) {
        const r = smoothStep(p / 0.22);
        return {
          ...flatBase,
          outGain: 1,
          inGain: 0,
          outLpfHz: Number((20000 - r * 9000).toFixed(1)),
          outFilterQ: Number((0.707 + r * 0.9).toFixed(2)),
          outReverbSend: Number((0.22 * r).toFixed(3)),
        };
      }
      if (p <= 0.56) {
        const r = clamp((p - 0.22) / 0.34, 0, 1);
        const slam = p >= 0.52 ? smoothStep((p - 0.52) / 0.06) : 0;
        return {
          ...flatBase,
          outGain: Number((1 - 0.85 * Math.pow(r, 1.5)).toFixed(4)),
          inGain: Number(slam.toFixed(4)),
          inHpfHz: Number((140 - 120 * slam).toFixed(1)),
          outLpfHz: Number((11000 - r * 10620).toFixed(1)),
          outFilterQ: Number((1.8 + r * 1.7).toFixed(2)),
          outReverbSend: Number((0.22 + 0.3 * Math.sin(r * Math.PI)).toFixed(3)),
          outRateMultiplier: Number(clamp(1 - 0.48 * Math.pow(r, 1.2), 0.52, 1).toFixed(4)),
          outPreservesPitch: false,
          subImpactTrigger: p >= 0.52 && p <= 0.56,
        };
      }
      const slam = p < 0.58 ? smoothStep((p - 0.52) / 0.06) : 1;
      const tail = (p - 0.56) / 0.44;
      return {
        ...flatBase,
        outGain: 0,
        inGain: Number(slam.toFixed(4)),
        inHpfHz: Number((20 + (1 - slam) * 120).toFixed(1)),
        outLpfHz: 380,
        outReverbSend: Number((0.14 * (1 - tail)).toFixed(3)),
        outRateMultiplier: 1,
        outPreservesPitch: true,
        subImpactTrigger: p <= 0.58,
      };
    }

    case 'riser_drop': {
      // Noise Riser passe-bande + HPF montée -> Air-Pocket (silence 46..54 %) -> Sub-Bass Impact + Slam B
      if (p < 0.46) {
        const r = smoothStep(p / 0.46);
        return {
          ...flatBase,
          outGain: Number((1 - 0.16 * r).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((20 + r * 2000).toFixed(1)),
          outFilterQ: Number((0.707 + r * 3.8).toFixed(2)),
          outLowDb: Number((-10 * r).toFixed(2)),
          outEchoSend: Number((0.65 * r).toFixed(3)),
          outEchoFeedback: 0.62,
          outReverbSend: Number((0.65 * r).toFixed(3)),
          riserGain: Number((0.36 * Math.pow(r, 1.25)).toFixed(4)),
          riserFreqHz: Number((300 + r * 7900).toFixed(1)),
        };
      }
      if (p < 0.54) {
        return {
          ...flatBase,
          outGain: 0,
          inGain: 0,
          outHpfHz: 2200,
          outEchoFeedback: 0.62,
          outReverbSend: 0.45,
          riserGain: 0.04,
          riserFreqHz: 7500,
        };
      }
      if (p <= 0.6) {
        const s = smoothStep((p - 0.54) / 0.06);
        return {
          ...flatBase,
          outGain: 0,
          inGain: Number(s.toFixed(4)),
          inHpfHz: Number((160 - 140 * s).toFixed(1)),
          outEchoFeedback: 0.45,
          outReverbSend: Number((0.35 * (1 - s)).toFixed(3)),
          subImpactTrigger: true,
        };
      }
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outEchoFeedback: 0.25,
      };
    }

    case 'rhythmic_gate': {
      // Beat-Chopper / Sidechain Gate synchronisé au BPM (modulation cosinus sans clic) + HPF résonant
      const gateCycles = recipe?.gateBeats === 0.25 ? 14 : 9;
      if (p < 0.54) {
        const u = p / 0.54;
        const r = smoothStep(u);
        const gateMod = 0.5 + 0.5 * Math.cos(u * gateCycles * 2 * Math.PI);
        const depth = 0.45 + 0.52 * r;
        return {
          ...flatBase,
          outGain: Number(clamp(1 - depth * (1 - gateMod), 0.03, 1).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((20 + r * 1880).toFixed(1)),
          outFilterQ: Number((0.707 + r * 3.7).toFixed(2)),
          outLowDb: Number((-8 * r).toFixed(2)),
          outEchoSend: Number((0.55 * r).toFixed(3)),
          outEchoFeedback: 0.58,
        };
      }
      if (p <= 0.62) {
        const s = smoothStep((p - 0.54) / 0.08);
        return {
          ...flatBase,
          outGain: Number((0.65 * (1 - s)).toFixed(4)),
          inGain: Number(s.toFixed(4)),
          outHpfHz: 1900,
          inHpfHz: Number((180 - 160 * s).toFixed(1)),
          outFilterQ: 2.5,
          outEchoSend: Number((0.55 * (1 - s)).toFixed(3)),
          outEchoFeedback: 0.48,
        };
      }
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outEchoFeedback: 0.28,
      };
    }

    case 'half_time_drop': {
      // Slow-Motion Breakdown (pitch préservé, vitesse 1.0 -> 0.72 + LPF sous-marin + reverb) -> Air-Pocket -> Sub-Impact B
      if (p < 0.52) {
        const r = smoothStep(p / 0.52);
        return {
          ...flatBase,
          outGain: Number((1 - 0.15 * r).toFixed(4)),
          inGain: 0,
          outLpfHz: Number((20000 - Math.pow(r, 0.65) * 19280).toFixed(1)),
          outFilterQ: Number((0.707 + r * 2.5).toFixed(2)),
          outReverbSend: Number((0.68 * r).toFixed(3)),
          outRateMultiplier: Number(clamp(1 - 0.28 * r, 0.72, 1).toFixed(4)),
          outPreservesPitch: true,
        };
      }
      if (p < 0.58) {
        return {
          ...flatBase,
          outGain: 0,
          inGain: 0,
          outLpfHz: 720,
          outReverbSend: 0.48,
          outRateMultiplier: 0.72,
          outPreservesPitch: true,
        };
      }
      if (p <= 0.64) {
        const s = smoothStep((p - 0.58) / 0.06);
        return {
          ...flatBase,
          outGain: 0,
          inGain: Number(s.toFixed(4)),
          inHpfHz: Number((180 - 160 * s).toFixed(1)),
          outReverbSend: Number((0.35 * (1 - s)).toFixed(3)),
          outRateMultiplier: 1,
          outPreservesPitch: true,
          subImpactTrigger: true,
        };
      }
      const tail = (p - 0.64) / 0.36;
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outReverbSend: Number((0.15 * (1 - tail)).toFixed(3)),
        outRateMultiplier: 1,
        outPreservesPitch: true,
      };
    }

    case 'backspin_cut': {
      // Turntable Pitch-Whip (accélération inversée 1.0 -> 1.82 + HPF aigu + écho) -> slam net de B à 56 %
      if (p < 0.3) {
        const r = smoothStep(p / 0.3);
        return {
          ...flatBase,
          outGain: 1,
          inGain: 0,
          outHpfHz: Number((20 + r * 630).toFixed(1)),
          outFilterQ: Number((0.707 + r * 1.4).toFixed(2)),
          outEchoSend: Number((0.35 * r).toFixed(3)),
        };
      }
      if (p < 0.56) {
        const r = clamp((p - 0.3) / 0.26, 0, 1);
        return {
          ...flatBase,
          outGain: Number((1 - 0.88 * Math.pow(r, 1.4)).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((650 + r * 2950).toFixed(1)),
          outFilterQ: 4.5,
          outEchoSend: 0.68,
          outEchoFeedback: 0.66,
          outRateMultiplier: Number(clamp(1 + 1.35 * Math.pow(r, 1.15), 1, 2.35).toFixed(4)),
          outPreservesPitch: false,
        };
      }
      if (p <= 0.62) {
        const s = smoothStep((p - 0.56) / 0.06);
        return {
          ...flatBase,
          outGain: 0,
          inGain: Number(s.toFixed(4)),
          inHpfHz: Number((120 - 100 * s).toFixed(1)),
          outHpfHz: 3600,
          outEchoFeedback: 0.48,
          outRateMultiplier: 1,
          outPreservesPitch: true,
          subImpactTrigger: true,
        };
      }
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outEchoFeedback: 0.22,
        outRateMultiplier: 1,
        outPreservesPitch: true,
      };
    }

    case 'sub_swap_sculpt': {
      // Teaser radio de B par-dessus A + chute subite des basses de A -> ouverture Hi-Fi + Sub-Impact
      if (p < 0.44) {
        const r = smoothStep(p / 0.44);
        const bassDrop = p >= 0.32 ? smoothStep((p - 0.32) / 0.12) : 0;
        return applyVoiceDucking({
          ...flatBase,
          outGain: 1,
          inGain: Number((0.62 * r).toFixed(4)),
          outLowDb: Number((-12 * bassDrop).toFixed(2)),
          inHpfHz: 950,
          inLpfHz: 4200,
          inFilterQ: 2.4,
          inLowDb: -12,
          inMidDb: -6,
          riserGain: Number((0.22 * Math.pow(r, 1.2)).toFixed(4)),
          riserFreqHz: Number((420 + r * 5200).toFixed(1)),
        });
      }
      if (p <= 0.54) {
        const s = smoothStep((p - 0.44) / 0.1);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((1 - 0.75 * s).toFixed(4)),
          inGain: Number((0.62 + 0.38 * s).toFixed(4)),
          outHpfHz: Number((20 + s * 1100).toFixed(1)),
          inHpfHz: Number((950 - 930 * s).toFixed(1)),
          inLpfHz: Number((4200 + 15800 * s).toFixed(1)),
          inFilterQ: Number((2.4 - 1.693 * s).toFixed(2)),
          outLowDb: -12,
          inLowDb: Number((-12 * (1 - s)).toFixed(2)),
          outMidDb: Number((-9 * s).toFixed(2)),
          inMidDb: Number((-6 * (1 - s)).toFixed(2)),
          outEchoSend: Number((0.42 * s).toFixed(3)),
          subImpactTrigger: p >= 0.45 && p <= 0.52,
        });
      }
      const t = (p - 0.54) / 0.46;
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((0.25 * (1 - smoothStep(t))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((1120 + t * 1400).toFixed(1)),
        outLowDb: -12,
        outMidDb: -10,
        outEchoSend: Number((0.42 * (1 - t)).toFixed(3)),
        outReverbSend: Number((0.25 * (1 - t)).toFixed(3)),
      });
    }

    case 'echo_freeze_throw': {
      // Lancer Dub Echo pointé + coupure nette immédiate de A + poche d'air -> slam B dans le rebond
      if (p < 0.4) {
        const r = smoothStep(p / 0.4);
        return {
          ...flatBase,
          outGain: Number((1 - 0.14 * r).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((20 + r * 1480).toFixed(1)),
          outFilterQ: Number((0.707 + r * 2.9).toFixed(2)),
          outLowDb: Number((-10 * r).toFixed(2)),
          outEchoSend: Number((0.74 * r).toFixed(3)),
          outEchoFeedback: Number((0.45 + 0.28 * r).toFixed(3)),
          outReverbSend: Number((0.38 * r).toFixed(3)),
        };
      }
      if (p < 0.48) {
        return {
          ...flatBase,
          outGain: 0,
          inGain: 0,
          outHpfHz: 1800,
          outEchoFeedback: 0.72,
          outReverbSend: 0.32,
        };
      }
      if (p <= 0.54) {
        const s = smoothStep((p - 0.48) / 0.06);
        return {
          ...flatBase,
          outGain: 0,
          inGain: Number(s.toFixed(4)),
          outHpfHz: 1800,
          outEchoFeedback: 0.68,
          outReverbSend: Number((0.32 * (1 - s * 0.5)).toFixed(3)),
        };
      }
      const t = (p - 0.54) / 0.46;
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outHpfHz: 1800,
        outEchoFeedback: Number((0.68 - 0.5 * t).toFixed(3)),
        outReverbSend: Number((0.16 * (1 - t)).toFixed(3)),
      };
    }

    case 'stutter_drop': {
      // Beat-Roll progressif 1 mesure -> 1/2 -> 1/4 + montée HPF résonante -> slam de B à 66 %
      if (p < 0.28) {
        const r = smoothStep(p / 0.28);
        return {
          ...flatBase,
          outGain: 1,
          inGain: 0,
          outHpfHz: Number((20 + r * 330).toFixed(1)),
          outFilterQ: Number((0.707 + r * 1.5).toFixed(2)),
          outEchoSend: Number((0.25 * r).toFixed(3)),
          outEchoFeedback: 0.48,
          loopActive: true,
          stutterDivision: 1,
        };
      }
      if (p < 0.5) {
        const r = smoothStep((p - 0.28) / 0.22);
        return {
          ...flatBase,
          outGain: Number((1 - 0.08 * r).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((350 + r * 800).toFixed(1)),
          outFilterQ: Number((2.2 + r * 1.6).toFixed(2)),
          outLowDb: Number((-6 * r).toFixed(2)),
          outEchoSend: Number((0.25 + 0.23 * r).toFixed(3)),
          outEchoFeedback: 0.58,
          outReverbSend: Number((0.15 + 0.27 * r).toFixed(3)),
          loopActive: true,
          stutterDivision: 2,
        };
      }
      if (p < 0.66) {
        const r = smoothStep((p - 0.5) / 0.16);
        return {
          ...flatBase,
          outGain: Number((0.92 - 0.17 * r).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((1150 + r * 1250).toFixed(1)),
          inHpfHz: 180,
          outFilterQ: Number((3.8 + r * 1.4).toFixed(2)),
          outLowDb: Number((-6 - 6 * r).toFixed(2)),
          outMidDb: Number((-4 * r).toFixed(2)),
          outEchoSend: Number((0.48 + 0.18 * r).toFixed(3)),
          outEchoFeedback: 0.68,
          outReverbSend: Number((0.42 + 0.24 * r).toFixed(3)),
          loopActive: true,
          stutterDivision: 4,
        };
      }
      if (p <= 0.72) {
        const s = smoothStep((p - 0.66) / 0.06);
        return {
          ...flatBase,
          outGain: Number((0.75 * (1 - s)).toFixed(4)),
          inGain: Number(s.toFixed(4)),
          outHpfHz: 2400,
          inHpfHz: Number((180 - 160 * s).toFixed(1)),
          outFilterQ: 2.0,
          outLowDb: -12,
          outMidDb: Number((-4 - 6 * s).toFixed(2)),
          outEchoSend: Number((0.66 * (1 - s)).toFixed(3)),
          outEchoFeedback: 0.62,
          outReverbSend: Number((0.66 * (1 - s * 0.6)).toFixed(3)),
          loopActive: false,
          stutterDivision: 0,
        };
      }
      const t = (p - 0.72) / 0.28;
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outHpfHz: 2400,
        outEchoFeedback: Number((0.55 * (1 - t * 0.7)).toFixed(3)),
        outReverbSend: Number((0.26 * (1 - t)).toFixed(3)),
        loopActive: false,
        stutterDivision: 0,
      };
    }

    case 'tempo_bridge': {
      // Pont de tempo dual-deck (A et B convergent vers un tempo médian) + bass-swap velouté
      if (p < 0.35) {
        const r = smoothStep(p / 0.35);
        return applyVoiceDucking({
          ...flatBase,
          outGain: 1,
          inGain: Number((0.68 * r).toFixed(4)),
          inHpfHz: 300,
          inFilterQ: Number((0.707 + 1.4 * (1 - r)).toFixed(2)),
          inLowDb: -10,
          inMidDb: -9,
        });
      }
      if (p <= 0.62) {
        const s = smoothStep((p - 0.35) / 0.27);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((1 - 0.42 * s).toFixed(4)),
          inGain: Number((0.68 + 0.32 * s).toFixed(4)),
          outHpfHz: Number((20 + s * 320).toFixed(1)),
          inHpfHz: Number((300 - s * 280).toFixed(1)),
          outFilterQ: Number((0.707 + 1.6 * s).toFixed(2)),
          inFilterQ: Number((0.707 + 1.4 * (1 - s)).toFixed(2)),
          outLowDb: Number((-10 * s).toFixed(2)),
          inLowDb: Number((-10 * (1 - s)).toFixed(2)),
          outMidDb: Number((-9 * s).toFixed(2)),
          inMidDb: Number((-9 * (1 - s)).toFixed(2)),
        });
      }
      const r = (p - 0.62) / 0.38;
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((0.58 * (1 - smoothStep(r))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((340 + r * 760).toFixed(1)),
        outFilterQ: Number((2.3 - 0.9 * r).toFixed(2)),
        outLowDb: -10,
        outMidDb: Number((-9 - r * 4).toFixed(2)),
        outEchoSend: p <= 0.92 ? 0.28 : 0,
        outEchoFeedback: 0.5,
        outReverbSend: Number((0.22 * (1 - r)).toFixed(3)),
      });
    }

    case 'energy_lift': {
      // Construction montante équilibrée, puis bascule lissée sur 55..63% vers le drop de B
      if (p < 0.55) {
        const r = smoothStep(p / 0.55);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((1 - r * 0.14).toFixed(4)),
          inGain: Number((r * 0.72).toFixed(4)),
          outHpfHz: Number((20 + r * 380).toFixed(1)),
          inHpfHz: 260,
          inMidDb: -4,
          inHighDb: Number((-3 * (1 - r)).toFixed(2)),
        });
      }
      if (p <= 0.63) {
        const swap = smoothStep((p - 0.55) / 0.08);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((0.86 - 0.26 * swap).toFixed(4)),
          inGain: Number((0.72 + 0.28 * swap).toFixed(4)),
          outHpfHz: Number((400 + swap * 140).toFixed(1)),
          inHpfHz: Number((260 - swap * 240).toFixed(1)),
          outMidDb: Number((-6 * swap).toFixed(2)),
          inMidDb: Number((-4 * (1 - swap)).toFixed(2)),
          outEchoSend: Number((0.2 * swap).toFixed(3)),
        });
      }
      const r = smoothStep((p - 0.63) / 0.37);
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((0.6 * (1 - r)).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((540 + r * 700).toFixed(1)),
        inHpfHz: 20,
        outMidDb: Number((-6 - r * 4).toFixed(2)),
        outEchoSend: Number((0.2 * (1 - r)).toFixed(3)),
      });
    }

    case 'energy_drop': {
      // Dive LPF résonant profond avec queue écho + réverbe et bloom HPF sur B
      const s = smoothStep(p);
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((1 - s * 0.95).toFixed(4)),
        inGain: Number(s.toFixed(4)),
        outLpfHz: Number((20000 - Math.pow(s, 0.7) * 19520).toFixed(1)),
        inLpfHz: Number((1400 + s * 18600).toFixed(1)),
        inHpfHz: Number((320 - s * 300).toFixed(1)),
        outFilterQ: Number((0.707 + 2.493 * Math.sin(p * Math.PI)).toFixed(2)),
        outEchoSend: Number((0.52 * Math.sin(p * Math.PI)).toFixed(3)),
        outEchoFeedback: 0.56,
        outReverbSend: Number((0.55 * Math.sin(p * Math.PI)).toFixed(3)),
      });
    }

    case 'instant_cut': {
      const swapped = p >= 0.5;
      return {
        ...flatBase,
        outGain: swapped ? 0 : 1,
        inGain: swapped ? 1 : 0,
      };
    }

    case 'silence_removal':
    case 'no_transition': {
      const s = smoothStep(p);
      return {
        ...flatBase,
        outGain: Number((1 - s).toFixed(4)),
        inGain: Number(s.toFixed(4)),
      };
    }

    case 'crossfade':
    default: {
      // Courbe S égale-puissance + léger bass-swap croisé + voice ducking si voix présentes
      const s = smoothStep(p);
      const bassSwap = p < 0.4 ? 0 : p > 0.6 ? 1 : smoothStep((p - 0.4) / 0.2);
      const midDip = Number((-2.5 * Math.sin(p * Math.PI)).toFixed(2));
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number(Math.cos(s * Math.PI * 0.5).toFixed(4)),
        inGain: Number(Math.sin(s * Math.PI * 0.5).toFixed(4)),
        outLowDb: Number((-7 * bassSwap).toFixed(2)),
        inLowDb: Number((-7 * (1 - bassSwap)).toFixed(2)),
        outMidDb: midDip,
        inMidDb: midDip,
      });
    }
    }
  };

  const base = computeBase();
  // Descente propre de toutes les queues d'écho/réverbe sur [0.84..0.96] jusqu'à 0 à p >= 0.96 (zéro coupure nette en fin de transition)
  if (p > 0.84 && transitionType !== 'no_transition' && transitionType !== 'silence_removal') {
    const tailFade = p >= 0.96 ? 0 : 1 - smoothStep((p - 0.84) / 0.12);
    const closedPoint: DspAutomationPoint = {
      ...base,
      outEchoSend: Number((base.outEchoSend * tailFade).toFixed(3)),
      outEchoFeedback: Number((base.outEchoFeedback * tailFade).toFixed(3)),
      outReverbSend: Number((base.outReverbSend * tailFade).toFixed(3)),
      inReverbSend: Number((base.inReverbSend * tailFade).toFixed(3)),
    };
    return applyRecipeMorph(closedPoint, p, transitionType, recipe);
  }
  return applyRecipeMorph(base, p, transitionType, recipe);
}
