import type { DspAutomationPoint, TransitionType } from '../types';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function smoothStep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Génère les automations DSP sans clic et sans clipping (gains bornés [0, 1])
 * pour les 14 types de transitions AutoMix, avec Voice Ducking EQ dynamique
 * sur la bande vocale (1.6 kHz) lorsqu'un risque de mélange de voix existe.
 */
export function computeDspAutomation(
  rawProgress: number,
  transitionType: TransitionType,
  vocalCollisionProb = 0
): DspAutomationPoint {
  const p = clamp(rawProgress, 0, 1);
  const vocalRisk = clamp(vocalCollisionProb, 0, 1);
  // Creux additionnel sur la bande vocale (1.6 kHz) pour la piste en second plan
  // dès que le risque de collision vocale dépasse 18 % (0 -> -7.5 dB max).
  const vocalDuckDb =
    vocalRisk > 0.18
      ? Number((-7.5 * clamp((vocalRisk - 0.18) / 0.52, 0, 1)).toFixed(2))
      : 0;

  const applyVoiceDucking = (pt: DspAutomationPoint): DspAutomationPoint => {
    if (vocalDuckDb === 0) return pt;
    const swap = p < 0.38 ? 0 : p > 0.62 ? 1 : smoothStep((p - 0.38) / 0.24);
    // Avant le swap : on creuse les médiums de B ; après le swap : on creuse les médiums de A.
    const extraInMid = vocalDuckDb * (1 - swap);
    const extraOutMid = vocalDuckDb * swap;
    return {
      ...pt,
      inMidDb: Number(clamp(pt.inMidDb + extraInMid, -14, 0).toFixed(2)),
      outMidDb: Number(clamp(pt.outMidDb + extraOutMid, -14, 0).toFixed(2)),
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
  };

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
        outHpfHz: Number((340 + r * 610).toFixed(1)),
        outMidDb: Number((-9 - r * 5).toFixed(2)),
        outHighDb: Number((-7 * r).toFixed(2)),
        outEchoSend: p >= 0.72 && p <= 0.94 ? 0.25 : 0,
        outReverbSend: p >= 0.75 ? Number((0.18 * (1 - r)).toFixed(3)) : 0,
      });
    }

    case 'eq_transition':
    case 'outro_shorten': {
      // Échange progressif 3 bandes : B plafonné à 0.68 avant 35%, bascule lissée sur 35..65%, A à 0.56 -> 0
      if (p < 0.35) {
        return applyVoiceDucking({
          ...flatBase,
          outGain: 1,
          inGain: Number((0.68 * smoothStep(p / 0.35)).toFixed(4)),
          inHpfHz: 320,
          inMidDb: -9,
          inLowDb: -10,
        });
      }
      if (p <= 0.65) {
        const s = smoothStep((p - 0.35) / 0.3);
        return applyVoiceDucking({
          ...flatBase,
          outGain: Number((1 - 0.44 * s).toFixed(4)),
          inGain: Number((0.68 + 0.32 * s).toFixed(4)),
          outHpfHz: Number((20 + s * 320).toFixed(1)),
          inHpfHz: Number((320 - s * 300).toFixed(1)),
          outMidDb: Number((-10 * s).toFixed(2)),
          inMidDb: Number((-9 * (1 - s)).toFixed(2)),
          outLowDb: Number((-10 * s).toFixed(2)),
          inLowDb: Number((-10 * (1 - s)).toFixed(2)),
        });
      }
      const r = (p - 0.65) / 0.35;
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((0.56 * (1 - smoothStep(r))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((340 + r * 560).toFixed(1)),
        outMidDb: -10,
        outLowDb: -10,
        outReverbSend: p >= 0.75 ? Number((0.16 * (1 - r)).toFixed(3)) : 0,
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
          outFilterQ: 2.2,
          outMidDb: Number((-3 - r * 6).toFixed(2)),
          outHighDb: Number((-5 * r).toFixed(2)),
          outEchoSend: Number((0.58 * (1 - r)).toFixed(3)),
          outEchoFeedback: 0.52,
        });
      }
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outHpfHz: 1800,
        outMidDb: -10,
        outHighDb: -8,
      };
    }

    case 'reverb_tail': {
      // Fondu égal-puissance velouté avec queue de réverbération maîtrisée en cloche
      const s = smoothStep(p);
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number(Math.cos(s * Math.PI * 0.5).toFixed(4)),
        inGain: Number(Math.sin(s * Math.PI * 0.5).toFixed(4)),
        outReverbSend: Number((0.58 * Math.sin(p * Math.PI)).toFixed(3)),
        inReverbSend: Number((0.16 * (1 - s)).toFixed(3)),
        outHpfHz: Number((20 + s * 260).toFixed(1)),
        outLowDb: Number((-8 * s).toFixed(2)),
        inLowDb: Number((-8 * (1 - s)).toFixed(2)),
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
      // Frein platine vinyle (preservesPitch=false + playbackRate -> 0.24 + LPF résonant) puis slam net de B à 62 %
      if (p < 0.38) {
        const r = smoothStep(p / 0.38);
        return {
          ...flatBase,
          outGain: 1,
          inGain: 0,
          outLpfHz: Number((20000 - r * 10500).toFixed(1)),
          outFilterQ: Number((0.707 + r * 0.9).toFixed(2)),
          outReverbSend: Number((0.22 * r).toFixed(3)),
        };
      }
      if (p <= 0.66) {
        const r = clamp((p - 0.38) / 0.28, 0, 1);
        const slam = p >= 0.62 ? smoothStep((p - 0.62) / 0.06) : 0;
        return {
          ...flatBase,
          outGain: Number((1 - 0.88 * Math.pow(r, 1.6)).toFixed(4)),
          inGain: Number(slam.toFixed(4)),
          inHpfHz: Number((140 - 120 * slam).toFixed(1)),
          outLpfHz: Number((9500 - r * 8400).toFixed(1)),
          outFilterQ: Number((1.6 + r * 1.4).toFixed(2)),
          outReverbSend: Number((0.22 + 0.28 * Math.sin(r * Math.PI)).toFixed(3)),
          outRateMultiplier: Number(clamp(1 - 0.76 * Math.pow(r, 1.35), 0.24, 1).toFixed(4)),
          outPreservesPitch: false,
        };
      }
      const slam = p < 0.68 ? smoothStep((p - 0.62) / 0.06) : 1;
      const tail = (p - 0.66) / 0.34;
      return {
        ...flatBase,
        outGain: 0,
        inGain: Number(slam.toFixed(4)),
        inHpfHz: Number((20 + (1 - slam) * 120).toFixed(1)),
        outLpfHz: 1100,
        outReverbSend: Number((0.12 * (1 - tail)).toFixed(3)),
        outRateMultiplier: 1,
        outPreservesPitch: true,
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
      // Descente fluide via LPF sur A pendant que B s'installe doucement
      const s = smoothStep(p);
      return applyVoiceDucking({
        ...flatBase,
        outGain: Number((1 - s * 0.95).toFixed(4)),
        inGain: Number(s.toFixed(4)),
        outLpfHz: Number((18000 - Math.pow(s, 0.7) * 17200).toFixed(1)),
        inLpfHz: Number((1600 + s * 18400).toFixed(1)),
        outReverbSend: Number((0.35 * Math.sin(p * Math.PI)).toFixed(3)),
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
}
