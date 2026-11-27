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
 * pour les 14 types de transitions AutoMix.
 */
export function computeDspAutomation(
  rawProgress: number,
  transitionType: TransitionType
): DspAutomationPoint {
  const p = clamp(rawProgress, 0, 1);

  const flatBase: DspAutomationPoint = {
    outGain: 1,
    inGain: 0,
    outHpfHz: 20,
    inHpfHz: 20,
    outLpfHz: 20000,
    inLpfHz: 20000,
    outLowDb: 0,
    inLowDb: 0,
    outMidDb: 0,
    inMidDb: 0,
    outHighDb: 0,
    inHighDb: 0,
    outEchoSend: 0,
    inEchoSend: 0,
    outReverbSend: 0,
    inReverbSend: 0,
    loopActive: false,
  };

  switch (transitionType) {
    case 'beatmatch_blend':
    case 'intro_skip': {
      // Anti-superposition strict : un seul morceau au premier plan à la fois
      // 0..48% : A devant (1.0), B filtré (HPF 320 Hz, Mid -8 dB, gain <= 0.72)
      // 48..52% : bascule nette basses + médiums + niveau
      // 52..100% : B devant (1.0), A recule vite (0.62 -> 0, HPF 340 -> 950 Hz, Mid -9 -> -14 dB)
      if (p < 0.48) {
        return {
          ...flatBase,
          outGain: 1,
          inGain: Number((0.72 * smoothStep(p / 0.48)).toFixed(4)),
          inHpfHz: 320,
          inMidDb: -8,
          inHighDb: p < 0.32 ? Number((-3 * (1 - p / 0.32)).toFixed(2)) : 0,
        };
      }
      if (p <= 0.52) {
        const swap = (p - 0.48) / 0.04;
        return {
          ...flatBase,
          outGain: Number((1 - 0.38 * swap).toFixed(4)),
          inGain: Number((0.72 + 0.28 * swap).toFixed(4)),
          outHpfHz: Number((20 + swap * 320).toFixed(1)),
          inHpfHz: Number((320 - swap * 300).toFixed(1)),
          outMidDb: Number((-9 * swap).toFixed(2)),
          inMidDb: Number((-8 * (1 - swap)).toFixed(2)),
        };
      }
      const r = (p - 0.52) / 0.48;
      return {
        ...flatBase,
        outGain: Number((0.62 * (1 - smoothStep(r))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((340 + r * 610).toFixed(1)),
        outMidDb: Number((-9 - r * 5).toFixed(2)),
        outHighDb: Number((-7 * r).toFixed(2)),
        outEchoSend: p >= 0.72 && p <= 0.94 ? 0.25 : 0,
      };
    }

    case 'eq_transition':
    case 'outro_shorten': {
      // Échange court sans bouillie : B plafonné à 0.70 / -9 dB avant 45%, A à 0.58 -> 0 après 55%
      if (p < 0.45) {
        return {
          ...flatBase,
          outGain: 1,
          inGain: Number((0.7 * smoothStep(p / 0.45)).toFixed(4)),
          inHpfHz: 320,
          inMidDb: -9,
          inLowDb: -10,
        };
      }
      if (p <= 0.55) {
        const s = (p - 0.45) / 0.1;
        return {
          ...flatBase,
          outGain: Number((1 - 0.42 * s).toFixed(4)),
          inGain: Number((0.7 + 0.3 * s).toFixed(4)),
          outHpfHz: Number((20 + s * 320).toFixed(1)),
          inHpfHz: Number((320 - s * 300).toFixed(1)),
          outMidDb: Number((-10 * s).toFixed(2)),
          inMidDb: Number((-9 * (1 - s)).toFixed(2)),
          outLowDb: Number((-10 * s).toFixed(2)),
          inLowDb: Number((-10 * (1 - s)).toFixed(2)),
        };
      }
      const r = (p - 0.55) / 0.45;
      return {
        ...flatBase,
        outGain: Number((0.58 * (1 - smoothStep(r))).toFixed(4)),
        inGain: 1,
        outHpfHz: Number((340 + r * 560).toFixed(1)),
        outMidDb: -10,
        outLowDb: -10,
      };
    }

    case 'filter_sweep': {
      const s = smoothStep(p);
      return {
        ...flatBase,
        outGain: Number(Math.cos(s * Math.PI * 0.5).toFixed(4)),
        inGain: Number(Math.sin(s * Math.PI * 0.5).toFixed(4)),
        outHpfHz: Number((20 + Math.pow(p, 1.5) * 1800).toFixed(1)),
        inLpfHz: Number((900 + s * 19100).toFixed(1)),
        outMidDb: Number((-5 * s).toFixed(2)),
      };
    }

    case 'echo_out': {
      if (p < 0.48) {
        const r = smoothStep(p / 0.48);
        return {
          ...flatBase,
          outGain: Number((1 - r * 0.1).toFixed(4)),
          inGain: 0,
          outHpfHz: Number((20 + r * 1380).toFixed(1)),
          inHpfHz: 250,
          outMidDb: Number((-3 * r).toFixed(2)),
          outEchoSend: Number((r * 0.8).toFixed(3)),
        };
      }
      if (p < 0.52) {
        const r = (p - 0.48) / 0.04;
        return {
          ...flatBase,
          outGain: Number((0.9 * (1 - r)).toFixed(4)),
          inGain: Number(smoothStep(r).toFixed(4)),
          outHpfHz: 1600,
          inHpfHz: Number((250 - r * 230).toFixed(1)),
          outMidDb: -8,
          outHighDb: -6,
          outEchoSend: Number((0.8 * (1 - r)).toFixed(3)),
        };
      }
      return {
        ...flatBase,
        outGain: 0,
        inGain: 1,
        outHpfHz: 2000,
        outMidDb: -10,
        outHighDb: -10,
      };
    }

    case 'reverb_tail': {
      if (p < 0.55) {
        const r = smoothStep(p / 0.55);
        return {
          ...flatBase,
          outGain: Number((1 - r * 0.55).toFixed(4)),
          inGain: Number((r * 0.45).toFixed(4)),
          outReverbSend: Number((0.15 + r * 0.65).toFixed(3)),
          inReverbSend: Number((0.25 * (1 - r * 0.5)).toFixed(3)),
          outHpfHz: Number((20 + r * 180).toFixed(1)),
        };
      }
      const tail = smoothStep((p - 0.55) / 0.45);
      return {
        ...flatBase,
        outGain: Number((0.45 * (1 - tail)).toFixed(4)),
        inGain: Number((0.45 + 0.55 * tail).toFixed(4)),
        outReverbSend: Number((0.8 * (1 - tail)).toFixed(3)),
        inReverbSend: Number((0.12 * (1 - tail)).toFixed(3)),
        outHpfHz: 220,
      };
    }

    case 'loop_transition': {
      const s = smoothStep(p);
      return {
        ...flatBase,
        outGain: Number((p < 0.65 ? 1 : 1 - smoothStep((p - 0.65) / 0.35)).toFixed(4)),
        inGain: Number((p < 0.45 ? smoothStep(p / 0.45) : 1).toFixed(4)),
        outHpfHz: p >= 0.5 ? Number((260 + (p - 0.5) * 600).toFixed(1)) : 20,
        inHpfHz: p < 0.5 ? 250 : 20,
        outMidDb: p >= 0.45 ? -6 : 0,
        inMidDb: p < 0.45 ? -5 : 0,
        outEchoSend: p >= 0.72 ? 0.35 : 0,
        loopActive: p < 0.85,
        outLowDb: p > 0.5 ? Number((-10 * s).toFixed(2)) : 0,
      };
    }

    case 'energy_lift': {
      // Construction montante avec HPF sur A puis explosion basse complète sur B à 60%
      if (p < 0.6) {
        const r = smoothStep(p / 0.6);
        return {
          ...flatBase,
          outGain: Number((1 - r * 0.15).toFixed(4)),
          inGain: Number((r * 0.85).toFixed(4)),
          outHpfHz: Number((20 + r * 420).toFixed(1)),
          inHpfHz: 240,
          inHighDb: Number((-3 * (1 - r)).toFixed(2)),
        };
      }
      const r = smoothStep((p - 0.6) / 0.4);
      return {
        ...flatBase,
        outGain: Number((0.85 * (1 - r)).toFixed(4)),
        inGain: Number((0.85 + 0.15 * r).toFixed(4)),
        outHpfHz: Number((440 + r * 800).toFixed(1)),
        inHpfHz: 20,
        outEchoSend: 0.2,
      };
    }

    case 'energy_drop': {
      // Descente fluide via LPF sur A pendant que B s'installe doucement
      const s = smoothStep(p);
      return {
        ...flatBase,
        outGain: Number((1 - s * 0.95).toFixed(4)),
        inGain: Number(s.toFixed(4)),
        outLpfHz: Number((18000 - Math.pow(s, 0.7) * 17200).toFixed(1)),
        inLpfHz: Number((1600 + s * 18400).toFixed(1)),
        outReverbSend: Number((0.35 * Math.sin(p * Math.PI)).toFixed(3)),
      };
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
      // Courbe S égale-puissance sans clic
      const s = smoothStep(p);
      return {
        ...flatBase,
        outGain: Number(Math.cos(s * Math.PI * 0.5).toFixed(4)),
        inGain: Number(Math.sin(s * Math.PI * 0.5).toFixed(4)),
      };
    }
  }
}
