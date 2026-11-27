/**
 * Synthétiseur FX DJ 100% natif Web Audio API (zéro fichier externe, latence < 5ms).
 * Reproduit les marqueurs des transitions Club Afro / Amapiano :
 *  - Riser + Snare Roll accéléré pendant le Build-Up
 *  - Vinyl Brake / Wheel-Up court sur la micro-coupe
 *  - Sub-Drop 808 + Impact sur le temps 1
 */

let fxCtx: AudioContext | null = null;
let cachedNoiseBuffer: AudioBuffer | null = null;

export async function ensureFxAudioContext(): Promise<AudioContext | null> {
  if (typeof window === 'undefined' || !window.AudioContext) {
    return null;
  }
  if (!fxCtx || fxCtx.state === 'closed') {
    fxCtx = new window.AudioContext();
    cachedNoiseBuffer = null;
  }
  if (fxCtx.state === 'suspended') {
    try {
      await fxCtx.resume();
    } catch {
      return null;
    }
  }
  return fxCtx;
}

function getNoiseBuffer(ctx: AudioContext): AudioBuffer {
  if (cachedNoiseBuffer && cachedNoiseBuffer.sampleRate === ctx.sampleRate) {
    return cachedNoiseBuffer;
  }
  const length = Math.floor(ctx.sampleRate * 2.5);
  const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < length; i++) {
    channel[i] = Math.random() * 2 - 1;
  }
  cachedNoiseBuffer = buffer;
  return buffer;
}

function scheduleSnareHit(
  ctx: AudioContext,
  noiseBuffer: AudioBuffer,
  when: number,
  gainPeak: number
): void {
  const noise = ctx.createBufferSource();
  noise.buffer = noiseBuffer;

  const bandpass = ctx.createBiquadFilter();
  bandpass.type = 'bandpass';
  bandpass.frequency.setValueAtTime(1950, when);
  bandpass.Q.setValueAtTime(1.4, when);

  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.0001, when);
  gain.gain.exponentialRampToValueAtTime(Math.max(0.01, gainPeak), when + 0.006);
  gain.gain.exponentialRampToValueAtTime(0.0001, when + 0.09);

  noise.connect(bandpass);
  bandpass.connect(gain);
  gain.connect(ctx.destination);

  noise.start(when);
  noise.stop(when + 0.1);
}

export function playRiserBuildUp(durationSec = 1.9, bpm = 120): void {
  void ensureFxAudioContext().then((ctx) => {
    if (!ctx) return;

    const safeDuration = Math.max(0.8, Math.min(3.5, durationSec));
    const now = ctx.currentTime;
    const noiseBuffer = getNoiseBuffer(ctx);

    // 1. Balayage Riser (bruit blanc filtré montant)
    const riserSource = ctx.createBufferSource();
    riserSource.buffer = noiseBuffer;
    riserSource.loop = true;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.setValueAtTime(2.5, now);
    filter.frequency.setValueAtTime(350, now);
    filter.frequency.exponentialRampToValueAtTime(4200, now + safeDuration);

    const riserGain = ctx.createGain();
    riserGain.gain.setValueAtTime(0.001, now);
    riserGain.gain.exponentialRampToValueAtTime(0.22, now + safeDuration * 0.88);
    riserGain.gain.linearRampToValueAtTime(0.001, now + safeDuration);

    riserSource.connect(filter);
    filter.connect(riserGain);
    riserGain.connect(ctx.destination);

    riserSource.start(now);
    riserSource.stop(now + safeDuration + 0.02);

    // 2. Snare / Clap Roll accélérant (1/4 -> 1/8 -> 1/16) sur la montée
    const beatSec = 60 / Math.max(80, Math.min(160, bpm));
    let cursor = now + safeDuration * 0.28;
    const endAt = now + safeDuration - 0.04;
    let stepIndex = 0;

    while (cursor < endAt) {
      const progress = (cursor - now) / safeDuration;
      const stepDiv = progress > 0.78 ? 4 : progress > 0.55 ? 2 : 1;
      const hitGain = 0.08 + progress * 0.18;
      scheduleSnareHit(ctx, noiseBuffer, cursor, hitGain);
      cursor += beatSec / stepDiv;
      stepIndex++;
      if (stepIndex > 24) break;
    }
  });
}

export function playVinylBrake(durationSec = 0.26): void {
  void ensureFxAudioContext().then((ctx) => {
    if (!ctx) return;

    const safeDur = Math.max(0.14, Math.min(0.45, durationSec));
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(520, now);
    osc.frequency.exponentialRampToValueAtTime(65, now + safeDur);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.2, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + safeDur);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + safeDur + 0.02);

    // Léger souffle court de coupe
    const noise = ctx.createBufferSource();
    noise.buffer = getNoiseBuffer(ctx);
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.setValueAtTime(1600, now);
    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.12, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + safeDur);

    noise.connect(hp);
    hp.connect(nGain);
    nGain.connect(ctx.destination);
    noise.start(now);
    noise.stop(now + safeDur + 0.02);
  });
}

export function playSubDropImpact(): void {
  void ensureFxAudioContext().then((ctx) => {
    if (!ctx) return;

    const now = ctx.currentTime;

    // 1. Sub-bass 808 punchy sur le temps 1
    const subOsc = ctx.createOscillator();
    subOsc.type = 'sine';
    subOsc.frequency.setValueAtTime(115, now);
    subOsc.frequency.exponentialRampToValueAtTime(38, now + 0.48);

    const subGain = ctx.createGain();
    subGain.gain.setValueAtTime(0.45, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.52);

    subOsc.connect(subGain);
    subGain.connect(ctx.destination);
    subOsc.start(now);
    subOsc.stop(now + 0.55);

    // 2. Impact d'air haute fréquence court
    const air = ctx.createBufferSource();
    air.buffer = getNoiseBuffer(ctx);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(6500, now);
    lp.frequency.exponentialRampToValueAtTime(450, now + 0.35);

    const airGain = ctx.createGain();
    airGain.gain.setValueAtTime(0.24, now);
    airGain.gain.exponentialRampToValueAtTime(0.001, now + 0.36);

    air.connect(lp);
    lp.connect(airGain);
    airGain.connect(ctx.destination);
    air.start(now);
    air.stop(now + 0.38);
  });
}
