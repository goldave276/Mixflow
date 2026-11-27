/**
 * Générateur déterministe de réponse impulsionnelle stéréo (Reverb Tail studio)
 * pour le ConvolverNode Web Audio sans dépendance à un fichier externe.
 */
export function generateStereoReverbIrSamples(
  sampleRate: number,
  durationSec = 2.4
): { readonly left: Float32Array; readonly right: Float32Array } {
  const safeRate = Math.max(8000, Math.round(sampleRate));
  const length = Math.max(512, Math.floor(safeRate * Math.max(0.5, durationSec)));
  const left = new Float32Array(length);
  const right = new Float32Array(length);

  // LCG déterministe pour reproductibilité stricte
  let seedL = 1337421;
  let seedR = 9824517;
  const nextRandL = () => {
    seedL = (seedL * 1664525 + 1013904223) >>> 0;
    return (seedL / 0xffffffff) * 2 - 1;
  };
  const nextRandR = () => {
    seedR = (seedR * 1664525 + 1013904223) >>> 0;
    return (seedR / 0xffffffff) * 2 - 1;
  };

  let lpL = 0;
  let lpR = 0;
  const alpha = 0.28; // Adoucissement haute fréquence pour une queue chaude
  const fadeInSamples = Math.min(length, Math.floor(safeRate * 0.015));

  for (let i = 0; i < length; i++) {
    const progress = i / length;
    const envelope = Math.exp(-4.6 * progress);
    const fadeIn = i < fadeInSamples ? i / Math.max(1, fadeInSamples) : 1;

    lpL += alpha * (nextRandL() - lpL);
    lpR += alpha * (nextRandR() - lpR);

    left[i] = lpL * envelope * fadeIn * 0.65;
    right[i] = lpR * envelope * fadeIn * 0.65;
  }

  return { left, right };
}

export function createStudioReverbBuffer(
  ctx: AudioContext,
  durationSec = 2.4
): AudioBuffer {
  const { left, right } = generateStereoReverbIrSamples(ctx.sampleRate, durationSec);
  const buffer = ctx.createBuffer(2, left.length, ctx.sampleRate);
  buffer.getChannelData(0).set(left);
  buffer.getChannelData(1).set(right);
  return buffer;
}
