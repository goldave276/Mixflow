import { buildPlaylistFromSpotifyTracks } from '../spotify/playlistParsers';
import type { ImportedPlaylist, SpotifyTrackMeta } from '../types/music';

const DEMO_SAMPLE_RATE = 22050;
const DEMO_DURATION_SEC = 32;

interface DemoTrackBlueprint {
  readonly spotifyId: string;
  readonly title: string;
  readonly artist: string;
  readonly album: string;
  readonly bpm: number;
  readonly bassRootHz: number;
  readonly chordHz: readonly [number, number, number];
}

const DEMO_BLUEPRINTS: readonly DemoTrackBlueprint[] = [
  {
    spotifyId: 'demo_midnight_pulse',
    title: 'Midnight Pulse',
    artist: 'MixFlow Studio',
    album: 'Club AutoMix Sessions',
    bpm: 120,
    bassRootHz: 55.0, // A1 (Am)
    chordHz: [220.0, 261.63, 329.63],
  },
  {
    spotifyId: 'demo_lome_sunset',
    title: 'Lomé Sunset Groove',
    artist: 'Kofi & Neon',
    album: 'Club AutoMix Sessions',
    bpm: 122,
    bassRootHz: 73.42, // D2 (Dm)
    chordHz: [293.66, 349.23, 440.0],
  },
  {
    spotifyId: 'demo_neon_drift',
    title: 'Neon Drift',
    artist: 'Pulse Collective',
    album: 'Club AutoMix Sessions',
    bpm: 124,
    bassRootHz: 82.41, // E2 (Em)
    chordHz: [329.63, 392.0, 493.88],
  },
  {
    spotifyId: 'demo_afterhours_echo',
    title: 'Afterhours Echo',
    artist: 'Atelier 228',
    album: 'Club AutoMix Sessions',
    bpm: 123,
    bassRootHz: 65.41, // C2 (Cm)
    chordHz: [261.63, 311.13, 392.0],
  },
];

function encodeWavMono16(samples: Float32Array, sampleRate: number): Blob {
  const numSamples = samples.length;
  const dataSize = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i] ?? 0));
    view.setInt16(offset, Math.round(clamped * 32767), true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

function synthesizeClubTrack(bp: DemoTrackBlueprint): Float32Array {
  const totalSamples = DEMO_SAMPLE_RATE * DEMO_DURATION_SEC;
  const samples = new Float32Array(totalSamples);
  const beatSec = 60 / bp.bpm;
  const stepSec = beatSec / 2; // Croche (8th note)

  let noiseSeed = 1337;
  const nextNoise = () => {
    noiseSeed = (noiseSeed * 16807) % 2147483647;
    return (noiseSeed / 2147483647) * 2 - 1;
  };

  for (let i = 0; i < totalSamples; i++) {
    const t = i / DEMO_SAMPLE_RATE;

    // Enveloppe globale propre (intro 0.6s, outro doux 1.5s)
    const fadeIn = Math.min(1, t / 0.6);
    const fadeOut = Math.min(1, Math.max(0, (DEMO_DURATION_SEC - t) / 1.5));
    const masterEnv = fadeIn * fadeOut;

    // Kick 4-on-the-floor
    const beatPos = t % beatSec;
    const kickEnv = Math.exp(-beatPos * 16);
    const kickFreq = 46 + 115 * Math.exp(-beatPos * 38);
    const kick = Math.sin(2 * Math.PI * kickFreq * beatPos) * kickEnv * 0.62;

    // Offbeat Hi-hat sur les contre-temps
    const hatPhase = (t + beatSec * 0.5) % beatSec;
    const hatEnv = Math.exp(-hatPhase * 45);
    const hat = nextNoise() * hatEnv * 0.14;

    // Ligne de basse groove par croches avec variation sur 4 mesures
    const stepIndex = Math.floor(t / stepSec);
    const stepPos = t % stepSec;
    const barIndex = Math.floor(stepIndex / 8) % 4;
    const bassMultiplier = barIndex === 2 ? 1.122 : barIndex === 3 ? 0.891 : 1;
    const isOffBeat = stepIndex % 2 === 1;
    const bassEnv = isOffBeat ? Math.exp(-stepPos * 7) : Math.exp(-stepPos * 11) * 0.45;
    const bassFreq = bp.bassRootHz * bassMultiplier;
    const bassWave =
      Math.sin(2 * Math.PI * bassFreq * t) * 0.7 +
      Math.sin(2 * Math.PI * bassFreq * 2 * t) * 0.25;
    const bass = bassWave * bassEnv * 0.42;

    // Pad / accords synthé pulsés (sidechain ducking sur chaque kick)
    const sidechain = 1 - Math.exp(-beatPos * 9) * 0.65;
    const chordShift = barIndex === 1 ? 1.059 : barIndex === 2 ? 1.122 : 1;
    const f1 = bp.chordHz[0] * chordShift;
    const f2 = bp.chordHz[1] * chordShift;
    const f3 = bp.chordHz[2] * chordShift;
    const pad =
      ((Math.sin(2 * Math.PI * f1 * t) +
        Math.sin(2 * Math.PI * f2 * t) +
        Math.sin(2 * Math.PI * f3 * t)) /
        3) *
      sidechain *
      0.24;

    samples[i] = Math.tanh((kick + bass + pad + hat) * masterEnv * 1.15);
  }

  return samples;
}

export interface DemoPackResult {
  readonly playlist: ImportedPlaylist;
  readonly files: readonly { readonly file: File; readonly meta: SpotifyTrackMeta }[];
}

export async function generateDemoPack(): Promise<DemoPackResult> {
  const metas: SpotifyTrackMeta[] = [];
  const files: { readonly file: File; readonly meta: SpotifyTrackMeta }[] = [];

  for (const bp of DEMO_BLUEPRINTS) {
    const pcm = synthesizeClubTrack(bp);
    const wavBlob = encodeWavMono16(pcm, DEMO_SAMPLE_RATE);
    const safeName = `${bp.artist} - ${bp.title}.wav`;
    const file = new File([wavBlob], safeName, { type: 'audio/wav' });

    const meta: SpotifyTrackMeta = {
      spotifyId: bp.spotifyId,
      title: bp.title,
      artists: [bp.artist],
      album: bp.album,
      durationMs: DEMO_DURATION_SEC * 1000,
    };

    metas.push(meta);
    files.push({ file, meta });
  }

  const playlist = buildPlaylistFromSpotifyTracks(
    'MixFlow Club Démo (120–124 BPM)',
    'spotify_json',
    metas
  );

  return { playlist, files };
}
