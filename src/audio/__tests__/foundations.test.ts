import { describe, expect, it } from 'vitest';
import { AUDIO_FORMATS, fileSupport, probeFormatSupport } from '../formatSupport';
import { ANALYSIS_VERSION, needsReanalysis } from '../analysisVersion';
import { AnalysisMemoryCache } from '../engine/cache/analysisCache';
import {
  DEFAULT_PLAYBACK_PREFS,
  clampVolume,
  parsePlaybackPrefs,
} from '../../storage/playbackPrefs';
import type { TrackAnalysis } from '../../types/music';

/** Simule Chrome desktop : pas d'AAC brut ni de FLAC dans cet exemple. */
const fakeCanPlay = (mime: string): string => {
  if (mime.startsWith('audio/mpeg')) return 'probably';
  if (mime.startsWith('audio/mp4')) return 'probably';
  if (mime.startsWith('audio/ogg')) return 'probably';
  if (mime.startsWith('audio/wav')) return 'maybe';
  return '';
};

function stubAnalysis(version: number | undefined): TrackAnalysis {
  return {
    analysisVersion: version,
    bpm: 120,
    confidence: 0.5,
    firstBeatSec: 0,
    barSec: 2,
    camelotKey: '8A',
    musicalKey: 'A minor',
    cues: { introStartSec: 0, mixInSec: 0, dropSec: 0, mixOutSec: 50, outroEndSec: 60 },
    waveformPeaks: [],
    lowPeaks: [],
    highPeaks: [],
  };
}

describe('formatSupport', () => {
  it('sonde chaque format cible et normalise le résultat', () => {
    const report = probeFormatSupport(fakeCanPlay);
    expect(report.size).toBe(AUDIO_FORMATS.length);
    expect(report.get('MP3')).toBe('probably');
    expect(report.get('WAV')).toBe('maybe');
    expect(report.get('FLAC')).toBe('no');
  });

  it('se fie à l’extension quand le MIME OS est vide ou exotique', () => {
    expect(fileSupport('track.m4a', 'audio/x-m4a', fakeCanPlay)).toBe('probably');
    expect(fileSupport('track.mp3', '', fakeCanPlay)).toBe('probably');
    expect(fileSupport('track.opus', '', fakeCanPlay)).toBe('probably');
  });

  it('rejette un format connu non décodable, laisse passer l’inconnu', () => {
    expect(fileSupport('track.flac', 'audio/flac', fakeCanPlay)).toBe('no');
    expect(fileSupport('track.xyz', 'audio/x-custom', fakeCanPlay)).toBe('unknown');
  });
});

describe('analysisVersion — réanalyse', () => {
  it('réanalyse absente, ancienne ou sans version ; pas la version courante', () => {
    expect(needsReanalysis(undefined)).toBe(true);
    expect(needsReanalysis(stubAnalysis(undefined))).toBe(true);
    expect(needsReanalysis(stubAnalysis(ANALYSIS_VERSION - 1))).toBe(true);
    expect(needsReanalysis(stubAnalysis(ANALYSIS_VERSION))).toBe(false);
  });
});

describe('AnalysisMemoryCache — non-régression', () => {
  it('signature stable par nom/taille/type et éviction LRU', () => {
    const cache = new AnalysisMemoryCache(16);
    for (let i = 0; i < 16; i++) {
      cache.set(`k${i}`, { durationSec: i, analysis: stubAnalysis(ANALYSIS_VERSION) });
    }
    cache.get('k0'); // k0 redevient récent → k1 sera évincé
    cache.set('k16', { durationSec: 16, analysis: stubAnalysis(ANALYSIS_VERSION) });
    expect(cache.size).toBe(16);
    expect(cache.get('k0')).not.toBeNull();
    expect(cache.get('k1')).toBeNull();

    const blob = new Blob([new Uint8Array(10)], { type: 'audio/mpeg' });
    expect(AnalysisMemoryCache.buildSignature(blob)).toBe('blob:10:audio/mpeg');
  });
});

describe('playbackPrefs — parsing robuste', () => {
  it('valeurs par défaut sur entrée absente ou corrompue', () => {
    expect(parsePlaybackPrefs(null)).toEqual(DEFAULT_PLAYBACK_PREFS);
    expect(parsePlaybackPrefs('{oops')).toEqual(DEFAULT_PLAYBACK_PREFS);
    expect(parsePlaybackPrefs('42')).toEqual(DEFAULT_PLAYBACK_PREFS);
  });

  it('borne le volume et valide repeat/seed', () => {
    const parsed = parsePlaybackPrefs(
      JSON.stringify({ volume: 3, shuffle: true, repeat: 'bad', shuffleSeed: 12 })
    );
    expect(parsed).toEqual({
      volume: 1,
      shuffle: true,
      repeat: 'off',
      shuffleSeed: 12,
      autoOrder: false,
    });
    expect(clampVolume(-1)).toBe(0);
    expect(clampVolume(Number.NaN)).toBe(DEFAULT_PLAYBACK_PREFS.volume);
  });
});
