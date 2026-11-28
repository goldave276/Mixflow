# MixFlow Apple Music-Like AutoMix Engine — Architecture & Référence DSP/MIR/IA

## 1. Vue d'ensemble du système

Le moteur AutoMix de MixFlow repose sur un pipeline modulaire en 4 étages, exécuté hors-ligne côté client sans latence réseau :

1. **DSP Bas Niveau (`src/audio/engine/dsp/`)**
   - `fft.ts` : FFT Radix-2 Cooley-Tukey in-place et fenêtrage de Hann.
   - `loudness.ts` : Mesure **ITU-R BS.1770-4** (filtre K-weighting high-shelf + RLB passe-haut, blocs 400 ms à gate -70 LKFS / -10 LU), calcul RMS/Peak/Dynamic Range et gain de trim normalisé à **-14 LUFS** avec marge anti-clipping `-1.0 dBFS`.
   - `spectral.ts` : Centroïde spectral, Spectral Flatness, banc Mel 26 filtres + **13 MFCC** (DCT-II) et projection **12 Chroma**.
   - `reverbIr.ts` : Synthèse déterministe d'une réponse impulsionnelle stéréo (2,4 s) filtrée passe-bas pour le `ConvolverNode`.

2. **Music Information Retrieval — MIR (`src/audio/engine/mir/`)**
   - `rhythm.ts` : Enveloppe d'onsets basse-fréquence (double LPF 150 Hz), détection d'onsets, autocorrélation pondérée (64–172 BPM), phase du premier temps, `beatGridSec`, `downbeatsSec`, `barsSec`, `phrasesSec` (4/8 mesures) et `danceability`.
   - `harmony.ts` : Profils Krumhansl-Schmuckler -> tonalité musicale, clé **Camelot** (`1A..12B`), compatibilité circulaire, décalage demi-ton minimal (`-1 / 0 / +1`) et tri harmonique de playlist.
   - `vocalDetector.ts` : Détection multi-bandes par mesure (poitrine `100–300 Hz`, formants `300–1100 Hz`, présence vocale `1100–3400 Hz`, sibilance `4000–8000 Hz`, modulation syllabique `3–7 Hz`) classant `instrumental | male_vocal | female_vocal | rap | spoken | choir`, `extractVocalActivities` et `analyzeVocalCollision` (`VocalCollisionReport` : `safe | ducking_required | rejected`, seuils `0.35` / `0.62`).
   - `structure.ts` : Détection des `silenceRegions`, segmentation par fonction de nouveauté en `intro | verse | chorus | bridge | outro`, et repères musicaux `introStartSec`, `mixInSec`, `dropSec`, `mixOutSec`, `outroEndSec`.
   - `energyModel.ts` : Courbe d'énergie normalisée par mesure, `emotionalEnergy`, `acousticness`, `endingQuality` et `beginningQuality`.
   - `trackAnalyzer.ts` : Orchestrateur complet produisant `FullMirProfile` dans le Web Worker.

3. **Intelligence Artificielle & Décision (`src/audio/engine/ai/` + `cache/` + `djCommands.ts`)**
   - `transitionCandidates.ts` : Génération multi-points A/B alignés sur mesures/phrases (`generateOutgoingCandidates`, `generateIncomingCandidates`, `generateAlignedPairCandidates`) en excluant zones silencieuses et phrases chantées pleines.
   - `strategyRegistry.ts` : Registre complet des **24 stratégies** DJ réparties sur 7 familles (`clean`, `energy`, `filter`, `repetition`, `effects`, `cut`, `safety`) avec préconditions, tolérances BPM/voix et générateur d'actions `buildActions`.
   - `transitionScorer.ts` : Barème composite **0..100** sur 8 axes (`tempo 20 %`, `key 15 %`, `phrase 15 %`, `vocal 20 %`, `energy 10 %`, `ending 8 %`, `beginning 8 %`, `novelty 4 %`) + octave-folding (`0.5× / 1× / 2×`).
   - `mlPredictor.ts` : Modèle léger multi-features évaluant les frontières de phrases candidates, calibré hors-ligne sur 152 retours annotés.
   - `generativeComposer.ts` : Compositeur live de chorégraphies paramétriques ; il dérive chaque variante de la paire et de la zone temporelle réelles (BPM, tonalité, énergie locale, voix, silence, timbre MFCC, chroma, onsets, sections, dynamique), simule 32 handoffs A/B sur 16 tranches et conserve strictement le meilleur score multi-critères. Les effets ne rapportent plus de points simplement parce qu'ils sont nombreux.
   - `decisionEngine.ts` : Sélection déterministe (`selectBestTransitionPlan` et `decideAutoMixTransition`) d'un `TransitionPlan` complet, avec audition de variantes live, anti-répétition LRU, respect strict **±6 %** max de beatmatch et production d'une suite ordonnée de `DjAction[]`. Le champ `closestLegacyStrategy` reste uniquement un adaptateur de compatibilité pour le registre et les diagnostics.
   - `djCommands.ts` : Couche de commandes sûre et bornée (`DJ_COMMAND_LIMITS`, `clampDjAction`, `sortAndValidateActions`, `buildScheduledDjActions`, `buildEmergencyResetActions`).
   - `transitionCurves.ts` : Générateur d'automations DSP continues pour les 24 stratégies modulé par `CreativeRecipe`.
   - `analysisCache.ts` : Cache mémoire LRU O(1) (`< 1 ms` à chaud, objectif `< 50 ms`).

4. **Moteur Audio Temps Réel (`src/audio/dualDeckEngine.ts`)**
   - Chaîne par deck : `MediaElementSource → trimGain (LUFS) → lowShelf → midPeak (Vocal Carve 1600 Hz) → highShelf → sweepFilter (HPF) → lpfFilter (LPF) → dry gain / echoSend / reverbSend`.
   - Bus Master : `masterCompressor → masterLimiter (-2 dBFS, ratio 12:1) → masterAnalyser → destination`.
   - Boucle PLL temps réel ajustant micro-vitesse jusqu'au Bass-Swap vertical à 50 % puis glissement imperceptible vers le tempo natif ; la chorégraphie choisie est réévaluée à chaque tick, et son empreinte est mémorisée après handoff.

Les profils `TrackAnalysis` portent également leur provenance (`mir` ou `fallback`). Un profil fallback ne peut pas piloter une transition créative : le moteur se replie sur un fondu neutre à vitesse `1×`.

## 2. Correspondance Web Audio / Écosystème DSP Natif (C++ / Rust / Python)

| Fonction | Module MixFlow (Web / TypeScript) | Équivalent natif cible (Desktop / Serveur) |
| --- | --- | --- |
| Time-stretch ±6 % & pitch | `audio.preservesPitch = true` + PLL `computePhaseLockRate` | **Rubber Band** / **SoundTouch** |
| Décodage / Resampling | `AudioContext.decodeAudioData` + décimation anti-alias | **FFmpeg** + **soxr** |
| Analyse spectrale FFT | `src/audio/engine/dsp/fft.ts` (Radix-2 Cooley-Tukey) | **FFTW** / `rustfft` |
| Extracteur MIR & Loudness | `trackAnalyzer.ts` + `loudness.ts` + `vocalDetector.ts` | **Essentia** (C++) / **librosa** / **aubio** |

## 3. Contraintes temps réel & budgets

- **Cache chaud** : `< 1 ms` (testé `< 50 ms`).
- **Pré-chargement & Seek** : amorcé `triggerAt - 30s`, attente `seeked` bornée (220 ms max), zéro double-déclenchement (`isStartingTransition` + `preloadPromise`).
- **Zéro clipping** : gains normalisés `-14 LUFS` plafonnés `-1 dBFS` + `masterLimiter` en sortie.
