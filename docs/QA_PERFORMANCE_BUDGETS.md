# Phase 9 — Profiling CPU, mémoire et budgets de performance

Ce document consigne les mesures reproductibles réalisées sur le moteur MIR, le cache mémoire, le DJ Brain et la boucle de transition 60 Hz de MixFlow.

## Protocole reproductible

```bash
npx vitest run src/audio/__tests__/performanceBudgets.test.ts
```

Suite : [src/audio/__tests__/performanceBudgets.test.ts](../src/audio/__tests__/performanceBudgets.test.ts) (`11 025 Hz` mono, fréquence exacte de `downsampleBufferToMono` dans `src/audio/audioAnalyzer.ts`).

## Mesures observées (27/11/2026)

### 1. Analyse MIR (`analyzeTrackPcm`) par taille de fichier

| Profil de fichier | Durée | Taille PCM 11 kHz | Latence analyse | Vitesse | Delta heap V8 | Taille JSON IndexedDB | Budget cible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Petit | 30 s | 1.26 Mo | **126.21 ms** | 237.7× temps réel | +1.61 Mo | **5.77 Ko** | < 1 500 ms / < 150 Ko |
| Moyen | 180 s (3 min) | 7.57 Mo | **127.30 ms** | 1 414.0× temps réel | -1.76 Mo (GC) | **18.88 Ko** | < 3 000 ms / < 150 Ko |
| Gros | 480 s (8 min) | 20.19 Mo | **289.96 ms** | 1 655.4× temps réel | +2.94 Mo | **44.37 Ko** | < 5 000 ms / < 150 Ko |

### 2. Coût runtime (cache, DJ Brain et transitions temps réel 60 Hz)

| Opération | Échantillon | Coût moyen observé | Budget cible | Part du budget 60 fps (16 667 µs) |
|---|---:|---:|---:|---:|
| `AnalysisMemoryCache.get` (cache chaud) | 1 000 appels | **0.21 µs** | < 1 000 µs (1 ms) | — |
| `buildTransitionPlan` (DJ Brain complet) | 200 décisions | **0.063 ms** (63 µs) | < 5 ms | — |
| Tick transition 60 Hz (`computeTransitionCurves` + `computePhaseLockRate` + `computeTempoRampRates`) | 1 000 ticks | **3.19 µs / tick** | < 500 µs / tick | **0.02 %** |

## Analyse des goulots mesurés (guide pour l’optimisation ciblée)

1. **Boucle DSP 60 Hz (`3.19 µs`) et DJ Brain (`63 µs`)** : largement sous les budgets temps réel. Aucune micro-optimisation CPU n’est justifiée sur ces chemins (pas besoin de Rust/WASM).
2. **Analyse MIR dans le Worker (`126–290 ms` jusqu’à 8 min)** : le calcul est déjà rapide (`> 1 400×` temps réel sur 3–8 min) et transféré en zero-copy hors du thread UI.
3. **Vrai risque terrain identifié (mobile entrée de gamme, fichiers longs ≥ 8–60 min)** :
   - Avant le downsampling à `11 025 Hz` mono (`20.19 Mo` pour 8 min), `AudioContext.decodeAudioData` dans `src/audio/audioAnalyzer.ts` décode l’intégralité du fichier en PCM Float32 natif (`48 kHz` stéréo ≈ `184 Mo` transitoires pour 8 min, `> 1 Go` pour un mix d’1 h).
   - La taille JSON sérialisée dans IndexedDB croît linéairement avec la durée (`~5.5 Ko/min` → `44.37 Ko` pour 8 min, principalement `beatGridSec` / `onsetsSec`).
4. **Optimisations ciblées appliquées & gains mesurés (Avant / Après)** :
   - **Garde-fou RAM mobile** (`src/audio/audioAnalyzer.ts`) : court-circuit vers le profil fallback au-delà de `MAX_DECODE_BLOB_BYTES = 80 Mo` sans appeler `decodeAudioData`.
   - **Compaction des grilles rythmiques** (`src/audio/engine/mir/rhythm.ts`) : conservation intégrale des zones d’intro/outro (`beatGridSec <= 256`, `barsSec/downbeatsSec <= 128`, `onsetsSec <= 128`), `phrasesSec` conservé intact.
   - **Fusion RLE des segments vocaux homogènes** (`src/audio/engine/mir/vocalDetector.ts` + fenêtre d’entrée adaptée dans `decisionEngine.ts`).
   - **Réutilisation du tampon `subVocRms`** hors boucle de mesure dans `src/audio/engine/mir/trackAnalyzer.ts` (zéro allocation `Float32Array` par mesure).

| Profil de fichier | JSON IndexedDB (Avant → Après) | Gain JSON | Latence MIR (Avant → Après) |
|---|---:|---:|---:|
| Petit (30 s) | 5.77 Ko → **4.56 Ko** | -21.0 % | 126.21 ms → **89.55 ms** |
| Moyen (3 min) | 18.88 Ko → **9.55 Ko** | **-49.4 %** | 127.30 ms → 171.20 ms |
| Gros (8 min) | 44.37 Ko → **13.16 Ko** | **-70.3 %** | 289.96 ms → **256.92 ms** |
