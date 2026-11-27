# QA Beat Matching — Mesure de dérive et cas limites (Phase 5)

Ce document consigne le protocole reproductible, les mesures observées et les cas limites du beat matching de MixFlow (`computeOctaveFoldedMatch`, `computeTargetPlaybackRate`, `computeBeatAlignedEntrySec` et `computePhaseLockRate` sur la boucle 60 Hz de `DualDeckEngine`).

## Protocole reproductible

Commande d’exécution :

```bash
npx vitest run src/audio/__tests__/beatmatchDrift.test.ts
```

La suite [src/audio/__tests__/beatmatchDrift.test.ts](../src/audio/__tests__/beatmatchDrift.test.ts) exécute :

1. Un banc de **12 paires de morceaux** simulant la boucle `DualDeckEngine.tick` à 60 Hz (`dt = 1/60 s`, transition de 16 s, phase de verrouillage PLL active jusqu’au bass-swap à `progress = 0.485`, seuil de mise à jour `|rate - lockedRate| > 0.002`).
2. Un test de **convergence sous latence de seek** (`+35 ms` d’écart initial).
3. Un test **bout-en-bout** (`analyzeTrackPcm` → alignement d’entrée → PLL) sur **4 paires PCM synthétiques** (`11 025 Hz`, 24 s).

Critère d’acceptation nominal : dérive moyenne et finale `< 20 ms` (en dessous du seuil perceptuel de flam rythmique, ~25–30 ms).

## Mesures observées (27/11/2026)

### Banc des 12 paires

| Paire | BPM A → B | Échelle octave | `targetRate` | Erreur initiale (ms) | Dérive max (ms) | Dérive moy. (ms) | Dérive finale (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 01. Identique | 120 → 120 | 1 | 1.0000 | 0.00 | 0.00 | 0.00 | 0.00 |
| 02. House (+1.7 %) | 120 → 122 | 1 | 0.9836 | 0.48 | 0.54 | 0.51 | 0.54 |
| 03. Deep House (-2.4 %) | 124 → 121 | 1 | 1.0248 | 0.44 | 0.49 | 0.47 | 0.49 |
| 04. Tech House (-2.3 %) | 128 → 125 | 1 | 1.0240 | 0.16 | 0.16 | 0.16 | 0.16 |
| 05. Afrobeats (+3.0 %) | 100 → 103 | 1 | 0.9709 | 0.29 | 0.29 | 0.19 | 0.08 |
| 06. Amapiano (+2.6 %) | 114 → 117 | 1 | 0.9744 | 0.39 | 0.72 | 0.56 | 0.72 |
| 07. Hip-Hop (+3.3 %) | 92 → 95 | 1 | 0.9684 | 0.22 | 0.39 | 0.30 | 0.39 |
| 08. Borne +6 % (+5.8 %) | 120 → 127 | 1 | 0.9449 | 0.23 | 0.23 | 0.15 | 0.08 |
| 09. Borne -6 % (-5.8 %) | 120 → 113 | 1 | 1.0600 | 0.10 | 9.03 | 6.21 | 8.97 |
| 10. Octave double/half | 140 → 72 | 0.5 | 0.9722 | 0.34 | 0.52 | 0.43 | 0.52 |
| 11. Octave half/double | 70 → 138 | 2 | 1.0145 | 0.17 | 0.23 | 0.20 | 0.23 |
| 12. Hors borne (+10 %) | 120 → 132 | 1 | 0.9400 | 0.30 | 74.07 | 55.91 | 74.07 |

- **Paires 01 à 11 (plage ±6 %, octave-folding inclus)** : dérive moyenne `0.00–6.21 ms` et dérive finale `0.00–8.97 ms` (toutes sous le seuil de 20 ms). Sur la paire 09 (`120 → 113 BPM`, ratio réel `1.0619` plafonné à `1.06`), la zone morte PLL (`|err| < 0.018` soit `~9 ms` à 120 BPM) stabilise la dérive juste sous `9 ms`.
- **Latence de seek simulée (+35 ms sur `122 → 125 BPM`)** : la boucle PLL ramène l’écart sous `15 ms` avant `progress = 0.485`.

### Validation bout-en-bout (`analyzeTrackPcm` + alignement + PLL)

| Paire PCM | BPM estimés (`analyzeTrackPcm`) | `targetRate` | Erreur initiale (ms) | Dérive max (ms) | Dérive finale (ms) |
|---|---|---:|---:|---:|---:|
| PCM 120 → 122 | 119.7 → 121.7 | 0.9836 | 0.07 | 0.20 | 0.20 |
| PCM 124 → 121 | 123.7 → 121.2 | 1.0206 | 0.41 | 0.41 | 0.31 |
| PCM 120 → 126 | 119.7 → 125.7 | 0.9523 | 0.24 | 0.24 | 0.11 |
| PCM 100 → 103 | 100.1 → 103.0 | 0.9718 | 0.13 | 0.31 | 0.31 |

## Cas limites documentés

1. **Écart BPM supérieur à ±6 % (ex. paire 12 : 120 → 132 BPM)** : `computeTargetPlaybackRate` plafonne volontairement le ratio dans `[0.94, 1.06]` pour préserver la qualité timbrale (`preservesPitch`). Au-delà de ±6 %, la dérive croît linéairement (`74.07 ms` à `progress = 0.485`) : le moteur de décision bascule alors vers des stratégies sans beatmatch continu (`echo_out`, `reverb_tail`, `filter_sweep`, `crossfade`).
2. **Tempo fluctuant / batteur acoustique live** : l’analyse MIR repose sur un BPM global unique et une grille régulière à partir de `firstBeatSec`. Un rubato ou une dérive interne de tempo > 1–2 % sur la zone d’outro/intro ne peut être compensé que dans la limite du gain PLL (`nudge ±4 %`).
3. **Granularité de `HTMLMediaElement.playbackRate` sur navigateur mobile** : `DualDeckEngine` filtre les micro-ajustements (`> 0.002`) pour éviter le jitter audio, mais certains moteurs WebView/iOS quantifient davantage le rate ou réinitialisent brièvement le tampon lors des changements rapides.
4. **Latence `seeked` sur VBR compressé (MP3/AAC)** : un décalage initial jusqu’à ~35–40 ms au démarrage du deck entrant est absorbé par la PLL avant le bass-swap ; un décalage supérieur à un demi-temps reste audible si l’en-tête VBR manque de table de seek.
5. **Validation auditive finale** : ces mesures quantifient l’estimateur MIR et l’asservissement PLL ; une écoute sur fichiers commerciaux réels reste à cocher dans la QA audio globale (Phases 4–7).
