# Phase 11A — Dissection des références `duel_2` et `duel_33` & Cahier des charges chiffré

Date de mesure : **08/12/2026**  
Sources analysées :
- [duel_2/duel.json](file:///c:/Users/MSI/Desktop/music/backend/data/prototypes/duels/duel_2/duel.json) (`A.wav`, `B.wav`) + [transition_duels.jsonl](file:///c:/Users/MSI/Desktop/music/backend/data/models/transition_duels.jsonl#L3)
- [duel_33/duel.json](file:///c:/Users/MSI/Desktop/music/backend/data/prototypes/duels/duel_33/duel.json) (`A.wav`, `B.wav`) + [transition_duels.jsonl](file:///c:/Users/MSI/Desktop/music/backend/data/models/transition_duels.jsonl#L39)

---

## 1. Mesures comparées (`A` perdant vs `B` gagnant)

Dans **les deux duels**, l'oreille humaine a voté **`winner = "b"`** alors que le score automatique initial donnait `A` devant (`0.8589 > 0.7310` sur `duel_2`, `0.7192 > 0.5691` sur `duel_33`).

### `duel_2` — *03. Asake - Gratitude → 01 - Bella Shmurda - Cash App* (`winner = "b"`)

| Métrique | Variante A (perdante) | Variante B (gagnante) | Constat |
| --- | --- | --- | --- |
| Durée totale (`44.1 kHz`) | `24.79 s` | `24.79 s` | — |
| `a_vocal_out_pos` | `0.70836` | **`0.31176`** | Voix A coupée tôt en B |
| `b_vocal_in_pos` | `0.27661` | **`0.60762`** | Voix B retardée au 2e tiers |
| Respiration sans voix (`b_in - a_out`) | `-0.43175` | **`+0.29586`** | **~30 % de groove instrumental pur** |
| `vocal_overlap` | `0.00011` | **`0.00000`** | Zéro collision vocale |
| `bass_swap_pos` / `width` | `0.72923` / `2.71 beats` | **`0.33713` / `5.03 beats`** | Basse B installée tôt & en douceur |
| `drums_swap_pos` / `width` | `0.20000` / `5.00 beats` | `0.26649` / `2.61 beats` | Relais rythmique dès le 1er tiers |
| `bass_spike_db` | `0.00 dB` | `0.00 dB` | Zéro empilement de basses |
| `loudness_dev_db` | `7.01 dB` | `7.42 dB` | Chute RMS tête (`-12.4 dB`) → queue (`-20.7 dB`) |
| `clip_fraction` / `phase_issue` | `0.0000` / `0.0818` | `0.0000` / `0.0892` | Propre, aucun clipping |

### `duel_33` — *01. Davido - Be There Still → 01. Toofan, Patoranking - Ma Girl* (`winner = "b"`)

| Métrique | Variante A (perdante) | Variante B (gagnante) | Constat |
| --- | --- | --- | --- |
| Mesures / Durée (`bpm_a=114.17`, `bpm_b=109.98`) | `12 bars` / `33.63 s` | **`16 bars` / `42.00 s`** | **Transition longue soutenue (`~28 s` actives)** |
| `a_vocal_out_pos` | `0.47455` | **`0.12500`** | Voix A sortie dès le début |
| `b_vocal_in_pos` | `0.54509` | **`0.61468`** | Voix B posée après installation du groove |
| Respiration sans voix (`b_in - a_out`) | `+0.07054` | **`+0.48968`** | **~49 % de tapis instrumental sans voix** |
| `vocal_ramp_beats` | `5.08 beats` | **`5.76 beats`** | Fondu vocal progressif |
| `vocal_overlap` | `0.00000` | `0.00000` | Zéro collision vocale |
| `bass_swap_pos` / `width` | `0.75000` / `2.00 beats` | **`0.35840` / `3.80 beats`** | Basse B installée tôt & en fondu |
| `drums_swap_pos` / `width` | `0.64463` / `4.00 beats` | **`0.75000` / `4.00 beats`** | **Échange en 2 temps : basse tôt, drums tard** |
| `other_overlap` | `1.00000` | **`0.25000`** | Mélodies dégagées au lieu d'être empilées |
| `bass_spike_db` | `0.00 dB` | `1.15 dB` | Sous le seuil `1.5 dB` |
| `loudness_dev_db` | `5.16 dB` | `5.54 dB` | Tenue RMS `-13.1..-17.9 dB` pendant `28 s` |
| `clip_fraction` / `phase_issue` | `0.0000` / `0.0466` | **`0.0000` / `0.0000`** | Phase stéréo irréprochable |

---

## 2. Angle mort critique détecté dans `TransitionCritic`

L'audit des 4 WAV révèle pourquoi le critique s'est trompé sur `duel_2` et n'a pas évalué le calage rythmique :
1. **`grid_evaluated = 0.0000` sur les 4 clips** : dans [`critic.py`](file:///c:/Users/MSI/Desktop/music/backend/app/critic.py), `_base_period_frames` détecte `~72.5–76.3 BPM` (rapport polyrythmique `2:3` sur du `114.17 BPM` Afrobeats). Comme `fit_grid` ne balaie que `±6 %`, il reste bloqué hors grille et échoue sous `1.4 * noise`, forçant `grid_shift = 0` et `tempo_gap_pct = 0`.
2. **Faux positif `pulse_spread` sur `duel_2 B`** : évalué à `73 BPM` au lieu du vrai tempo, `pulse_spread` passe à `0.6136` (`rhythm = 0.4338`) sur `B` contre `0.4278` (`rhythm = 0.9647`) sur `A`, pénalisant artificiellement la meilleure variante.

---

## 3. Cahier des charges chiffré pour la Phase 11A

### A. Fenêtre & structure temporelle
- **Plancher adaptatif** : **`20` mesures** (cible `20–32` mesures sur titres longs, soit `~42–70 s` à `110–115 BPM`), plafonné proportionnellement sur titres courts.
- **Échanges par blocs musicaux** : aligner les relais (`bass`, `drums`, `vocals`) sur des frontières de `4` ou `8` mesures.

### B. Propreté vocale & respiration instrumentale
- **`vocal_overlap`** : **`<= 0.001`** (cible `0.000`).
- **Sortie voix A** : **`a_vocal_out_pos <= 0.35`** (couper ou sortir la voix de A dans le premier tiers).
- **Entrée voix B** : **`b_vocal_in_pos >= 0.58`** avec **`vocal_ramp_beats >= 4.0`**.
- **Respiration instrumentale sans voix** : **`b_vocal_in_pos - a_vocal_out_pos >= 0.25`** (tapis rythmique/mélodique pur d'au moins 25 % de la transition, ~5 à 8+ mesures sur 20+ mesures).

### C. Relais rythmique, basses & énergie continue
- **Relais échelonné (pas de bascule simultanée en fin de fenêtre)** :
  - `bass_swap_pos` dans **`[0.30, 0.45]`** avec `bass_swap_width >= 3.5` beats.
  - `drums_swap_pos` découplé de la basse (soit en amont `[0.20, 0.30]`, soit en aval `[0.65, 0.78]` sur `4–8` beats).
- **Contrôle des basses** : `bass_spike_db <= 1.5 dB` (tolérance dure `<= 2.2 dB`).
- **Continuité d'énergie (loudness A → pont → B)** : corriger le décrochage observé en queue (`-12.5 → -20.7 dB` sur `duel_2`) pour tenir **`loudness_dev_db <= 4.5 dB`** entre tête A, cœur de transition et queue B.
- **Headroom & stéréo** : `clip_fraction == 0.0` (peak `<= -0.15 dBFS`), `phase_issue <= 0.05`.

### D. Prérequis sur le critique (`TransitionCritic`)
- Étendre `_base_period_frames` / `_grid_discontinuity` aux candidats harmoniques `3:2` / `2:3` / `2:1` (comme déjà fait dans `transition_lab.py`) pour que `grid_evaluated == 1.0` sur les titres Afrobeats/Amapiano et mesurer réellement `grid_shift` et `tempo_gap_pct` sur toute fenêtre de `20+` mesures (début / milieu / fin).
