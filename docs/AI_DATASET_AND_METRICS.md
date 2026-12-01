# Phase 8 — Spécification du Dataset IA & Métriques d'Évaluation

Ce document définit le contrat de données, les métriques et les critères d'acceptation **avant tout entraînement** d'un modèle ML/ONNX dans MixFlow (conformément à `task.md`).

## 1. Objectif du modèle

Compléter ou remplacer les poids heuristiques de `src/audio/engine/ai/mlPredictor.ts` pour mieux prédire :
1. **Qualité perçue d'une transition** à partir des features MIR de la paire `(Track A, Track B)` et du plan candidat.
2. **Choix de la meilleure stratégie** (`beatmatch_blend`, `eq_transition`, `filter_sweep`, `echo_out`, `reverb_tail`, `loop_transition`, `wash_out`, `vinyl_brake`, `stutter_drop`, `tempo_bridge`, `riser_drop`, `rhythmic_gate`, `half_time_drop`, `backspin_cut`, `sub_swap_sculpt`, `echo_freeze_throw`, `crossfade`, `energy_lift`, `energy_drop`, `intro_skip`, `outro_shorten`) et du **moment de sortie** (`triggerFraction`).
3. **Innovation DJ** : distinguer une transition simplement propre d'une signature musicale réellement originale, sans récompenser un effet forcé.

## 2. Format du Dataset (`mixflow.transition-feedback.v1`, JSONL)

Chaque ligne exportée depuis le panneau `🩺 Diagnostic` → **Dataset IA** (`↓ Export JSONL`) est un objet JSON anonymisé (aucun contenu audio, aucun chemin fichier local) :

| Champ | Type | Description |
|---|---|---|
| `schema` | `'mixflow.transition-feedback.v1'` | Version du schéma |
| `id` | `string` | Identifiant unique de la transition notée |
| `recordedAt` | `string` (ISO 8601) | Horodatage de la notation |
| `rating` | `'signature' \| 'clean' \| 'needs_work' \| 'avoid'` | Évaluation DJ principale ; `good`/`bad` restent acceptés en rétrocompatibilité |
| `assessment` | objet optionnel | Scores `quality`, `timing`, `energyFlow`, `innovation`, normalisés entre `0` et `1` |
| `tags` | `FeedbackTag[]` | Causes optionnelles actives (`wrong_strategy`, `bad_window`, `bad_trigger_a`, `bad_entry_b`, `vocal_clash`) ; tags legacy v1 (`too_fast`, `bad_timing`) rétrocompatibles |
| `features` | objet (16 scalaires) | `fromBpm`, `toBpm`, `diffRatio`, `octaveScale`, `camelotCompat`, `fromEnergy`, `toEnergy`, `energyDelta`, `fromVocalRatio`, `toVocalRatio`, `vocalCollisionProb`, `acousticAvg`, `danceAvg`, `dynamicAvg`, `fromDurationSec`, `toDurationSec` |
| `decision` | objet | `strategy`, `bars`, `durationSec`, `triggerAtSec`, `triggerFraction`, `entrySec`, `targetPlaybackRate`, `heuristicScore`, `heuristicConfidence`, `hasLoop` |

## 3. Seuil minimum de collecte avant entraînement (Étape 8.2)

- **Volume minimum** : `>= 150` transitions annotées sur des morceaux réels variés (genres, BPM, voix).
- **Équilibre minimal** : au moins `30` exemples à corriger (`needs_work`/`avoid`, convertis en cible négative) et au moins `3` stratégies représentées.
- **Séparation sans fuite (Group K-Fold)** : validation croisée 5-fold groupée par paire `(fromBpm, toBpm, fromDurationSec, toDurationSec)` pour interdire qu'une même paire apparaisse à la fois en train et en validation.

## 4. Métriques & critères de passage en production ONNX (Étape 8.3)

| Métrique | Baseline actuelle | Seuil requis pour adopter un modèle entraîné |
|---|---|---|
| **ROC-AUC** (mix acceptable vs à corriger) | Score heuristique `heuristicScore / 100` | **≥ baseline + 0.05** sur 5-fold CV |
| **F1-score classe à corriger** (détection des mauvaises transitions) | Baseline heuristique | **≥ baseline + 0.05** (réduit les faux positifs) |
| **Écoute A/B humaine** (50 transitions) | Moteur heuristique v6 | Taux `good` supérieur sans régression sur les collisions vocales |
| **Taille modèle ONNX** | `0 Ko` | **< 200 Ko** (quantifié int8/fp16) |
| **Latence inférence navigateur** | `0.063 ms` (Phase 9) | **< 5 ms** par décision, avec **fallback déterministe** garanti |

## 5. Rôle de Python dans l'Option A

Python (`scikit-learn` / `lightgbm` / `skl2onnx` ou `torch`) entraîne et évalue
les modèles sur les fichiers `.jsonl` exportés. Dans l'Option A, le service
FastAPI peut aussi publier le modèle validé et scorer une transition ou une
preview à la demande. Il reste toutefois hors de la boucle Web Audio critique :
le runtime TypeScript calcule immédiatement un plan et conserve le fallback
offline si le service est absent, lent ou non publié.

Les notes `signature` et `clean` deviennent des exemples positifs, tandis que
`needs_work` et `avoid` deviennent des exemples à corriger. La `signature` est
pondérée plus fortement à l'entraînement afin de pousser le modèle vers des
transitions à la fois propres et mémorables. L'évaluation ONNX concerne une
éventuelle publication du modèle dans le navigateur ; elle n'est pas une
condition pour utiliser le scoring Python optionnel décrit ici.
