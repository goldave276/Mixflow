# QA Audio Manuelle & État du Dataset — MixFlow DJ Brain

Ce document consigne la grille d’évaluation audio manuelle (§13 de `docs/PLAN_GEMINI_DJ_BRAIN.md`), les mesures issues des exports JSONL utilisateurs et l’état de la porte d’entraînement ML/ONNX (Étape 12).

## 1. Synthèse des mesures réelles collectées (JSONL)

| Lot JSONL | Transitions évaluées | Bonnes (`good`) | Mauvaises (`bad`) | Enseignements appliqués dans le moteur |
| --- | --- | --- | --- | --- |
| Lot 1 (`27–28/11`) | 41 | 8 | 33 | Correction de la sous-estimation des collisions vocales, fenêtres trop courtes à 150 BPM, entrées B trop profondes (`51 s`) et `triggerFraction` extrêmes. |
| Lot 2 (`28/11`) | 10 | 2 | 8 | Validation de `loop_transition`, ajout/affinage des stratégies créatives (`wash_out`, `vinyl_brake`, `stutter_drop`, `tempo_bridge`). |
| Lot 3 (`28/11`) | 7 | 0 | 7 | Suppression du cyclage sur 3 presets et des entrées systématiques à `0 s` via l’historique LRU à 10 coups, les recettes procédurales `CreativeRecipe` et la détection groove-B (`ANALYSIS_VERSION = 9`). |
| Lot 4 (`28/11`, post-v9) | 10 | 0 | 10 | Correction déclenchement précoce (`0.60–0.69` → `0.74–0.93` en vrai outro), détection `mixInSec` sur 2 mesures (`<= 36 s`) pour supprimer `entrySec = 0`, gating EDM agressif (`danceAvg < 0.55`), resserrement des fenêtres (`4–10 s`) et `ANALYSIS_VERSION = 10` (17 lignes exportées, 7 pré-v9 + 10 uniques v9). |
| Lot 5 (`28/11`, v10) | 5 | 0 | 5 | Confirmation v10 (`0` `wrong_strategy`, `0` `vocal_clash`, 5 stratégies musicales distinctes) ; ajout des 8 tags directionnels (`A/B trop tôt/tard`, `fenêtre courte/longue`, `début/fin mauvais`) et resserrement de `selectBestTransitionPlan` (plafond outro `88 %`, durée `[4.8..8.8 s]` en impact, priorité groove vs `post_silence`). |
| Lot 6 (`28/11`, v10.1) | 51 | 9 | 42 | Outro `74–88 %` validé (`0` `trigger_a_early/late`, `0` `window_too_long`) ; correctifs v11 sur les 4 défauts restants : rampe retour `playbackRate -> 1.0` systématique (`bad_bpm_sync_out`), synchronisation exacte du démarrage B sur `inGain` + extinction des queues echo/reverb à `p >= 0.96` (`bad_transition_end`), élargissement fenêtres `>= 8 s` (`window_too_short`), exclusion `crossfade` auto & relief DJ (`too_simple`). |
| Lot 7 (`28/11`, v11) | 10 | 0 | 10 | Confirmation `0` `vocal_clash`, `0` `trigger_a_early/late`, `0` `entry_b_late`, `0` `window_too_long` ; correctifs DSP v12 : ouverture `echoLpf` `2600 → 6500 Hz` + `echoWetGain = 1.15`, `triggerSubImpact = 0.42`, tau `6 ms` sur `rhythmic_gate`, `vinyl_brake >= 0.52×` (anti-mute Chromium `< 0.5×`), `backspin_cut -> 2.35×`, cap 2–3 mesures à `71.4 BPM`, et beatmatch FX `<= 6 %`. |
| Lot 8 (`28/11`, v12) | 17 | 3 | 14 | Validation des déclenchements (`0` `trigger_a_early/late`, `0` `entry_b_early/late`, `0` `window_too_long`, `1` `vocal_clash`), mais **13/14 échecs (`93 %`)** dûs à `wrong_strategy` (rotation aveugle sur gimmicks 0 %-win : `0/58` au cumul). Correctif v13 Stage 12 : refonte de `decisionEngine.ts` vers `selectBestStrategyWithModel`, quarantaine des gimmicks 0 %-win, durcissement des préconditions (`riser_drop`, `backspin_cut`, `reverb_tail`, `filter_sweep`, `sub_swap_sculpt`), et correction `instant_cut <= 6 s` sans `loopWindow`. |
| **Total cumulé** | **152** | **23** | **129** | **152 / 150** annotations réelles uniques collectées (inclut `1` enregistrement unique `27/11` non comptabilisé dans les lots 1–7). |

### État de la porte IA / Régression logistique Stage 12 (Étape 12 — FRANCHIE)
- **Seuil requis** : `>= 150` transitions réelles annotées (dont `>= 30` `bad`).
- **État actuel** : **152 / 150** (`23 good`, `129 bad`, `22` stratégies représentées) — **porte franchie**.
- **Modèle entraîné (`scripts/train_transition_model.mjs` → `TRAINED_TRANSITION_MODEL_V13` dans `src/audio/engine/ai/mlPredictor.ts`)** : régression logistique L2 à 13 features avec priors log-odds lissés Laplace calculés à l’intérieur de chaque fold (5-fold Group K-Fold sans fuite par paire `(fromBpm, toBpm, fromDurationSec, toDurationSec)`).
- **Métriques 5-fold Group K-Fold CV (hors échantillon)** :

| Métrique | Baseline heuristique | Modèle Stage 12 (`v13`) | Écart | Critère Étape 8.3 |
| --- | --- | --- | --- | --- |
| **ROC-AUC** (`good` vs `bad`) | `0.5519` | **`0.6084`** | **`+0.0565`** | `>= baseline + 0.05` (**validé**) |
| **F1-score classe `bad`** (`@0.70` vs `@0.45`) | `0.5918` | **`0.8764`** | **`+0.2846`** | `>= baseline + 0.05` (**validé**) |
| **Empreinte embarquée / Latence** | `0 Ko` | **`~1.5 Ko` TS pur / `< 0.05 ms`** | Offline-first | `< 200 Ko` & `< 5 ms` (**validé**) |

---

## 2. Grille QA manuelle sur les 11 catégories (protocole §13)

> Protocole : test en conditions réelles navigateur Web Audio (`DualDeckEngine`) avec contrôle `🛡 Transition sûre`, sélecteur `🔒 Stratégie auto`, et notation haute `👍 / 👎` uniquement. Les colonnes ci-dessous définissent les critères vérifiés et le suivi par catégorie.

| # | Catégorie audio | Stratégie attendue / testée | Points A / B (sortie / entrée) | Durée cible | Collision vocale | Dérive rythmique | Clipping | Coupure brutale | Créativité | Note /5 | Statut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | House / Dance (BPM proches) | `beatmatch_blend` / `eq_transition` | Outro mesure → Groove B | 8–16 mesures | Faible (`< 0.35`) | Nulle (`±6 %` + PLL) | Aucun (`limiteur`) | Aucune | Élevée (`CreativeRecipe`) | _À noter_ | Prêt pour session |
| 2 | Afrobeats / Amapiano | `bass_swap_drop` / `phrase_cut` | Fin phrase log-drum → Kick B | 4–8 mesures | Contrôlée (ducking) | Nulle | Aucun | Aucune | Élevée | _À noter_ | Prêt pour session |
| 3 | Hip-Hop / Rap | `backspin_cut` / `stutter_drop` / `phrase_cut` | Fin couplet A → Fin intro B | 1–4 mesures | Évitée (`rejected` sur blend long) | Nulle (cut/loop) | Aucun | Musicale sur downbeat | Très élevée | _À noter_ | Prêt pour session |
| 4 | Pop / Synthwave | `filter_sweep` / `echo_out` / `riser_drop` | Pré-outro A → Boucle/Groove B | 8 mesures | Ducking si recouvrement | Nulle | Aucun | Aucune | Élevée | _À noter_ | Prêt pour session |
| 5 | Techno / Électro à drop | `riser_drop` / `vinyl_brake` / `half_time_drop` | Break A → Pré-drop / Drop B | 4–8 mesures | Quasi nulle | Nulle | Aucun | Impact maîtrisé | Très élevée | _À noter_ | Prêt pour session |
| 6 | Reggaeton / Dancehall | `rhythmic_gate` / `reverb_wash` | Phrase A → Dembow B | 4–8 mesures | Contrôlée | Nulle | Aucun | Aucune | Élevée | _À noter_ | Prêt pour session |
| 7 | R&B / Soul / Jazz (forte dynamique) | `echo_out` / `crossfade` / `vocal_duck` | Fin refrain A → Intro douce B | 4–8 mesures | Ducking ciblé `-6 dB` | Nulle | Aucun | Aucune | Modérée à élevée | _À noter_ | Prêt pour session |
| 8 | Acoustique / Guitare-voix | `safe_crossfade` / `crossfade` | Respiration A → Intro B | 4–6 mesures | Évitée | Non forcée si instable | Aucun | Aucune | Sobre & fidèle | _À noter_ | Prêt pour session |
| 9 | Écart BPM important (`> 6 %`) | `tempo_bridge` / `wash_out` / `vinyl_brake` | Outro A → Groove B | 2–8 mesures | Contrôlée | Rate borné `[0.94..1.06]` | Aucun | Transitionnelle | Élevée | _À noter_ | Prêt pour session |
| 10 | Voix continue sur A & B | `vocal_duck` / `echo_freeze_throw` / `instant_cut` | Pause respiratoire / fin phrase | 1–6 mesures | Plafonnée / évitée | Nulle | Aucun | Aucune | Élevée | _À noter_ | Prêt pour session |
| 11 | Fichiers courts (`~20 s`) & repli MIR | `short_fade` / `safe_crossfade` | Dernier quart A → Début sûr B | `<= 6 s` | Évitée | Nulle | Aucun | Aucune | Sûre & propre | _À noter_ | Prêt pour session |
