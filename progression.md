# MixFlow — progression

Dernier audit : **16/12/2026 (Jalons M0, M1, M1b & M2 Code — Cahier des Charges v1.5)**

## Résumé

MixFlow PWA (`mixflow-pwa v1.0.0`) est un lecteur audio offline-first à double deck Web Audio, analyse MIR Worker (`11 025 Hz` natif), séparation de stems CUDA FP16 (`htdemucs` FLAC 24-bit via `backend/.venv-stems`), politique NumPy pure (`StemPolicyNet` 12 actions sans `torch` au boot), critique DSP (`TransitionCritic` + `other_clash_db` / `hf_artefact_ratio`), 5 archétypes DJ discrets avec crossover Linkwitz-Riley `140 Hz`, préférence par paires (`BradleyTerryTasteModel`) et mémoire de gestes (`DuelGestureMemory`).

Les jalons **M0** (`257cba8`), **M1** (`7180c42`), **M1b** (`0127524`, `580fcaa`, `1d4c75e`, `c45a32b`) et tout le socle code/tests/UI de **M2** sont validés et poussés sur `origin/main`. Prochaines étapes : campagne d'écoutes humaines A/B sur les 2 bancs disjoints (`20 + 30`), puis **M3** (découpage client ±12 s, LUFS `-14`, Worker GPU cloud) & **M4** (radar structurel appris + ONNX).

## Vérifications effectuées

| Vérification | Résultat |
| --- | --- |
| `npm run typecheck` | OK (`0` erreur TypeScript strict) |
| `npm test` | OK — **15 fichiers, 89 tests** (`2.57 s`) |
| `npm run build` | OK — bundle production **`389.97 kB` / `117.87 kB` gzip** (`1.19 s`) |
| Backend Python rapide (`unittest`, sans `MIXFLOW_SLOW`) | OK — **86 tests** (`70` exécutés, `16` lents ignorés) en **`13.40 s`** |
| Backend Python complet (`unittest`, `MIXFLOW_SLOW=1`) | OK — **86 tests / 86** (`77.28 s`) |
| Git | `M0` (`257cba8`) → `M1` (`7180c42`) → `M1b` (`0127524`..`c45a32b`) → `M2` poussés sur `origin/main` |

## État par phase

| Phase | État | Preuves / écarts |
| --- | --- | --- |
| 1. Lecteur audio | Code OK · QA partielle | Volume maître persisté `localStorage`, `stop()`, 8 formats, handoff gapless hors AutoMix (`docs/QA_GAPLESS_LIMITS.md`). Reste : QA manuelle sur fichiers corrompus réels et écoute longue. |
| 2. Playlist | Code OK · QA manuelle | Shuffle déterministe (mulberry32), repeat `off/all/one`, réordonnancement ↑/↓, création/ajout/suppression par lot. |
| 3. Analyse MIR | Livré & optimisé (M1b) | Worker MIR `11 025 Hz` avec décodage natif `AudioContext({ sampleRate: 11025 })`, plafond `80 Mo`, JSON compacté (`-70,3 %`). |
| 4. Transitions & 6. Effets DJ | Refactoré · QA ouverte | EQ 3B/LPF/HPF/Echo/Reverb câblés dans `DualDeckEngine`, pont stems Python + `applyAiTransitionActions`. Validation auditive sans clipping restante. |
| 5. Beat matching | Livré & mesuré | PLL/playback rate, octave-folding, ±6 % (`0.00–8.97 ms` de dérive sur 12 paires + 4 E2E dans `docs/QA_BEATMATCH_DRIFT.md`). |
| 7. DJ Brain & 11. Stems | Livré · M2 Code prêt | Transitions stems jusqu'à 64 mesures, Open-Format, Auto-ordre Camelot, lookahead `B → C`, 5 archétypes discrets, crossover `140 Hz`, pré-filtrage `StemPlan` Top 4–6, carrure `4/8` mesures. Reste : campagne d'écoute A/B sur les 2 bancs disjoints (`20+30`). |
| 8. IA v1 (Legacy) | Isolé (Legacy v1) | 210 retours `transition_feedback_dataset.jsonl` (5-fold GroupKFold ROC-AUC `0.6525`, F1-bad `0.7756`), isolé du flux stems v2. |
| 9. Optimisation & 10/12C PWA | Livré & optimisé (M1b) | `sw.js` v2 offline-first, import/export M3U & JSON, thème Dark OLED `#07080d`, LRU `3` ponts dans `App.tsx`, retry `422` borné à `15 Mo`, 0 issue DevTools. |
| 12A. PyTorch & Duels A/B | Livré · M2 Qualité prêt | `StemPolicyNet` NumPy pur (`0` `torch` au boot), `BradleyTerryTasteModel`, `DuelGestureMemory` + 9 `reason_tags`, raccourcis `1/2/3/4` (AZERTY inclus) + badges archétypes + pré-rendu duel suivant. |
| 12B. Rapidité & Cloud | Partiel (gelé avant M3) | Option Opus 128k, limiteur doux `tanh`, export ONNX opset 17 prêts ; upload fenêtre client ±12 s, LUFS `-14` et Worker GPU cloud planifiés en M3. |
| M0, M1, M1b & M2 (v1.5) | **M0/M1/M1b livrés · M2 code livré** | NVMe `D:\`, `+5 Go` libérés sur `C:\`, pipes RAM `pcm_f32le`, worker Demucs FP16 / FLAC 24-bit / LRU `5 Go` / kill 5 min, 5 archétypes + LR4 `140 Hz`, splitter SHA-256 `20/30`. Reste : campagne d'écoute humaine M2 puis M3/M4. |

## Architecture observée

- UI et orchestration : `src/App.tsx`, `src/components/`, `src/utils/keyboardShortcuts.ts`.
- Audio temps réel : `src/audio/dualDeckEngine.ts`, `src/audio/djFx.ts`.
- Analyse : `src/audio/audioAnalyzer.ts`, `src/audio/mirAnalyzer.worker.ts`, `src/audio/engine/mir/`.
- DSP & IA Stems (Python) : `backend/app/main.py`, `transition_lab.py`, `stems.py`, `stem_mix.py`, `critic.py`, `self_play.py`, `stem_policy_nn.py`, `renderer.py`, `duel_banks.py`.
- Persistance : `src/storage/libraryDb.ts`, `src/storage/opfsStore.ts`.
- Tests : `src/**/__tests__/` (89 tests) & `backend/tests/` (86 tests).

## Prochaine séquence (Feuille de route v1.5)

1. **M2 (Validation humaine)** : exécuter la campagne d'écoute sur les 2 bancs disjoints (20 calibration + 30 validation verrouillée via `backend/scripts/split_duel_banks.py`, `<= 5` `neither` sur 30).
2. **M3 (Cloud 12B)** : découpage client ±12 s avant upload, normalisation `-14 LUFS`, compensation pré-skip Opus, file Redis + Worker GPU cloud & cache S3/R2.
3. **M4 (Cerveau V2)** : radar structurel appris (+ C), archétype dans vecteur appris, runtime ONNX (`< 5 ms`), traçabilité licences 100 %.

## Journal

### 28/11/2026 — correction AutoMix qualité et exécution

- Réparation de deux régressions du compositeur génératif : fenêtres longues conservées à `>= 8 s` sur les morceaux longs et taux de beatmatch conservé sur les chorégraphies compatibles.
- Branchement de la chorégraphie dans chaque tick temps réel (`computeTransitionCurves`) et dans le démarrage différé de Deck B ; les courbes simulées sont maintenant réellement jouées.
- Historisation automatique des empreintes de chorégraphies terminées pour éviter les répétitions, sans dépendre d’une action manuelle.
- Ajout de la provenance `analysisKind: 'mir' | 'fallback'` et d’un garde-fou : une analyse fallback produit uniquement un fondu neutre à vitesse `1×`, sans composition créative ni beatmatch.
- Validation : `npm run typecheck`, `npm test` (**20 fichiers / 119 tests**) et `npm run build` OK.

### 28/11/2026 — plan d’exécution DJ Brain pour Gemini

- Création de `docs/PLAN_GEMINI_DJ_BRAIN.md`.
- Le document détaille l’architecture cible, les contrats de plan, les commandes DJ, la sélection des fenêtres A/B, la détection de collision vocale, le scoring, l’exécution double deck, les tests, la QA audio et le seuil avant IA entraînée.
- **Étape 1 (Baseline DJ Brain vérifié)** :
  - `npm run typecheck` : OK (`tsc --noEmit`, `0` erreur).
  - `npm test` : **14 fichiers / 95 tests** verts.
  - `npm run build` : OK (`vite build`, `dist/assets/index-CYoBqV6J.js` `353.80 kB`).
  - `TransitionType` (`src/audio/engine/types.ts`) : **24 stratégies** déclarées, `0` échec préexistant.
- **Étape 2 (Contrats DJ Brain formalisés)** :
  - `src/audio/engine/types.ts` & `src/types/music.ts` : ajout de `VocalKind`, `VocalActivity`, `VocalCollisionWindow`, `VocalCollisionReport`, `DjEffectSummary`, `DjAction`, `TransitionCandidate`, `TransitionPlan`, `noveltyScore?`, et réexport unifié de `DeckId` (zéro `any`).
  - `src/audio/engine/__tests__/djBrainContracts.test.ts` : vérification round-trip JSON et ordre chronologique des `DjAction`.
  - Validation : `npm run typecheck` OK, `npm test` **15 fichiers / 96 tests** verts.
- **Étape 3 (Couche de commandes DJ sûres)** :
  - `src/audio/engine/djCommands.ts` : constantes bornées `DJ_COMMAND_LIMITS`, `clampDjAction`, `sortAndValidateActions`, `buildScheduledDjActions`, `summarizePlanEffects` et `buildEmergencyResetActions` (arrêt d’urgence sans dépendance React).
  - `src/audio/engine/__tests__/djCommands.test.ts` : 3 tests (clamps hors bornes, ordre temporel des actions, reset d’urgence).
  - Validation : `npm run typecheck` OK, `npm test` **16 fichiers / 99 tests** verts.
- **Étape 4 (Génération des candidats sortants A et entrants B)** :
  - `src/audio/engine/ai/transitionCandidates.ts` : `generateOutgoingCandidates`, `generateIncomingCandidates` et `generateAlignedPairCandidates` alignés sur grille de mesures/phrases, octave-folding et limite ±6 %, excluant zones hors bornes, silences et phrases vocales intenses.
  - `src/audio/engine/__tests__/transitionCandidates.test.ts` : 2 tests (sans voix, tout vocal, intro longue, outro courte).
- **Étape 5 (Détection et scoring des fenêtres de collision vocale)** :
  - `src/audio/engine/mir/vocalDetector.ts` : `extractVocalActivities` et `analyzeVocalCollision` retournant `VocalCollisionReport` (`verdict: 'safe' | 'ducking_required' | 'rejected'`, seuils `0.35` et `0.62`, fenêtres datées par rôle vocal, sans pénaliser A silencieux).
  - `src/audio/engine/__tests__/vocalCollision.test.ts` : 4 tests (instrumental, lead+rap rejeté, sortie A silencieuse, collision modérée).
  - Validation : `npm run typecheck` OK, `npm test` **18 fichiers / 105 tests** verts.
- **Étape 6 (Registre des 24 stratégies DJ)** :
  - `src/audio/engine/ai/strategyRegistry.ts` : `STRATEGY_REGISTRY`, `ALL_REGISTERED_STRATEGIES`, `getStrategySpec`, `getEligibleStrategies` couvrant les 7 familles (`clean`, `energy`, `filter`, `repetition`, `effects`, `cut`, `safety`) avec préconditions, tolérances et `buildActions`.
  - `src/audio/engine/__tests__/strategyRegistry.test.ts` : 2 tests (24 stratégies enregistrées, actions ordonnées sans NaN, filtrage contextuel).
  - Validation : `npm run typecheck` OK, `npm test` **19 fichiers / 107 tests** verts.
- **Étape 7 (Scoring 100 pts & sélection déterministe de `TransitionPlan`)** :
  - `src/audio/engine/ai/transitionScorer.ts` : barème exact sur 100 pts (`tempo 20 %`, `key 15 %`, `phrase 15 %`, `vocal 20 %`, `energy 10 %`, `ending 8 %`, `beginning 8 %`, `novelty 4 %`).
  - `src/audio/engine/ai/decisionEngine.ts` : `decideAutoMixTransition` (options `forceSafe`, `lockedStrategy`, `seed`) et `selectBestTransitionPlan` produisant un `TransitionPlan` complet (`vocalReport`, `effects`, `actions[]` ordonnées).
  - Validation : `npm run typecheck` OK, `npm test` **19 fichiers / 107 tests** verts.
- **Étapes 8 & 9 (Exécution sécurisée Dual-Deck & contrôles manuels QA)** :
  - `src/audio/autoMixBot.ts` : propagation `forceSafe`, `lockedStrategy`, `seed` vers `decideAutoMixTransition` et exposition `plan` (`TransitionPlan`) sur `BotTransitionPlan`.
  - `src/audio/dualDeckEngine.ts` : `nextForceSafe`, `nextLockedStrategy`, `setNextForceSafe`, `setNextLockedStrategy`, `cancelActiveTransitionToSafeFallback`, garde anti-dérive/erreur en transition active dans `tick()`, remise à zéro des overrides dans `completeTransition()`.
  - `src/components/QaDiagnosticsPanel.tsx`, `src/components/DeckPlayer.tsx`, `src/App.tsx` : affichage `BPM cible` et `Effet en cours`, boutons `🛡 Transition sûre`, `⏭ Passer`, sélecteur `🔒 Stratégie auto` (24 stratégies) ; grille 👍/👎 conservée uniquement dans la barre haute.
  - Validation : `npm run typecheck` OK, `npm test` **19 fichiers / 107 tests** verts, `npm run build` OK.
- **Étape 10 (Tests d’intégration du planificateur — 10 scénarios & invariants)** :
  - `src/audio/engine/__tests__/djBrainPlanner.integration.test.ts` : 5 suites couvrant les 10 profils audio obligatoires (instrumentaux, voix continues, rap A/B, intro longue > 30 s, outro courte, écart BPM > 6 %, tonalités incompatibles, acoustique haute dynamique, électro à drop marqué, fichier court 20 s), le déterminisme par `seed`, `forceSafe`, `lockedStrategy`, le repli MIR dégénéré, la sérialisation JSON et les 24 stratégies via `computeDspAutomation`.
  - Validation : `npm run typecheck` OK, `npm test` **20 fichiers / 112 tests** verts.
- **Étape 11 (Documentation QA manuelle & architecture DJ Brain)** :
  - `docs/QA_DJ_TRANSITIONS.md` : grille QA audio 11 catégories (§13), synthèse des 58 transitions réelles mesurées (`41 + 10 + 7`), et statut de la porte IA/ONNX (`58 / 150`).
  - `docs/AUTOMIX_ENGINE_ARCHITECTURE.md` : mise à jour vers les 24 stratégies et les nouveaux modules (`djCommands.ts`, `transitionCandidates.ts`, `strategyRegistry.ts`, `VocalCollisionReport`, `TransitionPlan`, `DjAction`).
  - Validation finale attendue : `npm run typecheck`, `npm test` (**20 fichiers / 112 tests**), `npm run build` et push `origin/main`.
- **Correctifs DJ Brain v10 — Lot 4 JSONL (`mixflow-ai-dataset-2026-11-28 (3).jsonl`, +10 uniques → 68/150)** :
  - `src/audio/analysisVersion.ts` : `ANALYSIS_VERSION = 10` pour réanalyser le cache IndexedDB avec la détection d’entrée et de sortie recalibrée.
  - `src/audio/engine/mir/structure.ts`, `mlPredictor.ts`, `transitionCandidates.ts` : fin de la coupure précoce à `0.60–0.69` (déplacement vers le vrai outro `0.74–0.93` / `outroEnd - 56 s`), élargissement de `mixInSec` (`<= 36 s`, vérification sur 2 mesures + fallback sur énergie/intro).
  - `src/audio/engine/ai/strategyRegistry.ts`, `decisionEngine.ts`, `transitionCurves.ts`, `autoMixBot.ts` : gating des effets EDM agressifs (`half_time_drop`, `vinyl_brake`, `stutter_drop`, `rhythmic_gate`, `backspin_cut`) aux profils `danceAvg >= 0.55`, pool créatif musical pour profils vocaux/organiques, resserrement des fenêtres (`4–10 s`) et du `deferredStartProgress`, activation de `selectBestTransitionPlan` dans `autoMixBot.ts`.
- **Variation réelle de l’aléatoire (Shuffle + seed DJ Brain)** :
  - `src/audio/queueOrder.ts` : ajout de `generateRandomSeed(previousSeed?)` via `crypto.getRandomValues` (entier non nul distinct).
  - `src/audio/dualDeckEngine.ts` & `src/App.tsx` : graine renouvelée au rechargement si Shuffle actif, au démarrage depuis l’état vide, sur sélection manuelle de piste (`playTrackAt(idx, true)`), en fin de cycle `repeat: 'all'`, et passage d’une graine de session évolutive vers `buildTransitionPlan`.
- **Tags directionnels & recalibrage `selectBestTransitionPlan` — Lot 5 JSONL (`mixflow-ai-dataset-2026-11-28 (4).jsonl`, +5 uniques → 73/150)** :
  - `src/audio/engine/ai/feedbackDataset.ts` : 10 nouveaux tags actifs (`Transition trop simple`, `Mauvaise synchro BPM sortie`, `A trop tôt/tard`, `B trop tôt/tard`, `Fenêtre courte/longue`, `Début/Fin mauvais`) avec rétrocompatibilité JSONL complète ; notation conservée uniquement en barre haute (`DeckPlayer`).
  - `src/audio/dualDeckEngine.ts`, `src/components/DeckPlayer.tsx`, `src/App.tsx` : bouton `⚡ Écouter transition` (`jumpToPlannedTransition(5)`) préchargeant Deck B et sautant 5 s avant le déclenchement planifié.
  - `src/audio/engine/ai/transitionCandidates.ts` & `decisionEngine.ts` : plafond outro `88 %` (fin `0.74..0.88` au lieu de `0.95`), filtrage durée musicale dans `selectBestTransitionPlan` (`4.8–8.8 s` impact / `6–14.5 s` blend), et pénalité `-12` sur `post_silence` lorsqu'un vrai groove `mix_in` existe.
- **Correctifs v11 — Lot 6 JSONL (`mixflow-ai-dataset-2026-11-28 (5).jsonl`, +51 uniques `9 👍 / 42 👎` → 124/150)** :
  - `src/audio/dualDeckEngine.ts` : rampe de retour fluide de `toDeck.audio.playbackRate` vers `1.0` sur `p = [0.55..0.94]` même quand `targetRate === 1` après PLL (zéro snap BPM à la sortie).
  - `src/audio/engine/ai/decisionEngine.ts`, `autoMixBot.ts`, `strategyRegistry.ts` : alignement exact de `getDeferredProgressForPlan` / `getDeferredIncomingStartProgress` sur `inGain`, `targetPlaybackRate = 1` hors stratégies beatmatch (`<= 6 %` ou `tempo_bridge`), exclusion du fallback `crossfade` auto, et élargissement des fenêtres (`>= 8 s` impact / `10–17.5 s` blend).
  - `src/audio/engine/ai/transitionCurves.ts` : extinction complète des queues écho/réverbération à `p >= 0.96`, `maxQ = 3.4` sur filtres créatifs et sculpture EQ/filtre enrichie sur `reverb_tail`, `echo_out`, `beatmatch_blend`, `eq_transition`.
- **Correctifs v12 — Lot 7 JSONL (`mixflow-ai-dataset-2026-11-28 (6).jsonl`, +10 uniques → 134/150)** :
  - `src/audio/dualDeckEngine.ts` : ouverture `echoLpf` (`2600 → 6500 Hz`) et `echoWetGain` (`0.85 → 1.15`), `riserFilter.Q = 2.2`, `triggerSubImpact` doublé (`0.42`), tau `0.006` sur `rhythmic_gate`, et `playbackRate` borné `[0.52..2.45]` (anti-mute Chromium `< 0.5×`).
  - `src/audio/engine/ai/transitionCurves.ts` & `djCommands.ts` : `vinyl_brake` `>= 0.52` + LPF dive `380 Hz` + `subImpact`, `backspin_cut` jusqu'à `2.35×` + `subImpact`, `riserGain` jusqu'à `0.36` / `0.28`, `rhythmic_gate` profondeur `0.03`, `energy_drop` dive LPF résonant + echo/reverb, `eq_transition` bass-swap `-14 dB` + HPF 1400 Hz, `sub_swap_sculpt` avec riser.
  - `src/audio/engine/ai/decisionEngine.ts` : autorisation 2–3 mesures sur BPM lent (`fromBarSec > 2.5 s`, fin des fenêtres à `20.17 s`), et beatmatch étendu aux stratégies FX lorsque `diffRatio <= 6 %`.
- **Correctifs v13 — Stage 12 & Lot 8 JSONL (`152` uniques : `23 👍 / 129 👎`, seuil `150` franchi)** :
  - `scripts/train_transition_model.mjs` : entraînement L2 & validation croisée 5-fold Group K-Fold sans fuite sur les 152 transitions réelles (`ROC-AUC 0.5519 → 0.6084`, `F1-bad 0.5918 → 0.8764`).
  - `src/audio/engine/ai/mlPredictor.ts` : intégration de `TRAINED_TRANSITION_MODEL_V13` et `scoreTransitionCandidateWithModel`.
  - `src/audio/engine/ai/strategyRegistry.ts` : durcissement des préconditions musicales (`riser_drop` / `stutter_drop` / `backspin_cut` uniquement sur `energyDelta >= +0.12` + club, `vinyl_brake` sur baisse d’énergie, `reverb_tail` et `filter_sweep` protégés contre collision vocale haute, `sub_swap_sculpt` restreint à `diffRatio <= 6 %` + Camelot `>= 0.65`).
  - `src/audio/engine/ai/decisionEngine.ts` : remplacement de la rotation aveugle par `selectBestStrategyWithModel`, quarantaine en mode auto des stratégies 0 %-win (`0/58`), correction de `instant_cut` (`2.5–5.8 s`, jamais de `loopWindow` hérité), et bornage `filter_sweep` hors-beatmatch (`<= 8.8 s`).

### 27/11/2026 — audit initial

- Inspection du dépôt et de l’architecture existante.
- Aucun fichier applicatif modifié.
- Création de `task.md` et `progression.md`.
- Typecheck validé.
- Suite de tests validée : 29/29.

### 27/11/2026 — fermeture code Phases 1–3

- Nouveaux modules purs : `src/audio/queueOrder.ts`, `src/audio/formatSupport.ts`, `src/audio/analysisVersion.ts`, `src/storage/playbackPrefs.ts`.
- `DualDeckEngine` : `setMasterVolume`, `stop`, `setPlaybackMode` ; navigation via ordre de lecture ; garde `playbackEpoch` contre les transitions lancées après stop/saut.
- UI : ⏹, 🔀, 🔁/🔂, slider volume (`DeckPlayer`) ; ↑/↓ par piste hors filtre de recherche (`PlaylistView`).
- Correctif : l’ordre de « Mes fichiers locaux » était écrasé à chaque démarrage → fusion d’ordre persistant.
- Correctif : fin de queue = état `stopped` cohérent au lieu de `paused` en fin de piste.
- Supprimé : `src/audio/analyzer.worker.ts` (non référencé, version 4).
- Vérifications : `tsc` OK, `vitest` 6 fichiers / 51 tests OK, `vite build` OK.

#### Limites connues

- Fichier non décodable : l’analyse fallback est marquée version courante pour éviter un re-décodage à chaque démarrage ; elle n’est donc pas retentée automatiquement.
- Suppression de la piste en cours de la playlist active : la lecture continue, le suivant repart du début de l’ordre.

### 27/11/2026 — fermeture Phase 3 (tests de non-régression `audioAnalyzer`)

- Ajout de `src/audio/__tests__/audioAnalyzer.test.ts` (5 tests avec stubs typés `AudioContext`, `Worker`, `Audio` et `URL`) :
  - Chemin nominal + hit cache mémoire chaud sans re-décodage ni relance Worker.
  - Fallback sans `window.AudioContext`.
  - Fallback sur rejet de `decodeAudioData` (avec fermeture `AudioContext`, révocation `objectURL`, et sans polluer le cache mémoire).
  - Fallback sur erreur du Worker.
  - Fallback sur erreur totale (`decodeAudioData` + `Audio.onerror`).
- Case Phase 3 « tests de non-régression sur cache, réanalyse et fallback navigateur » cochée dans `task.md`.
- Vérifications : `npm run typecheck` OK, `npm test` 7 fichiers / 56 tests OK.

### 27/11/2026 — Phase 6 : exposition des contrôles Effets DJ

- Nouveau module pur `src/audio/djFx.ts` (bornes anti-clipping, courbe logarithmique LPF/HPF avec zone morte neutre, détection d’activité) et suite de tests `src/audio/__tests__/djFx.test.ts` (6 tests).
- `DualDeckEngine` : ajout de `userFx` dans `EngineState`, `setUserFx` / `resetUserFx` et réapplication sur le deck actif hors transition AutoMix.
- UI : panneau repliable `🎛 Effets` dans `DeckPlayer` (Graves, Médiums, Aigus, Filtre LPF/HPF, Echo, Reverb, Réinitialiser), désactivé pendant une transition active.
- Case Phase 6 « Exposer des contrôles utilisateur si la phase produit les exige » cochée dans `task.md`.
- Vérifications : `npm run typecheck` OK, `npm test` 8 fichiers / 62 tests OK.

### 27/11/2026 — Phase 5 : mesure de dérive beat matching (12 paires)

- Ajout de `src/audio/__tests__/beatmatchDrift.test.ts` (4 tests) : benchmark PLL 60 Hz sur 12 paires (dont 2 octave-folding et 1 cas limite > ±6 %), convergence après latence `seeked` de 35 ms, et validation E2E `analyzeTrackPcm` + alignement + PLL sur 4 paires PCM synthétiques.
- Création de `docs/QA_BEATMATCH_DRIFT.md` avec les mesures chiffrées (`0.00–8.97 ms` dans la plage ±6 %, `74.07 ms` hors borne à +10 %) et 5 cas limites documentés.
- Case Phase 5 « Mesurer la dérive réelle sur 10+ paires de morceaux et documenter les cas limites » cochée dans `task.md`.

### 27/11/2026 — QA navigateur interactive (Chrome 158, Pack Démo)

- **Navigateur observé** : `Chrome/158.0.0.0` (Windows) sur `http://127.0.0.1:5174/`.
- **Formats `canPlayType` (Phase 1)** : **bloqué** par règle de permission (`chrome_devtools/evaluate_script` refusé) — non mesuré dans le DOM.
- **Contrôles lecteur sur Pack Démo (Phase 1)** : **PASS** — synthèse 4 pistes (5.4 Mo), lecture (`0:02 / 0:32`), pause/reprise, seek barre de progression (`0:17`), persistance volume à `50` après `reload`, et `⏹` (retour `0:00`, bouton désactivé). Reste : erreur de décodage, fin de morceau et gapless sur fichiers réels.
- **Playlist sur Pack Démo (Phase 2)** : **PASS** — shuffle (`🔀`), cycle repeat (`off` → `all` → `one` → `off`), persistance après `reload`, réordonnancement `↓` persisté après `reload`, création `QA Test`, ajout piste, bascule sur `QA Test` pendant la lecture sans coupure, retrait (`Aucune piste dans cette vue.`) et suppression. Reste : passage automatique au suivant en écoute réelle.
- **Panneau Effets DJ (Phase 6 UI)** : **PASS** — ouverture `🎛 Effets`, 6 sliders présents à neutre, modification Echo `37 %` puis `Réinitialiser` remis à `0 %`. Reste : QA audio à l’oreille sans clipping.
- **Console & réseau** : `0` erreur JS, `0` warning JS, `0` erreur HTTP sur 174 requêtes.

### 27/11/2026 — Panneau Diagnostic QA (`QaDiagnosticsPanel`) & relevé réel Chrome 158

- Ajout de `src/components/QaDiagnosticsPanel.tsx` et du bouton `🩺 Diagnostic` dans `DeckPlayer` (sonde `canPlayType` des 8 formats + décision structurée DJ Brain en direct).
- Vérifications code : `npm run typecheck` OK, `npm test` 9 fichiers / 66 tests OK.
- Relevé `canPlayType` réel observé dans `Chrome/158.0.0.0` (`http://127.0.0.1:5174/`) :
  - `MP3`: `probably`, `AAC`: `probably`, `M4A`: `probably`, `FLAC`: `probably`, `WAV`: `maybe`, `OGG`: `probably`, `Opus`: `probably`, `WebM`: `probably`.
- Décision DJ Brain observée en lecture (`Lomé Sunset Groove` → `Midnight Pulse`) : `beatmatch_blend`, `4 mesures (11.8 s)`, `Déclenchement : 19.4 s`, `Rate : 0.9855× (-1.45 %)`, `Collision vocale : 36 %`, `Confiance : 77 %`, score `81.7/100`.
- Console JS : `0` erreur, `0` warning. Case Phase 1 « Vérifier les formats réellement supportés » cochée dans `task.md`.

### 27/11/2026 — Courbe ease-in-out tempo + Phase 9 (profiling & budgets)

- Glissement de tempo post-bass-swap (`51.5 % → 100 %`) remplacé par `computeTempoRampRates` (courbe ease-in-out quadratique) dans `src/audio/autoMixBot.ts` et `src/audio/dualDeckEngine.ts`, avec test unitaire dédié dans `src/audio/__tests__/beatmatchDrift.test.ts`.
- Phase 9 : création du banc de profiling `src/audio/__tests__/performanceBudgets.test.ts` et du rapport `docs/QA_PERFORMANCE_BUDGETS.md`.
- Mesures relevées : analyse MIR `126.21 ms` (30 s, `5.77 Ko` JSON), `127.30 ms` (3 min, `18.88 Ko`), `289.96 ms` (8 min, `44.37 Ko`) ; cache `0.21 µs` ; décision DJ Brain `0.063 ms` ; tick DSP 60 Hz `3.19 µs`.
- Cases Phase 9 items 1 et 2 cochées dans `task.md` ; vérification `npm run typecheck` + `npm test` (10 fichiers, 69 tests).

### 27/11/2026 — Clôture Phase 9 (optimisations ciblées mesurées)

- `src/audio/audioAnalyzer.ts` : ajout du garde-fou `MAX_DECODE_BLOB_BYTES = 80 Mo` avant `decodeAudioData` (protège la RAM mobile, testé dans `audioAnalyzer.test.ts`).
- `src/audio/engine/mir/rhythm.ts` : compaction des grilles longues (`beatGridSec <= 256`, `barsSec/downbeatsSec <= 128`, `onsetsSec <= 128`) en conservant intégralement intro/outro et `phrasesSec`.
- `src/audio/engine/mir/vocalDetector.ts` + `decisionEngine.ts` : fusion RLE des segments vocaux homogènes contigus.
- `src/audio/engine/mir/trackAnalyzer.ts` : réutilisation de `subVocRms` hors boucle de mesure.
- Gains mesurés sur JSON IndexedDB : 30 s `5.77 → 4.56 Ko` (`-21 %`), 3 min `18.88 → 9.55 Ko` (`-49.4 %`), 8 min `44.37 → 13.16 Ko` (`-70.3 %`). Phase 9 entièrement cochée dans `task.md`.

### 27/11/2026 — Phase 10 (Tâche 10.1 : raccourcis clavier & timeline ARIA)

- Ajout du module pur `src/utils/keyboardShortcuts.ts` (`resolveKeyboardShortcut`, `shouldIgnoreKeyboardTarget`, `computeMuteToggle`) et de 5 tests unitaires dans `src/utils/__tests__/keyboardShortcuts.test.ts`.
- Branchement global dans `src/App.tsx` (`Espace`, `S`, `←/→` ±5 s, `Shift+←/→` piste, `↑/↓` volume ±5 %, `M` mute/unmute avec restauration du niveau, ignoré dans les champs de saisie et avec `Ctrl`/`Meta`/`Alt`).
- Ajout de la navigation clavier sur la barre de progression (`←`, `→`, `Home`, `End`) dans `src/components/DeckPlayer.tsx` et d’un aide-mémoire discret dans `src/components/QaDiagnosticsPanel.tsx`.

### 27/11/2026 — Phase 10 (Tâche 10.2 : export / import de playlists JSON & M3U)

- Ajout du module pur `src/utils/playlistPortability.ts` (format JSON `mixflow-playlist` v1, import JSON + M3U/M3U8, sanitisation nom de fichier, résolution en cascade `assetId` → `fileName` → `titre+artiste` → `titre` unique avec rapport de pistes absentes) et 5 tests unitaires dans `src/utils/__tests__/playlistPortability.test.ts`.
- Boutons `↓ Exporter` et `↑ Importer` intégrés dans `PlaylistView` et `App.tsx`.
- Case Phase 10 « Export/import de playlists » cochée dans `task.md`.

### 27/11/2026 — Clôture Phase 10 (Tâche 10.3 : PWA/offline, accessibilité & QA production)

- `public/sw.js` (`mixflow-shell-v2`) : séparation `Network-First` + fallback `/index.html` pour les navigations HTML, `Cache-First` durable avec `event.waitUntil` pour les assets hashés, ajout de `/apple-touch-icon.png`.
- `public/manifest.webmanifest` : ajout de `id`, `scope` et icône PNG `180×180`.
- `DeckPlayer.tsx` & `PlaylistView.tsx` : ajout des attributs `id`/`name`/`htmlFor`/`aria-label` sur tous les contrôles de formulaire.
- QA sur build de production (`npm run build` + `vite preview` sur `http://127.0.0.1:4173/` dans Chrome 158) : `/manifest.webmanifest`, `/sw.js`, `/icon.svg` et assets en `200`, raccourci `m` (`85 → 0 → 85`), responsive `390×844` et `1280×800` OK, **`0` erreur JS, `0` warning, `0` issue DevTools**. Phase 10 entièrement cochée dans `task.md`.

### 27/11/2026 — Audit & durcissement du moteur de transitions (Phase 4 / 7)

- **Démarrage différé de Deck B sur `echo_out` (`0.48`) et `instant_cut` (`0.50`)** (`getDeferredIncomingStartProgress` + `startDeferredIncomingDeck` dans `DualDeckEngine`) : supprime l'intro de Track B jouée en silence avant la bascule.
- **Pause/reprise pendant une transition active** : gel du chronomètre `transitionStartCtxTime` (`transitionPausedAtCtxTime`) pour éviter tout saut de `progress`.
- **Seek pendant une transition active** : annulation propre du deck entrant + réinitialisation DSP avant `seekActive`.
- **DSP `filter_sweep` & `energy_lift`** : ajout d'un bass-swap propre sur `filter_sweep` (`-10 dB` sur les graves entrants avant 45 %, bascule à 50 %) et bascule lissée/équilibrée sur `energy_lift` (`55..63 %`).
- **Correctifs état** : réapplication de `userFx` après `completeTransition()` (`activeDeckId` basculé avant `resetDeckProcessing`) et exposition de `nextIndex` dans `EngineState` pour que « À suivre » reflète exactement Shuffle/Repeat.

### 27/11/2026 — Suppression simple & multiple de sons dans la bibliothèque

- Ajout du helper pur `src/utils/libraryDeletion.ts` (`pruneDeletedAssets`) et 2 tests dans `src/utils/__tests__/libraryDeletion.test.ts`.
- `App.tsx` : ajout de `handleDeleteAssets` (arrêt propre si le son est en cours sur Deck A/B, suppression blob OPFS/IDB + metadata asset + nettoyage de toutes les playlists + recalcul quota) et `handleRemoveTracksFromPlaylist` (retrait en lot).
- `PlaylistView.tsx` : bouton `🗑` par piste + mode `☑ Sélectionner` avec cases à cocher, `Tout sélectionner`, `Retirer de la playlist (N)` (playlists custom) et `🗑 Supprimer (N)`.

### 27/11/2026 — Affinement musical des transitions (retour écoute réelle)

- **Sortie anticipée au ~3/5 (`~60 %`) sur 2ᵉ partie répétitive** : ajout de `computeSecondHalfRepetition` (distance normalisée sur phrases de 4 mesures) dans `src/audio/engine/mir/structure.ts`, préservée par `mlPredictor.ts`, avec passage de `ANALYSIS_VERSION` à `6` (réanalyse silencieuse des pistes en cache) et test dans `dspAndMir.test.ts`.
- **Transitions plus progressives et plus longues** :
  - `decisionEngine.ts` : seuil confiance beatmatch abaissé à `0.48`, plancher musical `>= 6 s` sur morceaux `>= 60 s`, suppression d'`instant_cut` automatique et du `silence_removal` sur intro douce (`>= 4 s` requis), choix musical sur tempos éloignés (`4 mesures` en `reverb_tail` / `energy_drop` / `echo_out` si forte collision vocale / `filter_sweep` / `crossfade`).
  - `transitionCurves.ts` + `autoMixBot.ts` : fenêtres de swap élargies avec `smoothStep` (`beatmatch_blend` `38..62 %`, `eq_transition` `35..65 %`, `echo_out` croisement égal-puissance `38..62 %` avec démarrage différé Deck B à `0.38`), `reverb_tail` et `crossfade` en égal-puissance avec bass-swap doux.

### 27/11/2026 — Anti-mélange de voix, boucle instrumentale & entrée optimale sur Deck B

- **Voice Ducking EQ dynamique (`transitionCurves.ts` + `dualDeckEngine.ts`)** : passage de `vocalCollisionProb` aux courbes DSP pour creuser dynamiquement jusqu'à `-6 dB` supplémentaires la bande vocale (`midPeak` 1.6 kHz) du morceau en second plan (Deck B avant le swap, Deck A après) dès que le risque de mélange de voix dépasse 25 %, plus réverbe/écho finaux doux.
- **Choix optimal du moment d'entrée du prochain son (`pickOptimalEntryPoint` dans `decisionEngine.ts`)** : compare début réel, `mixInSec`, pré-drop et fenêtre instrumentale sans voix (aussi bien en beatmatch que sur tempos éloignés) pour minimiser la collision vocale et enchaîner sur le bon moment musical.
- **Looping instrumental strict (`findBestInstrumentalLoopWindow` dans `decisionEngine.ts`)** : cherche une boucle d'une mesure alignée sur la grille sans voix (`vocalProb < 0.38`) ; ne boucle jamais sur une phrase chantée (bascule vers `echo_out` progressif sinon). Courbe `loop_transition` filtrée + bass-swap + écho/réverbe doux.
- **Transparence QA (`QaDiagnosticsPanel.tsx`)** : affichage en direct de `Entrée B` (`entrySec`) et `Boucle A` (`loopWindow`).

### 27/11/2026 — Phase 8 (Étape 8.1 : dataset, métriques & collecte locale JSONL)

- Rédaction de `docs/AI_DATASET_AND_METRICS.md` (schéma `mixflow.transition-feedback.v1`, 16 features MIR, critères ROC-AUC / F1 +0.05 vs baseline, Group 5-Fold CV, budgets ONNX < 200 Ko / < 5 ms).
- Création de `src/audio/engine/ai/feedbackDataset.ts` et 3 tests dans `src/audio/engine/__tests__/feedbackDataset.test.ts`.
- Capture de `lastCompletedTransition` dans `DualDeckEngine`, notation 👍/👎 + tags d'échec + export `.jsonl` exposés dans `🩺 Diagnostic` (`QaDiagnosticsPanel.tsx`).
- 1ʳᵉ case de la Phase 8 cochée dans `task.md`.

### 27/11/2026 — Phase 1 : handoff gapless hors AutoMix & documentation des limites navigateur

- `DualDeckEngine` : préchargement systématique du titre suivant 20 s avant la fin même quand AutoMix est désactivé (calé à `0.00 s`), handoff instantané sur le deck préchargé dans `handleTrackEnded()` sans relire OPFS/IDB, et relance directe sans I/O en mode `Repeat One`.
- Création de `docs/QA_GAPLESS_LIMITS.md` documentant les limites navigateur (événement `ended`, padding MP3/AAC, compromis RAM mobile `HTMLAudioElement` vs `AudioBuffer`).
- Case Phase 1 « Valider le gapless / documenter les limites du décodage navigateur » cochée dans `task.md`.

### 27/11/2026 — Barre rapide 👍 / 👎 sur le lecteur principal (Phase 8.1)

- Ajout d’une barre rapide dans `DeckPlayer.tsx` qui apparaît dès qu’une transition AutoMix se termine : notation directe `👍` / `👎`, compteur `N/150`, tags de défaut en 1 clic après `👎` et masquage `✕` (synchronisée avec le panneau `🩺 Diagnostic` et l’export JSONL).

### 27/11/2026 — Correctif piloté par le 1ᵉʳ export JSONL terrain (`74.9 → 75.2 BPM`)

- Diagnostic sur la 1ʳᵉ entrée terrain `mixflow-ai-dataset-2026-11-27.jsonl` (`bad`, `wrong_strategy`) : paire quasi-identique (`74.9 → 75.2 BPM`, `diffRatio = 0.004`, `camelotCompat = 1`, `vocalCollision = 5 %`, `acousticAvg = 0.32`) envoyée à tort en `reverb_tail` sans beatmatch à cause d'un seuil `bpmConfidence >= 0.48` trop strict sur groove lent et d'un test `dynamicAvg >= 10` isolé.
- `decisionEngine.ts` : seuil `minBpmConf = diffRatio <= 0.03 ? 0.30 : 0.42`, et `reverb_tail` réservé aux morceaux acoustiques (`acousticAvg >= 0.5`) ou très dynamiques peu dansants (`dynamicAvg >= 12 && danceAvg < 0.5`).
- Test de non-régression ajouté dans `aiDecisionAndGenres.integration.test.ts`.

### 28/11/2026 — Recalibrage AutoMix v7 (41 transitions JSONL) + Notations 5 critères + Nettoyage Diagnostic

- **Analyse des 41 transitions réelles** (`mixflow-ai-dataset-2026-11-27 (1).jsonl` et `mixflow-ai-dataset-2026-11-28.jsonl` : 8 `good` / 33 `bad`, dont ~19 `too_fast`, ~16 `wrong_strategy`, ~14 `vocal_clash`, ~10 `bad_timing`) :
  - **Collision vocale & Voice Ducking EQ** (`vocalDetector.ts`, `transitionCurves.ts`) : normalisation vocale hors sous-basses (`nonBassRms`), réévaluation de `estimateVocalCollisionProbability` (moyenne 55 % + quartile pic 45 %), abaissement du seuil Voice Ducking (`0.25 → 0.18`, creux `-7.5 dB` appliqué aussi sur `energy_lift` et `energy_drop`).
  - **Stratégie & Fenêtre** (`decisionEngine.ts`, `mlPredictor.ts`) : plancher `bpmConfidence` à `0.18` sur paires quasi-identiques (`diffRatio <= 0.025`), garde combinée global+local (`effectiveEnergyDelta`) anti faux `energy_drop`, sélection de mesures adaptative (`pickMusicalBars`, plancher `>= 10 s` sur titres `>= 90 s`, `beatmatch_blend` 16 mesures réservé aux paires sans risque vocal `<= 0.18`), et fenêtre `findBestInstrumentalLoopWindow` élargie à `±4` mesures.
  - **Déclenchement chez A & Début chez B** (`structure.ts`, `mlPredictor.ts`, `decisionEngine.ts`) : sortie `triggerAtSec` bornée à `[60 %, 82 %]` sur titres `>= 90 s` (fini `0.52` et `0.93`), `dropSec` plafonné à `<= 44 s` et `entrySec` borné à `<= 20 s` (`<= 12 s` hors beatmatch) avec contrôle des 6 s suivantes sans voix (fini les sauts à `34–51 s`).
  - **Version MIR** : `ANALYSIS_VERSION` incrémentée (`6 → 7`) pour réanalyser automatiquement le cache PC & PWA mobile.
- **UI d'entraînement & Diagnostic** (`feedbackDataset.ts`, `DeckPlayer.tsx`, `QaDiagnosticsPanel.tsx`, `AI_DATASET_AND_METRICS.md`) :
  - Barre d'en haut enrichie avec les métriques compactes (`Fenêtre`, `A`, `B`, `Voix`) et les 5 tags actifs (`wrong_strategy`, `bad_window`, `bad_trigger_a`, `bad_entry_b`, `vocal_clash`), rétrocompatibles avec les anciens tags `too_fast` / `bad_timing`.
  - Suppression de la grille de notation en doublon dans `QaDiagnosticsPanel.tsx` (seuls le résumé chiffré et `↓ Export JSONL` / `Vider` restent dans Diagnostic).
- **Vérification** : `npm run build` (`tsc --noEmit && vite build`) OK ; `npm test` **14 fichiers / 90 tests** verts.

### 28/11/2026 (Suite) — Moteur DJ Créatif v8 (Signatures Apple Music / Club DJ)

- **Diagnostic sur `mixflow-ai-dataset-2026-11-28 (1).jsonl` (10 transitions)** : `loop_transition` (`hasLoop: true`) immédiatement validé (`good`), mais retombée sur des `crossfade`/`echo_out`/`reverb_tail` classiques sur les écarts de BPM, répétition d’`eq_transition` sur conflits harmoniques et entrées `entrySec = 0` sans punch.
- **4 nouvelles stratégies DJ natives Web Audio** (`types.ts`, `transitionCurves.ts`, `autoMixBot.ts`, `dualDeckEngine.ts`) :
  - `wash_out` : Dub Echo Freeze (`feedback → 0.72`) + HPF résonant (`Q → 4.6`) + Reverb Swell → coupure nette de A à `48 %` + entrée propre de B dans le nuage.
  - `vinyl_brake` : frein platine vinyle (`preservesPitch / webkitPreservesPitch = false`, `playbackRate → 0.24`, LPF résonant) + slam percutant sur le groove entrant de B à `62 %`.
  - `stutter_drop` : Beat-Roll progressif (`1 mesure → 1/2 → 1/4` clampé `>= 0.24 s`) + montée HPF résonante (`Q → 5.2`) → coupure et drop de B à `66 %`.
  - `tempo_bridge` : pont de tempo dual-deck façon Apple Music AutoMix pour écarts `6 % < diffRatio <= 12.5 %` (chaque platine reste strictement sous `±6 %`).
- **DSP résonant, entrées B percutantes & anti-répétition** :
  - Automation dynamique de `Q` (`0.707..5.2`) et du feedback d’écho (`<= 0.74`) sur `filter_sweep`, `loop_transition`, `echo_out` et les nouvelles stratégies.
  - Détection `mixInSec` renforcée dans `structure.ts` + mode `'impact'` dans `decisionEngine.ts` pour viser le vrai groove de B (`mixInSec` / pré-drop `<= 24 s`) au lieu d’un `0:00` mou.
  - Mémoire glissante `recentStrategies` (3 dernières transitions) dans `DualDeckEngine` + `pickCreativeAlternative` pour varier systématiquement le répertoire DJ et éviter les `crossfade` par défaut sur morceaux modernes.
  - `ANALYSIS_VERSION` passée à `8` pour réanalyser le cache local.
- **Vérification v8** : `npm run build` (`tsc --noEmit && vite build`) OK ; `npm test` **14 fichiers / 93 tests** verts.

### 28/11/2026 (Suite 2) — Studio DJ Procédural v9 (6 nouvelles techniques + Recettes uniques + Anti-répétition 10 coups + Entrée Groove B)

- **Diagnostic sur `mixflow-ai-dataset-2026-11-28 (2).jsonl` (7 transitions v8)** :
  - Boucle de 3 presets (`wash_out → vinyl_brake → echo_out`) liée à une mémoire courte (3 coups), `stutter_drop` bloqué sur titres chantés, et `entrySec = 0` récurrent (`6/7 bad_entry_b`) par pénalité vocale contre un Deck A pourtant coupé à 0.
- **6 nouvelles stratégies Web Audio natives (24 au total)** :
  - `riser_drop` (noise riser passe-bande + poche d’air + sub-bass boom 95→42 Hz), `rhythmic_gate` (beat-chopper cosinus `1/8–1/16`), `half_time_drop` (slow-motion `1.0 → 0.72` pitch préservé + LPF sous-marin), `backspin_cut` (pitch-whip `1.0 → 1.82`), `sub_swap_sculpt` (teaser radio B + bass drop-out A), `echo_freeze_throw` (dub freeze `3/8` + coupe sèche A).
- **ADN procédural `CreativeRecipe` & Non-répétition** :
  - `composeCreativeRecipe` génère une signature unique par transition (`filterStyle`, `echoDivision`, `resonanceIntensity`, `airPocketWidth`, `riserIntensity`, `gateBeats`, `entryFlavor`).
  - `recentStrategies` étendu à **10 transitions** avec rotation LRU stricte (`pickCreativeAlternative`) pour ne jamais répéter la même figure.
  - Détection renforcée du vrai groove entrant (`structure.ts` seuils `0.72/0.72` + `pickImpactEntryPoint`) pour viser l’entrée rythmique de B au lieu d’un `0:00` mou.
  - `ANALYSIS_VERSION` passée à `9`.
- **Vérification v9** : `npm run build` (`tsc --noEmit && vite build`) OK ; `npm test` **14 fichiers / 95 tests** verts.

#### Checklist QA manuelle à exécuter (navigateur cible, fichiers réels)

1. Volume : 0 % silencieux, 100 % sans clipping, valeur conservée après rechargement.
2. Stop pendant une transition AutoMix : silence immédiat, aucun deck B qui redémarre, ▶ reprend à 0.
3. Shuffle : ordre identique après rechargement ; toutes les pistes jouées une fois avant arrêt (repeat off).
4. Repeat one (AutoMix off) rejoue la piste ; ⏭ passe quand même au suivant. Repeat all reboucle.
5. ↑/↓ pendant la lecture : pas de coupure, « À suivre » mis à jour, ordre conservé après rechargement.
6. Changement de playlist pendant la lecture : la piste continue, puis enchaîne sur la 1ʳᵉ de la nouvelle playlist.
7. Import FLAC/Opus/AAC : fichiers non supportés listés dans la bannière, les autres importés.
8. Effets DJ (Phase 6) : tester Graves/Médiums/Aigus (`-12` à `+6 dB`), Filtre LPF/HPF, Echo et Reverb puis `Réinitialiser` ; vérifier l’absence de clipping (y compris à volume 100 %) et le verrouillage pendant une transition AutoMix.

### 28/11/2026 (Suite 3) — Dataset terrain : abandon du tirage de presets au profit d'une audition live

- **Diagnostic des exports `mixflow-ai-dataset-2026-11-28 (8)` et `(9)`** : 11 retours, 11 `bad`, dont 10 `wrong_strategy`, 3 fenêtres trop courtes, 2 collisions vocales et 2 mauvaises fins. Les transitions (`echo_out`, `energy_drop`, `instant_cut`, `loop_transition`) étaient donc encore perçues comme un répertoire imposé, pas comme une réponse au morceau.
- **`generativeComposer.ts`** : chaque paire A/B est maintenant construite à partir du contexte local : écart spectral, distance MFCC/chroma, densité d'onsets, vocal au point de sortie/entrée, qualité de phrase, silence, énergie locale, section, dynamique, confiance BPM/tonalité et compatibilité harmonique. Le compositeur auditionne 32 variantes, filtre les fenêtres irréalistes et privilégie une vraie entrée groove plutôt que `post_silence` quand elle existe.
- **Correction décisive de sélection** : suppression du choix aléatoire d'un candidat « presque meilleur » ; le meilleur score simulé est conservé. La créativité est récompensée par l'adéquation et la nouveauté, avec pénalité quand les effets s'empilent sur une voix ou un morceau acoustique.
- **Test de non-régression** : ajout de `generativeComposer.test.ts` pour vérifier l'audition des 32 variantes, la sélection de l'entrée groove et la déterminisme du résultat.
- **Vérifications** : `npm run typecheck`, test ciblé du compositeur, `npm test` et `npm run build` passent.

### 28/11/2026 (Suite 4) — Réorientation vers un vrai moteur IA audio Python/FastAPI

- **Constat** : le moteur TypeScript précédent était un bot de transitions basé sur MIR, stratégie et DSP. Il n'avait ni encodeur audio appris ni bibliothèque d'exemples sonores ; il ne pouvait donc pas apprendre ce que l'utilisateur entend comme une bonne transition.
- **Nouveau service séparé** : création de `backend/` avec FastAPI, FFmpeg, librosa, soundfile, PyTorch CPU et Transformers. `POST /v1/analyze` décode le fichier réel, le découpe en fenêtres et retourne des descripteurs acoustiques ainsi qu'un embedding CLAP de 512 dimensions (`laion/clap-htsat-unfused`). Le BPM n'est pas la décision principale de cette couche.
- **Modèle de préférence** : ajout de `PairPreferenceModel`, qui apprend `good`/`bad` sur des paires d'embeddings (`left`, `right`, distance absolue et produit), sans inventer de label si une classe manque. Endpoints : `/v1/preferences/train` et `/v1/preferences/predict`.
- **Exemples** : `POST /v1/examples` conserve les sons et annotations dans `backend/data/examples/manifest.jsonl`. Le dépôt ne vend ni n'embarque de bibliothèque musicale commerciale ; `HF_TOKEN` et `FREESOUND_API_KEY` sont prévus pour brancher des sources autorisées et conserver leur licence.
- **Installation vérifiée** : Python 3.12, environnement `backend/.venv`, poids CLAP téléchargés et inférence CPU vérifiée sur une waveform (`1 fenêtre`, `512 dimensions`).
- **Tests backend** : 3 tests `unittest` verts : décodage waveform, endpoints FastAPI santé/préférence et apprentissage `good`/`bad`.
- **Pont navigateur** : ajout de `src/audio/ai/audioIntelligenceClient.ts`. Le lecteur TypeScript reste propriétaire de l'UI et du rendu Web Audio ; il peut appeler `/v1/analyze` sans imposer le backend au mode offline. Deux tests vérifient le contrat HTTP snake_case → camelCase et les erreurs de taille.
- **Premier rendu audible Python** : ajout de `backend/app/renderer.py` et `backend/scripts/mix_preview.py`. Le renderer décode deux fichiers réels en stéréo avec FFmpeg, estime les attaques/BPM, explore 32 vecteurs continus de rendu pour cette paire (crossover, fondu, bass swap, ducking médiums, écho, poche d'air), retient le meilleur score et écrit un WAV. Preview v2 vérifié sur `Asake - Active → Tiakola - PSYCHOLOGIQUE` : 8 mesures, `112.35 → 117.45 BPM`, `17.09 s`, profil sélectionné avec écho `0.22` et swap `0.28`.

### 28/11/2026 (Suite 5) — Gestes réellement audibles dans le renderer Python

- **Retour d'écoute** : les premières previews étaient propres mais encore perçues comme un crossfade enrichi. Le renderer devait créer un événement de transition, pas seulement superposer A et B.
- **Nouvelles dimensions continues** : ajout d'un filtre de sortie/entrée animé (high-pass de A, low-pass de B), d'une poche d'air plus expressive et d'un micro-loop de A calé sur `1/4` à `1` beat autour du point de bascule. Chaque candidat reçoit des valeurs différentes et est retenu uniquement après simulation/scoring sur cette paire.
- **Sélection observable** : le rapport expose maintenant `filter` et `loop` en plus du crossover, de l'écho, du swap et de la poche d'air, pour vérifier qu'une preview ne retombe pas silencieusement sur une recette de crossfade.
- **Preview v3** : `Asake - Active → Tiakola - PSYCHOLOGIQUE`, 32 candidats, profil sélectionné avec écho et gestes spectraux/rythmiques évalués par le moteur.

### 28/11/2026 (Suite 6) — Automation multi-courbes inspirée des références Apple Music

- **Analyse des archives WhatsApp fournies** : 18 vidéos, dont plusieurs doublons, montrent des transitions visualisées sur **16 mesures**. Les decks A et B ne suivent pas une seule courbe de fondu : plusieurs rampes, paliers et creux sont automatisés indépendamment autour du point de phrase.
- **Renderer v4** : passage par défaut de 8 à 16 mesures, ajout de deux lanes d'automation continues A/B (9 points interpolés par candidat), d'un gate rythmique localisé et d'un score qui évalue la forme de ces courbes avec le conflit spectral, le niveau et les transitoires.
- **Preview v4** : `Asake - Active → Tiakola - PSYCHOLOGIQUE`, `34.18 s`, profil sélectionné avec `loop=0.51`, `gate=0.30`, `midDuck=0.15` et 16 mesures. Le renderer reste procédural et auditionne 32 variantes ; il ne rejoue pas une recette nommée.

### 28/11/2026 (Suite 7) — Phrases locales et branchement FastAPI ↔ lecteur

- **Entrée musicale** : ajout de `_find_entry_start` pour chercher une attaque forte après l'intro de B et la recaler sur la grille, au lieu d'entrer systématiquement à `first_beat`. Sur `Asake - Amapiano → Rema - FUN`, l'entrée sélectionnée est `19.48 s`.
- **Sources de loop** : ajout de `_find_loop_anchors` qui compare des fenêtres instrumentales et riches en phrase dans A (onsets, énergie basse, énergie médium, stabilité), puis injecte une source locale choisie par candidat (`loopSrc`) au lieu de boucler obligatoirement la fin de A.
- **API d'Automix** : `POST /v1/render-preview` reçoit deux fichiers, produit un WAV persistant dans le cache de previews et renvoie son URL streamable ainsi que le profil sélectionné. `GET /v1/previews/{id}` sert le WAV ; CORS local est activé pour le lecteur.
- **Pont TypeScript** : `AudioIntelligenceClient.renderPreview(blobA, blobB)` normalise le contrat et résout l'URL du WAV. Le lecteur existant garde son mode offline ; le backend devient une capacité d'audition IA activable.
- **Vérification** : backend `5/5`, frontend `22 fichiers / 123 tests`, typecheck et build production OK.

### 28/11/2026 (Suite 8) — Preview IA disponible depuis le lecteur

- **Intégration UI** : ajout du bouton `🧠 Preview IA` dans `DeckPlayer`. Il envoie le morceau actif et le suivant au renderer Python via `AudioIntelligenceClient.renderPreview`, puis affiche le WAV streamé et le profil choisi directement sous le lecteur.
- **Mode dégradé conservé** : l'AutoMix Web Audio offline continue de fonctionner si FastAPI n'est pas lancé ; le preview IA signale simplement l'indisponibilité du backend.
- **Vérification finale** : backend `5/5`, frontend `22 fichiers / 123 tests`, typecheck et build production OK.

### 28/11/2026 (Suite 9) — Port FastAPI compatible avec Windows

- **Diagnostic utilisateur** : `8000` et `8001` échouaient avec `WinError 10013`, alors que l’application démarrait correctement. Windows réservait la plage TCP `7925–8024`.
- **Correction** : port local par défaut déplacé à `18080` dans la documentation et le client TS ; `VITE_AUDIO_AI_URL` reste prioritaire pour une autre configuration.

### 28/11/2026 (Suite 10) — Régression terrain `(10)` : stratégies, fenêtres et sortie BPM

- **Diagnostic de `mixflow-ai-dataset-2026-11-28 (10).jsonl`** : 11/11 retours `bad`, 7/11 `wrong_strategy`, 7/11 `window_too_short`, 4/11 `bad_bpm_sync_out`, 3/11 mauvais début et 4/11 mauvaise fin. Le moteur retombait sur `echo_out`/`reverb_tail` en 3–6 mesures, entrait parfois à `0 s`, et laissait un taux `×1` ou non réinitialisé lorsque l'écart BPM dépassait le beatmatch direct.
- **Sélection musicale (`decisionEngine.ts`, `strategyRegistry.ts`)** : les paires proches BPM restent sur `beatmatch_blend`/`eq_transition` avec ducking vocal ; `6–12 %` active réellement `tempo_bridge` ; au-delà de `14 %`, le moteur choisit un handoff d'impact (`wash_out`, `riser_drop`, `echo_freeze_throw` ou `sub_swap_sculpt`) au lieu de maquiller l'écart avec un echo. La mémoire anti-répétition couvre maintenant trois stratégies récentes.
- **Fenêtre et placement** : audition prioritaire de 8/16 mesures sur les titres normaux, préférence 16 mesures quand la durée le permet, sélection d'une entrée B sur grille/phrase (`mixIn`, pré-drop ou drop) plutôt que `0:00`, et coût de saut réduit quand il apporte un vrai groove.
- **Synchronisation de sortie** : le calcul d'entrée est aligné sur la grille de B pour toutes les stratégies, et `DualDeckEngine` remet les deux `playbackRate` à `1` au handoff terminé.
- **Non-régression** : ajout de `feedbackRegression.test.ts` reproduisant les familles 75.2→83.4 BPM, 83.4→112.8 BPM et 112.3→112 BPM ; 3 tests verts.

### 28/11/2026 (Suite 11) — Robustesse navigateur : annulation des opérations obsolètes

- **`DualDeckEngine`** : `playTrackAt`, le préchargement et le démarrage de transition portent maintenant l'epoch de lecture jusqu'à chaque retour `await`. Un ancien chargement OPFS/IDB ne peut plus réécrire le deck après un skip, un seek ou un changement de playlist ; les jobs de préchargement obsolètes ne peuvent pas non plus effacer l'état d'un job plus récent.
- **Ingestion** : import globalement protégé par `try/catch/finally`, rollback des assets et blobs déjà créés en cas d'erreur, progression toujours remise à zéro et message utilisateur explicite.
- **Analyse fallback** : ajout d'un timeout de 5 secondes sur `loadedmetadata`/`error`, y compris quand le navigateur ne répond jamais.
- **Vérification** : typecheck OK ; tests audio/fallback et régression AutoMix OK (9 tests).

### 29/11/2026 (Suite 12) — Statut persistant du modèle de transitions

- **Backend** : `TransitionPreferenceModel` conserve maintenant son mode (`preference` ou `avoidance`), le nombre de retours et la répartition `good`/`bad`. Le mode évitement est également sérialisé, ce qui évite de perdre l'apprentissage négatif au redémarrage de FastAPI.
- **Contrat HTTP** : ajout de `GET /v1/feedback/status`. Le client TypeScript valide et normalise ce statut ; `App` initialise l'indicateur « Modèle backend actif » sans entraîner ni charger CLAP automatiquement.
- **Offline-first** : si le backend est arrêté ou inaccessible, l'interface conserve son moteur local et masque simplement l'état backend. Aucun appel Python n'est requis pour lire ou exécuter une transition.
- **Non-régression** : test de restauration du modèle en mode évitement et test du contrat frontend ; `npm run typecheck`, `npm test` (**23 fichiers / 129 tests**), `npm run build` et backend `unittest` (**6 tests**) passent.

### 29/11/2026 (Suite 13) — Dataset backend durable et dédoublonné

- **Synchronisation** : `POST /v1/feedback/train` fusionne maintenant les retours avec `backend/data/models/transition_feedback_dataset.jsonl` par `id`, puis entraîne sur le dataset complet. Un même export envoyé plusieurs fois ne gonfle donc pas artificiellement l'apprentissage.
- **Résilience** : écriture JSONL atomique, validation minimale `rating/features/decision`, conservation des retours déjà connus et métriques `dataset_records` dans la réponse d'entraînement.
- **Compatibilité** : le client TS accepte les anciennes réponses sans `dataset_records` ; le mode offline et le bouton d'export local restent inchangés.
- **Vérification** : backend `unittest` (**7 tests**), `npm run typecheck`, `npm test` (**23 fichiers / 129 tests**) et `npm run build` passent.

### 29/11/2026 (Suite 14) — Score backend comme garde-fou live

- **Pont de décision** : après le calcul immédiat du plan TypeScript, `App` envoie les features de la transition au backend si un modèle persistant est disponible. Le score est limité à `1200 ms` et ne bloque jamais la lecture.
- **Action prudente** : un score `good < 0.30` demande automatiquement la branche `forceSafe` locale pour la prochaine transition. Le backend ne remplace ni le DSP ni le planificateur temps réel ; une erreur réseau, un backend arrêté, une transition verrouillée ou le mode hors-ligne ne change rien.
- **Tests** : ajout du module pur `backendTransitionGuard.ts` et de ses cas score bon/mauvais, modèle absent et choix utilisateur explicite.
- **Vérification** : `npm run typecheck`, `npm test` (**24 fichiers / 132 tests**) et `npm run build` passent.

### 29/11/2026 (Suite 15) — Publication versionnée et tests backend isolés

- **Artefact publié** : chaque entraînement Python calcule l'empreinte SHA-256 du dataset fusionné et publie un manifeste `mixflow.transition-model.v1` (`model_id`, date, digest, métriques) dans l'état persistant. `GET /v1/feedback/status` expose ce manifeste ; `src` affiche l'identifiant actif sans télécharger les coefficients.
- **Contrat frontend** : `AudioIntelligenceClient` normalise les métadonnées de publication et conserve la compatibilité avec les réponses anciennes ; le panneau diagnostic rend l'identifiant visible.
- **Isolation QA** : les tests FastAPI remplacent désormais le store et le modèle globaux par des fichiers temporaires à chaque test. Ils ne modifient plus le dataset personnel sous `backend/data/models/`.
- **Vérification** : `npm run typecheck`, `npm test` (**24 fichiers / 132 tests**), `npm run build` et backend `unittest` (**7 tests**) passent.

### 29/11/2026 (Suite 16) — Contrat d’entraînement incrémental explicite

- **API** : `POST /v1/feedback/train` distingue maintenant `submitted_records` (lot reçu) de `records`/`good_records`/`bad_records` (dataset complet effectivement utilisé pour réentraîner le modèle).
- **Compatibilité** : le client TS accepte les réponses anciennes en repliant `submitted_records` sur `records` ; l’interface affiche désormais la taille réelle de l’apprentissage.
- **Vérification** : frontend `24 fichiers / 132 tests`, typecheck et build OK ; backend `7 tests` OK.

### 29/11/2026 (Suite 17) — Feuille de route alignée sur l’architecture Option A

- **État déclaré** : la phase IA indique désormais explicitement que le modèle Python complète le prédicteur TypeScript comme garde-fou, avec fallback offline garanti. L’ONNX et l’apprentissage CLAP sur paires d’embeddings restent ouverts et ne sont pas confondus avec ce modèle de feedback de transitions.
- **Outillage** : le script `backend/scripts/train_local_dataset.py` imprime aussi l’identifiant, la version, la date et l’empreinte du modèle publié.
- **Vérification** : typecheck, tests frontend (**24 fichiers / 132 tests**), build, backend (**7 tests**) et aide du script d’entraînement OK.

### 29/11/2026 (Suite 18) — Porte de publication IA appliquée au runtime

- **Garde de qualité** : le modèle backend peut être entraîné en expérimentation, mais n’est publié au scoring live qu’à partir de `150` retours dont `30` `bad`, conformément à `docs/AI_DATASET_AND_METRICS.md`.
- **Contrat** : les réponses distinguent `pending`/`ready` et exposent `published`. Tant que le seuil n’est pas atteint, `src` garde le moteur TypeScript, le preview n’injecte pas de préférence backend et `/v1/feedback/predict` renvoie `ready=false`.
- **Tests** : le test API vérifie `not_ready → ready` avec un dataset de `150/30`; le test frontend vérifie le contrat `pending`; le modèle négatif court reste non publié.
- **Vérification** : `npm run typecheck`, `npm test` (**24 fichiers / 132 tests**), `npm run build` et backend `unittest` (**7 tests**) passent.

### 29/11/2026 (Suite 19) — Validation stricte du contrat dataset

- **Intégrité** : `TransitionFeedbackStore` refuse désormais les schémas JSONL inconnus et normalise uniquement `mixflow.transition-feedback.v1`, comme le parseur TypeScript.
- **Test** : ajout d’un cas d’injection d’une version `v99`, avec vérification que le fichier durable reste vide.
- **Vérification** : frontend **24 fichiers / 132 tests**, typecheck et build OK ; backend **8 tests** OK.

### 29/11/2026 (Suite 20) — Diversité minimale avant publication

- **Porte complète** : l’activation backend exige désormais `>= 150` retours, `>= 30` `bad` et `>= 3` stratégies distinctes. Le compteur est persisté dans le manifeste et renvoyé à `src`.
- **Runtime** : un modèle entraîné mais sous-représenté reste `pending`; le planificateur TypeScript demeure seul actif.
- **Documentation** : le rôle Python Option A est clarifié : scoring/preview optionnels hors boucle Web Audio, fallback TypeScript obligatoire ; ONNX reste une piste distincte.
- **Vérification** : backend **8 tests** OK ; les suites frontend, typecheck et build restent vertes (**24 fichiers / 132 tests**).

### 29/11/2026 (Suite 21) — Persistance vérifiée après rechargement

- **Test de redémarrage** : après un entraînement publié, un nouvel objet `TransitionPreferenceModel` recharge le fichier JSON et conserve `published=true`, le même `model_id` et les `3` stratégies comptées.
- **Vérification** : backend **8 tests** OK ; aucun changement de la suite frontend (**24 fichiers / 132 tests**, typecheck/build déjà verts après la même tranche de code).

### 29/11/2026 (Suite 22) — Nettoyage du dataset local de test

- **Correction de l’état local** : suppression ciblée des quatre fixtures ajoutées avant l’isolation des tests (`good-1`, `good-2`, `bad-1`, `bad-2`), puis réentraînement à partir du dataset réel restant.
- **Artefact courant** : `176` retours (`23 good`, `153 bad`), `22` stratégies, modèle publié `mixflow.transition-model.v1` avec identifiant `transition-feedback-ab9879fe431c7ab0`.
- **Vérification finale** : frontend **24 fichiers / 132 tests**, typecheck, build, backend **8 tests** et `git diff --check` OK.

### 29/11/2026 (Suite 23) — Évaluation groupée du modèle Python

- **Évaluation** : `TransitionPreferenceModel` calcule désormais une validation croisée `StratifiedGroupKFold` à 5 folds, groupée par `(fromBpm, toBpm, fromDurationSec, toDurationSec)` pour éviter de réutiliser une même paire entre apprentissage et validation.
- **Publication** : le manifeste conserve `cv_roc_auc`, `cv_f1_bad` et `evaluation_folds`; un modèle sans évaluation exploitable reste non publié. L’artefact local courant mesure `ROC-AUC 0.5843`, `F1-bad 0.7519`, `5` folds.
- **Interface** : le panneau diagnostic affiche ces métriques à côté de l’identifiant du modèle actif.
- **Vérification** : frontend **24 fichiers / 132 tests**, typecheck et build OK ; backend **8 tests** OK.

### 29/11/2026 (Suite 24) — Migration des anciens manifestes

- **Compatibilité redémarrage** : si un manifeste existant ne possède pas encore ses métriques d’évaluation, FastAPI recharge le dataset durable, recalcule les folds et réécrit le manifeste avant d’exposer le modèle.
- **Vérification** : backend **8 tests** OK ; le build frontend reste validé après la suite 23.

### 29/11/2026 (Suite 25) — DJ Brain : plan canonique partagé

- **Autorité de décision** : `src` sérialise le plan réellement choisi au format `mixflow.transition-plan.v1` avec ses actions, sa durée, ses points d’entrée/sortie et sa confiance.
- **Renderer Python** : `POST /v1/render-preview` accepte `transition_plan`; Python rend les actions du plan au lieu de recalculer une variante concurrente. Le preview expose `plan_applied=true` et `plan=v1` dans son profil.
- **Compatibilité** : sans plan transmis, le renderer conserve son ancien mode autonome à 32 variantes pour les scripts historiques.
- **Vérification** : frontend **24 fichiers / 133 tests**, typecheck/build OK ; backend **9 tests** OK.

### 30/11/2026 (Suite 26) — Notation DJ multi-axes et innovation

- **Notation** : remplacement de `👍/👎` par `✨ Signature DJ`, `✅ Propre`, `🧪 À développer` et `⛔ À éviter`, avec rétrocompatibilité des anciennes valeurs `good/bad`.
- **Innovation** : ajout d'un second signal explicite (`Réinventée`, `Inspirée`, `Classique`, `Forcée`) et d'une évaluation persistée `quality/timing/energyFlow/innovation`.
- **Apprentissage** : les notes restent converties en cible de sécurité positive/négative, mais les signatures créatives sont pondérées plus fortement sans récompenser les effets forcés.
- **Vérification** : frontend **24 fichiers / 134 tests**, typecheck/build OK ; backend **10 tests** OK.

### 30/11/2026 (Suite 27) — Score d’innovation appris séparément

- **Recherche appliquée** : les systèmes de DJ automatique doivent optimiser simultanément timing, phrases, énergie, sécurité et nouveauté ; la créativité utile suit une zone d'équilibre plutôt qu'un maximum d'effets.
- **Modèle** : ajout d'une régression Ridge parallèle au classifieur qualité/sécurité. `POST /v1/feedback/predict` expose désormais `innovation_score` sans modifier la cible binaire de garde-fou.
- **Compatibilité** : les anciens artefacts restent chargeables ; le score innovation apparaît après un nouvel entraînement avec les évaluations DJ v2.
- **Vérification** : frontend **24 fichiers / 134 tests**, typecheck/build OK ; backend **10 tests** OK.

### 30/11/2026 (Suite 28) — Réparation des fichiers audio refusés par FFmpeg

- **Robustesse preview** : si FastAPI renvoie une erreur de décodage MPEG, le client tente un second envoi après décodage navigateur et ré-encodage temporaire en WAV PCM.
- **Sécurité** : le fallback ne s'active que sur les erreurs `422` de données audio invalides ; les erreurs réseau et les autres erreurs backend restent visibles.
- **Vérification** : frontend **24 fichiers / 134 tests**, typecheck/build OK ; backend **10 tests** OK.

### 30/11/2026 (Suite 29) — Preview IA comme autorité de transition

- **Contrat de décision Python** : lorsque le renderer choisit seul parmi ses 32 variantes, il renvoie maintenant le plan `mixflow.transition-plan.v1` retenu en plus du WAV (`gain`, `EQ`, filtres, écho, tempo et points d'entrée/sortie).
- **Pont frontend** : `AudioIntelligenceClient` valide et expose ce plan dans `AudioIntelligencePreview.transitionPlan`; les réponses anciennes sans ce champ restent acceptées.
- **Architecture cible** : le Preview IA Python devient le seul cerveau AutoMix ; `src` conserve le lecteur Web Audio, le transport et le fallback hors ligne. Après une audition, le plan Python est installé dans `DualDeckEngine` pour la paire courante et remplace la décision locale.
- **Préparation automatique** : lorsque AutoMix est actif et que le navigateur est en ligne, le preview est désormais demandé en arrière-plan pour chaque paire A→B ; le plan reçu est installé avant le déclenchement si le backend répond à temps.
- **Limite volontaire** : le WAV du preview reste une référence d'écoute ; le runtime live applique encore ses courbes Web Audio à partir du plan Python. Une future tranche pourra lire directement le rendu pré-calculé, mais elle ne doit être activée qu'après une QA de synchronisation et de latence.
- **Vérification** : frontend **24 fichiers / 134 tests**, typecheck/build OK ; backend **10 tests** OK.

### 06/12/2026 (Suite 30) — Parité Stems ↔ Duels, verrouillage rythmique et feuille de route Phase 11

- **Moteur Stems & DSP (`backend/app/`)** : time-stretch stéréo haute fidélité (`ffmpeg librubberband` dans `renderer.py`), verrouillage de phase multi-bandes + micro-calage post-stretch (`transition_lab.py`), compatibilité harmonique Camelot (`harmony.py`), `StemPolicyModel` (456 exp.) et `BradleyTerryTasteModel` (32 duels) avec contrainte de bon sens et pénalités `rhythm` / `bass` / `loudness` (`self_play.py`).
- **Exécution Live (`src/` + `backend/app/main.py`)** : pont stems temps réel dans `dualDeckEngine.ts` (compensation d'offset d'entrée, pré-démarrage muet du deck B, glissement doux `playbackRate`, badge `Mix · Stems (Duels)` / `Mix · Secours`), pré-rendu 12 mesures dans `App.tsx`, isolation de l'ancien garde-fou TypeScript `/v1/feedback/predict`, et alignement de `_try_render_stem_preview` sur `_generate_duel_sync` (`allow_tempo_mismatch=True`, `originality=0.0`).
- **Prochaine étape (Phase 11)** : dissection des références `duel_2` et `duel_33`, transitions longues adaptatives (minimum 20 mesures jusqu'à ~1 min 30), verrouillage tempo/phrases sur fenêtre longue, Auto-ordre intelligent (BPM + Camelot + énergie), puis refonte d'un frontend léger 100 % stems backend conservant OPFS/IndexedDB.
- **Vérification** : frontend **24 fichiers / 136 tests** + `tsc --noEmit` OK ; backend **28 tests** OK.

### 08/12/2026 (Suite 31) — Remise au vert post-intégration RIOT & Sons en ligne

- **Correctif TypeScript ([App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx))** : résolution des 4 erreurs `tsc` introduites dans `5030aa1` sur le pilotage autonome RIOT (`engineState.transition?.isActive` au lieu de `.isActive` non-nullable, et `entry.title` / `entry.artist` conformes à `QueueEntry`).
- **Vérification** : `npm run typecheck`, `npm test` (**26 fichiers / 142 tests**), `npm run build` et backend `unittest` (**31 tests**) OK.

### 08/12/2026 (Suite 32) — Phase 11A : dissection `duel_2` & `duel_33` et cahier des charges chiffré

- **Analyse des références ([PHASE11_SPEC_DUEL_REFERENCES.md](file:///c:/Users/MSI/Desktop/music/docs/PHASE11_SPEC_DUEL_REFERENCES.md))** : dissection audio (`44.1 kHz`, enveloppes RMS 2 s pleine bande / basses / médiums, grille rythmique et vecteurs `StemAction`) de `duel_2` et `duel_33` (tous deux gagnés par `B` malgré un score critique inférieur à `A`).
- **Enseignements chiffrés** :
  - Respiration instrumentale sans voix décisive : `a_vocal_out_pos <= 0.35` (`0.312` et `0.125`), `b_vocal_in_pos >= 0.58` (`0.608` et `0.615`), écart pur sans voix `>= 0.25` (`+0.30` et `+0.49`), `vocal_overlap == 0.0`.
  - Relais basse tôt et progressif (`bass_swap_pos` `0.34–0.36`, largeur `3.8–5.0 beats`) découplé du relais drums (`0.27` ou `0.75`), `bass_spike_db <= 1.15 dB`, `clip_fraction == 0.0`.
  - Deux défauts identifiés à corriger en 11A : `grid_evaluated == 0.0` dans `critic.py` sur tempo Afrobeats `2:3` (`~75 BPM` au lieu de `114 BPM`) et chute RMS A → B (`loudness_dev_db` `5.5–7.4 dB`).
- **Suivi** : item `11A — Références duel_2 & duel_33` coché dans [task.md](file:///c:/Users/MSI/Desktop/music/task.md).

### 08/12/2026 (Suite 33) — Phase 11A : transitions longues ≥ 20 mesures, verrouillage long et respiration `duel_2`/`duel_33`

- **Critique rythmique ([critic.py](file:///c:/Users/MSI/Desktop/music/backend/app/critic.py))** : sélection harmonique ancrée sur le kick (`1`, `3:2`, `2:3`, `1:2`, `2:1` avec plancher bruit `0.04`) et contrôle de dérive sur 3 zones (`début / milieu / fin`) pour les transitions `>= 24 s`.
- **Fenêtres adaptatives & loudness ([transition_lab.py](file:///c:/Users/MSI/Desktop/music/backend/app/transition_lab.py), [main.py](file:///c:/Users/MSI/Desktop/music/backend/app/main.py), [App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx), [audioIntelligenceClient.ts](file:///c:/Users/MSI/Desktop/music/src/audio/ai/audioIntelligenceClient.ts))** : suppression du plafond `16` mesures → budget adaptatif `4..36` mesures (défaut `20` mesures) selon la durée réelle de A et B, stabilisation bi-moitié dans `_relock_local_grid`, maintien du gain d'équilibrage B sur toute la transition + début de queue (`max_boost=1.62`).
- **Phrases & respiration vocale ([stem_mix.py](file:///c:/Users/MSI/Desktop/music/backend/app/stem_mix.py), [self_play.py](file:///c:/Users/MSI/Desktop/music/backend/app/self_play.py))** : calage des relais sur frontières 4/8 temps pour `>= 16` mesures, tolérance et récompense de la zone de respiration instrumentale (`a_vocal_out <= 0.38`, `b_vocal_in >= 0.56`, écart `>= 0.22`) et du relais basse/drums échelonné.
- **Vérification** : `npm run typecheck`, `npm test` (**26 fichiers / 142 tests**), `npm run build` et backend `unittest` (**34 tests**) OK.

### 08/12/2026 (Suite 34) — Phase 11A : Scoring Auto-ordre intelligent (BPM + Camelot + énergie)

- **Scoring unifié ([harmony.ts](file:///c:/Users/MSI/Desktop/music/src/audio/engine/mir/harmony.ts), [queueOrder.ts](file:///c:/Users/MSI/Desktop/music/src/audio/queueOrder.ts), [autoMixBot.ts](file:///c:/Users/MSI/Desktop/music/src/audio/autoMixBot.ts))** : ajout de `foldedBpmDiffRatio`, `scorePairCompatibility` (`BPM 45 %` avec repliement d’octave `1x/2x/0.5x` et palier `±6 % / ±10 %`, `Camelot 35 %`, `énergie 20 %` avec prime montée douce, malus `fallback`) et `computeSmartOrderAverageScore`. Déduplication de `foldedBpmRatio` dans `queueOrder.ts`.
- **Intégration UI ([App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx))** : `handleSortHarmonic` transmet désormais énergie, confiance et provenance MIR, préserve la piste en cours (`anchorIndex`) et affiche la compatibilité moyenne calculée.
- **Vérification** : `npm run typecheck`, `npm test` (**26 fichiers / 143 tests**), `npm run build` OK (`task.md` Phase 11A entièrement cochée).

### 08/12/2026 (Suite 35) — Phase 11B : toggle Auto-ordre & pré-calcul anticipé `B → C`

- **Auto-ordre activable ([playbackPrefs.ts](file:///c:/Users/MSI/Desktop/music/src/storage/playbackPrefs.ts), [PlaylistView.tsx](file:///c:/Users/MSI/Desktop/music/src/components/PlaylistView.tsx), [App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx))** : persistance de `autoOrder` dans `localStorage`, bouton toggle `✨ Auto-ordre ON / OFF` (`aria-pressed`), tri automatique à l’activation et à l’ajout de pistes, et désactivation propre lors d’un déplacement manuel `↑/↓` pour laisser la priorité à l’utilisateur.
- **Pré-calcul anticipé `A → B` et `B → C` ([dualDeckEngine.ts](file:///c:/Users/MSI/Desktop/music/src/audio/dualDeckEngine.ts), [App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx))** : exposition de `followingIndex` sur `EngineState` (respectant Shuffle/Repeat/Auto-ordre) et factorisation dans `requestStemsBridgeForPair` (`bars: 20, useStems: true`).
- **Vérification** : `npm run typecheck`, `npm test` (**26 fichiers / 144 tests**), `npm run build` OK.

### 08/12/2026 (Suite 36) — Phase 11B : Frontend léger PWA (Option 1 — Stems Python + Crossfade 4 s hors-ligne)

- **Suppression de l’ancien bot 24 stratégies (~213 Ko)** : suppression de `src/audio/engine/ai/` (8 modules), `src/audio/engine/djCommands.ts`, `src/audio/autoMixBot.ts`, `src/audio/ai/backendTransitionGuard.ts` et de leurs 11 fichiers de tests obsolètes, ainsi que des appels `setNextForceSafe` / `setNextLockedStrategy` / `/v1/feedback/predict` dans [App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx).
- **Lecteur léger ([dualDeckEngine.ts](file:///c:/Users/MSI/Desktop/music/src/audio/dualDeckEngine.ts), [transitionFallback.ts](file:///c:/Users/MSI/Desktop/music/src/audio/transitionFallback.ts))** : retrait de ~520 lignes de courbes DSP JS, riser/sub-impact et PLL dans `DualDeckEngine`, remplacés par le chemin unique **Pont WAV Stems Python (`20+` mesures)** avec secours hors-ligne **crossfade égal-puissance pur de 4 s** (`buildFallbackCrossfadePlan`, `computeEqualPowerCrossfade`).
- **Socle MIR PWA conservé** : `mirAnalyzer.worker.ts`, `harmony.ts`, `rhythm.ts`, `energyModel.ts` et OPFS/IndexedDB restent actifs pour garantir `Auto-ordre`, Shuffle et waveform 100 % hors-ligne.
- **Tests & Build** : ajout de [harmonyAndFallback.test.ts](file:///c:/Users/MSI/Desktop/music/src/audio/__tests__/harmonyAndFallback.test.ts), mise à jour de [performanceBudgets.test.ts](file:///c:/Users/MSI/Desktop/music/src/audio/__tests__/performanceBudgets.test.ts) ; `npm run typecheck`, `npm test` (**15 fichiers / 83 tests**) et `npm run build` (`365.99 kB` / `111.57 kB gzip`, `-101.8 kB` brut) OK (`task.md` Phase 11 100 % cochée).

### 08/12/2026 (Suite 37) — Correctif Open-Format (>12 %) & raccord Stems sans coupure

- **Relais non chevauchant pour tempos incompatibles ([transition_lab.py](file:///c:/Users/MSI/Desktop/music/backend/app/transition_lab.py), [stem_mix.py](file:///c:/Users/MSI/Desktop/music/backend/app/stem_mix.py), [self_play.py](file:///c:/Users/MSI/Desktop/music/backend/app/self_play.py), [main.py](file:///c:/Users/MSI/Desktop/music/backend/app/main.py))** : ajout de `tempo_matched` sur `PairWindows` ; quand l’écart de tempo dépasse `±12 %` (au lieu d’étirer `>12 %` ou de superposer 20 mesures à `128 vs 86 BPM` sans calage), la fenêtre est bornée (`<= 4` mesures / `16` temps), `plan["strategy"]` bascule sur `echo_out` avec un relais sec sans recouvrement batterie/basse (`drums_overlap < 0.01`, `bass_overlap < 0.01`), et le garde-fou `rhythm` du beatmatch n’est plus appliqué aux paires `tempo_matched=False`.
- **Alignement de gain et handoff deck sans coupure ([dualDeckEngine.ts](file:///c:/Users/MSI/Desktop/music/src/audio/dualDeckEngine.ts))** : alignement du gain du pont WAV sur `fromTrim -> toTrim` (`recommendedTrimGain`), entrée douce (`0.12 s`) avec mise en pause explicite de `fromDeck.audio` après chevauchement, garde-fou contre les ponts périmés (`durationSec - 2.5`), pré-roll anticipé (`0.35..0.85 s`), synchronisation de `toDeck.trimGain` et attente que `toDeck.state === 'playing'` avant la bascule de sortie (`0.10 s`).
- **Vérification** : [test_stem_mix.py](file:///c:/Users/MSI/Desktop/music/backend/tests/test_stem_mix.py) (`test_incompatible_tempo_pair_uses_non_overlapping_handover`), backend `unittest` (**35 tests OK**), `npm run typecheck`, `npm test` (**15 fichiers / 83 tests**) et `npm run build` (`367.11 kB` / `111.81 kB gzip`) OK.

### 08/12/2026 (Suite 38) — Conservation du `transitionPlan` en cache lookahead & hot-reload serveur local

- **Cache lookahead complet ([App.tsx](file:///c:/Users/MSI/Desktop/music/src/App.tsx))** : `prewarmedBridgesRef` stocke désormais `{ bridge, transitionPlan }` au lieu du seul `StemsBridgePayload` ; lors d’un hit du cache anticipé (`B → C`), `engine.setAuthoritativeAiPlan(cached.transitionPlan, ...)` est bien réappliqué avant `engine.setStemsBridge(cached.bridge)` pour préserver `targetPlaybackRate` à la sortie du pont.
- **Rechargement automatique Python ([start-local-engine.mjs](file:///c:/Users/MSI/Desktop/music/scripts/start-local-engine.mjs))** : ajout de `--reload --reload-dir backend/app` sur `uvicorn` afin que toute modification du moteur backend soit chargée à chaud en local.
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 83 tests**) et `npm run build` (`367.33 kB` / `111.85 kB gzip`) OK.

### 10/12/2026 (Suite 39) — Audit ciblé & Feuille de route Phase 12

- **Audit ciblé (lecture seule)** :
  - *Acquis confirmés* : worker Demucs CUDA persistant avec cache SHA-1 (`stems.py`, `demucs_worker.py`), contrat pont pré-rendu + fallback hors-ligne 4 s (`main.py`, `audioIntelligenceClient.ts`, `transitionFallback.ts`), `TransitionCritic` (`critic.py`), base de tri BPM/Camelot (`queueOrder.ts`) et copilote RIOT (`riotClient.ts`).
  - *Écarts identifiés* : `StemPolicyModel` limité à `Ridge` sur 10 scalaires (`self_play.py`), `StemAction` sans effets créatifs (`stem_mix.py`), plafond `bars <= 36` et `originality=0.0` figé dans `main.py`, sortie `.wav` lourde sur `/v1/render-preview` avec upload complet, et `RIOT` encore câblé sur `:8790` local avec `lockedStrategy`.
- **Nouvelle cible validée (Phase 12 dans [task.md](file:///F:/projet/music/task.md))** :
  - **Cerveau PyTorch à 2 étages** (entraîné sur RTX 3050 4 Go VRAM, inférence **ONNX** en prod) : choix libre des points de coupe sur le morceau complet + lookahead `A → B → C`, durée libre décidée par l’IA (de 4 temps jusqu’à 40–50 s+ en 3 actes), effets stems créatifs et **anti-répétition stricte (max 2 fois)**.
  - **Répartition RIOT / PyTorch** : RIOT gère l’Auto-Queue et l’intention artistique en asynchrone ; PyTorch garde le veto technique et l’exécution audio.
  - **Rapidité & Déploiement en ligne** : envoi ciblé des fenêtres utiles, ponts encodés en **Opus/AAC** avec normalisation LUFS, workers asynchrones + GPU serverless, et repli fluide instantané au *skip*.
  - **Refonte complète Frontend & Nouvelle Interface** : nouvelle UI PWA 100 % autonome sans réglages imposés à l’utilisateur.

### 10/12/2026 (Suite 40) — Phase 12A Étape 1 : Cerveau PyTorch temporel, anti-répétition (max 2×) et 64 mesures

- **Cerveau PyTorch ([stem_policy_nn.py](file:///F:/projet/music/backend/app/stem_policy_nn.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py))** : remplacement de la régression `Ridge` dans `StemPolicyModel` par `StemPolicyNet` (`Conv1D` sur enveloppes temporelles `(8, 32)` des 4 stems de A et B + MLP sur les descripteurs scalaires et le lookahead `C`, sortie bornée sur `StemAction`, sérialisation JSON `mixflow.stem-policy.v2`).
- **Anti-répétition stricte ([self_play.py](file:///F:/projet/music/backend/app/self_play.py), [main.py](file:///F:/projet/music/backend/app/main.py))** : ajout de `transition_signature` et `TransitionHistoryTracker(window=8, max_repeats=2)` branchés dans `search_best_transition` et `_try_render_stem_preview` (`originality=0.35`), bloquant toute signature déjà jouée 2 fois dans la fenêtre récente.
- **Durée libre étendue ([transition_lab.py](file:///F:/projet/music/backend/app/transition_lab.py), [main.py](file:///F:/projet/music/backend/app/main.py))** : plafond de `_resolve_adaptive_bars` et `/v1/render-preview` relevé de `36` à `64` mesures.
- **Vérification** : [test_self_play.py](file:///F:/projet/music/backend/tests/test_self_play.py) (+3 tests), backend `unittest` (**38 tests OK**), `npm run typecheck` et `npm test` (**15 fichiers / 83 tests OK**).

### 10/12/2026 (Suite 41) — Phase 12A Étape 2 : Primitives FX créatives & Radar structurel Étage 1

- **Primitives FX sur stems ([stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py))** : extension de `StemAction` et `StemPlan` avec `a_hpf_sweep`, `a_echo_throw`, `b_lpf_intro` et `loop_a_beats` (2 ou 4 temps), appliqués directement dans `mix_stems` (`_apply_progressive_filter`, `_apply_echo_throw`, `_apply_tail_loop`), explorés par `search_best_transition` et inclus dans `transition_signature` pour l’anti-répétition.
- **Radar Étage 1 ([transition_lab.py](file:///F:/projet/music/backend/app/transition_lab.py))** : ajout de `select_structural_exit_a` pour scorer les fenêtres candidates de A en évitant de couper juste avant un climax imminent et en écartant les outros mortes.
- **Vérification** : [test_stem_mix.py](file:///F:/projet/music/backend/tests/test_stem_mix.py) (+2 tests), backend `unittest` (**40 tests OK**), `npm run typecheck` et `npm test` (**15 fichiers / 83 tests OK**).

### 10/12/2026 (Suite 42) — Phase 12A Étape 3 : Répartition propre RIOT (Intention) ↔ PyTorch (Exécution & Veto)

- **Intention artistique RIOT ([riotClient.ts](file:///F:/projet/music/src/audio/ai/riotClient.ts), [audioIntelligenceClient.ts](file:///F:/projet/music/src/audio/ai/audioIntelligenceClient.ts), [App.tsx](file:///F:/projet/music/src/App.tsx))** : ajout de `normalizeRiotIntent` (`auto | keep_momentum | build_peak | breathe_contrast | surprise_switch`) ; `requestStemsBridgeForPair` transmet désormais l’intention de la directive RIOT au backend sans verrouiller la technique (`lockedStrategy`), et RIOT reste non bloquant s’il est hors-ligne.
- **Veto technique PyTorch/Critic ([main.py](file:///F:/projet/music/backend/app/main.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py))** : `/v1/render-preview` et `search_best_transition` acceptent `intent` comme pondération légère d’exploration/contraste sans jamais contourner `TransitionCritic` ni l’anti-répétition (`max_repeats=2`).
- **Vérification** : [riotClient.test.ts](file:///F:/projet/music/src/audio/__tests__/riotClient.test.ts) (+1 test), [test_self_play.py](file:///F:/projet/music/backend/tests/test_self_play.py) (+1 test) ; `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et backend `unittest` (**41 tests OK**). Phase **12A** 100 % cochée dans [task.md](file:///F:/projet/music/task.md).

### 10/12/2026 (Suite 43) — Phase 12B Étape 4 : Encodage Opus des ponts, limiteur doux, sémaphore et export ONNX

- **Encodage Opus & Concurrence ([main.py](file:///F:/projet/music/backend/app/main.py), [audioIntelligenceClient.ts](file:///F:/projet/music/src/audio/ai/audioIntelligenceClient.ts), [App.tsx](file:///F:/projet/music/src/App.tsx))** : `/v1/render-preview` supporte `output_format=opus` (`_transcode_to_opus` via `ffmpeg libopus 128k`, repli `.wav`), `get_preview` sert `.webm` (`audio/webm`), `_prune_old_previews` purge `*.wav` et `*.webm`, et `RENDER_SEMAPHORE = asyncio.Semaphore(2)` protège les rendus parallèles. La PWA demande `opus` automatiquement si `canPlayType('audio/webm; codecs="opus"')` est actif.
- **Limiteur doux & Export ONNX ([transition_lab.py](file:///F:/projet/music/backend/app/transition_lab.py), [stem_policy_nn.py](file:///F:/projet/music/backend/app/stem_policy_nn.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py))** : `finalize` applique une compression `tanh` douce au-dessus de `0.88` sans clipping (`<= 0.98`), et `StemPolicyModel.export_onnx` prépare le graphe ONNX pour la future prod.
- **Vérification** : [test_audio_pipeline.py](file:///F:/projet/music/backend/tests/test_audio_pipeline.py) (+1 test), [test_stem_mix.py](file:///F:/projet/music/backend/tests/test_stem_mix.py) (+1 test) ; `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et backend `unittest` (**43 tests OK**).

### 10/12/2026 (Suite 44) — Phase 12C Étape 5 : Refonte Dark Studio & Interface PWA 100 % autonome

- **Direction artistique Dark Studio ([styles.css](file:///F:/projet/music/src/styles.css))** : refonte de la palette (`#07080d` OLED, surfaces verre dépoli `backdrop-filter: blur(18px)`, accents cyan `#22d3ee` / émeraude `#10b981`) et tiroir dédié `.studio-lab-drawer`.
- **Lecteur épuré & autonome ([DeckPlayer.tsx](file:///F:/projet/music/src/components/DeckPlayer.tsx), [App.tsx](file:///F:/projet/music/src/App.tsx))** : rangement des outils avancés (`⚔️ Duel A/B`, `🩺 Diagnostic`) dans le tiroir repliable `🧪 Studio Lab` pour garder le lecteur principal centré sur l’écoute, les transitions IA (`✨ Écouter la transition`) et la file d’attente, sans réglages techniques imposés.
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et `npm run build` (`368.25 kB` / `112.24 kB gzip`) OK ; `12C` cochée dans [task.md](file:///F:/projet/music/task.md).

### 10/12/2026 (Suite 45) — Correctif pré-calcul anticipé `B → C` & accélération stems

- **Cause racine corrigée ([App.tsx](file:///F:/projet/music/src/App.tsx))** : `engineState.stemsBridgeReady` et `riotDirectives` dans les dépendances du `useEffect` provoquaient un `controller.abort()` immédiat dès que `A → B` devenait prêt, annulant le pré-calcul anticipé `B → C`. Isolation via `riotDirectivesRef`, retrait de `stemsBridgeReady` des dépendances et `lookaheadControllerRef` dédié pour `B → C`.
- **Accélération recherche stems ([main.py](file:///F:/projet/music/backend/app/main.py))** : passage de `12` à `6` candidats évalués dans `_try_render_stem_preview` (2× plus rapide sur CPU tout en conservant `htdemucs` sur CUDA).
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et backend `unittest` (**43 tests OK**).

### 10/12/2026 (Suite 46) — Suppression du tic de passation, alignement barre de secondes et qualité duels/mix

- **Handoff sans tic ([dualDeckEngine.ts](file:///F:/projet/music/src/audio/dualDeckEngine.ts), [App.tsx](file:///F:/projet/music/src/App.tsx))** : utilisation du `.wav` PCM sans padding Opus sur le serveur local (`isLocalEngine`), pré-démarrage et recalage précis de `toDeck` (`preRollSec = 0.6..1.4 s`), fondu doux `0.35 s` et délai de garde `0.40 s` avant arrêt du buffer pour éliminer le clic numérique.
- **Barre de secondes alignée ([dualDeckEngine.ts](file:///F:/projet/music/src/audio/dualDeckEngine.ts))** : `toSnapshot` calcule désormais `startASec + elapsed` en continu pendant la lecture du pont stems (avec throttling UI `100 ms`), évitant le gel du compteur pendant la transition.
- **Clarté harmonique & Duels contrastés ([stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py), [main.py](file:///F:/projet/music/backend/app/main.py))** : creusement progressif à `240 Hz` sur `other` de A lors des fondus longs et génération de duels (`_generate_duel_sync`) avec `originality=0.55` opposant les 2 meilleures signatures distinctes.
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et backend `unittest` (**43 tests OK**).

### 10/12/2026 (Suite 47) — Zéro double voix, relais batterie serré & vote négatif « Je n'aime pas »

- **Zéro double voix & relais batterie ([stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py))** : règle dure forçant la sortie vocale de A avant l’entrée de B (`a_out <= b_in`, avec `a_echo_throw >= 0.40` si coupure anticipée et resserrage de rampe si `overlap > 0.035`), et bornage du chevauchement batterie (`<= 4` temps) et basse (`<= 3` temps) sur transitions longues pour éviter la dérive rythmique.
- **Vote négatif Duels A/B ([schemas.py](file:///F:/projet/music/backend/app/schemas.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py), [audioIntelligenceClient.ts](file:///F:/projet/music/src/audio/ai/audioIntelligenceClient.ts), [DeckPlayer.tsx](file:///F:/projet/music/src/components/DeckPlayer.tsx), [App.tsx](file:///F:/projet/music/src/App.tsx))** : ajout du choix `neither` (« 👎 Je n’aime pas ») pénalisant les deux versions dans `BradleyTerryTasteModel` par rapport à un profil propre et relançant immédiatement un nouveau duel.
- **Vérification** : [test_stem_mix.py](file:///F:/projet/music/backend/tests/test_stem_mix.py) (+1 test), [test_self_play.py](file:///F:/projet/music/backend/tests/test_self_play.py) (+1 test) ; `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et backend `unittest` (**45 tests OK**).

### 10/12/2026 (Suite 48) — Sélection multiple lors de la création de playlist et ajout/suppression par lot

- **Création de playlist multi-pistes ([PlaylistView.tsx](file:///F:/projet/music/src/components/PlaylistView.tsx), [App.tsx](file:///F:/projet/music/src/App.tsx), [styles.css](file:///F:/projet/music/src/styles.css))** : ajout du sélecteur à cases à cocher (`Tout cocher / Tout décocher`) directement dans le panneau `+ Playlist` pour inclure plusieurs morceaux dès la création (`handleCreatePlaylist(name, initialAssetIds)`).
- **Ajout par lot depuis la sélection ([PlaylistView.tsx](file:///F:/projet/music/src/components/PlaylistView.tsx), [App.tsx](file:///F:/projet/music/src/App.tsx))** : ajout de `handleAddTracksToPlaylist` et du menu `+ Ajouter à playlist (N)…` dans la barre de sélection multiple (en complément de `Retirer de la playlist (N)` et `🗑 Supprimer (N)`).
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et `npm run build` (`371.67 kB` / `113.06 kB gzip`) OK.

### 10/12/2026 (Suite 49) — Refonte UX/UI fidèle à la maquette Figma Dark Studio

- **Maquette Figma validée** : création de [MixFlow — Refonte UI/UX](https://www.figma.com/design/Bwb446I9vBEFzKYffdxMY7) (écrans Desktop `1440×900`, Mobile Écoute `390×844` et Mobile Sélection multiple `390×844`).
- **Lecteur pur & Paramètres centralisés ([DeckPlayer.tsx](file:///F:/projet/music/src/components/DeckPlayer.tsx), [App.tsx](file:///F:/projet/music/src/App.tsx))** : suppression du jargon technique de l’écran principal (`✨ Mix IA actif`, `✨ Aperçu transition`), regroupement de `📖 Guide`, `⚔️ Duel A/B`, `↓ Exporter` et `QaDiagnosticsPanel` dans `⚙️ Paramètres & Lab`.
- **Bibliothèque & Explorer épurés ([PlaylistView.tsx](file:///F:/projet/music/src/components/PlaylistView.tsx), [styles.css](file:///F:/projet/music/src/styles.css))** : onglets `🎵 Bibliothèque` / `🌐 Explorer`, menu unique `+ Ajouter` (fichiers, dossier, Pack Démo, import M3U/JSON), bouton unique `✨ Ordre IA`, menu `⋯` par piste, et barre de navigation mobile fixe en bas (`🎧 Écoute` · `🎵 Biblio` · `🌐 Explorer`).
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et `npm run build` (`372.17 kB` / `113.23 kB gzip`) OK.

### 10/12/2026 (Suite 50) — Archive v1, duels à durée libre & apprentissage PyTorch en direct

- **Table rase v1 (`backend/data/models/archive_v1/`)** : archivage des 456 anciennes expériences, 47 anciens duels, `stem_policy.json` et `taste_model.json` pour repartir sur le nouveau moteur sans biais hérité.
- **Duels à durée libre & apprentissage direct ([main.py](file:///F:/projet/music/backend/app/main.py), [audioIntelligenceClient.ts](file:///F:/projet/music/src/audio/ai/audioIntelligenceClient.ts), [App.tsx](file:///F:/projet/music/src/App.tsx))** : `/v1/duels/generate` accepte `bars=0` (défaut client) pour laisser l’IA explorer librement entre `8` et `24` mesures (`_pick_free_duel_bars`), et `/v1/duels/vote` enregistre désormais l’expérience gagnante (`record_experience` + enveloppes temporelles) pour entraîner `StemPolicyModel` (PyTorch) dès que `>= 4` duels sont votés.
- **Vérification** : `npm run typecheck`, `npm test` (**15 fichiers / 84 tests OK**) et backend `unittest` (**45 tests OK**).

### 10/12/2026 (Suite 51) — Garde-fou rythmique automatique (anti-dérive sur transitions longues)

- **Protection contre la dérive rythmique ([self_play.py](file:///F:/projet/music/backend/app/self_play.py), [main.py](file:///F:/projet/music/backend/app/main.py))** : renforcement de la pénalité quand `rhythm < 0.30`, ajout systématique d’un candidat « relais batterie serré » (`drums_swap_width=2.0`, `bass_swap_width=2.0`) dans `search_best_transition`, et repli automatique vers `8` mesures propres dans `_try_render_stem_preview` et `_generate_duel_sync` si une fenêtre longue (`>= 48` temps) garde `rhythm < 0.45`.
- **Vérification** : [test_self_play.py](file:///F:/projet/music/backend/tests/test_self_play.py) (+1 test) et backend `unittest` (**46 tests OK**).

### 10/12/2026 (Suite 52) — Cerveau PyTorch à 12 outils complets (stems + FX libres)

- **12 sorties directement pilotées par PyTorch ([stem_policy_nn.py](file:///F:/projet/music/backend/app/stem_policy_nn.py), [stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py))** : passage de `ACTION_DIM=8` à `ACTION_DIM=12` intégrant les 4 primitives FX (`a_hpf_sweep`, `a_echo_throw`, `b_lpf_intro`, `loop_a_beats`) dans la sortie de `StemPolicyNet`, `to_full_vector()`, et `record_experience` (avec rétro-compatibilité 8→12 dans `fit`), ainsi qu’une exploration large et libre sur tout le spectre des 12 outils dans `search_best_transition`.
- **Vérification** : [test_self_play.py](file:///F:/projet/music/backend/tests/test_self_play.py) (+1 test) et backend `unittest` (**47 tests OK**).

### 10/12/2026 (Suite 53) — Liberté vocale sans biais & propositions de maintien tardif / tuilage

- **Suppression du biais de coupe précoce ([self_play.py](file:///F:/projet/music/backend/app/self_play.py), [stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py))** : neutralisation de `_duel_reference_alignment` et suppression de `breath_bonus` pour ne plus forcer la coupure précoce de A ni créer de trou instrumental avant l'entrée vocale de B ; déblocage du tuilage vocal contrôlé (`<= 8` temps) dans `mix_stems`.
- **Propositions libres dans l'espace des 12 outils ([self_play.py](file:///F:/projet/music/backend/app/self_play.py))** : ajout dans `search_best_transition` de propositions non imposées pour maintenir A tardivement sur l'intro de B (`a_vocal_out_pos >= 0.78`, `b_vocal_in_pos >= 0.82`) ou tenter un léger tuilage vocal contrôlé (`a_vocal_out_pos=0.68`, `b_vocal_in_pos=0.58`).
- **Vérification** : backend `unittest discover -s tests -v` (**47 tests OK**).

### 11/12/2026 (Suite 54) — Audit & déblocage P0/P1/P2 du pipeline IA et DSP

- **P0 — Libération des 12 outils & vérité Critique ([stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py), [self_play.py](file:///F:/projet/music/backend/app/self_play.py), [critic.py](file:///F:/projet/music/backend/app/critic.py))** : élargissement de `drums_swap_width` / `bass_swap_width` à `[0.5, 8.0]` / `[0.5, 6.0]`, respect de `StemAction` + 4 FX même quand `not tempo_matched` (relais séquentiel strict sans superposition), passage de `search_best_transition` et `extract_outcome_features` à 12 outils (`18` descripteurs avec rétro-compatibilité 14→18 et prise en compte de `"tie"`), et plafonnement de `rhythm` à `0.65` quand `grid_evaluated == 0.0`.
- **P1 — Correctifs audio FX & seuils BPM ([stem_mix.py](file:///F:/projet/music/backend/app/stem_mix.py), [transition_lab.py](file:///F:/projet/music/backend/app/transition_lab.py))** : filtrage `sosfiltfilt` à phase nulle (suppression du filtrage en peigne), écho déclenché après `a_vocal_out_beat`, boucle calée au temps avec crossfade `5 ms`, déblocage de `bars=2` (`8` temps) dans `_resolve_adaptive_bars`, et seuil `MAX_RATE_DEVIATION = 0.08` unifié.
- **P2 — Cohérence historique & durée ([main.py](file:///F:/projet/music/backend/app/main.py))** : enregistrement de `stem_history_tracker` après filtrage `clean[0]`, `actual_bars` autorisé dès `2` mesures, et durée des duels choisie par `_choose_brain_duel_bars`.
- **Vérification** : backend `unittest` (**48 tests OK** sur P0/P1, **24/24** ciblés sur P2).

### 16/12/2026 (Jalons M0 & M1) — Migration NVMe, Socle Stabilisé, Critic 0.42 & Garde-fou 21D

- **M0 (`257cba8`) — Migration NVMe `D:\projet\music` & Sobriété PC (`MOD-01`, `MOD-09`)** : copie du dépôt actif hors cache WAV 30,79 Go sur SSD NVMe `D:\`, ajout de `httpx2==2.16.2` et retrait de `transformers` dans [backend/requirements.txt](file:///D:/projet/music/backend/requirements.txt), purge des caches `pip` / `uv` / `huggingface` (`+5 Go` sur `C:\`), verrou batterie dans [setup-nightly-selfplay.ps1](file:///D:/projet/music/scripts/setup-nightly-selfplay.ps1), exclusion watcher Chokidar dans [vite.config.ts](file:///D:/projet/music/vite.config.ts), plafonnement `OMP/MKL/OPENBLAS/NUMEXPR=4` et `--reload` limité à `--dev` dans [start-local-engine.mjs](file:///D:/projet/music/scripts/start-local-engine.mjs) / `.ps1`.
- **M1 — Intégration des 14 fichiers en cours + Correctifs critiques (`MOD-02`, `MOD-03a`, `MOD-11` 21D)** :
  - **Grille unique & gain croisé non-mutant ([transition_lab.py](file:///D:/projet/music/backend/app/transition_lab.py), [main.py](file:///D:/projet/music/backend/app/main.py))** : extraction de `analyze_pair_grid` (`PairGridProbe`) + `build_pair_windows(..., apply_cross_gain=False)` supprimant les doubles/triples `prepare_pair`, ajout de `apply_cross_gain_to_stems` / `apply_cross_gain_to_pair`, correction du repli court `bars=8` (`_try_render_stem_preview`), restauration réelle de `transition_beats` dans `_pop_pending_duel`, et sémaphore moteur unifié `ENGINE_SEMAPHORE(1)` (`MIXFLOW_MAX_CONCURRENT_JOBS`) sur `/v1/render-preview` et `/v1/duels/generate`.
  - **Fermeture faille Critic `0.65` ([critic.py](file:///D:/projet/music/backend/app/critic.py))** : abaissement du plafond `grid_evaluated == 0.0` à `0.42` et contrôle explicite `grid_evaluated == 1.0` sur ponts beatmatchés `>= 16` temps.
  - **Garde-fou `21D` & Durcissements QA/Sécurité ([schemas.py](file:///D:/projet/music/backend/app/schemas.py), [self_play.py](file:///D:/projet/music/backend/app/self_play.py), [main.py](file:///D:/projet/music/backend/app/main.py))** : validation stricte `21D` finie sur `DuelGenerateResponse`, `DuelVoteRequest`, `record_duel` et fallback stéréo (tout en conservant le padding lecture `BradleyTerryTasteModel` sur anciens JSONL), handler `RequestValidationError` retournant HTTP `422` sur `NaN`/`Infinity`, verrou `PENDING_DUELS_LOCK` + écriture atomique sur `pending_duels.json`, `except BaseException` sur `_save_upload_to_temp` et isolation du repli `8` mesures dans `_generate_duel_sync`.
- **Vérification** : `npm run typecheck` (`0` erreur), `npm test` (**15 fichiers / 84 tests** en `3.01 s`), `npm run build` (**`115.96 kB` gzip** en `1.22 s`) et `unittest` (`MIXFLOW_SLOW=1`, **63 tests OK** en `141.98 s`).

### 16/12/2026 (Jalons M1b & M2 Code) — Performance ÷4–6, Sobriété PC, 5 Archétypes & Duels Qualité DJ

- **M1b (`0127524`, `580fcaa`, `1d4c75e`, `c45a32b`) — Vitesse, RAM & VRAM** :
  - `fit_grid` vectorisé NumPy (`_coherence_batch`) et `scipy.signal.resample_poly` dans [critic.py](file:///D:/projet/music/backend/app/critic.py).
  - `_stretch_stereo` en pipes RAM `f32le` sans fichiers disque ni clipping 16-bit dans [renderer.py](file:///D:/projet/music/backend/app/renderer.py) avec parallélisation bornée 2×2.
  - Worker Demucs FP16 (`autocast` + `inference_mode` + `shifts=0` + FLAC 24-bit) dans [demucs_worker.py](file:///D:/projet/music/backend/scripts/demucs_worker.py), verrou `_WORKER_LOCK` complet, purge LRU `5 Go`, timer inactivité 5 min et `POST /v1/system/unload-gpu` dans [stems.py](file:///D:/projet/music/backend/app/stems.py) / [main.py](file:///D:/projet/music/backend/app/main.py).
  - Précalcul unique des enveloppes vocales (`plan_stem_transition`, [stem_mix.py](file:///D:/projet/music/backend/app/stem_mix.py)), inférence NumPy/SciPy pure de `StemPolicyNet` sans import `torch` au boot ([stem_policy_nn.py](file:///D:/projet/music/backend/app/stem_policy_nn.py), [self_play.py](file:///D:/projet/music/backend/app/self_play.py)), MIR `11 025 Hz` natif + garde-fou retry `15 Mo` + LRU `3` ponts ([audioAnalyzer.ts](file:///D:/projet/music/src/audio/audioAnalyzer.ts), [audioIntelligenceClient.ts](file:///D:/projet/music/src/audio/ai/audioIntelligenceClient.ts), [App.tsx](file:///D:/projet/music/src/App.tsx)), et gate `MIXFLOW_SLOW=1`.
- **M2 (Code & UI) — 5 Archétypes, Crossover 140 Hz, Pré-filtrage, Tags Duels & Bancs Disjoints** :
  - **5 Archétypes & LR4 `140 Hz` ([stem_mix.py](file:///D:/projet/music/backend/app/stem_mix.py), [self_play.py](file:///D:/projet/music/backend/app/self_play.py))** : `bass_swap` (crossover zéro-phase LR4 `140 Hz` + coupe `a_other=0` sur transition), `drum_relay`, `filter_echo_out`, `loop_riser`, `break_cut`, invariants durs, pré-filtrage `StemPlan` Top 4–6 diversifié (`max_render=6`), 3 archétypes sobres dès `risk == 0`, libération RAM de `cand.mix` hors Top 2/sains avec garde-fou `_ensure_candidate_mix` dans [main.py](file:///D:/projet/music/backend/app/main.py).
  - **Critic & Carrure ([critic.py](file:///D:/projet/music/backend/app/critic.py), [transition_lab.py](file:///D:/projet/music/backend/app/transition_lab.py), [calibrate_critic.py](file:///D:/projet/music/backend/scripts/calibrate_critic.py))** : axes `other_clash_db` (`300–3500 Hz` à 22,05 kHz) et `hf_artefact_ratio` (`10–16 kHz` à 44,1 kHz) ; détection carrure 4/8 mesures basse/kick dans `_find_groove_bar_entry`.
  - **Archivage, Tags `reason_tags`, Raccourcis `1/2/3/4` & Bancs SHA-256 ([schemas.py](file:///D:/projet/music/backend/app/schemas.py), [duel_banks.py](file:///D:/projet/music/backend/app/duel_banks.py), [split_duel_banks.py](file:///D:/projet/music/backend/scripts/split_duel_banks.py), [DeckPlayer.tsx](file:///D:/projet/music/src/components/DeckPlayer.tsx), [keyboardShortcuts.ts](file:///D:/projet/music/src/utils/keyboardShortcuts.ts), [App.tsx](file:///D:/projet/music/src/App.tsx))** : archivage des 20 duels historiques dans `archive_v2_pre_archetypes.jsonl`, badges archétypes + 9 tags en 1 clic, raccourcis `1/2/3/4` (AZERTY `Digit1..4` inclus), pré-rendu fluide du duel suivant et split SHA-256 sans titre commun (`<= 20%` paire/artiste).
- **Vérification** : `npm run typecheck` (`0` erreur), `npm test` (**15 fichiers / 89 tests** en `2.57 s`), `npm run build` (**`117.87 kB` gzip** en `1.19 s`), suite rapide Python (**86 tests** en `13.40 s`, `16` skippés) et suite complète `MIXFLOW_SLOW=1` (**86/86 tests OK** en `77.28 s`).
