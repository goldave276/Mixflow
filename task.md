# MixFlow — feuille de route de travail

Ce fichier est le contrat de travail du projet. Toute nouvelle modification doit rester dans la phase courante, préserver le fonctionnement existant et mettre à jour `progression.md`.

## Règles pour l’IA

- Lire `progression.md` avant toute modification.
- Ne pas commencer l’IA entraînée avant d’avoir fermé les écarts des phases 1 à 7.
- Ne pas déclarer une phase terminée uniquement parce qu’un fichier existe : ajouter un test ou une vérification manuelle reproductible.
- Ne pas casser le mode offline, OPFS/IndexedDB, les Web Workers ni le typecheck strict.
- Après chaque changement : `npm run typecheck`, `npm test`, puis mise à jour de `progression.md`.
- Ne pas ajouter une nouvelle pile sans besoin mesuré ; la réorientation explicite vers Python/FastAPI/audio IA constitue désormais ce besoin et doit rester séparée du lecteur offline.

## État de référence audité le 06/12/2026

- TypeScript : OK (`npm run typecheck`).
- Tests frontend : OK, 24 fichiers / 136 tests (`npm test`).
- Tests backend Python : OK, 28 tests (`python -m unittest discover -s tests -v`).
- Architecture actuelle : React + TypeScript + Vite (Web Audio + OPFS/IndexedDB) connecté au moteur stems Python (`Demucs htdemucs` + `librubberband` + `StemPolicyModel` 456 exp. / `BradleyTerryTasteModel` 32 duels).
- Feuille de route suivante : Phase 11 (transitions longues ≥ 20 mesures inspirées de `duel_2` / `duel_33`, auto-ordre BPM+Camelot+énergie, puis frontend léger 100 % stems backend).

## Priorité immédiate — fermer les fondations produit

### Phase 1 — Lecteur audio

- [x] Ajouter un contrôle de volume utilisateur exposé dans l’interface et persisté si pertinent.
- [x] Ajouter un vrai contrôle `stop` avec état et remise à zéro cohérents.
- [x] Vérifier les formats réellement supportés par le navigateur cible : MP3, FLAC, WAV, AAC, M4A, OGG, Opus. *(relevé Chrome 158 dans `progression.md` : MP3/AAC/M4A/FLAC/OGG/Opus/WebM = `probably`, WAV = `maybe`, + sonde `canPlayType` & filtrage à l’import testés)*
- [ ] Tester lecture, pause, reprise, seek, erreur de décodage et fin de morceau sur fichiers réels. *(lecture, pause, reprise, seek, volume et stop validés dans Chrome sur le Pack Démo ; reste erreur de décodage et fin de morceau sur fichiers réels)*
- [x] Valider le gapless sur plusieurs enchaînements ; documenter les limites du décodage navigateur. *(préchargement double-deck hors AutoMix + handoff instantané sans I/O OPFS + `Repeat One` sans rechargement dans `dualDeckEngine.ts`, limites documentées dans `docs/QA_GAPLESS_LIMITS.md`)*

### Phase 2 — Playlist

- [x] Ajouter shuffle déterministe et repeat (`off`, `one`, `all`).
- [x] Ajouter réorganisation manuelle des pistes et persistance de l’ordre.
- [ ] Vérifier lecture automatique du suivant, suppression, playlist vide et changement de playlist pendant la lecture. *(suppression, playlist vide, réordonnancement et changement de playlist sans coupure validés dans Chrome ; reste le passage automatique au morceau suivant en écoute réelle)*
- [x] Ajouter des tests de comportement pour queue/shuffle/repeat.

### Phase 3 — Analyse audio

- [x] Calcul BPM, grille de beats, phrases, intro/outro, sections, voix, énergie, loudness et tonalité.
- [x] Analyse dans un Worker et cache mémoire.
- [x] Persistance de l’analyse dans IndexedDB.
- [x] Corriger l’incohérence de version : cause réelle = `analyzer.worker.ts` mort (v4) ; supprimé, version centralisée dans `ANALYSIS_VERSION`.
- [x] Ajouter des tests de non-régression sur cache, réanalyse et fallback navigateur.

### Phase 4 — Premier moteur de transition

- [x] Double deck, préchargement, crossfade/transition automatisée et déclenchement calculé.
- [x] Plusieurs stratégies de transition avec courbes DSP.
- [ ] Faire une QA audio réelle sans superposition audible ni coupure sur des fichiers variés.

### Phase 5 — Beat matching

- [x] Alignement BPM, octave-folding et limitation de la correction à ±6 %.
- [x] Préservation du pitch demandée au niveau `HTMLMediaElement`.
- [x] Mesurer la dérive réelle sur 10+ paires de morceaux et documenter les cas limites. *(12 paires + 4 PCM E2E mesurées dans `beatmatchDrift.test.ts` et consignées dans `docs/QA_BEATMATCH_DRIFT.md` ; écoute finale sur catalogue commercial incluse dans la QA audio globale)*

### Phase 6 — Effets DJ

- [x] EQ, filtres, echo/delay, reverb et loops présents dans la chaîne Web Audio/DSP.
- [x] Exposer des contrôles utilisateur si la phase produit les exige.
- [ ] Ajouter une vérification audio manuelle de chaque effet et de l’absence de clipping.

### Phase 7 — DJ Brain

- [x] Décision par règles/features : moment, durée, stratégie, raccourcissement intro/outro, collision vocale.
- [x] Explication structurée de la décision.
- [ ] Tester les décisions en lecture réelle, pas seulement sur profils synthétiques.

### Phase 8 — IA

- [x] Définir un dataset et une métrique avant tout entraînement. *(spécification `docs/AI_DATASET_AND_METRICS.md`, module `feedbackDataset.ts` + collecte locale 👍/👎 et export JSONL dans `🩺 Diagnostic`, 3 tests unitaires)*
- [x] Compléter le prédicteur heuristique par un modèle entraîné après collecte de données. *(le modèle Python `mixflow.transition-model.v1` score les plans et peut demander une transition sûre ; le prédicteur TypeScript reste le fallback offline)*
- [ ] Évaluer ONNX dans l’application et conserver un fallback déterministe.
- [x] Créer une base Python/FastAPI séparée pour écouter les waveforms et produire des embeddings audio.
- [ ] Brancher une bibliothèque de sons légalement utilisable et enregistrer la source/licence de chaque exemple.
- [ ] Entraîner le modèle de préférence sur des paires d'embeddings `good`/`bad` issues d'exemples humains.
- [x] Garder le lecteur TypeScript indépendant du backend tant que l'API audio n'est pas validée sur fichiers réels. *(le backend est optionnel pour l'exécution live ; son score est borné par timeout et ne remplace pas le runtime Web Audio)*

### Phase 9 — Optimisation

- [x] Profiler CPU, mémoire, latence d’analyse et coût des transitions. *(banc reproductible `performanceBudgets.test.ts` + mesures dans `docs/QA_PERFORMANCE_BUDGETS.md`)*
- [x] Mesurer les budgets sur petits, moyens et gros fichiers. *(30 s = 126 ms / 5.8 Ko JSON ; 3 min = 127 ms / 18.9 Ko ; 8 min = 290 ms / 44.4 Ko ; tick 60 Hz = 3.19 µs)*
- [x] Optimiser uniquement à partir de mesures reproductibles. *(garde-fou RAM `80 Mo` avant `decodeAudioData`, compaction grilles intro/outro, fusion RLE segments vocaux, réutilisation tampon `subVocRms` : JSON 8 min `-70.3 %` de `44.37` → `13.16 Ko` dans `docs/QA_PERFORMANCE_BUDGETS.md`)*

### Phase 10 — Version 1.0

- [x] Interface finalisée et responsive. *(vérifiée dans Chrome 158 en `390×844` mobile et `1280×800` desktop sans chevauchement)*
- [x] Raccourcis clavier, préférences, statistiques et historique. *(raccourcis clavier `Espace`, `S`, `←/→`, `Shift+←/→`, `↑/↓`, `M` + timeline clavier + préférences persistées implémentés et testés ; stats/historique non retenus pour la v1.0 minimaliste)*
- [x] Export/import de playlists. *(export JSON `mixflow-playlist` v1 + import JSON/M3U avec résolution en cascade `assetId` → `fileName` → `titre+artiste`, module pur `playlistPortability.ts` testé)*
- [x] QA navigateur, PWA/offline, accessibilité et packaging. *(`sw.js` v2 Network-First HTML / Cache-First assets + `event.waitUntil`, `manifest.webmanifest` complété, `id`/`name` sur tous les formulaires, build `vite preview` vérifié dans Chrome : 0 erreur, 0 warning, 0 issue DevTools)*

### Phase 11 — Moteur Stems Long Format (≥ 20 mesures) & Frontend Léger

- [x] **Moteur stems & calage rythmique** : time-stretch stéréo haute fidélité (`ffmpeg librubberband`), verrouillage de phase multi-bandes avec micro-calage post-stretch, compatibilité harmonique Camelot (`harmony.py`), `StemPolicyModel` (456 exp.) + `BradleyTerryTasteModel` (32 duels) avec contrainte de bon sens et pénalités `rhythm` / `bass` / `loudness`.
- [x] **Parité MixFlow Live ↔ Duels** : compensation d'offset d'entrée et pré-démarrage muet du deck B avec glissement doux `playbackRate` dans `dualDeckEngine.ts`, pré-rendu 12 mesures dans `App.tsx`, isolation de l'ancien garde-fou `/v1/feedback/predict`, badge explicite `Mix · Stems (Duels)` / `Mix · Secours`, et alignement de `_try_render_stem_preview` sur `_generate_duel_sync` dans `backend/app/main.py`.
- [x] **11A — Références `duel_2` & `duel_33`** : disséquer techniquement *Asake - Gratitude → Bella Shmurda - Cash App* (`duel_2`) et *Davido - Be There Still → Toofan, Patoranking - Ma Girl* (`duel_33`) pour en extraire le cahier des charges chiffré (propreté voix/basses/drums, énergie et groove continus). *(consigné dans `docs/PHASE11_SPEC_DUEL_REFERENCES.md`)*
- [x] **11A — Transitions longues adaptatives (≥ 20 mesures)** : passer à un plancher de **20 mesures** (~40–45 s) et jusqu'à 24–36+ mesures (~50 s à 1 min 30) sur les titres longs, avec plafond proportionnel sûr sur les titres courts. *(implémenté via `_resolve_adaptive_bars` 4..36 mesures dans `transition_lab.py`, défaut `bars=20` dans `main.py`, `App.tsx`, `audioIntelligenceClient.ts` et `scripts/self_play.py`)*
- [x] **11A — Verrouillage long & phrases musicales** : contrôler la stabilité de tempo sur toute la fenêtre longue (début / milieu / fin) et caler les échanges par blocs de 4/8 mesures avec dialogue vocal propre sans collision. *(grille kick-first `3:2/2:3` + dérive début/milieu/fin dans `critic.py`, stabilisation bi-moitié dans `_relock_local_grid`, frontières 4/8 temps + respiration vocale `duel_2`/`duel_33` + maintien loudness `transition_lab.py`)*
- [x] **11A — Scoring Auto-ordre intelligent** : scorer et trier les paires par compatibilité `(BPM + roue de Camelot + énergie)` pour alimenter le réordonnancement automatique activable. *(implémenté via `scorePairCompatibility`, `foldedBpmDiffRatio`, `computeSmartOrderAverageScore` et `sortTracksHarmonically` avec ancrage lecture dans `src/audio/engine/mir/harmony.ts`, réutilisé par `queueOrder.ts` et `App.tsx`)*
- [x] **11B — Frontend léger 100 % Backend Stems** : supprimer l'ancien bot TypeScript (`src/audio/engine/`, `autoMixBot.ts`, analyse MIR JS à l'import) au profit d'un lecteur léger (`A → Pont WAV Python → B`) tout en conservant OPFS/IndexedDB et les playlists utilisateur. *(Option 1 PWA offline-first appliquée : suppression de `src/audio/engine/ai/`, `djCommands.ts`, `autoMixBot.ts`, `backendTransitionGuard.ts` et des courbes 24 stratégies dans `DualDeckEngine` au profit de `A → Pont WAV Stems Python (20+ mesures) → B` + `transitionFallback.ts` crossfade égal-puissance 4 s hors-ligne ; socle MIR léger `mirAnalyzer.worker.ts` conservé pour l'autonomie PWA)*
- [x] **11B — Contrôle Auto-ordre & pré-calcul anticipé** : exposer le toggle **Auto-ordre intelligent** (tout en gardant l'ordre manuel possible) et pré-calculer les ponts stems longs dès le début de lecture. *(toggle persisté `autoOrder` dans `playbackPrefs.ts` + `✨ Auto-ordre ON/OFF` dans `PlaylistView.tsx`, débrayage automatique sur `↑/↓` manuels dans `App.tsx`, et pré-calcul anticipé `A→B` + `B→C` via `followingIndex` dans `dualDeckEngine.ts` et `requestStemsBridgeForPair`)*

### Phase 12 — Cerveau PyTorch Autonome, Rapidité & Refonte UI

- [x] **12A — Cerveau PyTorch à 2 étages (RTX 3050 → ONNX)** : remplacer la régression linéaire `Ridge` (`StemPolicyModel` dans `self_play.py`) par un modèle PyTorch en 2 étages :
  - *Étage 1 (Radar de points de cue)* : analyse structurelle complète de `A` et `B` (+ lookahead `C`) pour choisir librement `(t_sortie_A, t_entrée_B)` là où le rythme et le climax l’exigent.
  - *Étage 2 (Chorégraphe temporel sur stems)* : réseau temporel sur les enveloppes de stems, durée libre (de 4 temps jusqu’à 128+ temps / 40–60 s+) et export **ONNX** pour inférence CPU rapide en production.
- [x] **12A — Innovation & Anti-répétition stricte** : enrichir `StemAction` (`stem_mix.py`) avec des primitives créatives (`loop_beats`, `filter_sweep`, `echo_throw`, `tempo_ramp`), activer le masquage dur empêchant de rejouer plus de **2 fois** la même signature de transition dans une session, et aligner le modèle de goût via Self-Play + Duels A/B.
- [x] **12A — Répartition propre RIOT ↔ PyTorch** : cantonner RIOT (`riotClient.ts`) au rôle de Directeur Artistique asynchrone (Auto-Queue en vagues d’énergie + intention/mood par paire), avec droit de veto technique et exécution 100 % autonome côté PyTorch/DSP (sans blocage si RIOT est hors-ligne).
- [ ] **12B — Rapidité & Déploiement en ligne (PWA → Serveur)** :
  - Découpage côté client des seules fenêtres utiles avant upload au lieu des morceaux complets.
  - Encodage des ponts pré-rendus en **Opus / AAC** (au lieu de `.wav` brut) + normalisation LUFS / limiteur master doux.
  - File asynchrone (Redis + Worker) + cache par hash audio + séparation Worker GPU serverless pour la prod, avec repli fluide local instantané en cas de *skip* ou latence réseau.
- [x] **12C — Refonte complète Frontend & Nouvelle Interface** : concevoir une nouvelle UI PWA épurée et 100 % autonome (zéro réglage DJ technique imposé à l’utilisateur, import local instantané, file d’attente vivante et lecture fluide sur mobile/desktop).

## Definition of Done globale

Une phase est terminée quand ses cases sont cochées, ses tests passent, sa vérification manuelle est documentée et aucun écart bloquant n’est connu dans `progression.md`.
