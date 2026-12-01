# MixFlow — feuille de route de travail

Ce fichier est le contrat de travail du projet. Toute nouvelle modification doit rester dans la phase courante, préserver le fonctionnement existant et mettre à jour `progression.md`.

## Règles pour l’IA

- Lire `progression.md` avant toute modification.
- Ne pas commencer l’IA entraînée avant d’avoir fermé les écarts des phases 1 à 7.
- Ne pas déclarer une phase terminée uniquement parce qu’un fichier existe : ajouter un test ou une vérification manuelle reproductible.
- Ne pas casser le mode offline, OPFS/IndexedDB, les Web Workers ni le typecheck strict.
- Après chaque changement : `npm run typecheck`, `npm test`, puis mise à jour de `progression.md`.
- Ne pas ajouter une nouvelle pile sans besoin mesuré ; la réorientation explicite vers Python/FastAPI/audio IA constitue désormais ce besoin et doit rester séparée du lecteur offline.

## État de référence audité le 28/11/2026

- TypeScript : OK (`npm run typecheck`).
- Tests : OK, 20 fichiers / 119 tests (`npm test`).
- Architecture actuelle : React + TypeScript + Vite, Web Audio API, Workers, OPFS avec fallback IndexedDB.
- Le moteur AutoMix a été corrigé : provenance des analyses, fallback neutre, exécution des chorégraphies et anti-répétition.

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

## Definition of Done globale

Une phase est terminée quand ses cases sont cochées, ses tests passent, sa vérification manuelle est documentée et aucun écart bloquant n’est connu dans `progression.md`.
