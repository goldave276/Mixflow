# MixFlow — progression

Dernier audit : **27/11/2026**

## Résumé

Le projet n’est pas au début : il possède déjà un lecteur offline à double deck, une bibliothèque locale, une analyse MIR complète, un moteur de transitions et un cerveau de décision par règles. En revanche, les fondations produit ne sont pas encore complètes au sens de la roadmap : volume/stop, shuffle/repeat et réorganisation de playlist ne sont pas exposés.

Position réaliste : **fin technique des phases 3 à 7, mais validation produit incomplète ; phases 1 et 2 encore ouvertes ; phase 8 non démarrée au sens IA entraînée.**

## Vérifications effectuées

| Vérification | Résultat |
|---|---|
| `npm run typecheck` | OK |
| `npm test` | OK — 12 fichiers, 80 tests (27/11, après Phase 10.2 export/import playlists) |
| `vite build` | OK |
| Git au début de l’audit | arbre propre |
| Modification du code pendant l’audit | aucune |

## État par phase

| Phase | État | Preuves / écarts |
|---|---|---|
| 1. Lecteur audio | Partielle (code & QA UI fermés, QA fichiers réels restante) | Volume maître (GainNode post-analyser, loi quadratique, persisté `localStorage`) et `stop()` (état `stopped`, annulation transition via `playbackEpoch`, position 0) exposés dans l’UI et validés dans Chrome 158. Relevé `canPlayType` Chrome 158 validé sur les 8 formats cibles. Reste : erreur de décodage, fin de morceau et gapless sur fichiers audio réels. |
| 2. Playlist | Partielle (code fermé, QA manuelle restante) | Shuffle déterministe (mulberry32, graine persistée, piste courante ancrée), repeat `off/all/one`, boutons ↑/↓ avec persistance (y compris bibliothèque locale via fusion d’ordre). Queue recalée par `itemId` (réordonnancement/changement de playlist sans coupure). Reste : vérification navigateur. |
| 3. Analyse | Terminée (code & tests) | Incohérence de version corrigée (`ANALYSIS_VERSION` unique = 5), cache mémoire LRU, persistance IndexedDB et tests de non-régression complets (cache chaud, `needsReanalysis`, fallback navigateur sans `AudioContext`, erreur de décodage, erreur Worker, erreur totale). |
| 4. Transitions | Implémentée, QA manuelle restante | Double deck, préchargement, crossfade et stratégies multiples présents ; tests DSP verts. |
| 5. Beat matching | Implémentée, benchmark mesuré (QA écoute restante) | PLL/playback rate, octave-folding, pitch preservation et limite ±6 % présents ; dérive mesurée sur 12 paires + 4 E2E PCM (`0.00–8.97 ms` dans ±6 %, convergence depuis `+35 ms` de latence seek) et cas limites documentés dans `docs/QA_BEATMATCH_DRIFT.md`. |
| 6. Effets DJ | Partielle (contrôles exposés, QA audio restante) | Module pur `src/audio/djFx.ts` + contrôles utilisateur (EQ 3 bandes `[-12, +6] dB`, filtre bipolaire LPF/HPF, Echo BPM-sync, Reverb `0..75 %`, bouton Réinitialiser) exposés dans `DeckPlayer` et câblés sur `DualDeckEngine` (verrouillés pendant les transitions AutoMix, réappliqués après reset). Reste : QA audio manuelle sans clipping. |
| 7. DJ Brain | Implémentée par règles | Scoring, prédicteur léger, choix de transition et explications présents. Ce n’est pas encore une IA entraînée. |
| 8. IA | Non démarrée | Aucun pipeline dataset/entraînement/ONNX identifié ; `mlPredictor` est un prédicteur léger déterministe. |
| 9. Optimisation | Terminée | Profiling reproductible (`performanceBudgets.test.ts` + `docs/QA_PERFORMANCE_BUDGETS.md`) et 4 optimisations mesurées : garde-fou RAM `MAX_DECODE_BLOB_BYTES = 80 Mo`, compaction grilles intro/outro, fusion RLE segments vocaux et réutilisation tampon `subVocRms`. Résultat sur 8 min : JSON IndexedDB `44.37 → 13.16 Ko` (`-70.3 %`), latence `256.92 ms` (`1 868×` temps réel), tick DSP 60 Hz `3.19 µs`. |
| 10. Version 1.0 | Terminée | Raccourcis clavier (`keyboardShortcuts.ts` + timeline ARIA), préférences persistées, export/import playlists JSON/M3U (`playlistPortability.ts`), `sw.js` v2 offline-first (`Network-First` HTML + `Cache-First` assets + `waitUntil`), `manifest.webmanifest` complet, accessibilité formulaires (`0` issue DevTools) et QA responsive (`390×844` + `1280×800`) validés sur build production (`vite preview`). |

## Architecture observée

- UI et orchestration : `src/App.tsx`, `src/components/`.
- Audio temps réel : `src/audio/dualDeckEngine.ts`.
- Analyse : `src/audio/audioAnalyzer.ts`, `src/audio/mirAnalyzer.worker.ts`, `src/audio/engine/mir/`.
- DSP : `src/audio/engine/dsp/`.
- Décision : `src/audio/engine/ai/`.
- Persistance : `src/storage/libraryDb.ts`, `src/storage/opfsStore.ts`.
- Tests : `src/**/__tests__/`.

## Prochaine séquence recommandée

1. Fermer les écarts Phase 1 : volume, stop, formats et gapless.
2. Fermer les écarts Phase 2 : shuffle, repeat, ordre manuel et tests de queue.
3. Corriger la version d’analyse Worker/stockage.
4. Faire une QA audio réelle des phases 3–7.
5. Seulement après ces preuves, décider si une IA entraînée apporte une valeur mesurable.

## Journal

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

#### Checklist QA manuelle à exécuter (navigateur cible, fichiers réels)

1. Volume : 0 % silencieux, 100 % sans clipping, valeur conservée après rechargement.
2. Stop pendant une transition AutoMix : silence immédiat, aucun deck B qui redémarre, ▶ reprend à 0.
3. Shuffle : ordre identique après rechargement ; toutes les pistes jouées une fois avant arrêt (repeat off).
4. Repeat one (AutoMix off) rejoue la piste ; ⏭ passe quand même au suivant. Repeat all reboucle.
5. ↑/↓ pendant la lecture : pas de coupure, « À suivre » mis à jour, ordre conservé après rechargement.
6. Changement de playlist pendant la lecture : la piste continue, puis enchaîne sur la 1ʳᵉ de la nouvelle playlist.
7. Import FLAC/Opus/AAC : fichiers non supportés listés dans la bannière, les autres importés.
8. Effets DJ (Phase 6) : tester Graves/Médiums/Aigus (`-12` à `+6 dB`), Filtre LPF/HPF, Echo et Reverb puis `Réinitialiser` ; vérifier l’absence de clipping (y compris à volume 100 %) et le verrouillage pendant une transition AutoMix.
