# MixFlow — plan d’exécution pour Gemini

> Document à donner tel quel à Gemini. L’objectif est de transformer MixFlow en moteur de DJ automatique capable de choisir le meilleur extrait sortant, le meilleur point d’entrée, la stratégie, la durée et les effets, tout en évitant les collisions vocales.

## 0. Contexte actuel du projet

Le dépôt possède déjà une base importante. Ne pas repartir de zéro et ne pas réécrire le moteur existant sans preuve de nécessité.

- React + TypeScript + Vite, application offline-first.
- Web Audio API avec double deck dans `src/audio/dualDeckEngine.ts`.
- Analyse MIR dans `src/audio/engine/mir/` : BPM, beats, mesures, phrases, sections, voix, énergie, loudness et tonalité.
- Décision dans `src/audio/engine/ai/`.
- DSP dans `src/audio/engine/dsp/`.
- Persistance OPFS/IndexedDB.
- Version actuelle documentée : Studio DJ procédural v9, 24 stratégies, build OK, 95 tests verts selon `progression.md`.
- La détection vocale, le scoring, les recettes créatives, la mémoire anti-répétition et le beat matching existent déjà partiellement.

Avant toute modification, lire :

1. `task.md`
2. `progression.md`
3. `docs/AUTOMIX_ENGINE_ARCHITECTURE.md`
4. `src/audio/dualDeckEngine.ts`
5. `src/audio/engine/types.ts`
6. `src/audio/engine/ai/decisionEngine.ts`
7. `src/audio/engine/ai/transitionCurves.ts`
8. `src/audio/engine/mir/structure.ts`
9. `src/audio/engine/mir/vocalDetector.ts`

## 1. Règles absolues

- Ne pas commencer par une IA entraînée.
- Ne pas supprimer les stratégies existantes.
- Ne pas introduire de hasard non reproductible : utiliser une seed ou un contexte déterministe.
- Ne jamais dépasser ±6 % de correction de tempo par deck.
- Ne jamais laisser deux voix principales jouer ensemble sans stratégie explicitement prévue.
- Ne jamais planifier un point d’entrée ou de sortie hors des limites du fichier.
- Ne jamais programmer une transition avant que le deck entrant soit préchargé et seekable.
- Conserver un fallback sûr : transition EQ/crossfade, puis lecture séquentielle si le plan échoue.
- Ne pas modifier OPFS, IndexedDB, Workers ou les contrats publics sans test de non-régression.
- Après chaque étape : `npm run typecheck`, `npm test`, puis mise à jour de `progression.md`.
- Chaque étape doit produire soit un test, soit une mesure, soit une vérification manuelle documentée.

## 2. Objectif fonctionnel final

Pour chaque paire de morceaux A → B, le moteur doit répondre à cette question :

> Quel passage de A dois-je quitter, quel passage de B dois-je introduire, quand dois-je commencer, quelle technique dois-je utiliser, pendant combien de mesures, avec quels effets et quels réglages, pour obtenir une transition musicale, rythmique, créative et sans collision vocale ?

La réponse doit être un plan explicite et exécutable, pas seulement un nom de stratégie.

Exemple cible :

```ts
{
  fromTrackId: 'track-a',
  toTrackId: 'track-b',
  outgoingStartSec: 142.4,
  outgoingEndSec: 150.4,
  incomingStartSec: 16.0,
  incomingEndSec: 24.0,
  startAtSec: 142.4,
  durationSec: 32,
  bars: 16,
  strategy: 'sub_swap_sculpt',
  targetPlaybackRate: 1.018,
  pitchLock: true,
  vocalCollisionProbability: 0.08,
  effects: {
    fromEqLowDb: -8,
    toEqLowDb: 0,
    fromFilterHz: 420,
    toFilterHz: 18000,
    echoSend: 0.18,
    reverbSend: 0.1
  },
  confidence: 0.87,
  reason: 'Phrase instrumentale de B, sortie de A sans voix, tonalité compatible.'
}
```

## 3. Étape 1 — établir le baseline

### Travail

1. Exécuter `npm run typecheck`.
2. Exécuter `npm test`.
3. Exécuter `npm run build`.
4. Lire les tests existants et compter les stratégies réellement déclarées dans `TransitionType`.
5. Vérifier que le dépôt est propre avant de commencer.
6. Ne modifier aucun fichier pendant cette étape.

### Livrable

Ajouter dans `progression.md` : date, nombre de tests, résultat du build et liste des éventuels échecs avant changement.

### Critère d’acceptation

Le baseline est sauvegardé et tout échec préexistant est distingué d’une régression future.

## 4. Étape 2 — formaliser les contrats du DJ Brain

### Fichier principal

`src/audio/engine/types.ts`

### Ajouter ou compléter des types explicites

Créer des contrats proches de ceux-ci, en réutilisant les types existants quand ils couvrent déjà le besoin :

```ts
type VocalActivity = {
  startSec: number;
  endSec: number;
  intensity: number;
  kind: 'lead' | 'backing' | 'rap' | 'spoken' | 'choir';
};

type TransitionCandidate = {
  outgoingStartSec: number;
  outgoingEndSec: number;
  incomingStartSec: number;
  incomingEndSec: number;
  bars: number;
  durationSec: number;
  strategy: TransitionType;
  targetPlaybackRate: number;
  score: TransitionScoreBreakdown;
  vocalCollisionProbability: number;
  explanation: readonly string[];
};

type TransitionPlan = TransitionCandidate & {
  fromTrackId: string;
  toTrackId: string;
  startAtSec: number;
  confidence: number;
  actions: readonly DjAction[];
};

type DjAction =
  | { type: 'set-gain'; deck: DeckId; value: number; atSec: number }
  | { type: 'set-eq'; deck: DeckId; lowDb: number; midDb: number; highDb: number; atSec: number }
  | { type: 'set-filter'; deck: DeckId; mode: 'lowpass' | 'highpass'; hz: number; q: number; atSec: number }
  | { type: 'set-playback-rate'; deck: DeckId; value: number; atSec: number }
  | { type: 'set-echo'; deck: DeckId; send: number; delaySec: number; atSec: number }
  | { type: 'set-reverb'; deck: DeckId; send: number; atSec: number }
  | { type: 'start-loop'; deck: DeckId; startSec: number; endSec: number; atSec: number }
  | { type: 'start-deck'; deck: DeckId; atSec: number }
  | { type: 'cut-deck'; deck: DeckId; atSec: number };
```

Corriger les unions pour ne pas créer de `any`, de champs facultatifs ambigus ou de doublons avec les contrats déjà présents.

### Critères d’acceptation

- Un plan est sérialisable en JSON pour diagnostic.
- Un plan contient toujours : points A/B, durée, mesures, stratégie, tempo cible, risque vocal, score, confiance et explication.
- Les actions sont ordonnées par temps.
- `npm run typecheck` reste vert.

## 5. Étape 3 — construire le modèle de commandes de platine

### Fichiers

- `src/audio/dualDeckEngine.ts`
- éventuellement un nouveau `src/audio/engine/djCommands.ts`
- `src/audio/engine/ai/transitionCurves.ts`

### Commandes à couvrir

Vérifier qu’elles existent au niveau moteur, même si elles ne sont pas encore toutes visibles dans l’UI :

- play, pause, stop, cue et reprise ;
- chargement, préchargement, seek et démarrage à un point précis ;
- gain de deck et crossfader ;
- EQ low/mid/high ;
- filtre low-pass/high-pass avec résonance bornée ;
- playback rate et pitch lock ;
- echo/delay avec feedback borné ;
- reverb send ;
- loop musical quantifié ;
- cut, fade, drop, echo throw, brake/backspin et stutter ;
- arrêt d’urgence qui annule toutes les automatisations en attente.

### Contraintes techniques

- Tous les changements de paramètres doivent être lissés (`setTargetAtTime`, ramp ou équivalent).
- Les valeurs doivent être clampées avant d’atteindre Web Audio.
- Une transition doit pouvoir être annulée sans laisser de gain, filtre, loop ou playback rate actif.
- Un plan doit être exécutable sans dépendre du rendu React.

### Tests

Ajouter des tests purs pour les clamps, l’ordre temporel des actions et l’annulation d’une transition.

## 6. Étape 4 — choisir le meilleur extrait de A et de B

### Fichiers

- `src/audio/engine/mir/structure.ts`
- `src/audio/engine/mir/energyModel.ts`
- `src/audio/engine/mir/vocalDetector.ts`
- nouveau module recommandé : `src/audio/engine/ai/transitionCandidates.ts`

### Génération des candidats sortants A

Ne pas choisir uniquement `mixOutSec`. Générer plusieurs fenêtres candidates autour de :

- fin de phrase musicale ;
- fin de 4, 8 ou 16 mesures ;
- fin d’outro ;
- sortie après baisse d’énergie ;
- sortie après dernière phrase vocale ;
- sortie adaptée à un cut, un echo throw ou un brake.

Exclure les fenêtres trop proches du début, trop proches de la fin, silencieuses sans raison ou situées au milieu d’une phrase vocale importante.

### Génération des candidats entrants B

Générer plusieurs fenêtres autour de :

- `mixInSec` ;
- première phrase instrumentale ;
- pré-drop ;
- drop ou premier downbeat fort ;
- début de chorus ;
- début d’un loop sûr ;
- entrée après une zone de silence.

Ne pas imposer `0:00` comme entrée par défaut lorsqu’un meilleur groove est disponible.

### Alignement

Pour chaque paire A/B :

1. choisir une longueur musicale : 4, 8, 16 ou 32 mesures ;
2. calculer la durée réelle avec le BPM de A et le BPM de B ;
3. proposer octave-folding si nécessaire ;
4. limiter le playback rate de chaque deck à ±6 % ;
5. vérifier que les downbeats et phrases coïncident ;
6. rejeter toute fenêtre hors limites.

### Critères d’acceptation

- Une paire de morceaux produit plusieurs candidats distincts.
- Les candidats sont alignés sur des beats/downbeats, pas seulement sur des secondes arbitraires.
- Les points d’entrée et de sortie sont reproductibles.
- Des tests couvrent intro longue, outro courte, morceau sans voix et morceau vocal du début à la fin.

## 7. Étape 5 — détecter et éviter les collisions vocales

### Objectif

Empêcher deux voix principales de se superposer, sauf si une stratégie volontaire de mashup est explicitement activée.

### Algorithme

Pour chaque candidat :

1. récupérer les fenêtres vocales de A et B ;
2. convertir les fenêtres en temps de lecture pendant la transition ;
3. calculer le recouvrement pondéré par intensité ;
4. distinguer lead vocal, rap, spoken, chœur et backing vocal ;
5. calculer `vocalCollisionProbability` entre 0 et 1 ;
6. produire les fenêtres problématiques dans le diagnostic.

### Règles

- Risque `> 0.62` : rejeter le candidat normal.
- Risque `0.35–0.62` : autoriser seulement EQ/filter/echo/reverb avec réduction de la voix sortante.
- Risque `< 0.35` : beatmatch, EQ ou crossfade autorisés selon le score général.
- Risque élevé mais sortie de A silencieuse : ne pas pénaliser A à tort.
- Risque élevé des deux côtés : essayer d’abord une sortie instrumentale, une intro sans voix, un loop ou un cut.

### Livrables

- Fonction pure testable.
- Explication lisible, par exemple : `Collision refusée : voix lead A 4.2 s + rap B 6.0 s.`
- Tests avec voix en début, voix en fin, voix continues et morceaux instrumentaux.

## 8. Étape 6 — créer un registre de stratégies DJ

### Fichier recommandé

`src/audio/engine/ai/strategyRegistry.ts`

Chaque stratégie doit déclarer :

- son nom ;
- ses préconditions ;
- les types de morceaux adaptés ;
- la longueur minimale/maximale ;
- sa tolérance au risque vocal ;
- ses effets utilisés ;
- son niveau d’énergie ;
- ses paramètres bornés ;
- son score de sécurité ;
- sa fonction qui produit les `DjAction`.

Le registre doit couvrir au minimum les familles suivantes, en réutilisant les 24 stratégies existantes :

- transitions propres : `crossfade`, `eq_transition`, `beatmatch_blend` ;
- énergie : `energy_lift`, `energy_drop`, `riser_drop`, `half_time_drop` ;
- filtres : `filter_sweep`, `wash_out`, `sub_swap_sculpt` ;
- répétitions : `loop_transition`, `stutter_drop`, `rhythmic_gate` ;
- effets : `echo_out`, `echo_freeze_throw`, `reverb_tail` ;
- cuts : `instant_cut`, `backspin_cut`, `vinyl_brake` ;
- sécurité : `intro_skip`, `outro_shorten`, `silence_removal`, `no_transition`.

Ne pas sélectionner une stratégie uniquement parce qu’elle est nouvelle. La créativité doit venir d’un choix adapté au contexte et d’une recette paramétrée, pas d’un effet aléatoire.

## 9. Étape 7 — scorer les candidats

### Fichier

`src/audio/engine/ai/transitionScorer.ts`

Utiliser un score normalisé sur 100. Point de départ recommandé :

| Critère | Poids |
|---|---:|
| Compatibilité BPM / beatgrid | 20 |
| Compatibilité harmonique | 15 |
| Alignement de phrase | 15 |
| Absence de collision vocale | 20 |
| Évolution d’énergie | 10 |
| Qualité de fin de A | 8 |
| Qualité de début de B | 8 |
| Nouveauté par rapport aux dernières transitions | 4 |
| Total | 100 |

Le score de nouveauté ne doit jamais dépasser les contraintes musicales. Une transition risquée ne doit pas gagner uniquement parce qu’elle n’a pas été utilisée récemment.

### Sélection

1. générer les candidats valides ;
2. retirer ceux qui violent une contrainte dure ;
3. calculer le score détaillé ;
4. trier par score ;
5. prendre le meilleur candidat ou un candidat du top 3 si sa différence est inférieure à un seuil défini ;
6. appliquer la mémoire anti-répétition ;
7. produire l’explication finale.

La sélection doit rester déterministe pour un même contexte et une même seed.

## 10. Étape 8 — orchestrer l’exécution dans le double deck

### Fichier

`src/audio/dualDeckEngine.ts`

### Séquence obligatoire

1. Identifier le deck sortant et le deck entrant.
2. Calculer le plan avant le moment de déclenchement.
3. Précharger B au moins 30 secondes avant si possible.
4. Attendre `canplay`/`seeked` avec timeout borné.
5. Positionner B sur `incomingStartSec`.
6. Régler le playback rate initial et vérifier la limite ±6 %.
7. Démarrer B sur un downbeat ou un point quantifié.
8. Exécuter les actions DSP de manière lissée.
9. Surveiller la progression réelle et le risque de dérive.
10. Finaliser A, remettre les effets à zéro et promouvoir B comme deck actif.
11. Préparer le morceau suivant sans interrompre la lecture.

### Annulation et sécurité

Annuler le plan si :

- le fichier B ne peut pas être décodé ;
- le seek dépasse le timeout ;
- le deck A change ;
- l’utilisateur appuie sur stop ou passe manuellement au morceau suivant ;
- une transition est déjà en cours ;
- la position réelle diverge trop de la position planifiée.

Dans tous les cas, revenir à une sortie propre et remettre les gains/effets dans un état connu.

## 11. Étape 9 — exposer les commandes sans rendre l’interface obligatoire

Le cerveau doit fonctionner sans interaction, mais l’interface doit pouvoir afficher et éventuellement forcer :

- stratégie choisie ;
- raison de la décision ;
- durée et nombre de mesures ;
- BPM cible ;
- risque de collision vocale ;
- point de sortie A et point d’entrée B ;
- effet en cours ;
- bouton “transition sûre” ;
- bouton “passer” ;
- bouton “verrouiller cette stratégie” pour la prochaine transition.

Ne pas transformer le premier livrable en console DJ complète. Commencer par un panneau de diagnostic et des overrides minimaux.

## 12. Étape 10 — tests obligatoires

### Tests unitaires

- génération des fenêtres A/B ;
- quantification sur beats, mesures et phrases ;
- calcul du risque vocal ;
- score de chaque critère ;
- clamps BPM, gains, filtres, feedback et durée ;
- mémoire anti-répétition ;
- seed déterministe ;
- fallback lorsque aucun candidat n’est valide.

### Tests d’intégration

Créer des profils synthétiques pour au moins :

1. deux morceaux instrumentaux compatibles ;
2. deux morceaux avec voix continues ;
3. rap en fin de A et rap en début de B ;
4. intro instrumentale longue ;
5. outro très courte ;
6. grand écart BPM ;
7. tonalités incompatibles ;
8. morceau acoustique à forte dynamique ;
9. musique électronique à drop marqué ;
10. fichier court proche des limites.

### Tests de non-régression

Les 24 stratégies actuelles doivent rester générables sans `NaN`, clipping logique, fenêtre négative ni gain hors limites.

## 13. Étape 11 — QA audio manuelle

Utiliser des fichiers réels et noter chaque essai dans un document QA :

- A → B sans voix ;
- vocal → instrumental ;
- rap → rap ;
- pop → pop ;
- afro/amapiano ;
- rock ;
- jazz/acoustique ;
- électronique avec drop ;
- BPM proche ;
- BPM éloigné ;
- intro/outro atypiques.

Pour chaque essai, relever :

- stratégie choisie ;
- points A/B ;
- durée ;
- collision vocale audible ou non ;
- dérive rythmique ;
- clipping ;
- coupure ;
- créativité ;
- note humaine de 1 à 5.

Une transition n’est pas “réussie” parce que le test TypeScript passe : elle doit aussi être écoutable.

## 14. Étape 12 — seulement après validation, préparer l’IA

Ne commencer cette étape qu’après au moins 150 transitions notées, dont au moins 30 négatives, avec les features et la décision sauvegardées.

1. Exporter les features et labels en JSONL.
2. Définir une métrique hors ligne : qualité humaine, collision vocale, dérive, clipping et taux d’acceptation.
3. Entraîner en Python un modèle léger de ranking ou de classification.
4. Comparer le modèle aux règles existantes sur un jeu de test séparé.
5. Convertir vers ONNX uniquement si le modèle améliore réellement le baseline.
6. Exécuter ONNX dans l’application avec fallback déterministe obligatoire.
7. Ne jamais laisser le modèle violer les contraintes du planner.

## 15. Ordre exact des commits recommandé

1. `test: capture DJ brain baseline`
2. `refactor: formalize transition plan contracts`
3. `feat: add safe DJ command layer`
4. `feat: generate outgoing and incoming transition candidates`
5. `feat: score vocal collision windows`
6. `feat: register strategy preconditions and recipes`
7. `feat: select deterministic creative transition plans`
8. `feat: execute scheduled DJ actions on dual decks`
9. `test: cover creative transition scenarios`
10. `docs: add manual DJ transition QA results`

Un commit doit rester petit, compilable et testable. Ne pas mélanger refactor, nouvelle stratégie, UI et IA dans un seul commit.

## 16. Definition of Done

Le travail est terminé uniquement si :

- chaque transition possède un plan explicite ;
- A et B sont sélectionnés sur des points musicaux valides ;
- le BPM reste dans les limites ;
- les collisions vocales sont calculées et évitées ;
- les stratégies sont choisies selon le contexte ;
- la créativité est reproductible et anti-répétitive ;
- les 24 stratégies existantes restent compatibles ;
- stop, skip et erreur décodage annulent proprement toute transition ;
- les tests passent ;
- la QA audio réelle est documentée ;
- l’IA entraînée n’est envisagée qu’après collecte de données suffisante.
