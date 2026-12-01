# MixFlow Audio Intelligence

Ce service est le nouveau point de départ du moteur IA. Il ne choisit pas une
transition dans un catalogue. Il écoute le signal audio, extrait des fenêtres
réelles et produit :

- un résumé acoustique calculé sur la waveform ;
- des caractéristiques par fenêtre de 10 secondes ;
- un embedding appris par `laion/clap-htsat-unfused` quand l'endpoint est
  appelé avec `include_embedding=true` ;
- un stockage d'exemples annotés pour constituer le futur dataset humain.
- un premier modèle entraînable `PairPreferenceModel` qui apprend la
  préférence `good`/`bad` entre deux embeddings ; il est séparé de toute
  recette de transition.
- un modèle `TransitionPreferenceModel` qui apprend directement les feedbacks
  JSONL émis par `src` et réinjecte sa préférence dans le classement des
  candidats du renderer Python.

Le BPM et le beat ne sont pas utilisés comme décision principale ici. Ils
pourront devenir des signaux auxiliaires, mais le modèle d'écoute repose sur le
contenu audio, le timbre, la texture, la dynamique et le contexte temporel.

## Démarrer

```powershell
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 18080
```

Mode recommandé depuis la racine du projet :

```powershell
npm run engine:local
```

Pour entraîner directement le modèle local avec tous les exports présents dans
`Downloads` :

```powershell
cd backend
.venv\Scripts\python.exe -m scripts.train_local_dataset
```

Le script déduplique par identifiant, conserve le dataset fusionné dans
`backend/data/models/` et entraîne le modèle avant le prochain démarrage de
FastAPI.

Les vidéos WhatsApp de démonstration peuvent être analysées comme références
audio sans charger CLAP :

```powershell
.venv\Scripts\python.exe -m scripts.catalog_reference_videos
```

Le catalogue conserve leurs caractéristiques acoustiques. Une vidéo n'est pas
convertie automatiquement en exemple `good` ou `bad` : il faut encore annoter
la technique réellement démontrée pour éviter de contaminer l'apprentissage.

Le script lie FastAPI à `127.0.0.1`, utilise un seul worker et désactive CLAP.
Le moteur local traite les previews et l'entraînement sans consommer la mémoire
d'un service Render. Si la PWA est ouverte depuis Vercel, autorise son origine :

```powershell
npm run engine:local -- -FrontendOrigin https://ton-projet.vercel.app
```

Puis ouvrir `http://127.0.0.1:18080/docs`.

`POST /v1/analyze` accepte MP3, WAV, FLAC, OGG, M4A, AAC et Opus via FFmpeg.
Le premier appel avec `include_embedding=true` télécharge le modèle CLAP depuis
Hugging Face dans le cache local. `POST /v1/examples` conserve les sons et les
annotations dans `backend/data/examples/manifest.jsonl` ; aucun son commercial
n'est livré dans Git.

## Exemples humains attendus

Chaque exemple doit décrire ce que l'humain entend, pas une stratégie imposée :

- `sound` : caractère d'un son ou d'une section (`vocal dense`, `basse sèche`,
  `break instrumental`, `texture aérienne`) ;
- `segment` : rôle local et résultat perçu dans une fenêtre ;
- `transition` : jugement d'une paire réellement écoutée (`good`/`bad`, raison,
  moment de départ, moment d'entrée, collision éventuelle).

Les clés optionnelles `HF_TOKEN` et `FREESOUND_API_KEY` sont prévues dans
`.env.example`. Les fichiers de démonstration doivent rester légalement
utilisables et être référencés par leur source/licence.

## Apprentissage de préférence

Après analyse de deux sons, le client peut envoyer leurs embeddings à
`POST /v1/preferences/train` avec plusieurs exemples `good` et `bad`. Le
modèle concatène les deux représentations, leur distance absolue et leur
produit élément par élément. `POST /v1/preferences/predict` renvoie alors une
probabilité de préférence. Aucun résultat ne sera produit avant d'avoir des
exemples des deux classes : le service ne fabrique pas de vérité artificielle.

Le lecteur possède aussi une action « Entraîner le backend ». En mode
local-first, elle envoie uniquement les enregistrements
`mixflow.transition-feedback.v1` réellement notés dans `src` à l'instance
FastAPI locale via `POST /v1/feedback/train`. Les notes DJ `signature`, `clean`,
`needs_work` et `avoid` sont converties en cible de sécurité positive/négative,
mais leur niveau de qualité et d'innovation est conservé pour pondérer
l'apprentissage. Ce modèle utilise les paramètres
MIR et la décision effectivement jouée (stratégie, durée, déclenchement,
boucle, rate, etc.), pas une liste de transitions préconstruites. Aucun son et
aucun modèle CLAP ne sont chargés pendant cette action.

Le backend déduplique ces retours par identifiant et conserve le dataset
fusionné dans `backend/data/models/transition_feedback_dataset.jsonl` (ignoré
par Git), en plus de sérialiser les coefficients du modèle. `GET
/v1/feedback/status` permet au lecteur de retrouver cet état après un
redémarrage. Chaque entraînement publie un manifeste versionné
`mixflow.transition-model.v1` avec un identifiant dérivé de l'empreinte SHA-256
du dataset ; le lecteur affiche cet identifiant mais ne dépend jamais du
fichier de coefficients pour jouer hors-ligne.

Le manifeste conserve aussi l'évaluation groupée (`cv_roc_auc`, `cv_f1_bad`,
`evaluation_folds`). Le modèle local courant a été évalué sur 5 folds :
ROC-AUC `0.5843`, F1 de la classe à corriger `0.7519`.

En dessous du seuil de publication (`150` retours dont `30` `bad` et `3`
stratégies), le service
peut entraîner un modèle expérimental mais expose `status=pending` et refuse
son score au runtime (`ready=false`). Le moteur TypeScript reste alors le seul
planificateur actif.

CLAP reste une fonction optionnelle d'analyse offline. Elle est désactivée par
défaut avec `MIXFLOW_ENABLE_CLAP=0` et ne doit être activée que sur une machine
locale suffisamment dotée en mémoire, jamais comme étape automatique d'un clic
de feedback.

Lors du prochain preview, `src` demande la probabilité `good` à
`POST /v1/feedback/predict`. Le renderer explore toujours des candidats audio
continus et réellement simulés ; la préférence apprise module seulement le
classement, elle ne remplace pas les contrôles de collisions, de niveau et de
cohérence temporelle.

Les modèles entraînés sont conservés dans `backend/data/models/`, ignoré par
Git. Pour partager un modèle entre redémarrages du service, ce dossier doit
être monté sur un volume persistant côté hébergeur.

## Produire un vrai preview audio

Le premier renderer Python produit un aperçu audible à partir de deux fichiers
réels. Il ne choisit pas un nom de transition dans un registre : il explore 32
vecteurs continus de paramètres dérivés des deux fenêtres audio (crossover,
forme du fondu, bass swap, ducking médiums, écho, poche d'air, filtre spectral,
micro-loop, gate rythmique et courbes d'automation indépendantes A/B), les
simule et garde le meilleur score de collision/niveau. La transition par défaut
se déroule sur 16 mesures, avec des paliers et rampes différents pour la sortie
de A et l'entrée de B. Les gestes ne sont pas des noms de presets : leurs
intensités, durées, points d'action et courbes sont tirés du signal de la paire
puis évalués. Quand un modèle de feedback est entraîné, sa préférence intervient
en plus dans ce classement ; ce n'est déjà plus un crossfade unique.

```powershell
cd backend
.venv\Scripts\python.exe -m scripts.mix_preview `
  "C:\chemin\sortant.mp3" `
  "C:\chemin\entrant.mp3" `
  --bars 16 `
  --output "data\previews\preview.wav"
```

Le fichier contient les dernières mesures de A et les premières mesures de B,
avec un étirement borné par défaut à ±8 %. Le rapport affiche les BPM estimés,
la durée et le taux appliqué. Le fichier `preview.wav` peut ensuite être
importé manuellement dans le lecteur MixFlow.

Le même moteur est exposé par `POST /v1/render-preview` avec deux champs
multipart `track_a` et `track_b`. Il renvoie un `preview_url` WAV streamable et
le profil réellement sélectionné. Le client TS `AudioIntelligenceClient`
expose `renderPreview(blobA, blobB)` pour brancher ce résultat au lecteur sans
coupler le mode offline au backend.

Quand `src` connaît déjà une transition, il transmet aussi le champ multipart
`transition_plan` au format `mixflow.transition-plan.v1`. Dans ce cas, le plan
TypeScript est l'autorité : Python rend ses actions et n'effectue pas un
second choix concurrent. La réponse expose `plan_applied=true` et le profil
commence par `plan=v1`. Sans ce champ, le renderer conserve son mode de
recherche autonome à 32 variantes pour les scripts et les tests historiques.

Dans le mode autonome, la réponse contient également `transition_plan` : le
plan `mixflow.transition-plan.v1` choisi par Python, avec ses actions gain/EQ/
filtre/écho. Il s'agit de la future source d'autorité du lecteur live ; le WAV
reste la référence d'audition. Le plan est maintenant la source d'autorité de
la décision AutoMix ; après une audition manuelle ou une préparation
automatique, ce plan est
installé dans `DualDeckEngine` pour la paire courante ; `src` exécute alors ce
plan sans recalculer une décision concurrente. Le rendu live utilise encore
les courbes Web Audio du lecteur : le WAV n'est pas injecté directement dans
la boucle temps réel tant que la QA de synchronisation n'est pas terminée.

## Architecture local-first

Le `vercel.json` actuel déploie la PWA Vite uniquement. Pour l'usage personnel
recommandé, Vercel sert l'interface et FastAPI local sert l'analyse, le renderer
et l'apprentissage. Ouvre la PWA avec `?engine=local` pour forcer
`http://127.0.0.1:18080`, même si `VITE_AUDIO_AI_URL` pointe encore vers Render.

Render ne doit plus être dans le chemin des fichiers audio lourds. Un futur
mode public pourra déplacer le renderer vers un worker avec une file de jobs et
une mémoire dédiée ; ce n'est pas le rôle d'une petite instance web
synchronisée.

Le choix local suit maintenant une phrase musicale : B est calé sur une entrée
forte après son intro, et A fournit une fenêtre instrumentale ou riche en phrase
choisie dans la fenêtre de sortie. Le renderer peut ainsi combiner transfert de
basse, duck de voix, boucle locale, gate rythmique, filtre, écho et automation
multi-courbes selon le signal de la paire.
