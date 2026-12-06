# Tutoriel MixFlow × RIOT Studio — Nouvelles Fonctionnalités & Mises à Jour

Ce guide explique comment configurer les clés API, démarrer l’écosystème complet (**MixFlow PWA** + **Moteur Audio AI `:18080`** + **RIOT Studio `:8790`**) et utiliser toutes les nouveautés ajoutées lors des Lots 1, 2 et 3.

---

## 1. Les clés et variables d’environnement à renseigner

> **Bonne nouvelle :** pour utiliser MixFlow, la recherche musicale **Audius** et le copilote **RIOT** en local (avec Ollama), **aucune clé payante n’est obligatoire**.

### A. Frontend MixFlow (`.env` à la racine)
Copiez [`.env.example`](../.env.example) vers `.env` (facultatif en local car les valeurs par défaut pointent déjà sur localhost) :

```env
VITE_AUDIO_AI_URL=http://127.0.0.1:18080
VITE_RIOT_URL=http://127.0.0.1:8790
```

| Variable | Obligatoire ? | Rôle |
| --- | --- | --- |
| `VITE_AUDIO_AI_URL` | Non (défaut `http://127.0.0.1:18080`) | URL du backend FastAPI Audio Intelligence (Demucs, Stems, Critic, Jamendo/Freesound). |
| `VITE_RIOT_URL` | Non (défaut `http://127.0.0.1:8790`) | URL du serveur RIOT Studio (Copilote LLM, gestes caméra, ducking TTS). |

### B. Backend Audio MixFlow (`backend/.env`)
Copiez [`backend/.env.example`](../backend/.env.example) vers `backend/.env` :

```env
MIXFLOW_MODEL_ID=laion/clap-htsat-unfused
MIXFLOW_MODEL_LOCAL_ONLY=0
MIXFLOW_ENABLE_CLAP=0
MIXFLOW_SAMPLE_RATE=48000
MIXFLOW_RENDER_SAMPLE_RATE=44100
MIXFLOW_MAX_UPLOAD_BYTES=524288000
HF_TOKEN=
FREESOUND_API_KEY=
JAMENDO_CLIENT_ID=
MIXFLOW_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

| Clé / Variable | Obligatoire ? | Où l’obtenir & à quoi elle sert |
| --- | --- | --- |
| **Audius** | **Aucune clé** | Activé automatiquement par défaut pour chercher et streamer des morceaux complets. |
| `JAMENDO_CLIENT_ID` | Optionnelle (gratuite) | À créer sur le portail développeur Jamendo (`developer.jamendo.com`). Active le catalogue **Creative Commons** dans `🌐 Sons en ligne`. |
| `FREESOUND_API_KEY` | Optionnelle (gratuite) | À créer sur `freesound.org/apiv2/apply`. Active la recherche de **samples, boucles et FX** dans `🌐 Sons en ligne`. |
| `HF_TOKEN` | Optionnelle | Utile uniquement si vous passez `MIXFLOW_ENABLE_CLAP=1` et téléchargez des modèles Hugging Face soumis à quota. |
| `MIXFLOW_ALLOWED_ORIGINS` | En prod uniquement | Ajoutez l’URL de votre frontend déployé (ex. `https://votre-app.vercel.app`). |

### C. Côté RIOT Studio (`E:\PROJETS\Kéranos\keranos-assistant-vocal-main-1`)
- **Clés LLM** : RIOT réutilise vos clés déjà configurées dans RIOT (`GROQ_API_KEY`, `ANTHROPIC_API_KEY`, etc.) ou **Ollama** en mode `local` (0 clé).
- **Paramètres optionnels** dans `config.yaml` (ou env) :
  - `mixflow.url` / `MIXFLOW_API_URL` (défaut : `http://127.0.0.1:18080`).
  - `mixflow.allowed_origins` si MixFlow tourne sur un autre domaine que `http://localhost:5173` / `http://127.0.0.1:5173`.

---

## 2. Installation & Démarrage

### Étape 1 — Installer les dépendances (première fois)
Dans `E:\PROJETS\Mixflow\Mixflow` :

```powershell
# 1. Dépendances Frontend
npm install
npm run typecheck
npm test

# 2. Environnement Python du moteur Audio Intelligence (:18080)
cd backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests
cd ..
```

*(Assurez-vous que `ffmpeg` est présent dans le `PATH` Windows pour l’analyse et le rendu WAV.)*

### Étape 2 — Lancer les services
Ouvrez jusqu’à 3 terminaux selon vos besoins :

1. **Frontend MixFlow (obligatoire — port `5173`)** :
   ```powershell
   npm run dev
   ```
   Ouvrez ensuite `http://127.0.0.1:5173`.
2. **Backend Audio MixFlow (recommandé pour Stems Demucs, Duels A/B, Jamendo/Freesound — port `18080`)** :
   ```powershell
   npm run engine:local
   ```
3. **RIOT Studio (optionnel pour Copilote LLM, Gestes & Voix — port `8790`)** :
   Dans `E:\PROJETS\Kéranos\keranos-assistant-vocal-main-1`, lancez RIOT (`riot --app` ou `lancer_riot.bat`).

---

## 3. Tutoriel d’utilisation des nouvelles fonctionnalités

### Nouveauté 1 — Rechercher et mixer des sons en ligne sans téléchargement manuel (`🌐 Sons en ligne`)
1. Dans le panneau Bibliothèque à droite, cliquez sur **`🌐 Sons en ligne`**.
2. Tapez un titre, un artiste ou un genre (ex. `Amapiano`, `Afro House`, `Burna Boy`) et choisissez la source :
   - **`Toutes sources`** : interroge le backend `:18080` (Audius + Jamendo + Freesound si configurés), ou bascule directement sur **Audius** dans le navigateur si `:18080` est éteint.
   - **`Audius`** : morceaux complets sans clé API.
   - **`Jamendo (CC)`** / **`Freesound`** : nécessitent `npm run engine:local` et la clé correspondante dans `backend/.env`.
3. Cliquez sur :
   - **`+ File`** : télécharge la piste en arrière-plan, la stocke dans le cache local navigateur (**OPFS / IndexedDB**), lance l’analyse MIR complète (BPM, clé Camelot, voix, structure, `-14 LUFS`) et l’ajoute à la playlist. Une fois en cache (`✓ En cache`), le morceau reste disponible **hors-ligne**.
   - **`▶ Mixer`** : effectue le téléchargement + analyse MIR et lance immédiatement la lecture sur `DualDeckEngine`.
   - *(Note légale : lorsque le backend `:18080` télécharge un flux, la provenance et la licence sont consignées automatiquement dans `backend/data/examples/online_sources.jsonl`.)*

---

### Nouveauté 2 — Auto-DJ autonome Non-DJ (`🤖 Auto-DJ`) & Copilote (`⚡ RIOT DJ`)
- **Mode 1-clic zéro prompt (`🤖 Auto-DJ`)** : dès qu’une playlist contient au moins 2 pistes, cliquez sur **`🤖 Auto-DJ`**. RIOT organise automatiquement le set selon de vraies règles DJ (roue de Camelot, `±6 %` beatmatch, repli demi/double temps, rupture Open Format si écart `> 14 %`, anti-clash vocal) — avec repli harmonique local si RIOT est arrêté.
- **Pilotage silencieux pendant la lecture** : lorsque AutoMix et RIOT (`:8790`) sont actifs, RIOT choisit automatiquement la stratégie de chaque prochaine transition sans réordonner le morceau en cours ni demander de prompt.
- **Mode avancé (`⚡ RIOT DJ`)** : choisissez un préréglage rapide (**`🔥 Soirée`**, **`🌊 Détente`**, **`🎯 Fluide`**) ou tapez votre propre consigne avant de cliquer **`Organiser`**. MixFlow conserve 100 % du calcul DSP et du beatmatch PLL.
- Si RIOT est hors ligne, cliquez sur **`✨ Ordre intelligent`** pour le tri harmonique local hors-ligne.

---

### Nouveauté 3 — Contrôle par Gestes Caméra & Auto-Ducking Voix (`WS /ws/dj`)
Dans le panneau **`⚡ RIOT DJ`**, le bouton **`🎙️ Gestes & Voix ON`** active/coupe l’écoute temps réel de RIOT :
- **Pilotage par gestes** (lorsque les gestes sont activés dans RIOT) :
  - **Main ouverte** (maintenue 1 s) → Lecture / Pause
  - **Swipe droite** → Déclencher la transition planifiée (`⚡ Écouter transition`, ou piste suivante)
  - **Swipe gauche** → Piste précédente
  - **Pincement haut / bas** → Volume master `+10 %` / `-10 %`
  - **Poing fermé** (maintenu 1 s) → Stop
- **Auto-Ducking TTS** : dès que RIOT prend la parole à haute voix, le volume master de MixFlow baisse automatiquement à `40 %` pendant l’annonce puis remonte à votre niveau initial sans modifier votre réglage sauvegardé.

---

### Nouveauté 4 — Utiliser MixFlow directement depuis le chat ou la voix de RIOT
Dans **RIOT Studio** (chat web, CLI ou assistant vocal) :
- Demandez par exemple : *« Enchaîne un mix entre [Morceau A] et [Morceau B] »*.
- L’outil `enchainement_automix` utilise désormais **MixFlow AI (`:18080`, Demucs Stems + TransitionCritic)** par défaut (`technique="auto"` ou `"beatmatch"`), enregistre le `.wav` résultant dans `musique/mixes/` de RIOT, et bascule automatiquement sur le moteur local de RIOT si `:18080` n’est pas démarré.
- Les outils `enchainement_automix`, `identifier_musique_fichier` et `sortie_audio` sont maintenant directement accessibles dans les sessions interactives RIOT Studio et CLI.

---

## 4. Résumé des améliorations techniques backend (Lot 1)
- **Nettoyage automatique des previews** : `_prune_old_previews` purge désormais les anciens `.wav` dans `backend/data/previews/` pour tous les modes (`/v1/render-preview` avec/sans stems et `/v1/duels/generate`).
- **Entraînement local v2** : `backend/scripts/train_local_dataset.py` accepte les 4 nouvelles notes DJ (`signature`, `clean`, `needs_work`, `avoid`) en plus de `good`/`bad`.
- **Cohérence audio & dépendances** : `MIXFLOW_RENDER_SAMPLE_RATE` aligné à `44100` Hz et `scipy==1.18.0` déclaré dans `backend/requirements.txt`.
