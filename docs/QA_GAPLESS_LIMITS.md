# Phase 1 — Enchaînement Gapless & Limites du Décodage Navigateur

Ce document précise l’implémentation du handoff gapless hors AutoMix dans `DualDeckEngine` (`src/audio/dualDeckEngine.ts`) ainsi que les limites inhérentes au décodage audio dans un navigateur web.

## 1. Architecture du handoff gapless (`AutoMix OFF`)

1. **Préchargement anticipé systématique** : 20 secondes avant la fin de la piste courante (ou immédiatement sur les pistes `< 40 s`), `DualDeckEngine.preloadNextTrackIfNeeded` lit le blob OPFS/IndexedDB du titre suivant et le charge dans le second `HTMLAudioElement` (`deck B`) calé à `0.00 s`.
2. **Bascule sans I/O sur `ended`** : lorsque la piste courante émet `ended`, `handleTrackEnded()` bascule directement sur le deck préchargé (`state === 'ready'`) et appelle `otherDeck.audio.play()` sans lecture disque OPFS ni appel `audio.load()`.
3. **Boucle `Repeat One` instantanée** : remet `currentTime = 0` sur le deck actif déjà en mémoire et relance `play()` sans rechargement.
4. **En mode `AutoMix ON`** : la superposition double-deck contrôlée par Web Audio élimine totalement tout blanc inter-pistes.

## 2. Limites mesurées et connues du décodage navigateur (`HTMLMediaElement`)

| Facteur | Impact réel | Explication technique |
|---|---|---|
| **Événement DOM `ended`** | `~10–30 ms` | `HTMLAudioElement.ended` est délivré sur la boucle d’événements du thread principal (pas sample-accurate comme `AudioBufferSourceNode.start(when)`). |
| **Padding encodeur MP3 / AAC** | `~20–50 ms` | Les conteneurs MP3 (LAME sans lecture complète des tags `Xing/Info` selon navigateur) et certains M4A/AAC ajoutent 1–2 frames de silence en tête/fin. WAV, FLAC et Opus gèrent mieux le pré-skip exact. |
| **Compromis RAM mobile (`HTMLAudioElement` vs `AudioBuffer`)** | Volontaire | Un gapless sample-accurate via `AudioBufferSourceNode` obligerait à décoder intégralement chaque fichier en PCM Float32 48 kHz stéréo en RAM (~80–180 Mo par piste), incompatible avec les smartphones d’entrée de gamme (contrainte Phase 9). |
| **Onglet en arrière-plan (mobile)** | Variable selon OS | Sur iOS Safari / Android Chrome en veille, le throttling des timers peut légèrement retarder la réaction à `ended` ; l’usage de `AudioContext` actif + MediaSession atténue cet effet. |
