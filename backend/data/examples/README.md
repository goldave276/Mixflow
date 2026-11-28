# Bibliothèque d'exemples

Le service crée `audio/` et `manifest.jsonl` au premier upload. Le dépôt ne
contient pas de musique commerciale : les exemples doivent venir de fichiers
que l'on a le droit d'utiliser ou d'une source dont la licence est enregistrée
dans le champ `source`.

Le manifest est volontairement simple et append-only afin de pouvoir être
converti plus tard en dataset d'entraînement :

```json
{"example_id":"...","role":"transition","label":"good","source":"...","notes":"entrée après break, voix séparées"}
```
