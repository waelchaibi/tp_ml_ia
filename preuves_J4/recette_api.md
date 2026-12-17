# Recette de l'API — activité 4.3.b

Date : 17 décembre 2026. Serveur : `uvicorn api.main:app` sur http://127.0.0.1:8000, après `python train_model.py`.

Les quatre cas demandés dans `/docs` ont été rejoués en HTTP. Le corps renvoyé est celui du serveur, sans retouche.

## 1. Requête valide — attendu 200, sentiment positif

`POST /predict` avec l'exemple du contrat.

```json
{"text": "Great product, works exactly as described. Fast delivery."}
```

Réponse **200** :

```json
{"sentiment":"positive","positive_probability":0.9990792889013796,"model_version":"1.0.0","warnings":[]}
```

L'avis d'exemple est classé positif, avec une probabilité proche de 1 et sans avertissement : il dépasse quatre mots et il n'est pas dans la bande 0,4–0,6.

La commande du sujet, plus courte, renvoie aussi 200, avec l'avertissement de texte court :

```json
{"text": "Great product"}
```

```json
{"sentiment":"positive","positive_probability":0.9999647352935084,"model_version":"1.0.0","warnings":["prédiction peu fiable"]}
```

## 2. Valeur hors bornes — attendu 422

Texte « ok » (2 caractères, minimum 3).

Réponse **422**, type `string_too_short` :

```json
{"detail":[{"type":"string_too_short","loc":["body","text"],"msg":"String should have at least 3 characters","input":"ok","ctx":{"min_length":3}}]}
```

## 3. Champ manquant — attendu 422

Corps `{}`.

Réponse **422**, type `missing` sur `body.text` :

```json
{"detail":[{"type":"missing","loc":["body","text"],"msg":"Field required","input":{}}]}
```

## 4. Champ en trop — attendu 422

Le champ `label` n'appartient pas au contrat.

```json
{"text": "Great product, works exactly as described. Fast delivery.", "label": 1}
```

Réponse **422**, type `extra_forbidden` :

```json
{"detail":[{"type":"extra_forbidden","loc":["body","label"],"msg":"Extra inputs are not permitted","input":1}]}
```

## Cas supplémentaire observé

`{"text": "!!!"}` passe les bornes de longueur, mais le nettoyage ne laisse aucun mot. Réponse **400** : « Le texte ne contient aucun mot exploitable après nettoyage. »

`{"text": "Great it broke the first day"}` répond **200**, sentiment `positive`, probabilité 0,575, avertissement `avis ambigu`.

## Tests

`pytest -q` depuis `app/` : **11 passed** (voir `pytest.txt`).
