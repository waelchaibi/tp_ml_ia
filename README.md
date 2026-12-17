# Polarité des avis clients — Projet B

Module **Intelligence Artificielle — Machine Learning** (IPSSI). Le dépôt couvre les quatre journées : qualification des données, comparaison de modèles, optimisation, puis mise en service.

Le modèle servi classe un avis **en anglais** comme plutôt positif ou plutôt négatif. Il ne détecte pas les faux avis, et il n'a pas de classe neutre (les avis à 3 étoiles sont absents des données).

Les consignes détaillées sont dans `TP_PROJET_B_MACHINE_LEARNING.pdf`.

## Structure

```text
3_PROJET_B_REVIEWS/
├── README.md                          ce fichier (lancement)
├── CONTRIBUTIONS.md                   qui a fait quoi
├── note_methodologique.pdf            note des jours 1 à 4
├── TP_PROJET_B_MACHINE_LEARNING.pdf   consignes
├── requirements.txt                   dépendances (Python 3.11)
├── data/processed/                    données prêtes (non versionnées si le dépôt est allégé)
├── notebooks/tp/                      TP_J1_B, TP_J2_B, TP_J3_B exécutés
├── notebooks/cours/                   démonstrations, rien à rendre
├── models/                            modele_optimise.joblib (Jour 3)
├── outputs/J1 J2 J3/                  tableaux produits par les cahiers
├── app/                               Jour 4 : entraînement, API, interface, tests
└── preuves_J4/                        recette HTTP et sortie pytest
```

## Installation

Depuis la racine du dépôt, avec Python 3.11 :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Les données du projet B sont déjà dans `data/processed/projet_B/amazon_reviews_30k.csv` (30 000 avis, colonnes `label`, `title`, `content`). Ce fichier est volumineux : ne pas le pousser si le dépôt doit rester léger, et le recopier à cet emplacement avant `train_model.py`.

## Lancer l'application

Toutes les commandes suivantes se lancent **depuis le dossier `app/`**, environnement activé.

```powershell
cd app
python train_model.py
python -c "import joblib; print(type(joblib.load('models/model.joblib')))"
uvicorn api.main:app --reload
```

Dans un second terminal, toujours depuis `app/` :

```powershell
streamlit run webapp/app.py
pytest -q
```

- API et documentation interactive : http://127.0.0.1:8000/docs
- Interface : http://127.0.0.1:8501
- Santé du service : http://127.0.0.1:8000/health

`train_model.py` réentraîne le pipeline du Jour 3 (TF-IDF unigrammes et bigrammes, `min_df=3`, régression logistique `C=8`) sur le jeu de développement, l'évalue une fois sur le test, puis écrit `app/models/model.joblib` et `app/models/model.json`. L'API charge ces deux fichiers au démarrage. L'interface n'importe pas le modèle : elle appelle l'API.

## Exemple de requête

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Great product\"}"
```

Réponse réelle :

```json
{"sentiment":"positive","positive_probability":0.9999647352935084,"model_version":"1.0.0","warnings":["prédiction peu fiable"]}
```

L'avis est classé positif. L'avertissement est là parce que le texte fait moins de quatre mots : la prédiction est renvoyée, mais elle est signalée comme peu fiable. Une probabilité entre 0,4 et 0,6 ajoute l'avertissement « avis ambigu ».

Le contrat refuse un texte de moins de 3 caractères, de plus de 5 000 caractères, vide ou fait seulement d'espaces (422), et tout champ supplémentaire (422). Un texte sans mot exploitable après nettoyage, par exemple `!!!`, reçoit un 400.

## Performances sur le test

Jeu tenu à l'écart jusqu'à l'évaluation finale (6 000 avis, seuil 0,5) :

| Métrique | Valeur |
|---|---|
| Accuracy | 0,9028 |
| Precision | 0,9073 |
| Recall | 0,8973 |
| F1 | 0,9023 |
| AUC | 0,9653 |

Ces chiffres sont ceux du cahier du Jour 3. Ils sont recopiés dans `app/models/model.json` à chaque entraînement.

## Conteneur (bonus)

Depuis `app/`, après `python train_model.py` :

```powershell
docker compose up --build
docker compose down --rmi local --volumes
```

L'interface est sur le port 8501, l'API sur le port 8000.

## Auteurs

Membres du groupe : à compléter dans `CONTRIBUTIONS.md` avant la remise.
