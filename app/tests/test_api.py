"""
Tests automatisés de l'API — Jour 4, activité 4.5.

Lancement (depuis app/, après python train_model.py) :
    pytest -q
TestClient appelle l'API sans lancer de serveur.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app, model

client = TestClient(app)
avec_modele = pytest.mark.skipif(model is None, reason="modèle absent : lancez python train_model.py")

EXEMPLE = {"text": "Great product, works exactly as described. Fast delivery."}
AVIS_POSITIF = {"text": "Absolutely love it. Excellent quality, perfect gift, highly recommended."}
AVIS_NEGATIF = {"text": "Do not buy this. Terrible quality, very disappointed, complete waste of money."}


def test_health():
    """Fourni."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# TODO 4.5.a — Test d'une prédiction valide : statut 200, format de la réponse, bornes de la valeur prédite.
@avec_modele
def test_prediction_valide():
    r = client.post("/predict", json=EXEMPLE)
    assert r.status_code == 200
    corps = r.json()
    assert {"sentiment", "positive_probability", "model_version", "warnings"} <= set(corps)
    assert corps["sentiment"] in {"positive", "negative"}
    assert 0.0 <= corps["positive_probability"] <= 1.0


# TODO 4.5.b — Test d'une valeur hors bornes -> 422.
@pytest.mark.parametrize("texte", ["ok", "x" * 5001, "   "])
def test_valeur_hors_bornes(texte: str):
    r = client.post("/predict", json={"text": texte})
    assert r.status_code == 422


# TODO 4.5.c — Test d'un champ manquant -> 422.
def test_champ_manquant():
    r = client.post("/predict", json={})
    assert r.status_code == 422


# TODO 4.5.d — Test d'un champ en trop -> 422.
def test_champ_en_trop():
    r = client.post("/predict", json={**EXEMPLE, "label": 1})
    assert r.status_code == 422


# TODO 4.5.e — Test de cohérence métier (voir le document de TP).
@avec_modele
def test_avis_positif():
    r = client.post("/predict", json=AVIS_POSITIF)
    assert r.status_code == 200
    assert r.json()["sentiment"] == "positive"


@avec_modele
def test_avis_negatif():
    r = client.post("/predict", json=AVIS_NEGATIF)
    assert r.status_code == 200
    assert r.json()["sentiment"] == "negative"


@avec_modele
def test_texte_un_mot_avertit():
    r = client.post("/predict", json={"text": "Excellent"})
    assert r.status_code == 200
    assert "prédiction peu fiable" in r.json()["warnings"]
