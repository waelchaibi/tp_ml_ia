"""
API REST de prédiction — Jour 4, activités 4.2 et 4.3.

Lancement (depuis le dossier app/, après python train_model.py) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .features import nettoyer
from .schemas import PredictionInput, PredictionOutput

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "model.joblib"
META_PATH = BASE / "models" / "model.json"
LOG_PATH = BASE / "logs" / "predictions.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="API — polarité d'un avis client (projet B)", version="1.0.0")

# Le modèle est chargé UNE fois au démarrage ; s'il est absent, l'API démarre quand même (/health le signale).
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {"model_version": "absent"}


@app.get("/health")
def health() -> dict:
    """Fourni : état du service."""
    return {"status": "ok", "model_loaded": model is not None, "model_version": meta.get("model_version")}


# TODO 4.3.a — Gestion des erreurs : 503 si le modèle est absent, 400 pour une règle métier,
#              gestionnaire global qui renvoie un 500 générique et journalise la trace côté serveur.


def modele_disponible() -> None:
    """503 : le service tourne, mais il ne peut pas prédire tant que le modèle n'est pas chargé."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez d'abord python train_model.py",
        )


@app.exception_handler(Exception)
async def erreur_interne(request: Request, exc: Exception) -> JSONResponse:
    """500 générique : la trace reste dans les logs, elle n'est jamais renvoyée au client."""
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    log.exception("Erreur interne sur %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne du service."})


def avertissements(texte: str, proba: float) -> list[str]:
    """TODO 4.2.c — règles métier qui n'empêchent pas la prédiction, elles la nuancent."""
    messages: list[str] = []
    if len(texte.split()) < 4:
        messages.append("prédiction peu fiable")
    if 0.4 <= proba <= 0.6:
        messages.append("avis ambigu")
    return messages


def journaliser(texte: str, sentiment: str, proba: float) -> None:
    """C4.2 — une ligne CSV par prédiction, pour suivre ensuite la dérive des requêtes."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    nouveau = not LOG_PATH.exists()
    with LOG_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if nouveau:
            writer.writerow(["timestamp_utc", "text", "sentiment", "positive_probability"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            texte,
            sentiment,
            f"{proba:.6f}",
        ])


def predire(texte: str) -> PredictionOutput:
    modele_disponible()
    # 400 : le contrat Pydantic est respecté, mais le texte ne contient plus rien après nettoyage.
    if not nettoyer(texte):
        raise HTTPException(
            status_code=400,
            detail="Le texte ne contient aucun mot exploitable après nettoyage.",
        )
    proba = float(model.predict_proba([texte])[0, 1])
    sentiment = "positive" if proba >= float(meta.get("decision_threshold", 0.5)) else "negative"
    reponse = PredictionOutput(
        sentiment=sentiment,
        positive_probability=proba,
        model_version=str(meta.get("model_version", "inconnue")),
        warnings=avertissements(texte, proba),
    )
    journaliser(texte, reponse.sentiment, proba)
    return reponse


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput) -> PredictionOutput:
    # TODO 4.2.b — Construire l'entrée du modèle, prédire, appliquer le seuil, renvoyer PredictionOutput.
    # TODO 4.2.c — Ajouter les avertissements métier (voir le document de TP).
    return predire(payload.text)


# Complémentaire C4.1 — fiche du modèle
@app.get("/model-info")
def model_info() -> dict:
    modele_disponible()
    return meta


# Complémentaire C4.3 — prédiction par lot
@app.post("/predict_batch", response_model=list[PredictionOutput])
def predict_batch(payload: list[PredictionInput]) -> list[PredictionOutput]:
    return [predire(item.text) for item in payload]
