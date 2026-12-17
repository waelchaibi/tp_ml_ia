"""
Interface Streamlit — Jour 4, activité 4.4.

L'interface NE charge PAS le modèle : elle APPELLE l'API (séparation front / back).
Lancement (depuis app/, l'API étant démarrée dans un autre terminal) :
    streamlit run webapp/app.py
Variable d'environnement : API_URL (défaut http://127.0.0.1:8000)
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 10

st.set_page_config(page_title="Sentiment des avis", page_icon="💬")
st.title("Polarité d'un avis client")

# TODO 4.4.d — Afficher en permanence les limites du modèle.
st.info(
    "Ce modèle classe la polarité ; il ne détecte pas les faux avis. "
    "Il ne lit que l'anglais. Un avis très court ou une probabilité entre 0,4 et 0,6 "
    "est signalé comme peu fiable ou ambigu."
)


def appeler_api(methode: str, chemin: str, donnees: dict | None = None):
    """Appel HTTP avec messages d'erreur compréhensibles."""
    # TODO 4.4.c — Gérer : API injoignable (message clair, pas de plantage), 422 (champs refusés), autres codes >= 400.
    try:
        r = requests.request(methode, f"{API_URL}{chemin}", json=donnees, timeout=TIMEOUT)
    except requests.exceptions.RequestException:
        st.error(
            f"API injoignable à l'adresse {API_URL}. "
            "Depuis le dossier app/, lancez : uvicorn api.main:app --reload"
        )
        return None
    if r.status_code == 422:
        st.error("Champs refusés par l'API (le texte ne respecte pas le contrat).")
        try:
            st.json(r.json())
        except ValueError:
            st.write(r.text)
        return None
    if r.status_code >= 400:
        detail = r.text
        try:
            detail = r.json().get("detail", detail)
        except ValueError:
            pass
        st.error(f"L'API a répondu {r.status_code} : {detail}")
        return None
    return r.json()


with st.sidebar:
    etat = appeler_api("GET", "/health")
    if etat:
        st.success(f"API joignable — modèle chargé : {etat['model_loaded']} (version {etat['model_version']})")

# TODO 4.4.a — Créer les widgets de saisie adaptés aux variables attendues par l'API.
texte = st.text_area(
    "Avis à classer",
    value="Great product, works exactly as described. Fast delivery.",
    height=160,
    help="Entre 3 et 5 000 caractères. L'avis doit être en anglais.",
)
donnees = {"text": texte}

# TODO 4.4.b — Au clic, envoyer la requête à POST /predict et afficher le résultat de façon compréhensible (st.metric).
if st.button("Prédire", type="primary"):
    resultat = appeler_api("POST", "/predict", donnees)
    if resultat:
        libelle = "Positif" if resultat["sentiment"] == "positive" else "Négatif"
        st.metric("Sentiment", libelle)
        st.metric("Probabilité que l'avis soit positif", f"{resultat['positive_probability']:.1%}")
        st.caption(f"Modèle version {resultat['model_version']}")
        for message in resultat.get("warnings", []):
            st.warning(message)
