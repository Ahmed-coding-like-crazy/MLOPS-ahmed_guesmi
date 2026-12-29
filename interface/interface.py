"""Interface web de test de l'API Professional Profile Explorer."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

ETUDES = {
    "Préscolaire": 1,
    "1re - 4e année": 2,
    "5e - 6e année": 3,
    "7e - 8e année": 4,
    "9e année": 5,
    "10e année": 6,
    "11e année": 7,
    "12e année": 8,
    "Diplôme du secondaire": 9,
    "Études supérieures sans diplôme": 10,
    "Diplôme professionnel (Assoc-voc)": 11,
    "Diplôme académique (Assoc-acdm)": 12,
    "Licence (Bachelors)": 13,
    "Master": 14,
    "École professionnelle (Prof-school)": 15,
    "Doctorat": 16,
}
EMPLOYEURS = {
    "Privé": "Private",
    "Indépendant": "Self-emp-not-inc",
    "Indépendant (société)": "Self-emp-inc",
    "Public fédéral": "Federal-gov",
    "Public local": "Local-gov",
    "Public d'État": "State-gov",
    "Non renseigné": None,
}

st.set_page_config(page_title="Professional Profile Explorer")
st.title("Professional Profile Explorer")
st.write("Saisissez un profil pour estimer la famille de métiers la plus probable.")

with st.form("profil"):
    gauche, droite = st.columns(2)
    etudes = gauche.selectbox("Niveau d'études", list(ETUDES), index=13)
    employeur = droite.selectbox("Type d'employeur", list(EMPLOYEURS))
    age = gauche.slider("Âge", 17, 90, 45)
    heures = droite.slider("Heures de travail par semaine", 1, 99, 50)
    revenu = st.radio(
        "Revenu annuel", ["50 000 $ ou moins", "Plus de 50 000 $"], 1, horizontal=True
    )
    envoyer = st.form_submit_button("Prédire", type="primary")

if envoyer:
    profil = {
        "education-num": ETUDES[etudes],
        "age": age,
        "workclass": EMPLOYEURS[employeur],
        "hours-per-week": heures,
        "income": ">50K" if revenu.startswith("Plus") else "<=50K",
    }
    try:
        reponse = requests.post(f"{API_URL}/predict", json=profil, timeout=30)
        reponse.raise_for_status()
    except requests.RequestException as e:
        st.error(f"L'API n'a pas pu répondre : {e}")
        st.stop()
    resultat = reponse.json()
    if "famille" in resultat:
        st.success(f"Famille de métiers : {resultat['famille']}")
        a, b, c = st.columns([1, 1, 2])
        a.metric("Probabilité", f"{resultat['probabilite']:.0%}")
        b.metric("Fiabilité", resultat["fiabilite"])
        c.metric("Métier indicatif", resultat["metier_indicatif"])
    else:
        st.warning(
            f"Profil trop incertain pour une estimation fiable "
            f"(probabilité maximale : {resultat['probabilite']:.0%})."
        )
    st.caption(
        "Estimation exploratoire fondée sur des données de 1994 : "
        "ni outil de recrutement, ni garantie."
    )
