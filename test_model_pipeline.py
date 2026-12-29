"""Exemple de tests unitaires des fonctions de model_pipeline.py."""

import pandas as pd

from model_pipeline import dosage_smote, engineer, load_model, save_model


def test_engineer():
    """Les variables dérivées sont correctes."""
    profil = {
        "education-num": 14,
        "age": 45,
        "workclass": "Private",
        "hours-per-week": 50,
        "income": ">50K",
    }
    x = engineer(pd.DataFrame([profil]), {"Private": 2}).iloc[0]
    assert x["income"] == 1
    assert x["workclass"] == 2
    assert x["education-level"] == 4
    assert x["age-group"] == 3
    assert x["workload"] == 3


def test_engineer_workclass_inconnue():
    """Une valeur de workclass inconnue est codée -1."""
    profil = {
        "education-num": 9,
        "age": 30,
        "workclass": None,
        "hours-per-week": 40,
        "income": "<=50K",
    }
    assert engineer(pd.DataFrame([profil]), {"Private": 2}).iloc[0]["workclass"] == -1


def test_dosage_smote():
    """Chaque classe est portée à au moins 50 % de la plus grande."""
    assert dosage_smote([0] * 10 + [1] * 2 + [2] * 7) == {0: 10, 1: 5, 2: 7}


def test_save_load(tmp_path):
    """Un modèle sauvegardé est rechargé à l'identique."""
    chemin = save_model({"params": {"max_depth": 5}}, tmp_path / "m.joblib")
    assert load_model(chemin) == {"params": {"max_depth": 5}}
