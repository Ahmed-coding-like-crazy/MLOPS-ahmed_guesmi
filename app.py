"""Service REST exposant les fonctions predict() et retrain() avec FastAPI."""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import model_pipeline as mp

MODEL_PATH = mp.MODEL_PATH
etat = {"model": None}


@asynccontextmanager
async def demarrage(_app):
    """Charge le modèle depuis le disque au démarrage."""
    try:
        etat["model"] = mp.load_model(MODEL_PATH)
        print(f"Modèle chargé depuis {MODEL_PATH}")
    except FileNotFoundError:
        print(f"Modèle introuvable : vérifier MODEL_PATH ({MODEL_PATH})")
    yield


app = FastAPI(title="Professional Profile Explorer", lifespan=demarrage)


class Profil(BaseModel):
    """Caractéristiques d'un profil."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "education-num": 14,
                "age": 45,
                "workclass": "Private",
                "hours-per-week": 50,
                "income": ">50K",
            }
        }
    )
    education_num: int = Field(alias="education-num", ge=1, le=16)
    age: int = Field(ge=17, le=120)
    workclass: str | None = None
    hours_per_week: int = Field(alias="hours-per-week", ge=1, le=99)
    income: Literal["<=50K", ">50K"]


class Hyperparametres(BaseModel):
    """Hyperparamètres du modèle famille (valeurs par défaut : celles du projet)."""

    n_estimators: int = Field(mp.PARAMS_FAMILLE["n_estimators"], ge=10, le=1000)
    max_depth: int = Field(mp.PARAMS_FAMILLE["max_depth"], ge=1, le=12)
    learning_rate: float = Field(mp.PARAMS_FAMILLE["learning_rate"], gt=0, le=1)


@app.post("/predict")
def predict(profil: Profil):
    """Prédit la famille de métiers la plus probable pour un profil."""
    if etat["model"] is None:
        raise HTTPException(503, f"Modèle non chargé : vérifier {MODEL_PATH}")
    try:
        return mp.predict(etat["model"], profil.model_dump(by_alias=True))
    except Exception as e:
        raise HTTPException(500, f"Erreur de prédiction : {e}") from e


@app.post("/retrain")
def retrain(hyperparametres: Hyperparametres):
    """Réentraîne le modèle avec de nouveaux hyperparamètres et le sauvegarde."""
    try:
        data = mp.prepare_data()
        model = mp.train_model(data, hyperparametres.model_dump())
        metrics = mp.evaluate_model(model, data)
        mp.save_model(model, MODEL_PATH)
        etat["model"] = model
    except Exception as e:
        raise HTTPException(500, f"Erreur de réentraînement : {e}") from e
    return {"hyperparametres": model["params"], "metriques": metrics}
