"""Fonctions modularisées du projet Professional Profile Explorer.

Le module reprend le notebook Adult-occupation-explorer-v2.ipynb : il prédit la
famille de métiers la plus probable pour un profil (données Adult, 1994).
"""

import os
from collections import Counter

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

DATA_DIR = "adult"
MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")

# Configuration MLflow : backend SQLite local par défaut
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "professional-profile-explorer"

FEATURES = ["education-num", "age", "workclass", "hours-per-week", "income"]
CATEGORIELLES = ["income", "workclass", "education-level", "age-group", "workload"]

# Paramètres du modèle à 14 métiers (cellule 5 du notebook)
PARAMS_BASE = {
    "n_estimators": 250,
    "max_depth": 4,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}
# Meilleurs paramètres trouvés par RandomizedSearchCV (cellule 15 du notebook)
PARAMS_FAMILLE = {
    "n_estimators": 250,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
    "reg_lambda": 5,
}


def configurer_mlflow():
    """Pointe MLflow sur le backend de stockage et l'expérience du projet."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


# ---------------------------------------------------------------- données
def load_data(data_dir=DATA_DIR):
    """Charge et nettoie adult.data et adult.test ; renvoie (train, test)."""
    columns = []
    with open(f"{data_dir}/adult.names", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" in line and not line.startswith("|"):
                columns.append(line.split(":")[0])
    columns.append("income")

    options = {"names": columns, "na_values": "?", "skipinitialspace": True}
    train = pd.read_csv(f"{data_dir}/adult.data", **options).drop_duplicates()
    test = pd.read_csv(f"{data_dir}/adult.test", skiprows=1, **options)
    test["income"] = test["income"].str.rstrip(".")
    train = train.dropna(subset=["occupation"]).reset_index(drop=True)
    test = test.dropna(subset=["occupation"]).reset_index(drop=True)
    return train, test


def engineer(raw, workclass_codes):
    """Construit les variables du modèle à partir des colonnes brutes."""
    o = pd.DataFrame(index=raw.index)
    o["education-num"] = raw["education-num"]
    o["age"] = raw["age"]
    o["hours-per-week"] = raw["hours-per-week"]
    o["income"] = (raw["income"] == ">50K").astype(int)
    o["workclass"] = raw["workclass"].map(workclass_codes).fillna(-1).astype(int)
    o["education-level"] = pd.cut(
        raw["education-num"], [0, 8, 9, 12, 13, 16], labels=False
    ).astype(int)
    o["age-group"] = pd.cut(
        raw["age"], [0, 24, 34, 44, 54, 64, 120], labels=False
    ).astype(int)
    o["workload"] = pd.cut(
        raw["hours-per-week"], [0, 34, 40, 49, 200], labels=False
    ).astype(int)
    return o


def dosage_smote(y):
    """Porte chaque classe à au moins 50 % de la plus grande."""
    c = Counter(y)
    mx = max(c.values())
    return {k: int(max(v, 0.5 * mx)) for k, v in c.items()}


def build_pipeline(params, smote=True):
    """Crée le pipeline SMOTE-NC (facultatif) + XGBoost."""
    steps = []
    if smote:
        sampler = SMOTENC(
            categorical_features=CATEGORIELLES,
            sampling_strategy=dosage_smote,
            k_neighbors=3,
            random_state=42,
        )
        steps.append(("smote", sampler))
    clf = XGBClassifier(
        **params,
        objective="multi:softprob",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    steps.append(("clf", clf))
    return ImbPipeline(steps)


def get_cv():
    """Validation croisée stratifiée à 3 plis utilisée partout."""
    return StratifiedKFold(3, shuffle=True, random_state=42)


def nommer_famille(metiers):
    """Donne un nom lisible à un groupe de métiers."""
    s = set(metiers)
    if {"Exec-managerial", "Prof-specialty"} <= s:
        return "Cadres & prof. intellectuelles"
    if "Craft-repair" in s:
        return "Manuel & technique"
    if "Adm-clerical" in s:
        return "Bureau, vente & protection"
    if "Other-service" in s:
        return "Services & manutention"
    return "Groupe " + "/".join(sorted(s))[:30]


def build_families(X_train, y_metier, metiers):
    """Regroupe les métiers que le modèle confond (partie 1b du notebook).

    Renvoie un dictionnaire {métier: famille}, calculé sur l'apprentissage seul.
    """
    cnt = np.bincount(y_metier)
    proba = cross_val_predict(
        build_pipeline(PARAMS_BASE, smote=False),
        X_train,
        y_metier,
        cv=get_cv(),
        method="predict_proba",
    )
    M = np.vstack([proba[y_metier == k].mean(0) for k in range(len(cnt))])
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    D = np.clip(1 - M @ M.T, 0, None)
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2

    # regroupement hiérarchique, k choisi par la silhouette
    keep = np.where(cnt >= 100)[0]
    Dk = D[np.ix_(keep, keep)]
    essais = {}
    for k in [3, 4, 5]:
        labels = AgglomerativeClustering(
            n_clusters=k, metric="precomputed", linkage="complete"
        ).fit_predict(Dk)
        score = round(silhouette_score(Dk, labels, metric="precomputed"), 3)
        essais[k] = (score, labels)
    labels = essais[max(essais, key=lambda k: essais[k][0])][1]
    groups = {g: list(keep[labels == g]) for g in np.unique(labels)}

    # fusion des groupes de moins de 5 % puis rattachement des métiers rares
    def distance(membres, g):
        return np.mean([D[i, j] for i in membres for j in groups[g]])

    while len(groups) > 2:
        petits = [g for g in groups if cnt[groups[g]].sum() / len(y_metier) < 0.05]
        if not petits:
            break
        membres = groups.pop(petits[0])
        groups[min(groups, key=lambda g: distance(membres, g))] += membres
    for r in np.where(cnt < 100)[0]:
        groups[min(groups, key=lambda g: distance([r], g))].append(r)

    familles = {}
    for membres in groups.values():
        noms = [metiers[m] for m in membres]
        familles.update({m: nommer_famille(noms) for m in noms})
    return familles


def prepare_data(data_dir=DATA_DIR):
    """Charge et prétraite les données.

    Renvoie un dictionnaire : X_train, X_test, cibles (famille et métier),
    encodeurs, codes workclass et correspondance métier -> famille.
    """
    train, test = load_data(data_dir)
    valeurs = sorted(train["workclass"].dropna().unique())
    workclass_codes = {v: i for i, v in enumerate(valeurs)}
    X_train = engineer(train, workclass_codes)
    X_test = engineer(test, workclass_codes)

    le_metier = LabelEncoder().fit(train["occupation"])
    y_metier_train = le_metier.transform(train["occupation"])
    y_metier_test = le_metier.transform(test["occupation"])

    familles = build_families(X_train, y_metier_train, le_metier.classes_)
    le_famille = LabelEncoder().fit(list(familles.values()))
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": le_famille.transform(train["occupation"].map(familles)),
        "y_test": le_famille.transform(test["occupation"].map(familles)),
        "y_metier_train": y_metier_train,
        "y_metier_test": y_metier_test,
        "le_famille": le_famille,
        "le_metier": le_metier,
        "familles": familles,
        "workclass_codes": workclass_codes,
    }


# ---------------------------------------------------------------- modèle
def choisir_seuils(proba, y):
    """Seuils de fiabilité (élevée : 80 %, modérée : 65 % d'accuracy)."""
    conf, juste = proba.max(1), proba.argmax(1) == y
    grille = [t for t in np.round(np.arange(0.30, 0.96, 0.01), 2)]
    grille = [t for t in grille if (conf >= t).mean() >= 0.05]

    def premier(cible, defaut):
        ok = [t for t in grille if juste[conf >= t].mean() >= cible]
        return float(ok[0]) if ok else float(defaut)

    eleve = premier(0.80, grille[-1])
    return {"élevée": eleve, "modérée": min(premier(0.65, eleve), eleve)}


def train_model(data, params=None):
    """Entraîne le modèle famille et le modèle métier, suivis par MLflow.

    params remplace tout ou partie des hyperparamètres du modèle famille.
    Renvoie un dictionnaire contenant tout ce qu'il faut pour prédire.
    """
    params = {**PARAMS_FAMILLE, **(params or {})}
    X, y = data["X_train"], data["y_train"]
    configurer_mlflow()
    with mlflow.start_run() as run:
        for nom, valeur in params.items():
            mlflow.log_param(nom, valeur)
        pipeline = build_pipeline(params)
        oof = cross_val_predict(pipeline, X, y, cv=get_cv(), method="predict_proba")
        seuils = choisir_seuils(oof, y)
        mlflow.log_param("seuil_eleve", seuils["élevée"])
        mlflow.log_param("seuil_modere", seuils["modérée"])
        mlflow.log_metric("cv_accuracy", accuracy_score(y, oof.argmax(1)))
        mlflow.log_metric("cv_macro_f1", f1_score(y, oof.argmax(1), average="macro"))
        mlflow.log_metric("cv_log_loss", log_loss(y, oof))
        pipeline.fit(X, y)
        mlflow.sklearn.log_model(
            pipeline, name="modele_famille", serialization_format="cloudpickle"
        )
        modele_metier = build_pipeline(PARAMS_BASE).fit(X, data["y_metier_train"])
    return {
        "modele_famille": pipeline,
        "modele_metier": modele_metier,
        "params": params,
        "seuils": seuils,
        "le_famille": data["le_famille"],
        "le_metier": data["le_metier"],
        "familles": data["familles"],
        "workclass_codes": data["workclass_codes"],
        "run_id": run.info.run_id,
    }


def evaluate_model(model, data):
    """Évalue le modèle sur le test officiel.

    Les métriques sont renvoyées et ajoutées au run MLflow de l'entraînement.
    """
    X, y = data["X_test"], data["y_test"]
    proba = model["modele_famille"].predict_proba(X)
    pred, conf = proba.argmax(1), proba.max(1)
    sur = conf >= model["seuils"]["élevée"]
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "auc_ovr": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
        "log_loss": log_loss(y, proba),
        "brier": np.mean(np.sum((proba - np.eye(proba.shape[1])[y]) ** 2, axis=1)),
        "couverture_fiabilite_elevee": sur.mean(),
        "accuracy_fiabilite_elevee": (pred == y)[sur].mean(),
    }
    metrics = {nom: round(float(v), 4) for nom, v in metrics.items()}
    configurer_mlflow()
    with mlflow.start_run(run_id=model["run_id"]):
        for nom, valeur in metrics.items():
            mlflow.log_metric(f"test_{nom}", valeur)
    return metrics


def save_model(model, path=MODEL_PATH):
    """Sauvegarde le modèle avec joblib et l'enregistre comme artefact MLflow."""
    joblib.dump(model, path, compress=3)
    if "run_id" in model:
        configurer_mlflow()
        with mlflow.start_run(run_id=model["run_id"]):
            mlflow.log_artifact(str(path), artifact_path="modele_complet")
    return path


def load_model(path=MODEL_PATH):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)


def export_mlflow_model(destination="artefacts"):
    """Télécharge depuis MLflow le modèle du meilleur run (log-loss en CV)."""
    configurer_mlflow()
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.cv_log_loss ASC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("Aucun run MLflow : lancer d'abord le flow train")
    return mlflow.artifacts.download_artifacts(
        run_id=runs.iloc[0]["run_id"],
        artifact_path="modele_complet/model.joblib",
        dst_path=destination,
    )


def predict(model, profil):
    """Prédit la famille de métiers d'un profil (dictionnaire des 5 entrées)."""
    manquantes = [c for c in FEATURES if c not in profil]
    if manquantes:
        raise ValueError(f"Caractéristiques manquantes : {manquantes}")
    x = engineer(pd.DataFrame([profil]), model["workclass_codes"])
    proba = model["modele_famille"].predict_proba(x)[0]
    i = int(proba.argmax())
    p, seuils = float(proba[i]), model["seuils"]
    if p < seuils["modérée"]:
        return {
            "resultat": "profil trop incertain pour une estimation fiable",
            "probabilite": round(p, 2),
        }
    famille = model["le_famille"].classes_[i]
    metiers = model["le_metier"].classes_
    dans_famille = np.array([model["familles"][m] == famille for m in metiers])
    p_metier = model["modele_metier"].predict_proba(x)[0]
    return {
        "famille": str(famille),
        "probabilite": round(p, 2),
        "fiabilite": "élevée" if p >= seuils["élevée"] else "modérée",
        "metier_indicatif": str(metiers[np.where(dans_famille, p_metier, -1).argmax()]),
    }
