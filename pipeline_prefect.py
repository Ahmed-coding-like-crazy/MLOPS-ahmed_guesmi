"""Pipeline du projet orchestré avec Prefect.

Usage : python pipeline_prefect.py --flow all
"""

import argparse
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import main as etapes

REPO_URL = "https://github.com/Ahmed-coding-like-crazy/MLOPS-ahmed_guesmi.git"
PROJET = Path(__file__).resolve().parent
DOCKERHUB_USER = os.getenv("DOCKERHUB_USER", "ahmedguesmi4dasi9")
IMAGE = "ahmed_guesmi_4das_i9_mlops"
RESEAU = "mlops"
HOTE = "0.0.0.0"  # nosec B104
FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def executer(*commande):
    """Lance une commande dans le projet et échoue si elle échoue."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(commande))
    res = subprocess.run(  # nosec B603
        commande, cwd=PROJET, capture_output=True, text=True
    )
    sortie = (res.stdout + res.stderr).strip()
    if sortie:
        logger.info(sortie)
    if res.returncode != 0:
        raise RuntimeError(f"Échec de la commande : {' '.join(commande)}")


# ---------------------------------------------------------------- tasks
@task(name="recuperer-projet")
def recuperer_projet():
    """Récupère la dernière version du projet depuis le repo git distant."""
    if (PROJET / ".git").exists():
        executer("git", "pull", "--ff-only", REPO_URL, "main")
    else:
        executer("git", "clone", REPO_URL, str(PROJET / "projet"))


@task(name="installer-dependances")
def installer_dependances():
    """Installe les dépendances du projet."""
    executer(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt")


@task(name="formatage-code")
def formater_code():
    """Formate le code avec black."""
    executer(sys.executable, "-m", "black", *FICHIERS)


@task(name="qualite-code")
def verifier_qualite():
    """Vérifie la qualité du code avec flake8."""
    executer(sys.executable, "-m", "flake8", "--max-line-length", "88", *FICHIERS)


@task(name="securite-code")
def verifier_securite():
    """Analyse la sécurité du code avec bandit."""
    executer(sys.executable, "-m", "bandit", "-q", *FICHIERS)


@task(name="tests-unitaires")
def lancer_tests():
    """Exécute les tests unitaires avec pytest."""
    executer(sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py")


@task(name="preparation-donnees")
def preparer_donnees():
    """Prépare les données."""
    return etapes.prepare()


@task(name="entrainement-modele")
def entrainer_modele(data):
    """Entraîne le modèle."""
    return etapes.train(data)


@task(name="sauvegarde-modele")
def sauvegarder_modele(model):
    """Sauvegarde le modèle."""
    etapes.save(model)


@task(name="chargement-modele")
def charger_modele():
    """Charge le modèle sauvegardé."""
    return etapes.load()


@task(name="evaluation-modele")
def evaluer_modele(model, data):
    """Évalue le modèle."""
    return etapes.evaluate(model, data)


@task(name="prediction")
def predire(model):
    """Prédit le profil d'exemple."""
    return etapes.predict(model)


@task(name="lancer-api")
def lancer_api():
    """Démarre l'API FastAPI (Ctrl+C pour l'arrêter)."""
    get_run_logger().info("Documentation : http://127.0.0.1:8000/docs")
    commande = [sys.executable, "-m", "uvicorn", "app:app", "--reload"]
    commande += ["--host", HOTE, "--port", "8000"]
    subprocess.run(commande, cwd=PROJET, check=True)  # nosec B603


@task(name="lancer-mlflow")
def lancer_mlflow():
    """Démarre l'interface MLflow (Ctrl+C pour l'arrêter)."""
    get_run_logger().info("Interface MLflow : http://127.0.0.1:5000")
    commande = [sys.executable, "-m", "mlflow", "ui"]
    commande += ["--backend-store-uri", "sqlite:///mlflow.db"]
    commande += ["--host", HOTE, "--port", "5000"]
    subprocess.run(commande, cwd=PROJET, check=True)  # nosec B603


@task(name="exporter-artefact-mlflow")
def exporter_artefact():
    """Récupère le meilleur modèle enregistré dans MLflow."""
    etapes.export()


@task(name="construire-image")
def construire_image(image, dossier="."):
    """Construit une image Docker."""
    executer("docker", "build", "-q", "-t", image, dossier)


@task(name="lancer-conteneur")
def lancer_conteneur(image, nom, port, *options):
    """Lance un conteneur (remplace celui du même nom s'il existe)."""
    subprocess.run(  # nosec B603 B607
        ["docker", "network", "create", RESEAU], capture_output=True, check=False
    )
    subprocess.run(  # nosec B603 B607
        ["docker", "rm", "-f", nom], capture_output=True, check=False
    )
    commande = ["docker", "run", "-d", "--name", nom, "--network", RESEAU]
    executer(*commande, "-p", f"{port}:{port}", *options, image)


@task(name="pousser-image")
def pousser_image(image):
    """Tague et pousse une image sur Docker Hub (docker login nécessaire)."""
    distante = f"{DOCKERHUB_USER}/{image}:latest"
    executer("docker", "tag", image, distante)
    executer("docker", "push", "-q", distante)


# ---------------------------------------------------------------- flows
@flow(name="install")
def flow_install():
    """Récupération du projet et installation des dépendances."""
    recuperer_projet()
    installer_dependances()


@flow(name="code")
def flow_code():
    """Formatage, qualité, sécurité et tests unitaires."""
    formater_code()
    verifier_qualite()
    verifier_securite()
    lancer_tests()


@flow(name="train")
def flow_train():
    """Préparation des données, entraînement et sauvegarde."""
    data = preparer_donnees()
    sauvegarder_modele(entrainer_modele(data))


@flow(name="evaluate")
def flow_evaluate():
    """Chargement du modèle et évaluation."""
    data = preparer_donnees()
    evaluer_modele(charger_modele(), data)


@flow(name="predict")
def flow_predict():
    """Chargement du modèle et prédiction."""
    predire(charger_modele())


@flow(name="api")
def flow_api():
    """Lancement de l'API."""
    lancer_api()


@flow(name="mlflow")
def flow_mlflow():
    """Lancement de l'interface MLflow."""
    lancer_mlflow()


@flow(name="cd")
def flow_cd():
    """Image de l'API : construction, lancement du conteneur et publication."""
    exporter_artefact()
    construire_image(IMAGE)
    lancer_conteneur(IMAGE, "api", 8000)
    pousser_image(IMAGE)


@flow(name="cd-complet")
def flow_cd_complet():
    """API + interface web + serveur MLflow, reliés par le réseau Docker."""
    exporter_artefact()
    construire_image(f"{IMAGE}_mlflow", "serveur_mlflow")
    construire_image(IMAGE)
    construire_image(f"{IMAGE}_web", "interface")
    lancer_conteneur(f"{IMAGE}_mlflow", "mlflow", 5000, "-v", "mlflow_data:/mlflow")
    uri = "MLFLOW_TRACKING_URI=http://mlflow:5000"
    lancer_conteneur(IMAGE, "api", 8000, "-e", uri)
    lancer_conteneur(f"{IMAGE}_web", "web", 8501)
    for image in (f"{IMAGE}_mlflow", IMAGE, f"{IMAGE}_web"):
        pousser_image(image)


@flow(name="all")
def flow_all():
    """Pipeline complet."""
    recuperer_projet()
    installer_dependances()
    formater_code()
    verifier_qualite()
    verifier_securite()
    lancer_tests()
    data = preparer_donnees()
    model = entrainer_modele(data)
    sauvegarder_modele(model)
    evaluer_modele(model, data)


FLOWS = {
    "all": flow_all,
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "cd": flow_cd,
    "cd-complet": flow_cd_complet,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect du projet")
    parser.add_argument("--flow", choices=FLOWS, default="all")
    FLOWS[parser.parse_args().flow]()
