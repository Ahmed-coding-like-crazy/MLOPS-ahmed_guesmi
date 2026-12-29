"""Exécution des étapes du pipeline ML via des arguments CLI."""

import argparse
import json

import model_pipeline as mp

EXEMPLE = {
    "education-num": 14,
    "age": 45,
    "workclass": "Private",
    "hours-per-week": 50,
    "income": ">50K",
}


def prepare():
    """Charge et prétraite les données."""
    data = mp.prepare_data()
    print("Données préparées :", data["X_train"].shape, data["X_test"].shape)
    for famille in data["le_famille"].classes_:
        metiers = [m for m, f in data["familles"].items() if f == famille]
        print(f"  {famille:<32}{metiers}")
    return data


def train(data, params=None):
    """Entraîne le modèle."""
    model = mp.train_model(data, params)
    print("Modèle entraîné | seuils de fiabilité :", model["seuils"])
    return model


def save(model):
    """Sauvegarde le modèle."""
    print("Modèle sauvegardé :", mp.save_model(model))


def load():
    """Charge le modèle sauvegardé."""
    model = mp.load_model()
    print("Modèle chargé :", mp.MODEL_PATH)
    return model


def evaluate(model, data):
    """Évalue le modèle sur le test."""
    metrics = mp.evaluate_model(model, data)
    print("Évaluation sur adult.test :")
    for nom, valeur in metrics.items():
        print(f"  {nom:<30}{valeur}")
    return metrics


def export():
    """Exporte le meilleur modèle MLflow pour l'image Docker."""
    chemin = mp.export_mlflow_model()
    print("Artefact MLflow exporté :", chemin)
    return chemin


def predict(model, profil=None):
    """Prédit la famille de métiers d'un profil."""
    profil = profil or EXEMPLE
    resultat = mp.predict(model, profil)
    print("Profil     :", profil)
    print("Prédiction :", resultat)
    return resultat


def main():
    """Point d'entrée CLI."""
    parser = argparse.ArgumentParser(description="Pipeline ML - familles de métiers")
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument("--train", action="store_true", help="entraîner et sauvegarder")
    parser.add_argument("--evaluate", action="store_true", help="évaluer le modèle")
    parser.add_argument(
        "--predict",
        nargs="?",
        const=json.dumps(EXEMPLE),
        metavar="JSON",
        help="prédire un profil (profil d'exemple si aucun JSON n'est donné)",
    )
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.print_help()
        return

    data = prepare() if args.prepare or args.train or args.evaluate else None
    if args.train:
        save(train(data))
    if args.evaluate:
        evaluate(load(), data)
    if args.predict:
        predict(load(), json.loads(args.predict))


if __name__ == "__main__":
    main()
