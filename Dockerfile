# Image de l'API FastAPI (ahmed_guesmi_4das_i9_mlops)
FROM python:3.12-slim

WORKDIR /app

# Seulement les dépendances nécessaires à l'API
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code, données (pour /retrain) et modèle exporté depuis MLflow
COPY model_pipeline.py app.py ./
COPY adult ./adult
COPY artefacts/modele_complet/model.joblib ./model.joblib

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
