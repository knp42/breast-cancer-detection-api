# Utiliser une image Python légère
FROM python:3.10-slim

# Définir le dossier de travail dans le conteneur
WORKDIR /app

# Copier les fichiers de dépendances et installer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code et entraîner le modèle (génère model_cancer.joblib)
COPY train_model.py app_fastapi.py ./
RUN python train_model.py

# Exposer le port par défaut de FastAPI
EXPOSE 8000

# Commande pour démarrer l'application
CMD ["uvicorn", "app_fastapi:app", "--host", "0.0.0.0", "--port", "8000"]
