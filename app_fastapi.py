from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="API de Détection du Cancer du Sein",
    description="API pour prédire si une tumeur est bénigne ou maligne à partir de mesures physiques.",
    version="1.0.0",
)

# 1. Charger le modèle au démarrage
model = joblib.load("model_cancer.joblib")


class PatientData(BaseModel):
    # Dictionnaire contenant les 30 caractéristiques du dataset Breast Cancer Wisconsin
    features: dict


@app.get("/")
def accueil():
    return {"message": "API de détection du cancer du sein. Voir /docs pour la documentation."}


@app.post("/predict")
def predict(data: PatientData):
    try:
        # Convertir le dictionnaire de caractéristiques en DataFrame pandas
        df_input = pd.DataFrame([data.features])

        # Prédire
        prediction = model.predict(df_input)[0]
        proba = model.predict_proba(df_input)[0, 1]

        return {
            "prediction": int(prediction),
            "label": "Maligne" if prediction == 1 else "Bénin",
            "probabilite_malignite": float(proba),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Pour lancer l'application localement :
# uvicorn app_fastapi:app --reload --host 0.0.0.0 --port 8000
