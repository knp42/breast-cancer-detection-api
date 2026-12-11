import requests

# URL locale par défaut où tourne l'API FastAPI
URL_API = "http://localhost:8000/predict"

# Exemple de patient (échantillon X_test.iloc[0] converti en dictionnaire)
patient_data = {
    "mean radius": 12.47,
    "mean texture": 18.6,
    "mean perimeter": 81.09,
    "mean area": 481.9,
    "mean smoothness": 0.09965,
    "mean compactness": 0.08168,
    "mean concavity": 0.06107,
    "mean concave points": 0.04024,
    "mean symmetry": 0.1804,
    "mean fractal dimension": 0.0633,
    "radius error": 0.3168,
    "texture error": 1.304,
    "perimeter error": 2.127,
    "area error": 24.38,
    "smoothness error": 0.00719,
    "compactness error": 0.01511,
    "concavity error": 0.0191,
    "concave points error": 0.01037,
    "symmetry error": 0.02035,
    "fractal dimension error": 0.002886,
    "worst radius": 14.97,
    "worst texture": 24.64,
    "worst perimeter": 96.05,
    "worst area": 677.9,
    "worst smoothness": 0.1411,
    "worst compactness": 0.2378,
    "worst concavity": 0.2671,
    "worst concave points": 0.1015,
    "worst symmetry": 0.3014,
    "worst fractal dimension": 0.0875,
}

print("Envoi de la requête de prédiction à l'API...")

try:
    # L'API FastAPI attend les caractéristiques dans le champ "features"
    response = requests.post(URL_API, json={"features": patient_data})

    if response.status_code == 200:
        resultat = response.json()
        print("\n--- Réponse de l'API reçue avec succès ---")
        print(f"Verdict : {resultat['label']} (Classe: {resultat['prediction']})")
        print(f"Probabilité de malignité : {resultat['probabilite_malignite']:.2%}")
    else:
        print(f"Échec de la requête. Code statut : {response.status_code}")
        print("Détail de l'erreur :", response.text)

except requests.exceptions.ConnectionError:
    print("\nErreur : Impossible de se connecter à l'API.")
    print("Vérifiez que le serveur FastAPI est bien démarré localement sur le port 8000.")
