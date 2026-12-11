# 🩺 Détection du cancer du sein : modèle ML + API FastAPI

Projet de machine learning de bout en bout : un modèle prédit si une tumeur du sein est **bénigne** ou **maligne** à partir de 30 mesures cellulaires. Le modèle est ensuite servi par une **API REST FastAPI**, prête à être conteneurisée avec Docker.

## 🌐 Démo en ligne

L'API est déployée sur Render : **https://breast-cancer-detection-api-g3bu.onrender.com/docs**

(Offre gratuite : la première requête après une période d'inactivité peut prendre jusqu'à une minute.)

## 🖥️ Application pour les non-programmeurs

Une interface web Streamlit (`streamlit_app/app.py`) permet d'utiliser le modèle sans écrire de code : formulaire de saisie, exemples prêts à l'emploi, résultat en couleur, et analyse d'un fichier Excel/CSV de plusieurs patients.

En local : `pip install -r streamlit_app/requirements.txt` puis `streamlit run streamlit_app/app.py`.

## 📊 Données

Le jeu de données utilisé est **Breast Cancer Wisconsin (Diagnostic)**, chargé avec `sklearn.datasets.load_breast_cancer` : 569 patientes et 30 caractéristiques (rayon, texture, périmètre, concavité…).
La cible a été recodée pour que **1 = maligne** et **0 = bénin**.

## 🔬 Démarche (notebook `model_cancer.ipynb`)

1. Chargement et exploration des données (corrélations, boxplots)
2. Découpage train/test (80/20) et baseline (`DummyClassifier`)
3. Comparaison de 5 modèles par validation croisée stratifiée (Régression logistique, SVM, KNN, Random Forest, Gradient Boosting)
4. Réglage du SVM par `GridSearchCV`, avec optimisation du **rappel** (pour ne pas manquer de tumeurs malignes)
5. Évaluation finale : matrice de confusion, courbe ROC, importance des variables par permutation
6. Sauvegarde du modèle et déploiement sous forme d'API

## ✅ Résultats (jeu de test, 114 patientes)

| Métrique | Valeur |
|---|---|
| Accuracy | 0,98 |
| Précision (maligne) | 1,00 |
| Rappel (maligne) | 0,95 |
| AUC ROC | 0,997 |

Modèle retenu : `StandardScaler` + `SVC(C=10, gamma=0.01)`.

## 📁 Structure du projet

```
├── model_cancer.ipynb   # Notebook complet : exploration, modélisation, évaluation
├── train_model.py       # Entraîne le modèle final et crée model_cancer.joblib
├── app_fastapi.py       # API FastAPI de prédiction
├── test_api.py          # Script client pour tester l'API
├── requirements.txt     # Dépendances
└── Dockerfile           # Conteneur pour le déploiement (Render, Cloud Run…)
```

## 🚀 Lancer le projet en local

```bash
pip install -r requirements.txt
python train_model.py                 # génère model_cancer.joblib
uvicorn app_fastapi:app --reload --port 8000
```

La documentation interactive est disponible sur http://localhost:8000/docs.

Dans un autre terminal :

```bash
python test_api.py
```

## 🐳 Avec Docker

```bash
docker build -t cancer-api .
docker run -p 8000:8000 cancer-api
```

## 🔌 Exemple de requête

`POST /predict`

```json
{
  "features": {
    "mean radius": 12.47,
    "mean texture": 18.6,
    "...": "les 30 caractéristiques du dataset"
  }
}
```

Réponse :

```json
{
  "prediction": 0,
  "label": "Bénin",
  "probabilite_malignite": 0.0026
}
```

## ⚠️ Avertissement

Ce projet est pédagogique. Il ne remplace en aucun cas un diagnostic médical.

## 👩‍💻 Auteure

**Paulareine Kenfack**, data scientist, titulaire d'un master en biochimie clinique.
