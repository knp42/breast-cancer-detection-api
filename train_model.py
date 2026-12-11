"""Entraîne le modèle SVM final et le sauvegarde dans model_cancer.joblib.

Reprend les étapes du notebook model_cancer.ipynb (sections 3 à 7).
"""
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Données : 1 = maligne, 0 = bénin
data = load_breast_cancer(as_frame=True)
df = data.frame
df["maligne"] = 1 - df["target"]
df = df.drop(columns="target")

X = df.drop(columns="maligne")
y = df["maligne"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Réglage du SVM (optimisé sur le rappel)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pipe = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
grille = {"svc__C": [0.001, 0.01, 0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0]}
gs = GridSearchCV(pipe, grille, cv=cv, scoring="recall").fit(X_train, y_train)
final = gs.best_estimator_

print("Meilleurs paramètres :", gs.best_params_)
pred = final.predict(X_test)
proba = final.predict_proba(X_test)[:, 1]
print(classification_report(y_test, pred, target_names=["Bénin", "Maligne"]))
print("AUC :", roc_auc_score(y_test, proba))

joblib.dump(final, "model_cancer.joblib")
print("Modèle sauvegardé dans model_cancer.joblib")
