"""Interface web simple pour le modèle de détection du cancer du sein.

Aucune connaissance en programmation n'est nécessaire pour l'utiliser :
on saisit les mesures (ou on dépose un fichier Excel/CSV) et on clique sur « Analyser ».
"""
import io

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Détection du cancer du sein", page_icon="🩺", layout="wide")

# --------------------------------------------------------------------------
# Libellés en français des 10 mesures (chacune existe en « moyenne », « erreur type » et « pire valeur »)
# --------------------------------------------------------------------------
MESURES = {
    "radius": "Rayon",
    "texture": "Texture",
    "perimeter": "Périmètre",
    "area": "Surface",
    "smoothness": "Lissage",
    "compactness": "Compacité",
    "concavity": "Concavité",
    "concave points": "Points concaves",
    "symmetry": "Symétrie",
    "fractal dimension": "Dimension fractale",
}
GROUPES = {
    "Valeurs moyennes": ("mean {}", "moyen(ne)"),
    "Erreurs types": ("{} error", "erreur type"),
    "Pires valeurs": ("worst {}", "pire valeur"),
}


@st.cache_resource(show_spinner="Préparation du modèle…")
def charger_modele():
    """Entraîne le modèle final du notebook (StandardScaler + SVM, C=10, gamma=0.01)."""
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = 1 - data.target  # 1 = maligne, 0 = bénin
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    modele = make_pipeline(StandardScaler(), SVC(C=10, gamma=0.01, probability=True, random_state=42))
    modele.fit(X_train, y_train)
    return modele, X, y


modele, X_ref, y_ref = charger_modele()
COLONNES = list(X_ref.columns)
EXEMPLES = {
    "Valeurs moyennes du dataset": X_ref.mean(),
    "Exemple de tumeur bénigne": X_ref[y_ref == 0].iloc[0],
    "Exemple de tumeur maligne": X_ref[y_ref == 1].iloc[0],
}


def predire(df: pd.DataFrame) -> pd.DataFrame:
    df = df[COLONNES].astype(float)
    proba = modele.predict_proba(df)[:, 1]
    resultat = pd.DataFrame(
        {
            "Résultat": ["Maligne" if p >= 0.5 else "Bénin" for p in proba],
            "Probabilité de malignité (%)": (proba * 100).round(1),
        },
        index=df.index,
    )
    return resultat


def remplir_formulaire(valeurs: pd.Series):
    for col in COLONNES:
        st.session_state[col] = float(valeurs[col])


# --------------------------------------------------------------------------
# En-tête
# --------------------------------------------------------------------------
st.title("🩺 Détection du cancer du sein")
st.markdown(
    "Cet outil estime si une tumeur du sein est **bénigne** ou **maligne** à partir des "
    "30 mesures obtenues par l'analyse d'un prélèvement par ponction (cytoponction) au microscope."
)
st.warning(
    "⚠️ Outil pédagogique : il ne remplace en aucun cas l'avis d'un médecin ou un diagnostic anatomopathologique.",
)

onglet_un, onglet_lot, onglet_info = st.tabs(
    ["👤 Analyser un patient", "📂 Analyser un fichier de patients", "ℹ️ À propos du modèle"]
)

# --------------------------------------------------------------------------
# Onglet 1 : un patient
# --------------------------------------------------------------------------
with onglet_un:
    if COLONNES[0] not in st.session_state:
        remplir_formulaire(EXEMPLES["Valeurs moyennes du dataset"])

    st.subheader("1. Saisissez les mesures du patient")
    st.caption("Pour essayer l'outil, vous pouvez charger un exemple :")
    b1, b2, b3 = st.columns(3)
    for bouton, nom in zip((b1, b2, b3), EXEMPLES):
        bouton.button(nom, on_click=remplir_formulaire, args=(EXEMPLES[nom],), use_container_width=True)

    for titre, (modele_nom, suffixe) in GROUPES.items():
        with st.expander(titre, expanded=(titre == "Valeurs moyennes")):
            cols = st.columns(5)
            for i, (cle, libelle) in enumerate(MESURES.items()):
                col = modele_nom.format(cle)
                cols[i % 5].number_input(
                    f"{libelle} ({suffixe})",
                    key=col,
                    min_value=0.0,
                    format="%.4f",
                    help=f"Nom technique : {col}",
                )

    st.subheader("2. Lancez l'analyse")
    if st.button("🔍 Analyser", type="primary", use_container_width=True):
        patient = pd.DataFrame([{c: st.session_state[c] for c in COLONNES}])
        res = predire(patient).iloc[0]
        proba = res["Probabilité de malignité (%)"]
        if res["Résultat"] == "Maligne":
            st.error(f"### 🔴 Tumeur probablement **MALIGNE**\nProbabilité de malignité : **{proba:.1f} %**")
        else:
            st.success(f"### 🟢 Tumeur probablement **BÉNIGNE**\nProbabilité de malignité : **{proba:.1f} %**")
        st.progress(min(int(round(proba)), 100), text=f"Probabilité de malignité : {proba:.1f} %")

# --------------------------------------------------------------------------
# Onglet 2 : fichier de plusieurs patients
# --------------------------------------------------------------------------
with onglet_lot:
    st.subheader("Analyser plusieurs patients d'un coup")
    st.markdown(
        "1. Téléchargez le **modèle de fichier** ci-dessous.\n"
        "2. Remplissez une ligne par patient (vous pouvez ajouter une colonne `patient` avec un identifiant).\n"
        "3. Déposez le fichier rempli (CSV ou Excel) : les résultats s'affichent et peuvent être téléchargés."
    )
    modele_fichier = X_ref.head(3).copy()
    modele_fichier.insert(0, "patient", ["P001", "P002", "P003"])
    st.download_button(
        "⬇️ Télécharger le modèle de fichier (CSV)",
        modele_fichier.to_csv(index=False).encode("utf-8"),
        file_name="modele_patients.csv",
        mime="text/csv",
    )

    fichier = st.file_uploader("Déposez votre fichier ici", type=["csv", "xlsx"])
    if fichier is not None:
        try:
            if fichier.name.lower().endswith(".xlsx"):
                df = pd.read_excel(fichier)
            else:
                df = pd.read_csv(fichier, sep=None, engine="python")
            manquantes = [c for c in COLONNES if c not in df.columns]
            if manquantes:
                st.error(
                    "Il manque ces colonnes dans votre fichier : "
                    + ", ".join(manquantes)
                    + ". Utilisez le modèle de fichier pour avoir les bons noms."
                )
            else:
                res = predire(df)
                if "patient" in df.columns:
                    res.insert(0, "Patient", df["patient"].values)
                n_mal = int((res["Résultat"] == "Maligne").sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Patients analysés", len(res))
                c2.metric("Bénin", len(res) - n_mal)
                c3.metric("Maligne", n_mal)
                st.dataframe(res, use_container_width=True, hide_index=True)
                sortie = io.BytesIO()
                pd.concat([df, res.drop(columns=["Patient"], errors="ignore")], axis=1).to_csv(sortie, index=False)
                st.download_button(
                    "⬇️ Télécharger les résultats (CSV)",
                    sortie.getvalue(),
                    file_name="resultats_patients.csv",
                    mime="text/csv",
                )
        except Exception as e:  # message clair pour un utilisateur non technique
            st.error(f"Le fichier n'a pas pu être lu. Vérifiez son format. (Détail : {e})")

# --------------------------------------------------------------------------
# Onglet 3 : informations
# --------------------------------------------------------------------------
with onglet_info:
    st.subheader("Comment fonctionne ce modèle ?")
    st.markdown(
        """
- **Données** : *Breast Cancer Wisconsin (Diagnostic)*, 569 patientes, 30 mesures des noyaux cellulaires
  calculées à partir d'images numérisées de cytoponctions.
- **Modèle** : machine à vecteurs de support (SVM) avec normalisation des données, choisi parmi 5 modèles
  et réglé pour **maximiser le rappel** (ne pas manquer de tumeurs malignes).
- **Performances sur 114 patientes jamais vues** : 98 % de bonnes réponses, AUC = 0,997,
  aucune tumeur bénigne classée maligne, 2 tumeurs malignes sur 43 classées bénignes.

**Limites** : le modèle n'a été évalué que sur ce jeu de données de référence. Il n'a pas été validé
cliniquement et ne doit pas être utilisé pour un diagnostic réel.

Code source et API : [github.com/knp42/breast-cancer-detection-api](https://github.com/knp42/breast-cancer-detection-api)

Réalisé par **Paulareine Kenfack**.
"""
    )
