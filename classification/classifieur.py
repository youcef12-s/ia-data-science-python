"""
Classification supervisée — comparaison d'algorithmes ML
Dataset : Iris (sklearn) — 3 espèces de fleurs, 4 features

Algorithmes comparés :
  - K-Nearest Neighbors (KNN)
  - Arbre de décision
  - Random Forest
  - SVM (Support Vector Machine)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# ─────────────────────────────────────────────
# 1. Chargement et préparation des données
# ─────────────────────────────────────────────

iris = load_iris()
X, y = iris.data, iris.target
noms_classes = iris.target_names      # ['setosa', 'versicolor', 'virginica']
noms_features = iris.feature_names   # longueur/largeur sépales et pétales

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalisation (important pour KNN et SVM)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ─────────────────────────────────────────────
# 2. Définition des modèles
# ─────────────────────────────────────────────

modeles = {
    "KNN (k=5)":        KNeighborsClassifier(n_neighbors=5),
    "Arbre de décision": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest":     RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF)":         SVC(kernel="rbf", C=1.0, random_state=42),
}


# ─────────────────────────────────────────────
# 3. Entraînement, évaluation et comparaison
# ─────────────────────────────────────────────

print("=" * 60)
print("  COMPARAISON DES ALGORITHMES — DATASET IRIS")
print("=" * 60)
print(f"  Train : {len(X_train)} exemples | Test : {len(X_test)} exemples\n")

resultats = {}

for nom, modele in modeles.items():
    # Données normalisées pour KNN et SVM, brutes pour les arbres
    if nom in ("KNN (k=5)", "SVM (RBF)"):
        modele.fit(X_train_sc, y_train)
        y_pred = modele.predict(X_test_sc)
        scores_cv = cross_val_score(modele, scaler.transform(X), y, cv=5)
    else:
        modele.fit(X_train, y_train)
        y_pred = modele.predict(X_test)
        scores_cv = cross_val_score(modele, X, y, cv=5)

    acc = (y_pred == y_test).mean()
    resultats[nom] = {"accuracy": acc, "cv_mean": scores_cv.mean(), "cv_std": scores_cv.std()}

    print(f"  {nom:<22} Accuracy : {acc:.2%}  | CV 5-fold : {scores_cv.mean():.2%} ± {scores_cv.std():.2%}")

print()


# ─────────────────────────────────────────────
# 4. Rapport détaillé du meilleur modèle
# ─────────────────────────────────────────────

meilleur_nom = max(resultats, key=lambda k: resultats[k]["accuracy"])
print(f"  Meilleur modèle : {meilleur_nom} ({resultats[meilleur_nom]['accuracy']:.2%})\n")

modele_final = modeles[meilleur_nom]
if meilleur_nom in ("KNN (k=5)", "SVM (RBF)"):
    y_pred_final = modele_final.predict(X_test_sc)
else:
    y_pred_final = modele_final.predict(X_test)

print(classification_report(y_test, y_pred_final, target_names=noms_classes))


# ─────────────────────────────────────────────
# 5. Visualisations
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Classification Iris — Analyse", fontsize=14, fontweight="bold")

# 5a. Comparaison des accuracy
noms = list(resultats.keys())
accs = [resultats[n]["accuracy"] for n in noms]
couleurs = ["#4CAF50" if n == meilleur_nom else "#2196F3" for n in noms]
axes[0].barh(noms, accs, color=couleurs)
axes[0].set_xlim(0.85, 1.01)
axes[0].set_xlabel("Accuracy (test set)")
axes[0].set_title("Comparaison des modèles")
for i, v in enumerate(accs):
    axes[0].text(v + 0.001, i, f"{v:.2%}", va="center", fontsize=9)

# 5b. Matrice de confusion du meilleur modèle
cm = confusion_matrix(y_test, y_pred_final)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=noms_classes)
disp.plot(ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title(f"Matrice de confusion ({meilleur_nom})")

# 5c. Scatter : longueur pétale vs largeur pétale (les 2 features les plus discriminantes)
couleurs_points = ["#e74c3c", "#3498db", "#2ecc71"]
for i, (classe, couleur) in enumerate(zip(noms_classes, couleurs_points)):
    masque = y == i
    axes[2].scatter(X[masque, 2], X[masque, 3], c=couleur, label=classe, alpha=0.7, edgecolors="k", linewidths=0.3)
axes[2].set_xlabel("Longueur pétale (cm)")
axes[2].set_ylabel("Largeur pétale (cm)")
axes[2].set_title("Séparation des classes (features pétale)")
axes[2].legend()

plt.tight_layout()
plt.savefig("resultats_classification.png", dpi=150, bbox_inches="tight")
plt.show()
print("  [OK] Graphiques sauvegardés : resultats_classification.png")
