"""
Analyse exploratoire de données (EDA) — Pandas / NumPy / Matplotlib
Dataset : Titanic (passagers du naufrage)

Étapes :
  1. Chargement et nettoyage
  2. Statistiques descriptives
  3. Visualisations (distributions, corrélations, taux de survie)
  4. Préparation pour le ML (encodage, imputation)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


# ─────────────────────────────────────────────
# 1. Chargement des données
# ─────────────────────────────────────────────

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

print("=== Analyse exploratoire — Titanic ===\n")

try:
    df = pd.read_csv(URL)
    print(f"[OK] Dataset chargé : {df.shape[0]} passagers, {df.shape[1]} colonnes")
except Exception:
    # Fallback : créer un dataset minimal pour les tests
    print("[!] Impossible de télécharger le dataset. Utilisation d'un jeu de données local.")
    df = pd.DataFrame({
        "Survived": [0, 1, 1, 0, 1, 0, 0, 1],
        "Pclass":   [3, 1, 3, 1, 3, 3, 1, 3],
        "Sex":      ["male","female","female","female","male","male","male","female"],
        "Age":      [22, 38, 26, 35, 35, None, 54, 27],
        "SibSp":    [1, 1, 0, 1, 0, 0, 0, 0],
        "Parch":    [0, 0, 0, 0, 0, 0, 0, 2],
        "Fare":     [7.25, 71.28, 7.92, 53.1, 8.05, 8.46, 51.86, 11.13],
        "Embarked": ["S","C","S","S","S","Q","S","S"],
    })


# ─────────────────────────────────────────────
# 2. Exploration initiale
# ─────────────────────────────────────────────

print("\n--- Aperçu ---")
print(df.head())

print("\n--- Types et valeurs manquantes ---")
manquants = df.isnull().sum()
manquants_pct = (manquants / len(df) * 100).round(1)
rapport_manquants = pd.DataFrame({"Manquants": manquants, "Pourcentage (%)": manquants_pct})
print(rapport_manquants[rapport_manquants["Manquants"] > 0])

print("\n--- Statistiques descriptives (variables numériques) ---")
print(df.describe().round(2))


# ─────────────────────────────────────────────
# 3. Nettoyage
# ─────────────────────────────────────────────

df_clean = df.copy()

# Imputer l'âge par la médiane par classe
df_clean["Age"] = df_clean.groupby("Pclass")["Age"].transform(
    lambda x: x.fillna(x.median())
)

# Supprimer les colonnes peu utiles ou trop manquantes
cols_a_supprimer = [c for c in ["Cabin", "Ticket", "Name", "PassengerId"] if c in df_clean.columns]
df_clean.drop(columns=cols_a_supprimer, inplace=True)

# Imputer Embarked par le mode
if "Embarked" in df_clean.columns:
    df_clean["Embarked"].fillna(df_clean["Embarked"].mode()[0], inplace=True)

print(f"\n[OK] Données nettoyées — {df_clean.isnull().sum().sum()} valeur(s) manquante(s) restante(s)")


# ─────────────────────────────────────────────
# 4. Analyses clés
# ─────────────────────────────────────────────

taux_survie_global = df_clean["Survived"].mean()
print(f"\nTaux de survie global : {taux_survie_global:.1%}")

if "Pclass" in df_clean.columns:
    print("\nTaux de survie par classe :")
    print(df_clean.groupby("Pclass")["Survived"].mean().map("{:.1%}".format).to_string())

if "Sex" in df_clean.columns:
    print("\nTaux de survie par sexe :")
    print(df_clean.groupby("Sex")["Survived"].mean().map("{:.1%}".format).to_string())


# ─────────────────────────────────────────────
# 5. Visualisations
# ─────────────────────────────────────────────

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Analyse exploratoire — Titanic", fontsize=15, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# 5a. Distribution de l'âge
ax1 = fig.add_subplot(gs[0, 0])
survives   = df_clean[df_clean["Survived"] == 1]["Age"].dropna()
non_surviv = df_clean[df_clean["Survived"] == 0]["Age"].dropna()
ax1.hist(non_surviv, bins=20, alpha=0.6, color="#e74c3c", label="Décédé")
ax1.hist(survives,   bins=20, alpha=0.6, color="#2ecc71", label="Survivant")
ax1.set_xlabel("Âge"); ax1.set_ylabel("Nombre"); ax1.set_title("Distribution de l'âge")
ax1.legend()

# 5b. Taux de survie par classe
ax2 = fig.add_subplot(gs[0, 1])
if "Pclass" in df_clean.columns:
    taux_classe = df_clean.groupby("Pclass")["Survived"].mean()
    bars = ax2.bar([f"Classe {c}" for c in taux_classe.index], taux_classe.values,
                   color=["#3498db", "#e67e22", "#e74c3c"])
    ax2.set_ylabel("Taux de survie"); ax2.set_title("Survie par classe")
    ax2.set_ylim(0, 1)
    for bar, val in zip(bars, taux_classe.values):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.02, f"{val:.0%}",
                 ha="center", fontsize=10, fontweight="bold")

# 5c. Taux de survie par sexe
ax3 = fig.add_subplot(gs[0, 2])
if "Sex" in df_clean.columns:
    taux_sexe = df_clean.groupby("Sex")["Survived"].mean()
    couleurs_sexe = {"female": "#e91e8c", "male": "#2196F3"}
    bars = ax3.bar(taux_sexe.index, taux_sexe.values,
                   color=[couleurs_sexe.get(s, "#999") for s in taux_sexe.index])
    ax3.set_ylabel("Taux de survie"); ax3.set_title("Survie par sexe")
    ax3.set_ylim(0, 1)
    for bar, val in zip(bars, taux_sexe.values):
        ax3.text(bar.get_x() + bar.get_width()/2, val + 0.02, f"{val:.0%}",
                 ha="center", fontsize=10, fontweight="bold")

# 5d. Distribution du prix du billet
ax4 = fig.add_subplot(gs[1, 0])
if "Fare" in df_clean.columns:
    df_clean["Fare"].clip(upper=300).hist(bins=30, ax=ax4, color="#9b59b6", edgecolor="white")
    ax4.set_xlabel("Prix du billet (£)"); ax4.set_ylabel("Nombre")
    ax4.set_title("Distribution des tarifs (plafonné à 300£)")

# 5e. Matrice de corrélation
ax5 = fig.add_subplot(gs[1, 1:])
cols_num = df_clean.select_dtypes(include=[np.number]).columns.tolist()
corr = df_clean[cols_num].corr()
im = ax5.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax5.set_xticks(range(len(cols_num))); ax5.set_xticklabels(cols_num, rotation=45, ha="right")
ax5.set_yticks(range(len(cols_num))); ax5.set_yticklabels(cols_num)
ax5.set_title("Matrice de corrélation")
for i in range(len(cols_num)):
    for j in range(len(cols_num)):
        ax5.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                 color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
fig.colorbar(im, ax=ax5, fraction=0.03)

plt.savefig("analyse_titanic.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n[OK] Graphiques sauvegardés : analyse_titanic.png")


# ─────────────────────────────────────────────
# 6. Préparation pour le ML (encodage)
# ─────────────────────────────────────────────

df_ml = df_clean.copy()
if "Sex" in df_ml.columns:
    df_ml["Sex"] = (df_ml["Sex"] == "female").astype(int)
if "Embarked" in df_ml.columns:
    df_ml = pd.get_dummies(df_ml, columns=["Embarked"], drop_first=True)

print("\n--- Dataset prêt pour le ML ---")
print(df_ml.dtypes)
print(f"\nShape final : {df_ml.shape}")
