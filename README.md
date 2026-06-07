# 🤖 Projets IA & Data Science — Python

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn) ![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas) ![Replicate](https://img.shields.io/badge/Replicate-GenAI-black) ![Matplotlib](https://img.shields.io/badge/Matplotlib-viz-blue)

Ensemble d'expérimentations en **Intelligence Artificielle** et **Data Science** : génération d'images par IA générative, classification supervisée avec comparaison d'algorithmes ML, et analyse exploratoire de données.

---

## Modules

```
IA/
├── main.py                        # Génération d'images — Replicate API (SDXL, Flux)
├── classification/
│   └── classifieur.py             # Classification supervisée — 4 algorithmes comparés
├── analyse_donnees/
│   └── analyse.py                 # Analyse exploratoire (EDA) — dataset Titanic
└── requirements.txt
```

---

## 1. Génération d'images — IA Générative (`main.py`)

Génération d'images à partir de prompts textuels via l'API **Replicate** (Stable Diffusion XL, Flux).

```bash
export REPLICATE_API_TOKEN=ton_token
python main.py
```

Fonctionnalités :
- Génération unitaire ou en série
- Sauvegarde automatique dans `images_generees/`
- Support SDXL et Flux Schnell

---

## 2. Classification supervisée (`classification/classifieur.py`)

Comparaison de 4 algorithmes ML sur le dataset **Iris** (sklearn) avec validation croisée.

```bash
python classification/classifieur.py
```

| Algorithme | Type | Normalisation |
|---|---|---|
| KNN (k=5) | Instance-based | Oui (StandardScaler) |
| Arbre de décision | Symbolique | Non |
| Random Forest | Ensemble | Non |
| SVM (RBF) | Kernel | Oui (StandardScaler) |

Sorties générées :
- Rapport de classification (précision, rappel, F1)
- Matrice de confusion
- Graphique de comparaison des accuracy
- Visualisation de la séparation des classes

---

## 3. Analyse exploratoire de données — EDA (`analyse_donnees/analyse.py`)

Analyse complète du dataset **Titanic** : nettoyage, statistiques, visualisations, préparation ML.

```bash
python analyse_donnees/analyse.py
```

Étapes couvertes :
- Détection et imputation des valeurs manquantes (médiane par groupe, mode)
- Statistiques descriptives et corrélations
- Visualisations : distributions, taux de survie par classe/sexe, matrice de corrélation
- Encodage des variables catégorielles pour le ML

---

## Installation

```bash
git clone <url>
cd IA

python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

---

## Contexte

Expérimentations personnelles en Data Science et IA générative.  
Domaines ciblés : Data / IA — M'sili Youcef, Licence 3 Informatique, Université de Bourgogne (2025-2026).
