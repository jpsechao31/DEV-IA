# 🚢 Projet ML — Prédiction Survie Titanic

## 📋 Description
Un projet complet de Machine Learning pour prédire si un passager du Titanic a survécu,
basé sur ses caractéristiques (âge, sexe, classe du billet, etc.).

## 🚀 Installation & Lancement

### 1. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 2. Lancer le projet
```bash
python titanic_ml.py
```

## 📁 Structure du projet
```
titanic_ml/
├── titanic_ml.py       ← Script principal (tout le code ML)
├── requirements.txt    ← Bibliothèques nécessaires
├── README.md           ← Ce fichier
├── exploration.png     ← Graphiques générés automatiquement
└── evaluation.png      ← Performances du modèle
```

## 🧠 Algorithme utilisé : Random Forest
- 100 arbres de décision qui "votent" ensemble
- Précision attendue : ~80-83%
- Avantage : robuste, facile à interpréter

## 📊 Variables utilisées
| Variable     | Description                        |
|--------------|------------------------------------|
| Pclass       | Classe du billet (1, 2 ou 3)       |
| Sex          | Sexe du passager                   |
| Age          | Âge en années                      |
| SibSp        | Nbre de frères/sœurs/conjoints     |
| Parch        | Nbre de parents/enfants            |
| Fare         | Prix du billet (en £)              |
| Embarked     | Port d'embarquement                |
| FamilySize   | Taille de la famille (calculée)    |

## 🔮 Faire une prédiction personnalisée
Dans le script, appelez la fonction :
```python
predire_survie(pclass=1, sexe='female', age=30,
               siblings=0, parents=0, fare=80)
```
