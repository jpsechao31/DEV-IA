# ============================================================
#  PROJET MACHINE LEARNING — TITANIC
#  Prédire la survie des passagers
# ============================================================
#
#  STRUCTURE DU PROJET :
#  1. Chargement des données
#  2. Exploration des données (EDA)
#  3. Nettoyage & préparation
#  4. Entraînement du modèle
#  5. Évaluation des performances
#  6. Prédiction sur un nouveau passager
# ============================================================

# --- ÉTAPE 0 : Importer les bibliothèques ---
import pandas as pd          # manipulation de données (tableaux)
import numpy as np           # calculs numériques
import matplotlib.pyplot as plt  # graphiques
import seaborn as sns        # graphiques avancés

from sklearn.model_selection import train_test_split  # diviser données
from sklearn.ensemble import RandomForestClassifier   # notre modèle ML
from sklearn.metrics import (accuracy_score,          # mesurer les performances
                              classification_report,
                              confusion_matrix)
from sklearn.preprocessing import LabelEncoder        # encoder les catégories

import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("  🚢  PROJET ML — PRÉDICTION SURVIE TITANIC")
print("=" * 55)


# ============================================================
# ÉTAPE 1 — CHARGEMENT DES DONNÉES
# ============================================================
print("\n📦 Étape 1 : Chargement des données...")

# On télécharge directement le dataset Titanic depuis internet
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print(f"  ✅ {len(df)} passagers chargés, {df.shape[1]} colonnes")
print(f"\n  Colonnes disponibles : {list(df.columns)}")


# ============================================================
# ÉTAPE 2 — EXPLORATION DES DONNÉES (EDA)
# ============================================================
print("\n🔍 Étape 2 : Exploration des données...")

print("\n  Aperçu des 5 premières lignes :")
print(df[['Name', 'Age', 'Sex', 'Pclass', 'Fare', 'Survived']].head())

print(f"\n  Taux de survie global : {df['Survived'].mean()*100:.1f}%")
print(f"  Valeurs manquantes :\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# Graphiques d'exploration
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("🚢 Exploration des données Titanic", fontsize=16, fontweight='bold')

# Graphique 1 : Survie par sexe
survival_sex = df.groupby('Sex')['Survived'].mean()
axes[0,0].bar(survival_sex.index, survival_sex.values * 100,
              color=['#E74C3C', '#3498DB'], edgecolor='white', linewidth=1.5)
axes[0,0].set_title('Taux de survie par sexe')
axes[0,0].set_ylabel('Taux de survie (%)')
axes[0,0].set_ylim(0, 100)
for i, v in enumerate(survival_sex.values * 100):
    axes[0,0].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')

# Graphique 2 : Survie par classe
survival_class = df.groupby('Pclass')['Survived'].mean()
colors = ['#F1C40F', '#95A5A6', '#CD7F32']
axes[0,1].bar(['1ère classe', '2ème classe', '3ème classe'],
              survival_class.values * 100,
              color=colors, edgecolor='white', linewidth=1.5)
axes[0,1].set_title('Taux de survie par classe')
axes[0,1].set_ylabel('Taux de survie (%)')
axes[0,1].set_ylim(0, 100)
for i, v in enumerate(survival_class.values * 100):
    axes[0,1].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')

# Graphique 3 : Distribution des âges
axes[1,0].hist(df[df['Survived']==1]['Age'].dropna(), bins=20,
               alpha=0.7, label='Survivants', color='#2ECC71')
axes[1,0].hist(df[df['Survived']==0]['Age'].dropna(), bins=20,
               alpha=0.7, label='Non survivants', color='#E74C3C')
axes[1,0].set_title('Distribution des âges')
axes[1,0].set_xlabel('Âge')
axes[1,0].set_ylabel('Nombre de passagers')
axes[1,0].legend()

# Graphique 4 : Matrice de corrélation
numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn',
            ax=axes[1,1], center=0, linewidths=0.5)
axes[1,1].set_title('Corrélation entre les variables')

plt.tight_layout()
plt.savefig('exploration.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Graphique d'exploration sauvegardé")


# ============================================================
# ÉTAPE 3 — NETTOYAGE & PRÉPARATION DES DONNÉES
# ============================================================
print("\n🧹 Étape 3 : Nettoyage des données...")

df_clean = df.copy()

# 3a. Gérer les valeurs manquantes
df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)   # âge manquant → médiane
df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0], inplace=True)  # port → le plus fréquent
df_clean.drop(columns=['Cabin'], inplace=True)  # trop de valeurs manquantes (77%)

# 3b. Encoder les variables textuelles en nombres
le = LabelEncoder()
df_clean['Sex_encoded'] = le.fit_transform(df_clean['Sex'])       # female=0, male=1
df_clean['Embarked_encoded'] = le.fit_transform(df_clean['Embarked'])  # C=0, Q=1, S=2

# 3c. Créer une nouvelle variable : taille de la famille
df_clean['FamilySize'] = df_clean['SibSp'] + df_clean['Parch'] + 1

# 3d. Sélectionner les variables utiles pour le modèle
features = ['Pclass', 'Sex_encoded', 'Age', 'SibSp', 'Parch',
            'Fare', 'Embarked_encoded', 'FamilySize']

X = df_clean[features]   # Variables d'entrée (ce qu'on donne au modèle)
y = df_clean['Survived'] # Variable cible (ce qu'on veut prédire)

print(f"  ✅ {X.shape[0]} passagers avec {X.shape[1]} variables")
print(f"  Variables utilisées : {features}")

# 3e. Diviser en jeu d'entraînement (80%) et de test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  ✅ Entraînement : {len(X_train)} passagers | Test : {len(X_test)} passagers")


# ============================================================
# ÉTAPE 4 — ENTRAÎNEMENT DU MODÈLE
# ============================================================
print("\n🤖 Étape 4 : Entraînement du modèle Random Forest...")

# Random Forest = une "forêt" de plusieurs arbres de décision
# Chaque arbre vote, la majorité l'emporte → très robuste !
model = RandomForestClassifier(
    n_estimators=100,    # 100 arbres dans la forêt
    max_depth=6,         # profondeur max de chaque arbre
    random_state=42      # pour reproduire les mêmes résultats
)

model.fit(X_train, y_train)  # 🎓 Le modèle apprend sur les données d'entraînement
print("  ✅ Modèle entraîné avec succès !")


# ============================================================
# ÉTAPE 5 — ÉVALUATION DES PERFORMANCES
# ============================================================
print("\n📊 Étape 5 : Évaluation des performances...")

y_pred = model.predict(X_test)  # Prédictions sur les données de test
accuracy = accuracy_score(y_test, y_pred)

print(f"\n  🎯 Précision globale : {accuracy*100:.1f}%")
print("\n  Rapport détaillé :")
print(classification_report(y_test, y_pred,
      target_names=['N\'a pas survécu', 'A survécu']))

# Graphiques d'évaluation
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("📊 Performances du modèle Random Forest", fontsize=14, fontweight='bold')

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=["Prédit : Non", "Prédit : Oui"],
            yticklabels=["Réel : Non", "Réel : Oui"])
axes[0].set_title(f'Matrice de confusion\n(Précision : {accuracy*100:.1f}%)')
axes[0].set_ylabel('Valeur réelle')

# Importance des variables
importances = pd.Series(model.feature_importances_, index=features).sort_values()
colors_imp = ['#E74C3C' if v > 0.1 else '#85929E' for v in importances.values]
importances.plot(kind='barh', ax=axes[1], color=colors_imp)
axes[1].set_title("Importance des variables\n(plus c'est long, plus c'est important)")
axes[1].set_xlabel('Importance')
axes[1].axvline(x=0.1, color='red', linestyle='--', alpha=0.5, label='Seuil 10%')
axes[1].legend()

plt.tight_layout()
plt.savefig('evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Graphiques d'évaluation sauvegardés")


# ============================================================
# ÉTAPE 6 — PRÉDICTION SUR UN NOUVEAU PASSAGER
# ============================================================
print("\n🔮 Étape 6 : Prédiction sur de nouveaux passagers...")

def predire_survie(pclass, sexe, age, siblings, parents, fare, embarked='S'):
    """
    Prédit si un passager survit.

    Paramètres :
    - pclass   : classe du billet (1, 2 ou 3)
    - sexe     : 'male' ou 'female'
    - age      : âge en années
    - siblings : nombre de frères/sœurs/conjoints à bord
    - parents  : nombre de parents/enfants à bord
    - fare     : prix du billet en £
    - embarked : port d'embarquement ('C'=Cherbourg, 'Q'=Queenstown, 'S'=Southampton)
    """
    sex_enc = 1 if sexe == 'male' else 0
    emb_map = {'C': 0, 'Q': 1, 'S': 2}
    emb_enc = emb_map.get(embarked, 2)
    family_size = siblings + parents + 1

    passager = pd.DataFrame([[pclass, sex_enc, age, siblings, parents,
                               fare, emb_enc, family_size]], columns=features)

    prediction = model.predict(passager)[0]
    probabilite = model.predict_proba(passager)[0][1]

    resultat = "✅ SURVIE" if prediction == 1 else "❌ N'A PAS SURVÉCU"
    print(f"    {resultat} (probabilité de survie : {probabilite*100:.1f}%)")
    return prediction, probabilite

print("\n  Exemple 1 — Rose (1ère classe, femme, 17 ans) :")
predire_survie(pclass=1, sexe='female', age=17, siblings=0, parents=2, fare=100)

print("\n  Exemple 2 — Jack (3ème classe, homme, 20 ans) :")
predire_survie(pclass=3, sexe='male', age=20, siblings=0, parents=0, fare=7.25)

print("\n  Exemple 3 — Enfant (2ème classe, fille, 8 ans) :")
predire_survie(pclass=2, sexe='female', age=8, siblings=1, parents=2, fare=26)

print("\n" + "=" * 55)
print("  ✅  PROJET TERMINÉ AVEC SUCCÈS !")
print("=" * 55)
print("""
  📁 Fichiers générés :
     - exploration.png  → graphiques d'analyse
     - evaluation.png   → performances du modèle

  💡 Pour personnaliser une prédiction, appelez :
     predire_survie(pclass=..., sexe='male'/'female',
                    age=..., siblings=..., parents=...,
                    fare=...)
""")
