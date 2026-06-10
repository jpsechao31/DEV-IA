import pandas as pd
import os

def load_csv(file):
    """
    Charge les données CSV depuis un chemin de fichier et retourne un DataFrame pandas.
    """
    try:
        # Chargement du fichier CSV depuis le chemin
        if isinstance(file, str) and os.path.isfile(file):
            return pd.read_csv(file)
        else:
            print("Fichier introuvable")
            return pd.DataFrame(columns=["Series_Title", "Genre", "Released_Year", "IMDB_Rating", "Certificate", "Runtime"])
    except Exception as e:
        print(f"Erreur lors du chargement du CSV: {e}")
        # Retourner un DataFrame vide avec les colonnes attendues
        return pd.DataFrame(columns=["Series_Title", "Genre", "Released_Year", "IMDB_Rating", "Certificate", "Runtime"])

def preprocess_dataframe(df):
    """
    Prétraite le DataFrame pour assurer des types de données cohérents et gérer les valeurs manquantes.
    """
    try:
        # Créer une copie pour respecter les bonnes pratiques pandas
        df = df.copy()
        
        # S'assurer que tous les noms de colonnes sont sans espaces
        df.columns = df.columns.str.strip()
        
        # Convertir les colonnes numériques aux types appropriés
        df["Released_Year"] = pd.to_numeric(df["Released_Year"], errors="coerce")
        df["IMDB_Rating"] = pd.to_numeric(df["IMDB_Rating"], errors="coerce")
        
        # Supprimer les lignes avec des valeurs manquantes dans les colonnes critiques
        df = df.dropna(subset=["Released_Year", "IMDB_Rating"])
        
        # Remplir les valeurs NaN dans les colonnes non critiques
        df["Certificate"] = df["Certificate"].fillna("Non classé")
        df["Runtime"] = df["Runtime"].fillna("Inconnue")
        df["Genre"] = df["Genre"].fillna("Non catégorisé")
        
        return df
    except Exception as e:
        print(f"Erreur lors du prétraitement du DataFrame: {e}")
        return df
