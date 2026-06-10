from data_utils import load_csv, preprocess_dataframe
from filters import filter_dataframe
import pandas as pd

def process_and_filter(file, genre_filter, rating_range, year_range, search_title):
    try:
        # Gestion robuste de rating_range, quelle que soit sa forme
        if not isinstance(rating_range, (list, tuple)) or len(rating_range) != 2:
            # Si ce n'est pas un tuple à 2 valeurs, on utilise la même valeur pour min et max
            # Conversion explicite en float pour éviter les problèmes avec les entiers
            min_rating = max_rating = float(rating_range)
        else:
            # C'est un tuple ou une liste à 2 valeurs
            min_rating, max_rating = float(rating_range[0]), float(rating_range[1])
            
        # Gestion robuste de year_range, quelle que soit sa forme
        if not isinstance(year_range, (list, tuple)) or len(year_range) != 2:
            # Si ce n'est pas un tuple à 2 valeurs, on utilise la même valeur pour min et max
            # Conversion explicite en int pour les années
            min_year = max_year = int(float(year_range))
        else:
            # C'est un tuple ou une liste à 2 valeurs
            min_year, max_year = int(float(year_range[0])), int(float(year_range[1]))
        
        # Chargement et prétraitement du dataframe
        df = load_csv(file)
        df = preprocess_dataframe(df)
        
        # Application des filtres
        filtered_df = filter_dataframe(df, genre_filter, min_rating, max_rating, (min_year, max_year), search_title)
        
        # Création d'un nouveau dataframe avec les colonnes nécessaires pour l'affichage
        display_df = filtered_df[["Series_Title", "Genre", "Released_Year", "IMDB_Rating", "Certificate", "Runtime"]].copy()
        
        # Conversion des données au format correct
        display_df["Released_Year"] = display_df["Released_Year"].astype(float)
        display_df["IMDB_Rating"] = display_df["IMDB_Rating"].astype(float)
        
        # Renommer les colonnes en français
        display_df = display_df.rename(columns={
            "Series_Title": "Titre",
            "Released_Year": "Année",
            "IMDB_Rating": "Note",
            "Certificate": "Classification",
            "Runtime": "Durée"
        })
        
        # Retour du dataframe avec les noms de colonnes traduits
        return display_df
    except Exception as e:
        # Création d'un dataframe vide avec les colonnes requises en cas d'erreur
        error_df = pd.DataFrame(columns=["Titre", "Genre", "Année", "Note", "Classification", "Durée"])
        error_df.loc[0] = ["Erreur de chargement", str(e), 0, 0, "", ""]
        return error_df
