import pandas as pd

def filter_dataframe(df, genre, min_rating, max_rating, year_range, search_title):
    try:
        # Création d'une copie pour éviter de modifier le dataframe original
        filtered_df = df.copy()
        
        # Filtre de recherche par titre
        if search_title and len(str(search_title).strip()) > 0:
            filtered_df = filtered_df[filtered_df["Series_Title"].str.contains(str(search_title), case=False, na=False)]

        # Filtre par genre
        if genre and genre != "Tous" and len(str(genre).strip()) > 0:
            filtered_df = filtered_df[filtered_df["Genre"].str.contains(str(genre), case=False, na=False)]

        # S'assurer que les valeurs de rating sont des nombres
        min_rating = float(min_rating)
        max_rating = float(max_rating)
        
        # Filtre par plage de notes
        filtered_df = filtered_df[
            (filtered_df["IMDB_Rating"] >= min_rating) & 
            (filtered_df["IMDB_Rating"] <= max_rating)
        ]
        
        # S'assurer que les valeurs de year_range sont des nombres
        min_year, max_year = year_range
        min_year = int(float(min_year))
        max_year = int(float(max_year))
        
        # Filtre par plage d'années
        filtered_df = filtered_df[
            (filtered_df["Released_Year"] >= min_year) & 
            (filtered_df["Released_Year"] <= max_year)
        ]

        # Tri par note (décroissante) et réinitialisation de l'index
        filtered_df = filtered_df.sort_values(by="IMDB_Rating", ascending=False).reset_index(drop=True)
        
        # Si aucun résultat après filtrage, ajouter un message
        if filtered_df.empty:
            filtered_df = pd.DataFrame({
                "Series_Title": ["Aucun résultat trouvé"],
                "Genre": [""],
                "Released_Year": [0],
                "IMDB_Rating": [0],
                "Certificate": [""],
                "Runtime": [""]
            })
            
        return filtered_df
        
    except Exception as e:
        print(f"Erreur lors du filtrage: {e}")
        # Retourner un message d'erreur dans le dataframe
        return pd.DataFrame({
            "Series_Title": [f"Erreur de filtrage: {e}"],
            "Genre": [""],
            "Released_Year": [0],
            "IMDB_Rating": [0],
            "Certificate": [""],
            "Runtime": [""]
        })
