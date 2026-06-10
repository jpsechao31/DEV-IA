import gradio as gr
import os
from processing import process_and_filter

# Définition du chemin vers le fichier CSV par défaut
DEFAULT_CSV_PATH = os.path.join(os.path.dirname(__file__), "imdb_top_1000.csv")

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎥 Explorer le Top 1000 IMDB – Films & Séries
    
    Cet outil vous permet de rechercher et filtrer les films et séries du top 1000 IMDB.
    """)

    with gr.Tabs():
        with gr.TabItem("Filtres"):
            with gr.Row():
                with gr.Column(scale=3):
                    search_title = gr.Textbox(
                        label="🔎 Rechercher un titre",
                        placeholder="Entrez un mot-clé..."
                    )
                    
                    with gr.Row():
                        genre = gr.Dropdown(
                            choices=["Tous", "Action", "Drama", "Comedy", "Horror", "Thriller", "Romance", "Sci-Fi", "Adventure", "Fantasy", "Crime", "Biography"],
                            label="🎭 Genre", 
                            value="Tous"
                        )
                        
                        rating_slider = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=(7, 10),
                            step=0.1,
                            label="⭐ Note IMDB"
                        )
                    
                    with gr.Row():
                        year_slider = gr.Slider(
                            minimum=1920,
                            maximum=2023,
                            value=(2000, 2023),
                            step=1,
                            label="📅 Année de sortie"
                        )
                        
                        btn = gr.Button("🔍 Afficher les résultats", variant="primary")
            
            gr.Markdown("""
            ### 💡 Conseils d'utilisation :
            - Plus vous ajoutez de filtres, plus les résultats seront précis.
            - Les films sont classés par note IMDB décroissante.
            - Utilisez la barre de défilement pour parcourir tous les résultats.
            """)
            
        with gr.TabItem("À propos"):
            gr.Markdown("""
            ### À propos de cette application
            
            Cette application a été créée avec Gradio pour explorer les films et séries du top 1000 IMDB.
            
            #### Structure des données
            La base de données contient les informations suivantes pour chaque film/série :
            - **Titre** : Nom du film ou de la série
            - **Genre** : Catégorie du film (Action, Drame, Comédie, etc.)
            - **Année** : Année de sortie
            - **Note** : Note IMDB sur 10
            - **Certificat** : Classification du film (PG, R, etc.)
            - **Durée** : Durée du film
            
            #### Source des données
            Les données proviennent du top 1000 des films et séries sur IMDB.
            """)

    # Zone d'affichage des résultats avec défilement
    output = gr.Dataframe(
        headers=["Titre", "Genre", "Année", "Note", "Certificat", "Durée"],
        datatype=["str", "str", "number", "number", "str", "str"],
        label="🎬 Résultats filtrés",
        row_count=15
    )
    
    # Fonction pour filtrer les données
    def filter_data(genre_filter, rating_range, year_range, search_title):
        return process_and_filter(DEFAULT_CSV_PATH, genre_filter, rating_range, year_range, search_title)
    
    # Configuration de l'événement du bouton
    btn.click(
        fn=filter_data,
        inputs=[genre, rating_slider, year_slider, search_title],
        outputs=output
    )
    
    # Chargement des données par défaut au démarrage
    demo.load(
        fn=filter_data,
        inputs=[
            gr.State("Tous"), 
            gr.State((7, 10)), 
            gr.State((2000, 2023)), 
            gr.State("")
        ],
        outputs=output
    )

# Lancement de l'application
demo.launch(server_name="0.0.0.0", server_port=7860)
