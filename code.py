import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_excel("Movies_Recommendation_Dataset.xlsx")

print("Dataset Loaded Successfully!\n")
print(df.head())

vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(df['genre'])

similarity_matrix = cosine_similarity(genre_matrix)

def recommend_movies(movie_name, num_recommendations=5):
    if movie_name not in df['movie_name'].values:
        print("Movie not found in dataset.")
        return

    movie_index = df[df['movie_name'] == movie_name].index[0]

    similarity_scores = list(enumerate(similarity_matrix[movie_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print(f"\nMovies recommended for '{movie_name}':\n")

    count = 0
    for i in similarity_scores:
        if count >= num_recommendations:
            break
        if i[0] != movie_index:
            print(df.iloc[i[0]]['movie_name'])
            count += 1

print("\nAvailable Movies:\n")
print(df['movie_name'].head(20).to_string(index=False))

movie_input = input("\nEnter a movie name from the list above: ")
recommend_movies(movie_input)
