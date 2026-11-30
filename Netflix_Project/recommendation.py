
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("NETFLIX RECOMMENDATION SYSTEM STARTED!")

# Load cleaned Netflix dataset
df = pd.read_csv("netflix_cleaned.csv")

print("DATASET LOADED SUCCESSFULLY!")
print("Dataset Shape:", df.shape)

# Combine important text columns
df["combined_features"] = (
    df["type"].fillna("") + " " +
    df["listed_in"].fillna("") + " " +
    df["description"].fillna("")
)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["combined_features"])

print("TF-IDF VECTORIZATION COMPLETED!")

# Calculate Cosine Similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print("COSINE SIMILARITY CALCULATED!")

# Recommendation Function
def recommend_movies(title, num_recommendations=5):

    if title not in df["title"].values:
        print("Title not found in Netflix dataset!")
        return

    index = df[df["title"] == title].index[0]

    similarity_scores = list(enumerate(cosine_sim[index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[1:num_recommendations+1]

    recommended_indices = [i[0] for i in similarity_scores]

    print("\nRECOMMENDED TITLES:")

    for i in recommended_indices:
        print(df.iloc[i]["title"])

# Test Recommendation System
recommend_movies("Kota Factory")

print("\nRECOMMENDATION SYSTEM COMPLETED!")
scikit-learn

