
import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_excel("NETFLIX DATASET.xlsx")

# Fill missing descriptions
df["description"] = df["description"].fillna("")

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["description"])

# Calculate similarity
similarity = cosine_similarity(tfidf_matrix)

print("TF-IDF Completed!")
print("Cosine Similarity Completed!")

# Save model
with open("similarity.pkl", "wb") as file:
    pickle.dump(similarity, file)

print("Similarity file saved successfully!")
