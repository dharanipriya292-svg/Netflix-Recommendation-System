
# ==========================================
# NETFLIX RECOMMENDATION SYSTEM
# EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import os

# Load Processed Dataset
df = pd.read_csv("netflix_processed.csv")

print("NETFLIX DATASET LOADED SUCCESSFULLY!")

# Create folder to save charts
os.makedirs("charts", exist_ok=True)


# ==========================================
# 1. MOVIES VS TV SHOWS
# ==========================================

print("\n1. MOVIES VS TV SHOWS")

content_type = df['type'].value_counts()

print(content_type)

plt.figure(figsize=(7, 5))
content_type.plot(kind='bar')

plt.title("Movies vs TV Shows")
plt.xlabel("Content Type")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/content_type.png")
plt.show()


# ==========================================
# 2. TOP 10 COUNTRIES
# ==========================================

print("\n2. TOP 10 COUNTRIES")

countries = (
    df['country']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

countries = countries[countries != "Unknown"]

top_countries = countries.value_counts().head(10)

print(top_countries)

plt.figure(figsize=(10, 6))
top_countries.plot(kind='bar')

plt.title("Top 10 Countries on Netflix")
plt.xlabel("Country")
plt.ylabel("Number of Titles")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/top_countries.png")
plt.show()


# ==========================================
# 3. TOP 10 GENRES
# ==========================================

print("\n3. TOP 10 GENRES")

genres = (
    df['listed_in']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

genres = genres[genres != "Unknown"]

top_genres = genres.value_counts().head(10)

print(top_genres)

plt.figure(figsize=(10, 6))
top_genres.plot(kind='bar')

plt.title("Top 10 Netflix Genres")
plt.xlabel("Genre")
plt.ylabel("Number of Titles")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/top_genres.png")
plt.show()


# ==========================================
# 4. CONTENT RELEASED PER YEAR
# ==========================================

print("\n4. CONTENT RELEASED PER YEAR")

yearly_content = df['release_year'].value_counts().sort_index()

print(yearly_content.tail(20))

plt.figure(figsize=(12, 6))
yearly_content.plot(kind='line')

plt.title("Netflix Content Released Per Year")
plt.xlabel("Release Year")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.savefig("charts/yearly_content.png")
plt.show()


# ==========================================
# 5. CONTENT RATINGS
# ==========================================

print("\n5. CONTENT RATINGS")

ratings = df['rating'].value_counts().head(10)

print(ratings)

plt.figure(figsize=(10, 6))
ratings.plot(kind='bar')

plt.title("Netflix Content Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Titles")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/content_ratings.png")
plt.show()


# ==========================================
# 6. MOVIES AND TV SHOWS BY YEAR
# ==========================================

print("\n6. MOVIES AND TV SHOWS BY YEAR")

year_type = df.groupby(
    ['release_year', 'type']
).size().unstack(fill_value=0)

year_type.tail(20).plot(
    kind='line',
    figsize=(12, 6)
)

plt.title("Movies and TV Shows Released Per Year")
plt.xlabel("Release Year")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.savefig("charts/year_type.png")
plt.show()


# ==========================================
# FINAL RESULT
# ==========================================

print("\nALL EDA CHARTS CREATED SUCCESSFULLY!")
print("EDA ANALYSIS COMPLETED SUCCESSFULLY!")
print("Charts saved in charts folder.")
