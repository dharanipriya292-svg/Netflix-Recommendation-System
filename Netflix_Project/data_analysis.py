# ==========================================
# NETFLIX RECOMMENDATION SYSTEM
# DATA INSPECTION
# ==========================================

import pandas as pd
import numpy as np

# 1. Load Dataset
df = pd.read_csv("netflix_titles.csv")

print("\nDATASET LOADED SUCCESSFULLY!")

# 2. First 5 Rows
print("\nFIRST 5 ROWS:")
print(df.head().to_string())

# 3. Last 5 Rows
print("\nLAST 5 ROWS:")
print(df.tail().to_string())

# 4. Dataset Shape
print("\nDATASET SHAPE:")
print(df.shape)

# 5. Number of Rows and Columns
print("\nNUMBER OF ROWS:", df.shape[0])
print("NUMBER OF COLUMNS:", df.shape[1])

# 6. Column Names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# 7. Dataset Information
print("\nDATASET INFORMATION:")
df.info()

# 8. Data Types
print("\nDATA TYPES:")
print(df.dtypes)

# 9. Statistical Summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe(include='all').to_string())

# 10. Missing Values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 11. Total Missing Values
print("\nTOTAL MISSING VALUES:")
print(df.isnull().sum().sum())

# 12. Duplicate Records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# 13. Unique Values
print("\nUNIQUE VALUES IN EACH COLUMN:")
print(df.nunique())

# 14. Dataset Size
print("\nTOTAL DATASET SIZE:")
print(df.size)

print("\nDATA INSPECTION COMPLETED SUCCESSFULLY!")
# ==========================================
# DATA CLEANING
# ==========================================

print("\n========== DATA CLEANING STARTED ==========")

# Create a copy of original dataset
df_cleaned = df.copy()

# Check missing values before cleaning
print("\nMISSING VALUES BEFORE CLEANING:")
print(df_cleaned.isnull().sum())

# Fill missing values in text columns
text_columns = df_cleaned.select_dtypes(
    include=['object', 'str']
).columns

for column in text_columns:
    df_cleaned[column] = df_cleaned[column].fillna("Unknown")

# Check missing values after cleaning
print("\nMISSING VALUES AFTER CLEANING:")
print(df_cleaned.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df_cleaned.duplicated().sum())

# Check dataset shape
print("\nORIGINAL DATASET SHAPE:", df.shape)
print("CLEANED DATASET SHAPE:", df_cleaned.shape)

# Save cleaned dataset
df_cleaned.to_csv("netflix_cleaned.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")
# ==========================================
# TEXT PREPROCESSING
# ==========================================

import re

print("\n========== TEXT PREPROCESSING STARTED ==========")

# Create a copy of cleaned dataset
df_processed = df_cleaned.copy()

# Function to clean text
def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Apply text cleaning to description
df_processed['description'] = df_processed['description'].apply(clean_text)

# Apply text cleaning to listed_in
df_processed['listed_in'] = df_processed['listed_in'].apply(clean_text)

# Apply text cleaning to director
df_processed['director'] = df_processed['director'].apply(clean_text)

# Apply text cleaning to cast
df_processed['cast'] = df_processed['cast'].apply(clean_text)

# Display processed data
print("\nPROCESSED DATA:")
print(df_processed[['title', 'description']].head().to_string())

# Check dataset shape
print("\nPROCESSED DATASET SHAPE:")
print(df_processed.shape)

# Save processed dataset
df_processed.to_csv("netflix_processed.csv", index=False)

print("\nPROCESSED DATASET SAVED SUCCESSFULLY!")

print("\nTEXT PREPROCESSING COMPLETED SUCCESSFULLY!")