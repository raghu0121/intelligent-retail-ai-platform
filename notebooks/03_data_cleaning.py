
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# STEP 25: DATA CLEANING AND PREPROCESSING
# ============================================

# 1. Import required libraries

import pandas as pd
import numpy as np

# 2. Load the original dataset

file_path = "data/raw/online_retail_II.xlsx"

df = pd.read_excel(file_path, sheet_name=0)

# 3. Create a working copy

clean_df = df.copy()

# 4. Display basic information

print("DATA CLEANING - INITIAL DATASET")

print("\nOriginal Dataset Shape:")
print(df.shape)

print("\nWorking Dataset Shape:")
print(clean_df.shape)

print("\nFirst 5 Records:")
print(clean_df.head())

print("\nColumn Names:")
print(clean_df.columns.tolist())

print("\nData Types:")
print(clean_df.dtypes)

# ============================================
# STEP 25.2: INVESTIGATE DATA QUALITY ISSUES
# ============================================

print("\nDATA QUALITY INVESTIGATION")

# 1. Check missing values
print("\n1. Missing Values:")
print(clean_df.isnull().sum())

# 2. Check duplicate records
print("\n2. Duplicate Records:")
print(clean_df.duplicated().sum())

# 3. Investigate cancelled invoices
print("\n3. Cancelled Invoices:")

cancelled = clean_df[
    clean_df["Invoice"].astype(str).str.startswith("C")
]

print("Cancelled invoice records:", len(cancelled))
print(cancelled.head())

# 4. Investigate negative quantities
print("\n4. Negative Quantity Records:")

negative_quantity = clean_df[
    clean_df["Quantity"] < 0
]

print("Negative quantity records:", len(negative_quantity))
print(negative_quantity.head())

# 5. Investigate zero and negative prices
print("\n5. Invalid Price Records:")

invalid_prices = clean_df[
    clean_df["Price"] <= 0
]

print("Zero or negative price records:", len(invalid_prices))
print(invalid_prices.head())

# 6. Check unique countries
print("\n6. Number of Unique Countries:")
print(clean_df["Country"].nunique())

# ============================================
# STEP 25.1: DATA CLEANING
# ============================================

print("\nDATA CLEANING PROCESS")

# Create a fresh working copy
clean_df = df.copy()

print("\nOriginal Records:", len(clean_df))

# 1. Remove duplicate records
clean_df = clean_df.drop_duplicates()

print("After removing duplicates:", len(clean_df))

# 2. Remove cancelled invoices
clean_df["Invoice"] = clean_df["Invoice"].astype(str)

clean_df = clean_df[
    ~clean_df["Invoice"].str.startswith("C", na=False)
]

print("After removing cancelled invoices:", len(clean_df))

# 3. Remove negative and zero quantities
clean_df = clean_df[clean_df["Quantity"] > 0]

print("After removing invalid quantities:", len(clean_df))

# 4. Remove zero and negative prices
clean_df = clean_df[clean_df["Price"] > 0]

print("After removing invalid prices:", len(clean_df))

# 5. Handle missing product descriptions
clean_df["Description"] = clean_df["Description"].fillna(
    "Unknown Product"
)

# 6. Calculate transaction revenue
clean_df["Revenue"] = (
    clean_df["Quantity"] * clean_df["Price"]
)

# 7. Display final dataset information
print("\nCLEANED DATASET SUMMARY")

print("Final Dataset Shape:", clean_df.shape)

print("\nMissing Values:")
print(clean_df.isnull().sum())

print("\nFirst 5 Cleaned Records:")
print(clean_df.head())

print("\nTotal Revenue:")
print(clean_df["Revenue"].sum())

print("\nTotal Quantity Sold:")
print(clean_df["Quantity"].sum())

# ============================================
# STEP 25.2: SAVE CLEANED DATASET
# ============================================

import os

# Create processed data directory
os.makedirs("data/processed", exist_ok=True)

# Save cleaned dataset
output_path = "data/processed/cleaned_retail_data.csv"

clean_df.to_csv(output_path, index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
print("Location:", output_path)

# Verify saved file
saved_df = pd.read_csv(output_path)

print("\nSAVED DATASET VERIFICATION")
print("Rows:", saved_df.shape[0])
print("Columns:", saved_df.shape[1])
print("File exists:", os.path.exists(output_path))
