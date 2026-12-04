
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# STEP 26: EXPLORATORY DATA ANALYSIS
# ============================================

# 1. Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Load the cleaned dataset

file_path = "data/processed/cleaned_retail_data.csv"

df = pd.read_csv(file_path)

# 3. Display dataset information

print("EXPLORATORY DATA ANALYSIS")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 4. Check column names

print("\nColumn Names:")
print(df.columns.tolist())

# 5. Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

# 6. Check duplicate records

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nINITIAL EDA COMPLETED SUCCESSFULLY!")
