
import pandas as pd
import os

# STEP 1: LOAD DATASET

file_path = "data/raw/online_retail_II.xlsx"

df = pd.read_excel(file_path)

print("DATA QUALITY REPORT")
print("=" * 50)

# STEP 2: BASIC DATASET INFORMATION

print("\n1. DATASET OVERVIEW")

print("Total Rows:", len(df))
print("Total Columns:", len(df.columns))
print("Memory Usage (MB):", round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2))

# STEP 3: MISSING VALUES

print("\n2. MISSING VALUE ANALYSIS")

missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (df.isnull().sum() / len(df)) * 100
})

print(missing)

# STEP 4: DUPLICATE RECORDS

print("\n3. DUPLICATE ANALYSIS")

duplicates = df.duplicated().sum()

print("Duplicate Rows:", duplicates)
print("Duplicate Percentage:", round((duplicates / len(df)) * 100, 2), "%")

# STEP 5: INVALID VALUES

print("\n4. INVALID VALUE ANALYSIS")

print("Negative Quantities:", (df["Quantity"] < 0).sum())
print("Zero Quantities:", (df["Quantity"] == 0).sum())

print("Negative Prices:", (df["Price"] < 0).sum())
print("Zero Prices:", (df["Price"] == 0).sum())

# STEP 6: DATA TYPES

print("\n5. COLUMN DATA TYPES")

print(df.dtypes)

# STEP 7: SAVE REPORT

os.makedirs("reports", exist_ok=True)

report_path = "reports/data_quality_report.csv"

missing.to_csv(report_path)

print("\nReport saved successfully!")
print("Location:", report_path)
