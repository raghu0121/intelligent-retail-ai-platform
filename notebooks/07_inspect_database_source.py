
import pandas as pd

file_path = "data/processed/cleaned_retail_data.csv"

df = pd.read_csv(file_path, nrows=10)

print("COLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nSAMPLE RECORDS:")
print(df.head())

print("\nMISSING VALUES IN SAMPLE:")
print(df.isnull().sum())
