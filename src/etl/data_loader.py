
import pandas as pd

file_path = "data/raw/online_retail_II.xlsx"

excel_file = pd.ExcelFile(file_path)

print("Available worksheets:")
print(excel_file.sheet_names)

df = pd.read_excel(file_path, sheet_name=0)

print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)
