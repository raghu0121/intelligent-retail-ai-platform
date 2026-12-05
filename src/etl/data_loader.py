
import pandas as pd
import time

start_time = time.perf_counter()

file_path = "data/raw/online_retail_II.xlsx"

print("=" * 60)
print("INTELLIGENT RETAIL AI PLATFORM")
print("Optimized Dataset Loading")
print("=" * 60)

# Open Excel using the Calamine engine
with pd.ExcelFile(file_path, engine="calamine") as excel_file:

    print("\nAvailable worksheets:")
    print(excel_file.sheet_names)

    print("\nLoading worksheet 1 of 2...", flush=True)
    df_2009 = pd.read_excel(excel_file, sheet_name=0)
    print("Worksheet 1 shape:", df_2009.shape)

    print("\nLoading worksheet 2 of 2...", flush=True)
    df_2010 = pd.read_excel(excel_file, sheet_name=1)
    print("Worksheet 2 shape:", df_2010.shape)

# Combine both worksheets
print("\nCombining worksheets...", flush=True)

df = pd.concat([df_2009, df_2010], ignore_index=True)

print("\nCombined dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head().to_string())

print("\nColumn names:")
print(df.columns.tolist())

# Validate row count
expected_rows = len(df_2009) + len(df_2010)

print("\nExpected rows:", expected_rows)
print("Actual rows:", len(df))
print("Verification passed:", len(df) == expected_rows)

# Calculate execution time
execution_time = time.perf_counter() - start_time

print(f"\nExecution time: {execution_time:.2f} seconds")
print("\nDataset loaded successfully!")
