
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# UNIFIED DATA CLEANING PIPELINE
# ============================================
# Adapted from Sneha's data cleaning logic
# Integrated with Raghu's full dataset loader
# ============================================

import pandas as pd
import time

from src.etl.data_loader import load_retail_data


def clean_retail_data(df):
    """
    Clean retail transactions for positive-sales
    analytics and machine learning preparation.
    """

    start_time = time.perf_counter()

    clean_df = df.copy()
    original_rows = len(clean_df)

    print("=" * 60)
    print("INTELLIGENT RETAIL AI PLATFORM")
    print("UNIFIED DATA CLEANING")
    print("=" * 60)

    print("\nOriginal records:", original_rows)

    # 1. Standardize identifier data types
    clean_df["Invoice"] = clean_df["Invoice"].astype("string")
    clean_df["StockCode"] = clean_df["StockCode"].astype("string")

    # 2. Remove duplicate records
    before = len(clean_df)

    clean_df = clean_df.drop_duplicates().copy()

    print("\nDuplicates removed:",
          before - len(clean_df))

    # 3. Remove cancelled invoices
    before = len(clean_df)

    clean_df = clean_df.loc[
        ~clean_df["Invoice"].str.upper().str.startswith(
            "C", na=False
        )
    ].copy()

    print("Cancelled records removed:",
          before - len(clean_df))

    # 4. Remove invalid quantities
    before = len(clean_df)

    clean_df = clean_df.loc[
        clean_df["Quantity"] > 0
    ].copy()

    print("Invalid quantity records removed:",
          before - len(clean_df))

    # 5. Remove invalid prices
    before = len(clean_df)

    clean_df = clean_df.loc[
        clean_df["Price"] > 0
    ].copy()

    print("Invalid price records removed:",
          before - len(clean_df))

    # 6. Handle missing product descriptions
    clean_df["Description"] = (
        clean_df["Description"]
        .astype("string")
        .fillna("Unknown Product")
    )

    # 7. Validate transaction dates
    clean_df["InvoiceDate"] = pd.to_datetime(
        clean_df["InvoiceDate"],
        errors="coerce"
    )

    before = len(clean_df)

    clean_df = clean_df.dropna(
        subset=["InvoiceDate"]
    ).copy()

    print("Invalid date records removed:",
          before - len(clean_df))

    # 8. Standardize Customer ID
    # Preserve missing customer IDs
    clean_df["Customer ID"] = (
        clean_df["Customer ID"].astype("Int64")
    )

    # 9. Calculate positive-sales revenue
    clean_df["Revenue"] = (
        clean_df["Quantity"] * clean_df["Price"]
    )

    # 10. Reset dataframe index
    clean_df = clean_df.reset_index(drop=True)

    # 11. Calculate cleaning statistics
    final_rows = len(clean_df)
    removed_rows = original_rows - final_rows

    retention_rate = (
        final_rows / original_rows * 100
        if original_rows else 0
    )

    # 12. Display final cleaning summary
    print("\n" + "=" * 60)
    print("DATA CLEANING SUMMARY")
    print("=" * 60)

    print("Original records:", original_rows)
    print("Cleaned records:", final_rows)
    print("Removed records:", removed_rows)

    print(f"Data retention rate: {retention_rate:.2f}%")

    print("\nCleaned dataset shape:", clean_df.shape)

    print("\nMissing values:")
    print(clean_df.isnull().sum())

    print("\nData types:")
    print(clean_df.dtypes)

    print("\nTransaction date range:")
    print("Start:", clean_df["InvoiceDate"].min())
    print("End:", clean_df["InvoiceDate"].max())

    print("\nUnique identified customers:",
          clean_df["Customer ID"].nunique())

    print("\nTotal positive-sales revenue:",
          f"{clean_df['Revenue'].sum():,.2f}")

    execution_time = time.perf_counter() - start_time

    print(f"\nCleaning time: {execution_time:.2f} seconds")

    print("\nData cleaning completed successfully!")

    return clean_df


if __name__ == "__main__":

    raw_df = load_retail_data()

    cleaned_df = clean_retail_data(raw_df)

    print("\nFirst five cleaned records:")
    print(cleaned_df.head().to_string())
