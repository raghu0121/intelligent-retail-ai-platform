
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# DATA QUALITY VALIDATION
# ============================================

import pandas as pd
import numpy as np

from src.etl.data_storage import load_processed_data


def validate_retail_data(df):
    """
    Validate the cleaned retail dataset
    before analytics and machine learning.
    """

    print("=" * 60)
    print("INTELLIGENT RETAIL AI PLATFORM")
    print("DATA QUALITY VALIDATION")
    print("=" * 60)

    expected_columns = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
        "Revenue"
    ]

    # Define validation checks
    checks = {
        "Dataset is not empty":
            not df.empty,

        "Expected columns present":
            df.columns.tolist() == expected_columns,

        "Expected row count":
            len(df) == 1007913,

        "No duplicate records":
            df.duplicated().sum() == 0,

        "No cancelled invoices":
            not df["Invoice"].str.upper().str.startswith(
                "C", na=False
            ).any(),

        "All quantities are positive":
            (df["Quantity"] > 0).all(),

        "All prices are positive":
            (df["Price"] > 0).all(),

        "No missing transaction dates":
            df["InvoiceDate"].notna().all(),

        "Valid transaction date type":
            pd.api.types.is_datetime64_any_dtype(
                df["InvoiceDate"]
            ),

        "No missing invoice identifiers":
            df["Invoice"].notna().all(),

        "No missing product identifiers":
            df["StockCode"].notna().all(),

        "No missing product descriptions":
            df["Description"].notna().all(),

        "No missing country values":
            df["Country"].notna().all(),

        "Revenue calculation is correct":
            np.allclose(
                df["Revenue"],
                df["Quantity"] * df["Price"],
                rtol=0,
                atol=1e-8
            ),

        "All revenue values are finite":
            np.isfinite(df["Revenue"]).all(),

        "All revenue values are positive":
            (df["Revenue"] > 0).all()
    }

    # Display validation results
    print("\nVALIDATION RESULTS\n")

    for check_name, result in checks.items():

        status = "PASSED" if result else "FAILED"

        print(f"{check_name}: {status}")

    # Calculate validation summary
    total_checks = len(checks)
    passed_checks = sum(bool(result)
                        for result in checks.values())

    failed_checks = total_checks - passed_checks

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print("Total checks:", total_checks)
    print("Passed checks:", passed_checks)
    print("Failed checks:", failed_checks)

    print("\nCUSTOMER DATA AVAILABILITY")

    identified_records = df["Customer ID"].notna().sum()
    missing_records = df["Customer ID"].isna().sum()

    print("Identified customer records:", identified_records)
    print("Missing customer IDs:", missing_records)

    print("Unique identified customers:",
          df["Customer ID"].nunique())

    coverage = identified_records / len(df) * 100

    print(f"Customer identification coverage: {coverage:.2f}%")

    if failed_checks > 0:
        raise ValueError("Dataset validation failed.")

    print("\nOverall validation status: PASSED")
    print("Dataset passed all defined quality checks.")

    return checks


if __name__ == "__main__":

    df = load_processed_data()

    validate_retail_data(df)
