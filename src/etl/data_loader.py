
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# REUSABLE DATASET LOADER
# ============================================

import pandas as pd
import time
from pathlib import Path


# Project directory configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
)


def load_retail_data(file_path=RAW_DATA_PATH):
    """
    Load and combine both worksheets of the
    Online Retail II dataset using Calamine.
    """

    start_time = time.perf_counter()

    file_path = Path(file_path)

    # Verify dataset availability
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    print("=" * 60)
    print("INTELLIGENT RETAIL AI PLATFORM")
    print("Optimized Dataset Loading")
    print("=" * 60)

    # Load both worksheets
    with pd.ExcelFile(
        file_path, engine="calamine"
    ) as excel_file:

        print("\nAvailable worksheets:")
        print(excel_file.sheet_names)

        expected_sheets = [
            "Year 2009-2010",
            "Year 2010-2011"
        ]

        datasets = []

        for sheet_name in expected_sheets:

            print(
                f"\nLoading {sheet_name}...",
                flush=True
            )

            sheet_df = pd.read_excel(
                excel_file,
                sheet_name=sheet_name
            )

            print("Worksheet shape:", sheet_df.shape)

            datasets.append(sheet_df)

    # Combine both worksheets
    print("\nCombining worksheets...", flush=True)

    df = pd.concat(datasets, ignore_index=True)

    # Validate row count
    expected_rows = sum(
        len(dataset) for dataset in datasets
    )

    if len(df) != expected_rows:
        raise ValueError(
            "Combined dataset row count mismatch."
        )

    print("\nCombined dataset shape:", df.shape)
    print("Expected rows:", expected_rows)
    print("Actual rows:", len(df))
    print("Verification passed: True")

    execution_time = time.perf_counter() - start_time

    print(
        f"\nExecution time: {execution_time:.2f} seconds"
    )

    print("\nDataset loaded successfully!")

    return df


# Execute only when this file is run directly
if __name__ == "__main__":

    df = load_retail_data()

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nColumn names:")
    print(df.columns.tolist())
