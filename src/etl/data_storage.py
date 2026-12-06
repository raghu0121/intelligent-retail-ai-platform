
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# PARQUET DATA STORAGE
# ============================================

import pandas as pd
import time
from pathlib import Path

from src.etl.data_loader import load_retail_data
from src.etl.data_cleaner import clean_retail_data


# Project directory configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

PARQUET_PATH = (
    PROCESSED_DATA_DIR / "cleaned_retail_data.parquet"
)


def save_retail_data(df, file_path=PARQUET_PATH):
    """
    Save the cleaned retail dataset in Parquet format.
    """

    start_time = time.perf_counter()

    file_path = Path(file_path)

    # Create output directory if necessary
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("PARQUET DATA STORAGE")
    print("=" * 60)

    # Save dataset
    df.to_parquet(
        file_path,
        engine="pyarrow",
        compression="snappy",
        index=False
    )

    # Verify file availability
    if not file_path.is_file():
        raise FileNotFoundError(
            "Parquet file was not created."
        )

    file_size_mb = (
        file_path.stat().st_size / (1024 ** 2)
    )

    execution_time = (
        time.perf_counter() - start_time
    )

    print("\nParquet file saved successfully!")
    print("Location:", file_path)
    print("Rows saved:", len(df))
    print("Columns saved:", len(df.columns))

    print(f"File size: {file_size_mb:.2f} MiB")
    print(f"Saving time: {execution_time:.2f} seconds")

    return file_path


def load_processed_data(file_path=PARQUET_PATH):
    """
    Load the cleaned dataset from Parquet storage.
    """

    start_time = time.perf_counter()

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found: {file_path}"
        )

    df = pd.read_parquet(
        file_path,
        engine="pyarrow"
    )

    execution_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)
    print("PROCESSED DATASET LOADING")
    print("=" * 60)

    print("Dataset shape:", df.shape)

    print(
        f"Loading time: {execution_time:.2f} seconds"
    )

    return df


if __name__ == "__main__":

    # Load original dataset
    raw_df = load_retail_data()

    # Clean original dataset
    cleaned_df = clean_retail_data(raw_df)

    # Save cleaned dataset
    saved_path = save_retail_data(cleaned_df)

    # Reload saved dataset
    saved_df = load_processed_data(saved_path)

    # Verify saved dataset
    print("\n" + "=" * 60)
    print("PARQUET DATASET VERIFICATION")
    print("=" * 60)

    print("Original cleaned shape:", cleaned_df.shape)
    print("Reloaded dataset shape:", saved_df.shape)

    # Verify complete round-trip data integrity
    pd.testing.assert_frame_equal(
        cleaned_df,
        saved_df
    )

    print("Data integrity verification: PASSED")

    print("\nReloaded data types:")
    print(saved_df.dtypes)

    print("\nFirst five records:")
    print(saved_df.head().to_string())

    print("\nParquet storage pipeline completed!")
