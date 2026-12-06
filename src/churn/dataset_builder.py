"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Machine Learning Dataset Builder

Purpose:
    Combine historical customer features and churn labels,
    validate dataset integrity and save ML-ready datasets.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.churn_config import (
    CUSTOMER_ID_COLUMN,
    TARGET_COLUMN,
    TRAIN_CUTOFF_DATE,
    VALIDATION_CUTOFF_DATE
)

from src.churn.rfm_features import (
    RFM_FEATURE_COLUMNS,
    create_rfm_features
)

from src.churn.behavior_features import (
    BEHAVIOR_FEATURE_COLUMNS,
    create_behavior_features
)

from src.churn.churn_target import (
    construct_churn_target
)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ML_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "churn"
)

TRAIN_DATA_PATH = ML_DATA_DIR / "train_dataset.parquet"

VALIDATION_DATA_PATH = (
    ML_DATA_DIR / "validation_dataset.parquet"
)

KEY_COLUMNS = [
    CUSTOMER_ID_COLUMN,
    "CutoffDate"
]

ML_FEATURE_COLUMNS = [
    *RFM_FEATURE_COLUMNS,
    *BEHAVIOR_FEATURE_COLUMNS
]

DATASET_COLUMNS = [
    *KEY_COLUMNS,
    *ML_FEATURE_COLUMNS,
    TARGET_COLUMN
]


# ============================================================
# CUSTOMER ALIGNMENT VALIDATION
# ============================================================

def validate_customer_alignment(
    rfm_df,
    behavior_df,
    target_df
):

    datasets = {
        "RFM": rfm_df,
        "Behaviour": behavior_df,
        "Target": target_df
    }

    customer_keys = {}

    for name, dataset in datasets.items():

        if dataset[KEY_COLUMNS].isna().any().any():
            raise ValueError(
                f"Missing customer keys in {name} dataset"
            )

        if dataset.duplicated(KEY_COLUMNS).any():
            raise ValueError(
                f"Duplicate customer keys in {name} dataset"
            )

        customer_keys[name] = set(
            dataset[KEY_COLUMNS].itertuples(
                index=False,
                name=None
            )
        )

    if not (
        customer_keys["RFM"]
        == customer_keys["Behaviour"]
        == customer_keys["Target"]
    ):
        raise ValueError(
            "Customer snapshot alignment failed"
        )

    print("\nCustomer snapshot alignment: PASSED")


# ============================================================
# MACHINE LEARNING DATASET CONSTRUCTION
# ============================================================

def build_ml_dataset(df, cutoff_date):

    start_time = perf_counter()

    cutoff_date = pd.Timestamp(cutoff_date).normalize()

    print("\n" + "=" * 60)
    print("MACHINE LEARNING DATASET CONSTRUCTION")
    print("=" * 60)

    print(f"Cutoff date: {cutoff_date.date()}")

    # Generate historical features
    rfm_df = create_rfm_features(
        df,
        cutoff_date
    )

    behavior_df = create_behavior_features(
        df,
        cutoff_date
    )

    # Generate future outcome labels
    target_df = construct_churn_target(
        df,
        cutoff_date
    )

    # Verify all three modules contain identical snapshots
    validate_customer_alignment(
        rfm_df,
        behavior_df,
        target_df
    )

    # Merge basic and advanced features
    dataset = rfm_df.merge(
        behavior_df,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one"
    )

    # Merge churn labels
    dataset = dataset.merge(
        target_df,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one"
    )

    # Apply consistent column order
    dataset = dataset[DATASET_COLUMNS]

    dataset = (
        dataset.sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    validate_ml_dataset(
        dataset,
        cutoff_date,
        expected_rows=len(target_df)
    )

    elapsed_time = perf_counter() - start_time

    print("\nDATASET CONSTRUCTION SUMMARY")
    print("-" * 60)

    print(f"Dataset shape: {dataset.shape}")

    print(
        f"ML features: "
        f"{len(ML_FEATURE_COLUMNS)}"
    )

    print(f"Customer snapshots: {len(dataset):,}")

    print(
        f"Construction time: "
        f"{elapsed_time:.2f} seconds"
    )

    print("\nTARGET DISTRIBUTION")
    print("-" * 60)

    target_counts = (
        dataset[TARGET_COLUMN]
        .value_counts()
        .sort_index()
    )

    for label, count in target_counts.items():

        percentage = count / len(dataset) * 100

        print(
            f"Churn = {label}: "
            f"{count:,} ({percentage:.2f}%)"
        )

    return dataset


# ============================================================
# DATASET INTEGRITY VALIDATION
# ============================================================

def validate_ml_dataset(
    dataset,
    cutoff_date,
    expected_rows
):

    print("\nML DATASET VALIDATION")
    print("-" * 60)

    checks = {

        "Dataset is not empty":
            not dataset.empty,

        "Correct dataset schema":
            list(dataset.columns) == DATASET_COLUMNS,

        "Correct feature count":
            len(ML_FEATURE_COLUMNS) == 20,

        "Unique column names":
            dataset.columns.is_unique,

        "Correct customer count":
            len(dataset) == expected_rows,

        "Unique customer snapshots":
            not dataset.duplicated(KEY_COLUMNS).any(),

        "No missing values":
            not dataset.isna().any().any(),

        "All ML features are numerical":
            all(
                pd.api.types.is_numeric_dtype(
                    dataset[column]
                )
                for column in ML_FEATURE_COLUMNS
            ),

        "All ML features are finite":
            np.isfinite(
                dataset[ML_FEATURE_COLUMNS]
                .to_numpy(dtype=float)
            ).all(),

        "Valid binary target":
            dataset[TARGET_COLUMN].isin([0, 1]).all(),

        "Both target classes exist":
            dataset[TARGET_COLUMN].nunique() == 2,

        "Correct cutoff date":
            dataset["CutoffDate"].eq(cutoff_date).all(),

        "Target excluded from feature columns":
            TARGET_COLUMN not in ML_FEATURE_COLUMNS,

        "Customer ID excluded from feature columns":
            CUSTOMER_ID_COLUMN not in ML_FEATURE_COLUMNS,

        "Cutoff date excluded from feature columns":
            "CutoffDate" not in ML_FEATURE_COLUMNS,

        "No duplicate feature names":
            len(ML_FEATURE_COLUMNS)
            == len(set(ML_FEATURE_COLUMNS))
    }

    for name, result in checks.items():

        status = "PASSED" if result else "FAILED"

        print(f"{name}: {status}")

    passed = sum(
        bool(result)
        for result in checks.values()
    )

    print(f"\nTotal checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(checks) - passed}")

    if not all(checks.values()):

        raise ValueError(
            "Machine learning dataset validation failed"
        )

    print("\nAll ML dataset validation checks: PASSED")

    return checks


# ============================================================
# PARQUET STORAGE
# ============================================================

def save_ml_dataset(dataset, file_path):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_parquet(
        file_path,
        engine="pyarrow",
        compression="snappy",
        index=False
    )

    # Reload and verify saved dataset
    reloaded_dataset = pd.read_parquet(
        file_path,
        engine="pyarrow"
    )

    pd.testing.assert_frame_equal(
        dataset,
        reloaded_dataset
    )

    file_size_kb = (
        file_path.stat().st_size / 1024
    )

    print("\nDATASET STORAGE")
    print("-" * 60)

    print(f"Saved file: {file_path}")

    print(f"File size: {file_size_kb:.2f} KiB")

    print("Parquet round-trip verification: PASSED")

    return file_path


# ============================================================
# MACHINE LEARNING INPUT EXTRACTION
# ============================================================

def get_ml_inputs(dataset):

    X = dataset[ML_FEATURE_COLUMNS].copy()

    y = dataset[TARGET_COLUMN].copy()

    return X, y


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    total_start = perf_counter()

    retail_df = load_processed_data()

    print("\nBUILDING TRAINING DATASET")

    train_dataset = build_ml_dataset(
        retail_df,
        TRAIN_CUTOFF_DATE
    )

    print("\nBUILDING VALIDATION DATASET")

    validation_dataset = build_ml_dataset(
        retail_df,
        VALIDATION_CUTOFF_DATE
    )

    # Save datasets only after both have been validated
    save_ml_dataset(
        train_dataset,
        TRAIN_DATA_PATH
    )

    save_ml_dataset(
        validation_dataset,
        VALIDATION_DATA_PATH
    )

    # Separate predictors and target labels
    X_train, y_train = get_ml_inputs(
        train_dataset
    )

    X_validation, y_validation = get_ml_inputs(
        validation_dataset
    )

    print("\n" + "=" * 60)
    print("FINAL MACHINE LEARNING DATASET SUMMARY")
    print("=" * 60)

    print(
        f"Training dataset: "
        f"{train_dataset.shape}"
    )

    print(
        f"Validation dataset: "
        f"{validation_dataset.shape}"
    )

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    print(
        f"X_validation shape: "
        f"{X_validation.shape}"
    )

    print(
        f"y_validation shape: "
        f"{y_validation.shape}"
    )

    print(
        f"\nTotal ML features: "
        f"{len(ML_FEATURE_COLUMNS)}"
    )

    print("\nML feature columns:")

    for number, feature in enumerate(
        ML_FEATURE_COLUMNS,
        start=1
    ):

        print(f"{number:>2}. {feature}")

    print(
        f"\nTotal execution time: "
        f"{perf_counter() - total_start:.2f} seconds"
    )

    print(
        "\nTest dataset construction deferred "
        "until final model evaluation."
    )

    print("\nML dataset builder completed successfully!")