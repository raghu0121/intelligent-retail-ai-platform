"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Temporal Validation and Data Leakage Prevention

Purpose:
    Validate chronological dataset separation,
    historical feature construction and ML input integrity.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.churn_config import (
    CUSTOMER_ID_COLUMN,
    DATE_COLUMN,
    TARGET_COLUMN,
    OBSERVATION_WINDOW_DAYS,
    PREDICTION_WINDOW_DAYS,
    TRAIN_CUTOFF_DATE,
    VALIDATION_CUTOFF_DATE,
    TEST_CUTOFF_DATE,
    get_temporal_windows
)

from src.churn.dataset_builder import (
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    ML_FEATURE_COLUMNS,
    get_ml_inputs
)

from src.churn.rfm_features import (
    create_rfm_features,
    RFM_FEATURE_COLUMNS
)

from src.churn.behavior_features import (
    create_behavior_features,
    BEHAVIOR_FEATURE_COLUMNS
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

KEY_COLUMNS = [
    CUSTOMER_ID_COLUMN,
    "CutoffDate"
]

VALIDATION_RESULTS = []


# ============================================================
# VALIDATION RESULT RECORDER
# ============================================================

def record_check(category, name, result):

    result = bool(result)

    VALIDATION_RESULTS.append({
        "Category": category,
        "Check": name,
        "Status": "PASSED" if result else "FAILED"
    })

    status = "PASSED" if result else "FAILED"

    print(f"{name}: {status}")


# ============================================================
# 1. TEMPORAL WINDOW VALIDATION
# ============================================================

def validate_temporal_windows(retail_df):

    print("\nTEMPORAL WINDOW VALIDATION")
    print("-" * 60)

    cutoffs = {
        "Training": TRAIN_CUTOFF_DATE,
        "Validation": VALIDATION_CUTOFF_DATE,
        "Test": TEST_CUTOFF_DATE
    }

    windows = {}

    window_records = []

    data_start = retail_df[DATE_COLUMN].min()

    data_end = retail_df[DATE_COLUMN].max()

    for name, cutoff in cutoffs.items():

        window = get_temporal_windows(cutoff)

        windows[name] = window

        observation_days = (
            window["observation_end"]
            - window["observation_start"]
        ).days

        prediction_days = (
            window["prediction_end"]
            - window["prediction_start"]
        ).days

        print(f"\n{name.upper()} WINDOW")

        for key, value in window.items():

            print(f"{key}: {value.date()}")

        record_check(
            name,
            "Correct observation window length",
            observation_days == OBSERVATION_WINDOW_DAYS
        )

        record_check(
            name,
            "Correct prediction window length",
            prediction_days == PREDICTION_WINDOW_DAYS
        )

        record_check(
            name,
            "Observation ends before prediction transactions",
            window["observation_end"]
            == window["prediction_start"]
        )

        record_check(
            name,
            "Historical data coverage",
            window["observation_start"]
            >= data_start.normalize()
        )

        record_check(
            name,
            "Prediction data coverage",
            window["prediction_end"] <= data_end
        )

        window_records.append({
            "Dataset": name,
            **window,
            "ObservationDays": observation_days,
            "PredictionDays": prediction_days
        })

    train = windows["Training"]

    validation = windows["Validation"]

    test = windows["Test"]

    print("\nCHRONOLOGICAL SEPARATION")

    record_check(
        "Chronology",
        "Training cutoff precedes validation cutoff",
        TRAIN_CUTOFF_DATE < VALIDATION_CUTOFF_DATE
    )

    record_check(
        "Chronology",
        "Validation cutoff precedes test cutoff",
        VALIDATION_CUTOFF_DATE < TEST_CUTOFF_DATE
    )

    record_check(
        "Chronology",
        "Training labels available before validation cutoff",
        train["prediction_end"]
        <= VALIDATION_CUTOFF_DATE
    )

    record_check(
        "Chronology",
        "Validation labels available before test cutoff",
        validation["prediction_end"]
        <= TEST_CUTOFF_DATE
    )

    record_check(
        "Chronology",
        "Training and validation observation windows separated",
        train["observation_end"]
        <= validation["observation_start"]
    )

    record_check(
        "Chronology",
        "Validation and test observation windows separated",
        validation["observation_end"]
        <= test["observation_start"]
    )

    pd.DataFrame(window_records).to_csv(
        REPORT_DIR / "temporal_windows.csv",
        index=False
    )


# ============================================================
# 2. SAVED DATASET VALIDATION
# ============================================================

def validate_saved_dataset(
    dataset,
    cutoff,
    name
):

    print(f"\n{name.upper()} DATASET VALIDATION")
    print("-" * 60)

    X, y = get_ml_inputs(dataset)

    checks = {

        "Dataset is not empty":
            not dataset.empty,

        "Correct cutoff date":
            dataset["CutoffDate"].eq(cutoff).all(),

        "Unique customer snapshots":
            not dataset.duplicated(KEY_COLUMNS).any(),

        "Correct number of ML features":
            X.shape[1] == 20,

        "Correct feature order":
            list(X.columns) == ML_FEATURE_COLUMNS,

        "No missing feature values":
            not X.isna().any().any(),

        "Finite feature values":
            np.isfinite(
                X.to_numpy(dtype=float)
            ).all(),

        "Customer ID excluded":
            CUSTOMER_ID_COLUMN not in X.columns,

        "Cutoff date excluded":
            "CutoffDate" not in X.columns,

        "Churn target excluded":
            TARGET_COLUMN not in X.columns,

        "Valid binary target":
            y.isin([0, 1]).all(),

        "Feature and target row counts match":
            len(X) == len(y),

        "Feature and target indices aligned":
            X.index.equals(y.index)
    }

    for check_name, result in checks.items():

        record_check(
            name,
            check_name,
            result
        )

    return X, y


# ============================================================
# 3. FUTURE DATA LEAKAGE TEST
# ============================================================

def validate_future_data_independence(
    retail_df,
    saved_dataset,
    cutoff,
    name
):

    print(f"\n{name.upper()} FUTURE DATA LEAKAGE TEST")
    print("-" * 60)

    window = get_temporal_windows(cutoff)

    # Remove every transaction occurring on or after cutoff.
    historical_df = retail_df.loc[
        retail_df[DATE_COLUMN] < cutoff
    ].copy()

    observation_df = historical_df.loc[
        (
            historical_df[DATE_COLUMN]
            >= window["observation_start"]
        )
        & historical_df[CUSTOMER_ID_COLUMN].notna()
    ]

    record_check(
        name,
        "Historical data is not empty",
        not historical_df.empty
    )

    record_check(
        name,
        "Future transactions removed",
        historical_df[DATE_COLUMN].lt(cutoff).all()
    )

    record_check(
        name,
        "Observation transactions precede cutoff",
        observation_df[DATE_COLUMN].lt(cutoff).all()
    )

    # Reconstruct features without access to future data.
    historical_rfm = create_rfm_features(
        historical_df,
        cutoff
    )

    historical_behavior = create_behavior_features(
        historical_df,
        cutoff
    )

    historical_features = historical_rfm.merge(
        historical_behavior,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one"
    )

    historical_features = (
        historical_features[
            [*KEY_COLUMNS, *ML_FEATURE_COLUMNS]
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    original_features = (
        saved_dataset[
            [*KEY_COLUMNS, *ML_FEATURE_COLUMNS]
        ]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    # Compare original features against features generated
    # using strictly historical transactions.

    try:

        pd.testing.assert_frame_equal(
            original_features,
            historical_features,
            check_exact=True
        )

        identical = True

    except AssertionError as error:

        print(error)

        identical = False

    record_check(
        name,
        "Features unchanged after removing future data",
        identical
    )

    record_check(
        name,
        "Customer population unchanged",
        original_features[KEY_COLUMNS].equals(
            historical_features[KEY_COLUMNS]
        )
    )

    print(
        f"Historical transactions available: "
        f"{len(historical_df):,}"
    )

    print(
        f"Observation transactions: "
        f"{len(observation_df):,}"
    )


# ============================================================
# 4. INDEPENDENT TARGET VERIFICATION
# ============================================================

def validate_target_labels(
    retail_df,
    dataset,
    cutoff,
    name
):

    print(f"\n{name.upper()} TARGET VERIFICATION")
    print("-" * 60)

    window = get_temporal_windows(cutoff)

    future_transactions = retail_df.loc[
        (
            retail_df[DATE_COLUMN]
            >= window["prediction_start"]
        )
        & (
            retail_df[DATE_COLUMN]
            < window["prediction_end"]
        )
        & retail_df[CUSTOMER_ID_COLUMN].notna()
    ]

    returning_customers = set(
        future_transactions[CUSTOMER_ID_COLUMN]
    )

    expected_labels = (
        ~dataset[CUSTOMER_ID_COLUMN]
        .isin(returning_customers)
    ).astype("int8")

    actual_labels = dataset[TARGET_COLUMN]

    record_check(
        name,
        "Prediction transactions begin at cutoff or later",
        future_transactions[DATE_COLUMN]
        .ge(cutoff).all()
    )

    record_check(
        name,
        "Prediction transactions within horizon",
        future_transactions[DATE_COLUMN]
        .lt(window["prediction_end"]).all()
    )

    record_check(
        name,
        "All churn labels independently verified",
        np.array_equal(
            expected_labels.to_numpy(),
            actual_labels.to_numpy()
        )
    )


# ============================================================
# 5. CUSTOMER OVERLAP ANALYSIS
# ============================================================

def analyze_customer_overlap(
    train_df,
    validation_df
):

    print("\nCUSTOMER OVERLAP ANALYSIS")
    print("-" * 60)

    train_customers = set(
        train_df[CUSTOMER_ID_COLUMN]
    )

    validation_customers = set(
        validation_df[CUSTOMER_ID_COLUMN]
    )

    common_customers = (
        train_customers & validation_customers
    )

    training_only = (
        train_customers - validation_customers
    )

    validation_only = (
        validation_customers - train_customers
    )

    overlap_percentage = (
        len(common_customers)
        / len(validation_customers)
        * 100
    )

    print(
        f"Training customers: "
        f"{len(train_customers):,}"
    )

    print(
        f"Validation customers: "
        f"{len(validation_customers):,}"
    )

    print(
        f"Common customers: "
        f"{len(common_customers):,}"
    )

    print(
        f"Training-only customers: "
        f"{len(training_only):,}"
    )

    print(
        f"Validation-only customers: "
        f"{len(validation_only):,}"
    )

    print(
        f"Validation customer overlap: "
        f"{overlap_percentage:.2f}%"
    )

    train_keys = set(
        train_df[KEY_COLUMNS].itertuples(
            index=False,
            name=None
        )
    )

    validation_keys = set(
        validation_df[KEY_COLUMNS].itertuples(
            index=False,
            name=None
        )
    )

    record_check(
        "Customer overlap",
        "No identical snapshots across datasets",
        train_keys.isdisjoint(validation_keys)
    )

    overlap_report = pd.DataFrame([{
        "TrainingCustomers": len(train_customers),
        "ValidationCustomers": len(validation_customers),
        "CommonCustomers": len(common_customers),
        "TrainingOnlyCustomers": len(training_only),
        "ValidationOnlyCustomers": len(validation_only),
        "ValidationOverlapPercentage": overlap_percentage
    }])

    overlap_report.to_csv(
        REPORT_DIR / "customer_overlap.csv",
        index=False
    )


# ============================================================
# 6. FINAL VALIDATION REPORT
# ============================================================

def save_validation_report():

    report = pd.DataFrame(
        VALIDATION_RESULTS
    )

    report.to_csv(
        REPORT_DIR / "temporal_validation.csv",
        index=False
    )

    passed = int(
        report["Status"].eq("PASSED").sum()
    )

    failed = int(
        report["Status"].eq("FAILED").sum()
    )

    print("\n" + "=" * 60)
    print("FINAL TEMPORAL VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Total checks: {len(report)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed > 0:

        print("\nFAILED CHECKS")

        print(
            report.loc[
                report["Status"].eq("FAILED")
            ].to_string(index=False)
        )

        raise ValueError(
            "Temporal validation failed"
        )

    print("\nAll temporal validation checks: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    start_time = perf_counter()

    print("=" * 60)
    print("TEMPORAL VALIDATION AND LEAKAGE PREVENTION")
    print("=" * 60)

    retail_df = load_processed_data()

    train_df = pd.read_parquet(
        TRAIN_DATA_PATH
    )

    validation_df = pd.read_parquet(
        VALIDATION_DATA_PATH
    )

    validate_temporal_windows(
        retail_df
    )

    X_train, y_train = validate_saved_dataset(
        train_df,
        TRAIN_CUTOFF_DATE,
        "Training"
    )

    X_validation, y_validation = (
        validate_saved_dataset(
            validation_df,
            VALIDATION_CUTOFF_DATE,
            "Validation"
        )
    )

    validate_future_data_independence(
        retail_df,
        train_df,
        TRAIN_CUTOFF_DATE,
        "Training"
    )

    validate_future_data_independence(
        retail_df,
        validation_df,
        VALIDATION_CUTOFF_DATE,
        "Validation"
    )

    validate_target_labels(
        retail_df,
        train_df,
        TRAIN_CUTOFF_DATE,
        "Training"
    )

    validate_target_labels(
        retail_df,
        validation_df,
        VALIDATION_CUTOFF_DATE,
        "Validation"
    )

    analyze_customer_overlap(
        train_df,
        validation_df
    )

    save_validation_report()

    print("\nMACHINE LEARNING INPUT SUMMARY")

    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")

    print(f"X_validation: {X_validation.shape}")
    print(f"y_validation: {y_validation.shape}")

    print("\nTest dataset construction remains deferred.")

    print(
        f"\nExecution time: "
        f"{perf_counter() - start_time:.2f} seconds"
    )

    print(
        "\nTemporal validation completed successfully!"
    )