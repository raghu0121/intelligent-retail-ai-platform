"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: RFM Feature Engineering

Purpose:
    Generate customer-level historical features
    for machine learning without future data leakage.
"""

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.churn_config import (
    CUSTOMER_ID_COLUMN,
    DATE_COLUMN,
    OBSERVATION_WINDOW_DAYS,
    MINIMUM_PURCHASES,
    TRAIN_CUTOFF_DATE,
    VALIDATION_CUTOFF_DATE,
    get_temporal_windows
)


RFM_FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "AverageOrderValue",
    "CustomerTenure",
    "TotalQuantity",
    "UniqueProducts"
]


# ============================================================
# HISTORICAL TRANSACTION EXTRACTION
# ============================================================

def get_observation_data(df, cutoff_date):

    windows = get_temporal_windows(cutoff_date)

    observation_start = windows["observation_start"]
    observation_end = windows["observation_end"]

    if observation_start < df[DATE_COLUMN].min().normalize():
        raise ValueError(
            "Insufficient historical data coverage"
        )

    observation_df = df.loc[
        (df[DATE_COLUMN] >= observation_start)
        & (df[DATE_COLUMN] < observation_end)
        & df[CUSTOMER_ID_COLUMN].notna()
    ].copy()

    if observation_df.empty:
        raise ValueError(
            "Observation dataset is empty"
        )

    return observation_df


# ============================================================
# RFM FEATURE ENGINEERING
# ============================================================

def create_rfm_features(df, cutoff_date):

    cutoff_date = pd.Timestamp(cutoff_date).normalize()

    print("\n" + "=" * 60)
    print("RFM FEATURE ENGINEERING")
    print("=" * 60)

    observation_df = get_observation_data(
        df,
        cutoff_date
    )

    print(f"Cutoff date: {cutoff_date.date()}")

    print(
        f"Historical transactions: "
        f"{len(observation_df):,}"
    )

    # Aggregate transaction data at customer level
    features = (
        observation_df.groupby(CUSTOMER_ID_COLUMN)
        .agg(
            FirstPurchase=(DATE_COLUMN, "min"),
            LastPurchase=(DATE_COLUMN, "max"),
            Frequency=("Invoice", "nunique"),
            Monetary=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique")
        )
        .reset_index()
    )

    # Apply customer eligibility criteria
    features = features.loc[
        features["Frequency"] >= MINIMUM_PURCHASES
    ].copy()

    # Recency: calendar days since last purchase
    features["Recency"] = (
        cutoff_date
        - features["LastPurchase"].dt.normalize()
    ).dt.days

    # Tenure: calendar days since first observed purchase
    features["CustomerTenure"] = (
        cutoff_date
        - features["FirstPurchase"].dt.normalize()
    ).dt.days

    # Average spending per invoice
    features["AverageOrderValue"] = (
        features["Monetary"]
        / features["Frequency"]
    )

    # Store snapshot date
    features["CutoffDate"] = cutoff_date

    # Retain only required output columns
    features = features[
        [
            CUSTOMER_ID_COLUMN,
            "CutoffDate",
            *RFM_FEATURE_COLUMNS
        ]
    ].reset_index(drop=True)

    validate_rfm_features(
        features,
        observation_df,
        cutoff_date
    )

    print("\nFEATURE DATASET SUMMARY")
    print("-" * 60)

    print(f"Customer records: {len(features):,}")
    print(f"ML features: {len(RFM_FEATURE_COLUMNS)}")
    print(f"Dataset shape: {features.shape}")

    print("\nFEATURE STATISTICS")
    print("-" * 60)

    print(
        features[RFM_FEATURE_COLUMNS]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nSAMPLE CUSTOMER FEATURES")
    print("-" * 60)

    print(
        features.head(10)
        .round({"Monetary": 2, "AverageOrderValue": 2})
        .to_string(index=False)
    )

    print("\nRFM feature engineering completed!")

    return features


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_rfm_features(
    features,
    observation_df,
    cutoff_date
):

    print("\nFEATURE VALIDATION")
    print("-" * 60)

    expected_customers = (
        observation_df.groupby(CUSTOMER_ID_COLUMN)["Invoice"]
        .nunique()
    )

    expected_customers = expected_customers[
        expected_customers >= MINIMUM_PURCHASES
    ].index

    checks = {

        "Dataset is not empty":
            not features.empty,

        "Unique customer IDs":
            features[CUSTOMER_ID_COLUMN].is_unique,

        "No missing values":
            not features.isna().any().any(),

        "All features are finite":
            np.isfinite(
                features[RFM_FEATURE_COLUMNS]
                .to_numpy(dtype=float)
            ).all(),

        "Valid recency":
            features["Recency"].between(
                1,
                OBSERVATION_WINDOW_DAYS
            ).all(),

        "Valid customer tenure":
            features["CustomerTenure"].between(
                1,
                OBSERVATION_WINDOW_DAYS
            ).all(),

        "Tenure greater than or equal to recency":
            (
                features["CustomerTenure"]
                >= features["Recency"]
            ).all(),

        "Valid purchase frequency":
            (
                features["Frequency"]
                >= MINIMUM_PURCHASES
            ).all(),

        "Positive monetary value":
            (features["Monetary"] > 0).all(),

        "Positive average order value":
            (features["AverageOrderValue"] > 0).all(),

        "Positive total quantity":
            (features["TotalQuantity"] > 0).all(),

        "Positive unique product count":
            (features["UniqueProducts"] > 0).all(),

        "Correct average order value":
            np.allclose(
                features["AverageOrderValue"],
                features["Monetary"]
                / features["Frequency"]
            ),

        "No future transactions":
            (
                observation_df[DATE_COLUMN]
                < cutoff_date
            ).all(),

        "Correct eligible customer IDs":
            set(features[CUSTOMER_ID_COLUMN])
            == set(expected_customers),

        "Correct snapshot date":
            features["CutoffDate"].eq(cutoff_date).all()
    }

    passed = 0

    for name, result in checks.items():

        status = "PASSED" if result else "FAILED"

        print(f"{name}: {status}")

        if result:
            passed += 1

    failed = len(checks) - passed

    print(f"\nTotal checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed > 0:
        raise ValueError(
            "RFM feature validation failed"
        )

    print("\nAll RFM feature validation checks: PASSED")

    return checks


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    retail_df = load_processed_data()

    print("\nTRAINING FEATURE ENGINEERING")

    train_features = create_rfm_features(
        retail_df,
        TRAIN_CUTOFF_DATE
    )

    print("\nVALIDATION FEATURE ENGINEERING")

    validation_features = create_rfm_features(
        retail_df,
        VALIDATION_CUTOFF_DATE
    )

    print("\n" + "=" * 60)
    print("FINAL RFM FEATURE SUMMARY")
    print("=" * 60)

    print(f"Training dataset: {train_features.shape}")

    print(
        f"Validation dataset: "
        f"{validation_features.shape}"
    )

    print(f"Number of ML features: {len(RFM_FEATURE_COLUMNS)}")

    print("\nFeature columns:")

    for feature in RFM_FEATURE_COLUMNS:
        print(f" - {feature}")

    print("\nRFM feature module completed successfully!")