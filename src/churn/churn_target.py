"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Churn Target Construction

Purpose:
    Validate the proposed prediction horizon using
    historical data and construct customer churn labels.
"""

import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.churn_config import (
    CUSTOMER_ID_COLUMN,
    DATE_COLUMN,
    TARGET_COLUMN,
    MINIMUM_PURCHASES,
    PREDICTION_WINDOW_DAYS,
    CHURNED,
    NOT_CHURNED,
    TRAIN_CUTOFF_DATE,
    VALIDATION_CUTOFF_DATE,
    TEST_CUTOFF_DATE,
    get_temporal_windows
)


# ============================================================
# HISTORICAL THRESHOLD VALIDATION
# ============================================================

def validate_prediction_horizon(df):

    print("\n" + "=" * 60)
    print("HISTORICAL PREDICTION HORIZON VALIDATION")
    print("=" * 60)

    # Use only data available before the training cutoff
    historical_df = df.loc[
        (df[DATE_COLUMN] < TRAIN_CUTOFF_DATE)
        & df[CUSTOMER_ID_COLUMN].notna()
    ].copy()

    historical_df["PurchaseDate"] = (
        historical_df[DATE_COLUMN].dt.normalize()
    )

    purchases = (
        historical_df[
            [CUSTOMER_ID_COLUMN, "PurchaseDate"]
        ]
        .drop_duplicates()
        .sort_values(
            [CUSTOMER_ID_COLUMN, "PurchaseDate"]
        )
    )

    intervals = (
        purchases.groupby(CUSTOMER_ID_COLUMN)["PurchaseDate"]
        .diff()
        .dt.days
        .dropna()
    )

    if intervals.empty:
        raise ValueError("No historical purchase intervals found")

    print(f"Training cutoff: {TRAIN_CUTOFF_DATE.date()}")
    print(f"Historical transactions: {len(historical_df):,}")
    print(f"Observed purchase intervals: {len(intervals):,}")

    print(
        f"Median purchase interval: "
        f"{intervals.median():.2f} days"
    )

    print(
        f"80th percentile: "
        f"{intervals.quantile(0.80):.2f} days"
    )

    print(
        f"90th percentile: "
        f"{intervals.quantile(0.90):.2f} days"
    )

    print("\nCANDIDATE PREDICTION HORIZONS")
    print("-" * 60)

    for threshold in [30, 60, 90, 120, 180]:

        coverage = (
            intervals <= threshold
        ).mean() * 100

        print(
            f"{threshold:>3} days: "
            f"{coverage:.2f}% of observed intervals"
        )

    selected_coverage = (
        intervals <= PREDICTION_WINDOW_DAYS
    ).mean() * 100

    print(
        f"\nConfigured prediction horizon: "
        f"{PREDICTION_WINDOW_DAYS} days"
    )

    print(
        f"Historical interval coverage: "
        f"{selected_coverage:.2f}%"
    )

    print("\nHistorical horizon analysis completed!")

    return selected_coverage


# ============================================================
# TEMPORAL TRANSACTION SPLITTING
# ============================================================

def split_transaction_windows(df, cutoff_date):

    windows = get_temporal_windows(cutoff_date)

    observation_start = windows["observation_start"]
    observation_end = windows["observation_end"]

    prediction_start = windows["prediction_start"]
    prediction_end = windows["prediction_end"]

    # Ensure sufficient dataset coverage
    data_start = df[DATE_COLUMN].min().normalize()
    data_end = df[DATE_COLUMN].max()

    if observation_start < data_start:
        raise ValueError(
            "Insufficient observation window coverage"
        )

    if prediction_end > data_end:
        raise ValueError(
            "Insufficient prediction window coverage"
        )

    identified_df = df.dropna(
        subset=[CUSTOMER_ID_COLUMN, DATE_COLUMN]
    )

    observation_df = identified_df.loc[
        (identified_df[DATE_COLUMN] >= observation_start)
        & (identified_df[DATE_COLUMN] < observation_end)
    ].copy()

    prediction_df = identified_df.loc[
        (identified_df[DATE_COLUMN] >= prediction_start)
        & (identified_df[DATE_COLUMN] < prediction_end)
    ].copy()

    return observation_df, prediction_df


# ============================================================
# CUSTOMER CHURN TARGET CONSTRUCTION
# ============================================================

def construct_churn_target(df, cutoff_date):

    cutoff_date = pd.Timestamp(cutoff_date).normalize()

    observation_df, prediction_df = (
        split_transaction_windows(df, cutoff_date)
    )

    # Count historical invoices for each customer
    historical_purchases = (
        observation_df.groupby(CUSTOMER_ID_COLUMN)["Invoice"]
        .nunique()
    )

    eligible_customers = historical_purchases[
        historical_purchases >= MINIMUM_PURCHASES
    ].index

    # Identify customers returning in the prediction window
    returning_customers = (
        prediction_df[CUSTOMER_ID_COLUMN].unique()
    )

    target_df = pd.DataFrame({
        CUSTOMER_ID_COLUMN: eligible_customers
    })

    target_df[TARGET_COLUMN] = CHURNED

    target_df.loc[
        target_df[CUSTOMER_ID_COLUMN].isin(
            returning_customers
        ),
        TARGET_COLUMN
    ] = NOT_CHURNED

    target_df["CutoffDate"] = cutoff_date

    target_df[TARGET_COLUMN] = (
        target_df[TARGET_COLUMN].astype("int8")
    )

    target_df = target_df.reset_index(drop=True)

    # ========================================================
    # VALIDATION CHECKS
    # ========================================================

    assert not target_df.empty, "Empty target dataset"

    assert target_df[CUSTOMER_ID_COLUMN].is_unique, (
        "Duplicate customer IDs detected"
    )

    assert target_df[CUSTOMER_ID_COLUMN].notna().all(), (
        "Missing customer IDs detected"
    )

    assert target_df[TARGET_COLUMN].isin(
        [CHURNED, NOT_CHURNED]
    ).all(), "Invalid target labels"

    assert (
        observation_df[DATE_COLUMN] < cutoff_date
    ).all(), "Observation window leakage detected"

    assert (
        prediction_df[DATE_COLUMN] >= cutoff_date
    ).all(), "Invalid prediction window"

    assert len(target_df) == len(eligible_customers), (
        "Eligible customer count mismatch"
    )

    expected_churn = (
        ~target_df[CUSTOMER_ID_COLUMN].isin(
            returning_customers
        )
    ).astype("int8")

    assert target_df[TARGET_COLUMN].eq(
        expected_churn
    ).all(), "Incorrect churn labels"

    # ========================================================
    # DISPLAY TARGET STATISTICS
    # ========================================================

    total_customers = len(target_df)

    churned_customers = (
        target_df[TARGET_COLUMN] == CHURNED
    ).sum()

    retained_customers = (
        target_df[TARGET_COLUMN] == NOT_CHURNED
    ).sum()

    churn_rate = (
        churned_customers / total_customers * 100
    )

    print(f"\nCutoff date: {cutoff_date.date()}")
    print(f"Observation transactions: {len(observation_df):,}")
    print(f"Prediction transactions: {len(prediction_df):,}")
    print(f"Eligible customers: {total_customers:,}")
    print(f"Churned customers: {churned_customers:,}")
    print(f"Returning customers: {retained_customers:,}")
    print(f"Churn rate: {churn_rate:.2f}%")

    print("\nAll 8 target validation checks: PASSED")

    return target_df


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    retail_df = load_processed_data()

    validate_prediction_horizon(retail_df)

    print("\n" + "=" * 60)
    print("TRAINING CHURN TARGET CONSTRUCTION")
    print("=" * 60)

    train_targets = construct_churn_target(
        retail_df,
        TRAIN_CUTOFF_DATE
    )

    print("\n" + "=" * 60)
    print("VALIDATION CHURN TARGET CONSTRUCTION")
    print("=" * 60)

    validation_targets = construct_churn_target(
        retail_df,
        VALIDATION_CUTOFF_DATE
    )

    print("\n" + "=" * 60)
    print("TARGET DATASET SUMMARY")
    print("=" * 60)

    print(f"Training samples: {len(train_targets):,}")

    print(
        f"Validation samples: "
        f"{len(validation_targets):,}"
    )

    print("\nSample training target records:")

    print(train_targets.head(10).to_string(index=False))

    print(
        "\nTest target construction deferred "
        "until final model evaluation."
    )

    print("\nChurn target construction completed!")