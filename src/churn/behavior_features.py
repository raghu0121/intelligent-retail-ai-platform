"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Advanced Customer Behaviour Features

Purpose:
    Generate purchasing interval, spending variability,
    recent activity and momentum features.
"""

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.churn_config import (
    CUSTOMER_ID_COLUMN,
    DATE_COLUMN,
    MINIMUM_PURCHASES,
    TRAIN_CUTOFF_DATE,
    VALIDATION_CUTOFF_DATE
)

from src.churn.rfm_features import get_observation_data


BEHAVIOR_FEATURE_COLUMNS = [
    "PurchaseDays",
    "AveragePurchaseInterval",
    "PurchaseIntervalStd",
    "MaxPurchaseInterval",
    "HasRepeatPurchaseDays",
    "AverageBasketSize",
    "OrderValueStd",
    "Recent30DayOrders",
    "Recent60DayOrders",
    "Recent30DayRevenue",
    "Recent60DayRevenue",
    "RevenueMomentum",
    "OrderMomentum"
]


def create_behavior_features(df, cutoff_date):

    cutoff_date = pd.Timestamp(cutoff_date).normalize()

    print("\n" + "=" * 60)
    print("ADVANCED CUSTOMER BEHAVIOUR FEATURES")
    print("=" * 60)

    print(f"Cutoff date: {cutoff_date.date()}")

    observation_df = get_observation_data(
        df,
        cutoff_date
    )

    customer_col = CUSTOMER_ID_COLUMN

    # ========================================================
    # 1. CUSTOMER ELIGIBILITY
    # ========================================================

    frequency = (
        observation_df.groupby(customer_col)["Invoice"]
        .nunique()
    )

    eligible_customers = frequency[
        frequency >= MINIMUM_PURCHASES
    ].index

    features = pd.DataFrame(
        index=eligible_customers
    )

    # ========================================================
    # 2. PURCHASE INTERVAL FEATURES
    # ========================================================

    observation_df["PurchaseDate"] = (
        observation_df[DATE_COLUMN].dt.normalize()
    )

    purchase_days = (
        observation_df[
            [customer_col, "PurchaseDate"]
        ]
        .drop_duplicates()
        .sort_values(
            [customer_col, "PurchaseDate"]
        )
    )

    purchase_days["PurchaseInterval"] = (
        purchase_days.groupby(customer_col)["PurchaseDate"]
        .diff()
        .dt.days
    )

    interval_features = (
        purchase_days.groupby(customer_col)
        .agg(
            PurchaseDays=("PurchaseDate", "count"),
            AveragePurchaseInterval=(
                "PurchaseInterval", "mean"
            ),
            PurchaseIntervalStd=(
                "PurchaseInterval", "std"
            ),
            MaxPurchaseInterval=(
                "PurchaseInterval", "max"
            )
        )
    )

    features = features.join(interval_features)

    features["HasRepeatPurchaseDays"] = (
        features["PurchaseDays"] > 1
    ).astype("int8")

    interval_columns = [
        "AveragePurchaseInterval",
        "PurchaseIntervalStd",
        "MaxPurchaseInterval"
    ]

    features[interval_columns] = (
        features[interval_columns].fillna(0)
    )

    # ========================================================
    # 3. INVOICE-LEVEL FEATURES
    # ========================================================

    invoice_data = (
        observation_df.groupby(
            [customer_col, "Invoice"]
        )
        .agg(
            OrderValue=("Revenue", "sum"),
            BasketSize=("Quantity", "sum")
        )
        .reset_index()
    )

    invoice_features = (
        invoice_data.groupby(customer_col)
        .agg(
            AverageBasketSize=("BasketSize", "mean"),
            OrderValueStd=("OrderValue", "std")
        )
    )

    features = features.join(invoice_features)

    features["OrderValueStd"] = (
        features["OrderValueStd"].fillna(0)
    )

    # ========================================================
    # 4. RECENT CUSTOMER ACTIVITY
    # ========================================================

    for days in [30, 60]:

        recent_start = (
            cutoff_date
            - pd.Timedelta(days=days)
        )

        recent_data = observation_df.loc[
            observation_df[DATE_COLUMN] >= recent_start
        ]

        recent_features = (
            recent_data.groupby(customer_col)
            .agg(
                Orders=("Invoice", "nunique"),
                Revenue=("Revenue", "sum")
            )
            .rename(
                columns={
                    "Orders": f"Recent{days}DayOrders",
                    "Revenue": f"Recent{days}DayRevenue"
                }
            )
        )

        features = features.join(recent_features)

        features[f"Recent{days}DayOrders"] = (
            features[f"Recent{days}DayOrders"]
            .fillna(0)
            .astype("int64")
        )

        features[f"Recent{days}DayRevenue"] = (
            features[f"Recent{days}DayRevenue"]
            .fillna(0)
        )

    # ========================================================
    # 5. PREVIOUS 30-DAY ACTIVITY
    # ========================================================

    previous_start = (
        cutoff_date - pd.Timedelta(days=60)
    )

    previous_end = (
        cutoff_date - pd.Timedelta(days=30)
    )

    previous_data = observation_df.loc[
        (observation_df[DATE_COLUMN] >= previous_start)
        & (observation_df[DATE_COLUMN] < previous_end)
    ]

    previous_features = (
        previous_data.groupby(customer_col)
        .agg(
            PreviousOrders=("Invoice", "nunique"),
            PreviousRevenue=("Revenue", "sum")
        )
        .reindex(features.index)
        .fillna(0)
    )

    previous_orders = previous_features["PreviousOrders"]

    previous_revenue = previous_features["PreviousRevenue"]

    # ========================================================
    # 6. CUSTOMER MOMENTUM FEATURES
    # ========================================================

    features["RevenueMomentum"] = (
        features["Recent30DayRevenue"]
        - previous_revenue
    ) / (
        features["Recent30DayRevenue"]
        + previous_revenue
        + 1
    )

    features["OrderMomentum"] = (
        features["Recent30DayOrders"]
        - previous_orders
    ) / (
        features["Recent30DayOrders"]
        + previous_orders
        + 1
    )

    # ========================================================
    # 7. FINAL FEATURE DATASET
    # ========================================================

    features["CutoffDate"] = cutoff_date

    features = features.reset_index()

    features = features[
        [
            customer_col,
            "CutoffDate",
            *BEHAVIOR_FEATURE_COLUMNS
        ]
    ]

    # ========================================================
    # 8. VALIDATION CHECKS
    # ========================================================

    checks = {

        "Dataset is not empty":
            not features.empty,

        "Unique customer IDs":
            features[customer_col].is_unique,

        "Correct eligible customers":
            set(features[customer_col])
            == set(eligible_customers),

        "No missing values":
            not features.isna().any().any(),

        "All numerical features are finite":
            np.isfinite(
                features[BEHAVIOR_FEATURE_COLUMNS]
                .to_numpy(dtype=float)
            ).all(),

        "Valid purchase days":
            (features["PurchaseDays"] >= 1).all(),

        "Non-negative purchase intervals":
            (
                features[interval_columns] >= 0
            ).all().all(),

        "Valid repeat purchase indicator":
            features["HasRepeatPurchaseDays"].eq(
                (features["PurchaseDays"] > 1)
                .astype("int8")
            ).all(),

        "Positive basket size":
            (features["AverageBasketSize"] > 0).all(),

        "Non-negative order value variability":
            (features["OrderValueStd"] >= 0).all(),

        "Valid recent order counts":
            (
                features["Recent60DayOrders"]
                >= features["Recent30DayOrders"]
            ).all(),

        "Valid recent revenue":
            (
                features["Recent60DayRevenue"] + 1e-8
                >= features["Recent30DayRevenue"]
            ).all(),

        "Valid revenue momentum":
            features["RevenueMomentum"].between(
                -1, 1
            ).all(),

        "Valid order momentum":
            features["OrderMomentum"].between(
                -1, 1
            ).all(),

        "No future transactions":
            (
                observation_df[DATE_COLUMN] < cutoff_date
            ).all(),

        "Correct snapshot date":
            features["CutoffDate"].eq(cutoff_date).all()
    }

    print("\nFEATURE VALIDATION")
    print("-" * 60)

    for name, result in checks.items():

        status = "PASSED" if result else "FAILED"

        print(f"{name}: {status}")

    passed = sum(bool(result) for result in checks.values())

    print(f"\nTotal checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(checks) - passed}")

    if not all(checks.values()):

        raise ValueError(
            "Advanced behaviour feature validation failed"
        )

    print("\nFEATURE DATASET SUMMARY")
    print("-" * 60)

    print(f"Customer records: {len(features):,}")
    print(f"Dataset shape: {features.shape}")

    print(
        f"Advanced ML features: "
        f"{len(BEHAVIOR_FEATURE_COLUMNS)}"
    )

    print("\nFEATURE STATISTICS")

    print(
        features[BEHAVIOR_FEATURE_COLUMNS]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nAdvanced behaviour feature engineering completed!")

    return features


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    retail_df = load_processed_data()

    print("\nTRAINING BEHAVIOUR FEATURES")

    train_features = create_behavior_features(
        retail_df,
        TRAIN_CUTOFF_DATE
    )

    print("\nVALIDATION BEHAVIOUR FEATURES")

    validation_features = create_behavior_features(
        retail_df,
        VALIDATION_CUTOFF_DATE
    )

    print("\n" + "=" * 60)
    print("FINAL BEHAVIOUR FEATURE SUMMARY")
    print("=" * 60)

    print(f"Training dataset: {train_features.shape}")

    print(
        f"Validation dataset: "
        f"{validation_features.shape}"
    )

    print(
        f"Advanced ML features: "
        f"{len(BEHAVIOR_FEATURE_COLUMNS)}"
    )

    print("\nBehaviour feature module completed successfully!")
    