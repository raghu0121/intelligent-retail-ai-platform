"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Churn Configuration

Purpose:
    Centralize machine learning configuration,
    temporal windows and churn definitions.
"""

import pandas as pd


# ============================================================
# CUSTOMER CONFIGURATION
# ============================================================

CUSTOMER_ID_COLUMN = "Customer ID"

DATE_COLUMN = "InvoiceDate"

TARGET_COLUMN = "Churn"


# ============================================================
# TEMPORAL CONFIGURATION
# ============================================================

OBSERVATION_WINDOW_DAYS = 180

PREDICTION_WINDOW_DAYS = 90

MINIMUM_PURCHASES = 1


# ============================================================
# TARGET CONFIGURATION
# ============================================================

CHURNED = 1

NOT_CHURNED = 0


# ============================================================
# MODEL CONFIGURATION
# ============================================================

RANDOM_STATE = 42


# ============================================================
# DEVELOPMENT AND EVALUATION CUTOFFS
# ============================================================

TRAIN_CUTOFF_DATE = pd.Timestamp("2010-09-01")

VALIDATION_CUTOFF_DATE = pd.Timestamp("2011-03-01")

TEST_CUTOFF_DATE = pd.Timestamp("2011-09-01")


def get_temporal_windows(cutoff_date):

    cutoff_date = pd.Timestamp(cutoff_date).normalize()

    observation_start = (
        cutoff_date
        - pd.Timedelta(days=OBSERVATION_WINDOW_DAYS)
    )

    observation_end = cutoff_date

    prediction_start = cutoff_date

    prediction_end = (
        cutoff_date
        + pd.Timedelta(days=PREDICTION_WINDOW_DAYS)
    )

    return {
        "observation_start": observation_start,
        "observation_end": observation_end,
        "prediction_start": prediction_start,
        "prediction_end": prediction_end
    }


def display_configuration():

    print("=" * 60)
    print("CUSTOMER CHURN CONFIGURATION")
    print("=" * 60)

    print(
        f"Observation window: "
        f"{OBSERVATION_WINDOW_DAYS} days"
    )

    print(
        f"Prediction window: "
        f"{PREDICTION_WINDOW_DAYS} days"
    )

    print(f"Minimum purchases: {MINIMUM_PURCHASES}")
    print(f"Customer identifier: {CUSTOMER_ID_COLUMN}")
    print(f"Target column: {TARGET_COLUMN}")
    print(f"Random state: {RANDOM_STATE}")

    print("\nTARGET DEFINITIONS")
    print("-" * 60)

    print(f"Churned: {CHURNED}")
    print(f"Not churned: {NOT_CHURNED}")

    cutoffs = {
        "Training": TRAIN_CUTOFF_DATE,
        "Validation": VALIDATION_CUTOFF_DATE,
        "Testing": TEST_CUTOFF_DATE
    }

    print("\nTEMPORAL DATASET CONFIGURATION")
    print("-" * 60)

    for name, cutoff in cutoffs.items():

        windows = get_temporal_windows(cutoff)

        print(f"\n{name} dataset")

        print(f"Cutoff date: {cutoff.date()}")

        for key, value in windows.items():

            print(f"{key}: {value.date()}")

    print("\nConfiguration loaded successfully!")


if __name__ == "__main__":

    display_configuration()