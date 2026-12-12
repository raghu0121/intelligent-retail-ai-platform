
"""Reusable RFM customer segmentation.

Original quartile scoring and segmentation rules:
    Sneha, feature/data-engineering branch.
    notebooks/06_advanced_business_analytics.py

Reusable temporal integration:
    Raghu, feature/analytics-ml branch.
"""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.rfm_features import (
    create_rfm_features,
)

from src.churn.churn_config import (
    CUSTOMER_ID_COLUMN,
    OBSERVATION_WINDOW_DAYS,
    MINIMUM_PURCHASES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "customer"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer"
)

RFM_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
]

SCORE_COLUMNS = [
    "R_Score",
    "F_Score",
    "M_Score",
]

SEGMENTS = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "At Risk",
    "Hibernating Customers",
]


# ==========================================================
# CUSTOMER SNAPSHOT
# ==========================================================


def create_customer_snapshot(retail):

    cutoff = pd.Timestamp(
        retail["InvoiceDate"].max()
    ).normalize()

    features = create_rfm_features(
        retail,
        cutoff,
    )

    return features, cutoff


# ==========================================================
# ORIGINAL SEGMENTATION RULES
# ==========================================================


def segment_customer(score):
    """Preserve Sneha's original RFM segment thresholds."""

    if not 3 <= score <= 12:
        raise ValueError("Invalid combined RFM score.")

    if score >= 10:
        return "Champions"

    if score >= 8:
        return "Loyal Customers"

    if score >= 6:
        return "Potential Loyalists"

    if score >= 4:
        return "At Risk"

    return "Hibernating Customers"


# ==========================================================
# QUARTILE SCORING
# ==========================================================


def calculate_rfm_scores(features):
    """Apply deterministic quartile-based RFM scoring."""

    required = {
        CUSTOMER_ID_COLUMN,
        "CutoffDate",
        *RFM_COLUMNS,
    }

    if not required.issubset(features.columns):
        raise ValueError("Missing required RFM columns.")

    if len(features) < 4:
        raise ValueError(
            "At least four customers are required."
        )

    if features[CUSTOMER_ID_COLUMN].isna().any():
        raise ValueError("Missing customer identifiers.")

    if not features[CUSTOMER_ID_COLUMN].is_unique:
        raise ValueError("Duplicate customer identifiers.")

    if features["CutoffDate"].isna().any():
        raise ValueError("Missing snapshot date.")

    if features["CutoffDate"].nunique() != 1:
        raise ValueError("Multiple snapshot dates.")

    values = features[RFM_COLUMNS].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite RFM values.")

    if (values <= 0).any():
        raise ValueError("Nonpositive RFM values.")

    # Deterministic tie-breaking for identical RFM values.

    result = features.sort_values(
        CUSTOMER_ID_COLUMN
    ).reset_index(drop=True).copy()

    result["R_Score"] = pd.qcut(
        result["Recency"].rank(method="first"),
        4,
        labels=[4, 3, 2, 1],
    ).astype("int64")

    result["F_Score"] = pd.qcut(
        result["Frequency"].rank(method="first"),
        4,
        labels=[1, 2, 3, 4],
    ).astype("int64")

    result["M_Score"] = pd.qcut(
        result["Monetary"].rank(method="first"),
        4,
        labels=[1, 2, 3, 4],
    ).astype("int64")

    result["RFM_Score"] = (
        result[SCORE_COLUMNS].sum(axis=1)
    )

    result["Customer_Segment"] = (
        result["RFM_Score"].map(segment_customer)
    )

    return result


# ==========================================================
# BUSINESS INTERPRETATION
# ==========================================================


def recommend_segment_action(segment):

    actions = {
        "Champions":
            "Reward loyalty and maintain engagement",

        "Loyal Customers":
            "Encourage repeat purchases and cross-selling",

        "Potential Loyalists":
            "Develop engagement and repeat purchasing",

        "At Risk":
            "Review retention and re-engagement opportunities",

        "Hibernating Customers":
            "Evaluate selective win-back campaigns",
    }

    if segment not in actions:
        raise ValueError("Unknown customer segment.")

    return actions[segment]


def add_business_recommendations(data):

    result = data.copy()

    result["SegmentRecommendedAction"] = (
        result["Customer_Segment"].map(
            recommend_segment_action
        )
    )

    result["SegmentationMethod"] = (
        "RFMQuartileCombinedScore"
    )

    result["ObservationWindowDays"] = (
        OBSERVATION_WINDOW_DAYS
    )

    return result


# ==========================================================
# SEGMENT PROFILES
# ==========================================================


def build_segment_profiles(data):

    profiles = (
        data.groupby(
            "Customer_Segment",
            as_index=False,
        )
        .agg(
            CustomerCount=(
                CUSTOMER_ID_COLUMN, "size"
            ),
            TotalRevenue=("Monetary", "sum"),
            MeanRevenue=("Monetary", "mean"),
            MedianRevenue=("Monetary", "median"),
            MeanRecency=("Recency", "mean"),
            MedianRecency=("Recency", "median"),
            MeanFrequency=("Frequency", "mean"),
            TotalOrders=("Frequency", "sum"),
            MeanRFMScore=("RFM_Score", "mean"),
            MeanOrderValue=(
                "AverageOrderValue", "mean"
            ),
        )
    )

    profiles["CustomerSharePct"] = (
        profiles["CustomerCount"]
        / len(data)
        * 100
    )

    profiles["RevenueSharePct"] = (
        profiles["TotalRevenue"]
        / data["Monetary"].sum()
        * 100
    )

    profiles["WeightedOrderValue"] = (
        profiles["TotalRevenue"]
        / profiles["TotalOrders"]
    )

    profiles["CutoffDate"] = (
        data["CutoffDate"].iloc[0]
    )

    profiles["RecommendedAction"] = (
        profiles["Customer_Segment"].map(
            recommend_segment_action
        )
    )

    return profiles.sort_values(
        "MeanRFMScore",
        ascending=False,
    ).reset_index(drop=True)


# ==========================================================
# SCORE DISTRIBUTION
# ==========================================================


def build_score_distribution(data):

    records = []

    for column in SCORE_COLUMNS:

        counts = (
            data[column]
            .value_counts()
            .reindex(range(1, 5), fill_value=0)
        )

        for score, count in counts.items():

            records.append({
                "Metric": column,
                "Score": int(score),
                "Customers": int(count),
                "CustomerSharePct": (
                    count / len(data) * 100
                ),
            })

    return pd.DataFrame(records)


# ==========================================================
# VALIDATION
# ==========================================================


def validate_segmentation(
    features,
    segmented,
    profiles,
    distribution,
    cutoff,
):

    original = features.sort_values(
        CUSTOMER_ID_COLUMN
    ).reset_index(drop=True)

    repeated = calculate_rfm_scores(
        features.sample(
            frac=1,
            random_state=42,
        )
    )

    checks = {
        "Nonempty customer segmentation":
            not segmented.empty,

        "Customer count preserved":
            len(segmented) == len(features),

        "Unique customer identifiers":
            segmented[CUSTOMER_ID_COLUMN].is_unique,

        "Customer population preserved":
            set(segmented[CUSTOMER_ID_COLUMN])
            == set(features[CUSTOMER_ID_COLUMN]),

        "Original feature values preserved":
            segmented[original.columns].equals(original),

        "Correct snapshot date":
            segmented["CutoffDate"].eq(cutoff).all(),

        "No missing RFM values":
            not segmented[RFM_COLUMNS].isna().any().any(),

        "Valid individual RFM scores":
            segmented[SCORE_COLUMNS]
            .ge(1).all().all()
            and segmented[SCORE_COLUMNS]
            .le(4).all().all(),

        "Valid combined RFM score":
            segmented["RFM_Score"]
            .between(3, 12).all(),

        "Combined score calculation correct":
            segmented["RFM_Score"].eq(
                segmented[SCORE_COLUMNS].sum(axis=1)
            ).all(),

        "Valid customer segment names":
            segmented["Customer_Segment"]
            .isin(SEGMENTS).all(),

        "Original segment rules preserved":
            segmented["Customer_Segment"].equals(
                segmented["RFM_Score"].map(
                    segment_customer
                )
            ),

        "Deterministic scoring after row shuffle":
            segmented[SCORE_COLUMNS].equals(
                repeated[SCORE_COLUMNS]
            ),

        "Customer profiles reconciled":
            profiles["CustomerCount"].sum()
            == len(segmented),

        "Revenue profiles reconciled":
            np.isclose(
                profiles["TotalRevenue"].sum(),
                segmented["Monetary"].sum(),
            ),

        "Order counts reconciled":
            profiles["TotalOrders"].sum()
            == segmented["Frequency"].sum(),

        "Customer percentages reconciled":
            np.isclose(
                profiles["CustomerSharePct"].sum(),
                100,
            ),

        "Revenue percentages reconciled":
            np.isclose(
                profiles["RevenueSharePct"].sum(),
                100,
            ),

        "Correct score distribution rows":
            len(distribution) == 12,

        "Score distribution reconciled":
            distribution.groupby("Metric")[
                "Customers"
            ].sum().eq(len(segmented)).all(),

        "All business recommendations available":
            segmented["SegmentRecommendedAction"]
            .notna().all(),

        "Observation window preserved":
            segmented["ObservationWindowDays"]
            .eq(OBSERVATION_WINDOW_DAYS).all(),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nSEGMENTATION VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():
        raise AssertionError(
            "Customer segmentation validation failed."
        )

    return validation


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    retail = load_processed_data()

    features, cutoff = create_customer_snapshot(
        retail
    )

    segmented = calculate_rfm_scores(features)

    segmented = add_business_recommendations(
        segmented
    )

    profiles = build_segment_profiles(segmented)

    distribution = build_score_distribution(
        segmented
    )

    validation = validate_segmentation(
        features,
        segmented,
        profiles,
        distribution,
        cutoff,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Customer-level data remains local.

    output_path = (
        OUTPUT_DIR / "rfm_customer_segments.parquet"
    )

    segmented.to_parquet(
        output_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    restored = pd.read_parquet(output_path)

    pd.testing.assert_frame_equal(
        segmented,
        restored,
    )

    # Aggregate reports may be version controlled.

    reports = {
        "rfm_segment_profiles.csv": profiles,

        "rfm_score_distribution.csv": distribution,

        "rfm_segmentation_validation.csv": validation,
    }

    for filename, frame in reports.items():

        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    manifest = {
        "schema_version": 1,

        "cutoff_date": str(cutoff.date()),

        "observation_window_days":
            OBSERVATION_WINDOW_DAYS,

        "minimum_purchases":
            MINIMUM_PURCHASES,

        "customers": len(segmented),

        "observed_segments":
            int(segmented["Customer_Segment"].nunique()),

        "scoring_method":
            "QuartileRankFirst",

        "tie_breaking":
            "AscendingCustomerID",

        "original_segmentation_author":
            "Sneha",

        "original_source":
            "notebooks/06_advanced_business_analytics.py",

        "integration_author":
            "Raghu",

        "validation_checks":
            len(validation),

        "customer_level_data_public":
            False,

        "churn_model_retrained":
            False,
    }

    (
        REPORT_DIR / "rfm_segmentation_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nCUSTOMER SEGMENT PROFILES")

    print(
        profiles[[
            "Customer_Segment",
            "CustomerCount",
            "CustomerSharePct",
            "TotalRevenue",
            "RevenueSharePct",
            "MeanRecency",
            "MeanFrequency",
        ]].round(2).to_string(index=False)
    )

    print("\nSnapshot cutoff:", cutoff.date())

    print("Customers segmented:", len(segmented))

    print(
        "Segments observed:",
        segmented["Customer_Segment"].nunique(),
    )

    print("Validation checks passed:", len(validation))

    print("Parquet persistence: PASSED")

    print("Aggregate CSV reports:", len(reports))

    print("Customer-level Parquet files: 1")

    print("JSON manifests: 1")

    print("Existing churn model modified: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("RFM CUSTOMER SEGMENTATION COMPLETED")


if __name__ == "__main__":
    main()
