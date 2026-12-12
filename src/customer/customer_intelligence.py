
"""Consolidate RFM, clustering and existing churn predictions."""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.behavior_features import (
    create_behavior_features,
)

from src.churn.dataset_builder import (
    KEY_COLUMNS,
    ML_FEATURE_COLUMNS,
)

from src.churn.final_model_selection import (
    load_final_model,
    predict_churn,
)

from src.churn.churn_config import (
    OBSERVATION_WINDOW_DAYS,
)

from src.customer.rfm_segmentation import (
    create_customer_snapshot,
    calculate_rfm_scores,
    OUTPUT_DIR,
    REPORT_DIR,
    CUSTOMER_ID_COLUMN,
)

from src.forecasting.final_model_refit import (
    calculate_hash,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLUSTER_PATH = (
    OUTPUT_DIR / "clustered_customers.parquet"
)

CLUSTER_MANIFEST_PATH = (
    REPORT_DIR / "kmeans_manifest.json"
)

CHURN_MANIFEST_PATH = (
    PROJECT_ROOT
    / "reports"
    / "churn"
    / "final_churn_model_manifest.json"
)

CHURN_METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "churn"
    / "final_churn_test_metrics.csv"
)

PREDICTION_WINDOW_DAYS = 90


# ==========================================================
# CUSTOMER SNAPSHOT ALIGNMENT
# ==========================================================


def get_customer_keys(data):

    if data[KEY_COLUMNS].isna().any().any():
        raise ValueError("Missing customer snapshot keys.")

    if data.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate customer snapshots.")

    return set(
        data[KEY_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    )


def build_inference_dataset(retail, clustered):

    rfm, cutoff = create_customer_snapshot(retail)

    behavior = create_behavior_features(
        retail,
        cutoff,
    )

    expected_keys = get_customer_keys(rfm)

    if expected_keys != get_customer_keys(behavior):
        raise ValueError("Behaviour snapshot mismatch.")

    if expected_keys != get_customer_keys(clustered):
        raise ValueError("Clustering snapshot mismatch.")

    # Verify the saved RFM features against the
    # newly generated historical snapshot.

    original = rfm.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    saved = clustered[rfm.columns].sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original,
        saved,
    )

    # Verify that the saved segmentation still
    # follows the original RFM scoring rules.

    expected_scores = calculate_rfm_scores(rfm)

    score_columns = [
        *KEY_COLUMNS,
        "R_Score",
        "F_Score",
        "M_Score",
        "RFM_Score",
        "Customer_Segment",
    ]

    pd.testing.assert_frame_equal(
        expected_scores[score_columns]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True),

        clustered[score_columns]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True),
    )

    result = clustered.merge(
        behavior,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    if len(result) != len(rfm):
        raise ValueError("Customer records lost during merge.")

    values = result[ML_FEATURE_COLUMNS].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all():
        raise ValueError("Invalid inference features.")

    return result, cutoff


# ==========================================================
# CHURN MODEL INFERENCE
# ==========================================================


def score_customers(data, artifact):

    if list(artifact["FeatureColumns"]) != list(
        ML_FEATURE_COLUMNS
    ):
        raise ValueError("Model feature schema mismatch.")

    predictions = predict_churn(
        artifact,
        data,
    )

    if not predictions.index.equals(data.index):
        raise ValueError("Prediction alignment failed.")

    result = pd.concat(
        [data, predictions],
        axis=1,
    )

    result["ChurnModel"] = artifact["ModelFamily"]

    result["ChurnCandidateID"] = artifact["CandidateID"]

    result["CalibrationMethod"] = (
        artifact["CalibrationMethod"]
    )

    result["ThresholdPolicy"] = (
        artifact["ThresholdPolicy"]
    )

    result["PredictionWindowDays"] = (
        PREDICTION_WINDOW_DAYS
    )

    result["PredictionStart"] = result["CutoffDate"]

    result["PredictionEndExclusive"] = (
        result["CutoffDate"]
        + pd.Timedelta(days=PREDICTION_WINDOW_DAYS)
    )

    result["PredictionTarget"] = (
        "NoRecordedPurchaseWithin90Days"
    )

    result["OutcomeObserved"] = False

    result["ProbabilityInterpretation"] = (
        "ScreeningScoreCalibrationDriftObserved"
    )

    return result


# ==========================================================
# CUSTOMER VALUE AND RETENTION PRIORITY
# ==========================================================


def classify_customer_value(score):

    if not 3 <= score <= 12:
        raise ValueError("Invalid RFM score.")

    if score >= 8:
        return "High"

    if score >= 6:
        return "Medium"

    return "Low"


def assign_retention_priority(value, predicted_churn):

    if value not in {"High", "Medium", "Low"}:
        raise ValueError("Invalid customer value.")

    if predicted_churn not in {0, 1}:
        raise ValueError("Invalid churn classification.")

    rules = {
        ("High", 1): "Critical Retention",
        ("Medium", 1): "High Retention",
        ("Low", 1): "Selective Retention",
        ("High", 0): "Loyalty Protection",
        ("Medium", 0): "Growth Opportunity",
        ("Low", 0): "Routine Monitoring",
    }

    return rules[(value, predicted_churn)]


def recommend_retention_action(priority):

    actions = {
        "Critical Retention":
            "Review valuable customers for personalized outreach",

        "High Retention":
            "Review engagement and repeat purchase opportunities",

        "Selective Retention":
            "Evaluate low-cost re-engagement opportunities",

        "Loyalty Protection":
            "Maintain customer satisfaction and loyalty",

        "Growth Opportunity":
            "Explore relevant cross-selling opportunities",

        "Routine Monitoring":
            "Continue routine customer engagement",
    }

    return actions[priority]


def add_retention_intelligence(data):

    result = data.copy()

    result["CustomerValueClass"] = (
        result["RFM_Score"].map(
            classify_customer_value
        )
    )

    result["ChurnRiskClass"] = np.where(
        result["PredictedChurn"].eq(1),
        "Flagged",
        "Not Flagged",
    )

    result["RetentionPriority"] = [
        assign_retention_priority(value, churn)
        for value, churn in zip(
            result["CustomerValueClass"],
            result["PredictedChurn"],
        )
    ]

    result["RetentionRecommendedAction"] = (
        result["RetentionPriority"].map(
            recommend_retention_action
        )
    )

    # Screening order is based on business priority,
    # then model score and historical spending.

    priority_order = {
        "Critical Retention": 1,
        "High Retention": 2,
        "Selective Retention": 3,
        "Loyalty Protection": 4,
        "Growth Opportunity": 5,
        "Routine Monitoring": 6,
    }

    result["RetentionPriorityOrder"] = (
        result["RetentionPriority"].map(
            priority_order
        )
    )

    result = result.sort_values(
        [
            "RetentionPriorityOrder",
            "ChurnProbability",
            "Monetary",
            CUSTOMER_ID_COLUMN,
        ],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)

    result["RetentionRank"] = (
        np.arange(len(result)) + 1
    )

    return result


# ==========================================================
# AGGREGATE BUSINESS REPORTS
# ==========================================================


def summarize_customer_group(data, group_column):

    summary = (
        data.groupby(
            group_column,
            as_index=False,
        )
        .agg(
            Customers=(CUSTOMER_ID_COLUMN, "size"),

            FlaggedCustomers=("PredictedChurn", "sum"),

            MeanChurnProbability=(
                "ChurnProbability", "mean"
            ),

            HistoricalRevenue=("Monetary", "sum"),

            MeanRecency=("Recency", "mean"),

            MeanFrequency=("Frequency", "mean"),

            MeanRFMScore=("RFM_Score", "mean"),
        )
    )

    flagged_revenue = (
        data.loc[data["PredictedChurn"].eq(1)]
        .groupby(group_column)["Monetary"]
        .sum()
        .rename("FlaggedHistoricalRevenue")
        .reset_index()
    )

    summary = summary.merge(
        flagged_revenue,
        on=group_column,
        how="left",
        validate="one_to_one",
    )

    summary["FlaggedHistoricalRevenue"] = (
        summary["FlaggedHistoricalRevenue"].fillna(0)
    )

    summary["FlaggedCustomerPct"] = (
        summary["FlaggedCustomers"]
        / summary["Customers"]
        * 100
    )

    summary["CustomerSharePct"] = (
        summary["Customers"]
        / len(data)
        * 100
    )

    summary["RevenueSharePct"] = (
        summary["HistoricalRevenue"]
        / data["Monetary"].sum()
        * 100
    )

    summary["CutoffDate"] = (
        data["CutoffDate"].iloc[0]
    )

    return summary


def build_business_reports(data):

    reports = {
        "customer_churn_by_rfm_segment.csv":
            summarize_customer_group(
                data,
                "Customer_Segment",
            ),

        "customer_churn_by_cluster.csv":
            summarize_customer_group(
                data,
                "ClusterID",
            ),

        "customer_retention_priority_summary.csv":
            summarize_customer_group(
                data,
                "RetentionPriority",
            ),

        "customer_churn_by_value.csv":
            summarize_customer_group(
                data,
                "CustomerValueClass",
            ),
    }

    portfolio = pd.DataFrame([{
        "CutoffDate":
            data["CutoffDate"].iloc[0],

        "Customers": len(data),

        "FlaggedCustomers":
            int(data["PredictedChurn"].sum()),

        "FlaggedCustomerPct":
            data["PredictedChurn"].mean() * 100,

        "MeanChurnProbability":
            data["ChurnProbability"].mean(),

        "HistoricalRevenue":
            data["Monetary"].sum(),

        "FlaggedHistoricalRevenue":
            data.loc[
                data["PredictedChurn"].eq(1),
                "Monetary",
            ].sum(),

        "CriticalRetentionCustomers":
            int(
                data["RetentionPriority"]
                .eq("Critical Retention").sum()
            ),

        "ObservedFutureOutcomesAvailable":
            False,
    }])

    reports["customer_intelligence_summary.csv"] = (
        portfolio
    )

    return reports


# ==========================================================
# VALIDATION
# ==========================================================


def validate_intelligence(
    data,
    original,
    artifact,
    reports,
    cutoff,
):

    probability = data["ChurnProbability"]

    threshold = float(artifact["Threshold"])

    original_sorted = original.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    integrated_sorted = data[
        original.columns
    ].sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    checks = {
        "Nonempty customer intelligence":
            not data.empty,

        "Customer population preserved":
            get_customer_keys(data)
            == get_customer_keys(original),

        "Original segmentation preserved":
            integrated_sorted.equals(original_sorted),

        "Unique customer snapshots":
            not data.duplicated(KEY_COLUMNS).any(),

        "Correct cutoff date":
            data["CutoffDate"].eq(cutoff).all(),

        "Twenty model features available":
            len(ML_FEATURE_COLUMNS) == 20
            and set(ML_FEATURE_COLUMNS)
            .issubset(data.columns),

        "Finite model features":
            np.isfinite(
                data[ML_FEATURE_COLUMNS]
                .to_numpy(dtype=float)
            ).all(),

        "Valid raw churn probabilities":
            data["RawChurnProbability"]
            .between(0, 1).all(),

        "Valid calibrated probabilities":
            probability.between(0, 1).all(),

        "Locked classification threshold preserved":
            data["ClassificationThreshold"]
            .eq(threshold).all(),

        "Correct churn classification":
            data["PredictedChurn"].eq(
                probability.ge(threshold).astype(int)
            ).all(),

        "Correct model family":
            data["ChurnModel"]
            .eq(artifact["ModelFamily"]).all(),

        "Correct calibration method":
            data["CalibrationMethod"]
            .eq(artifact["CalibrationMethod"]).all(),

        "Correct prediction horizon":
            data["PredictionWindowDays"]
            .eq(PREDICTION_WINDOW_DAYS).all(),

        "Correct prediction dates":
            (
                data["PredictionEndExclusive"]
                - data["PredictionStart"]
            ).dt.days.eq(
                PREDICTION_WINDOW_DAYS
            ).all(),

        "Future outcomes not fabricated":
            not data["OutcomeObserved"].any(),

        "Valid customer value classes":
            data["CustomerValueClass"]
            .isin(["High", "Medium", "Low"]).all(),

        "Correct retention priority rules":
            all(
                priority == assign_retention_priority(
                    value, churn
                )
                for value, churn, priority in zip(
                    data["CustomerValueClass"],
                    data["PredictedChurn"],
                    data["RetentionPriority"],
                )
            ),

        "Retention recommendations available":
            data["RetentionRecommendedAction"]
            .notna().all(),

        "Unique retention ranks":
            data["RetentionRank"].is_unique,

        "Complete retention ranking":
            set(data["RetentionRank"])
            == set(range(1, len(data) + 1)),

        "Customer counts reconciled":
            all(
                report["Customers"].sum() == len(data)
                for report in reports.values()
            ),

        "Flagged counts reconciled":
            all(
                report["FlaggedCustomers"].sum()
                == data["PredictedChurn"].sum()
                for report in reports.values()
            ),

        "Historical revenue reconciled":
            all(
                np.isclose(
                    report["HistoricalRevenue"].sum(),
                    data["Monetary"].sum(),
                )
                for report in reports.values()
            ),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nCUSTOMER INTELLIGENCE VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():
        raise AssertionError(
            "Customer intelligence validation failed."
        )

    return validation


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    retail = load_processed_data()

    clustered = pd.read_parquet(CLUSTER_PATH)

    cluster_manifest = json.loads(
        CLUSTER_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if len(clustered) != cluster_manifest["customers"]:
        raise ValueError("Clustering customer count mismatch.")

    if (
        clustered["ClusterID"].nunique()
        != cluster_manifest["selected_clusters"]
    ):
        raise ValueError("Cluster count mismatch.")

    inference_data, cutoff = build_inference_dataset(
        retail,
        clustered,
    )

    if str(cutoff.date()) != cluster_manifest["cutoff_date"]:
        raise ValueError("Clustering cutoff mismatch.")

    # Load the existing fingerprint-verified model.
    # No fitting or threshold optimization is performed.

    artifact = load_final_model()

    scored = score_customers(
        inference_data,
        artifact,
    )

    integrated = add_retention_intelligence(scored)

    reports = build_business_reports(integrated)

    validation = validate_intelligence(
        integrated,
        clustered,
        artifact,
        reports,
        cutoff,
    )

    reports["customer_intelligence_validation.csv"] = (
        validation
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "unified_customer_intelligence.parquet"
    )

    integrated.to_parquet(
        output_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    pd.testing.assert_frame_equal(
        integrated,
        pd.read_parquet(output_path),
    )

    for filename, frame in reports.items():

        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    churn_manifest = json.loads(
        CHURN_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    test_metrics = pd.read_csv(CHURN_METRICS_PATH)

    locked = test_metrics.loc[
        test_metrics["Model"].eq("LockedFinalModel")
    ]

    if len(locked) != 1:
        raise ValueError("Missing locked test metrics.")

    locked = locked.iloc[0]

    manifest = {
        "schema_version": 1,

        "cutoff_date": str(cutoff.date()),

        "customers": len(integrated),

        "observation_window_days":
            OBSERVATION_WINDOW_DAYS,

        "prediction_window_days":
            PREDICTION_WINDOW_DAYS,

        "prediction_end_exclusive": str(
            (
                cutoff
                + pd.Timedelta(
                    days=PREDICTION_WINDOW_DAYS
                )
            ).date()
        ),

        "model_family": artifact["ModelFamily"],

        "candidate_id": artifact["CandidateID"],

        "calibration_method":
            artifact["CalibrationMethod"],

        "classification_threshold":
            float(artifact["Threshold"]),

        "flagged_customers":
            int(integrated["PredictedChurn"].sum()),

        "critical_retention_customers": int(
            integrated["RetentionPriority"]
            .eq("Critical Retention").sum()
        ),

        "rfm_segments":
            int(
                integrated["Customer_Segment"].nunique()
            ),

        "kmeans_clusters":
            int(integrated["ClusterID"].nunique()),

        "model_features": len(ML_FEATURE_COLUMNS),

        "reserved_test_roc_auc":
            float(locked["ROC_AUC"]),

        "reserved_test_recall":
            float(locked["Recall"]),

        "reserved_test_precision":
            float(locked["Precision"]),

        "reserved_test_calibration_bias":
            float(locked["CalibrationBias"]),

        "validation_checks": len(validation),

        "model_retrained": False,

        "threshold_changed": False,

        "future_outcomes_available": False,

        "customer_level_data_public": False,

        "retention_effectiveness_validated": False,

        "churn_model_sha256":
            churn_manifest["ModelSHA256"],

        "clustering_input_sha256":
            calculate_hash(CLUSTER_PATH),

        "intelligence_sha256":
            calculate_hash(output_path),
    }

    (
        REPORT_DIR / "customer_intelligence_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nCUSTOMER INTELLIGENCE SUMMARY")

    print(
        reports["customer_intelligence_summary.csv"]
        .to_string(index=False)
    )

    print("\nRETENTION PRIORITY DISTRIBUTION")

    print(
        integrated["RetentionPriority"]
        .value_counts()
        .to_string()
    )

    print("\nCustomers scored:", len(integrated))

    print("Model features:", len(ML_FEATURE_COLUMNS))

    print("Model:", artifact["ModelFamily"])

    print("Calibration:", artifact["CalibrationMethod"])

    print("Threshold:", artifact["Threshold"])

    print("Validation checks passed:", len(validation))

    print("Aggregate CSV reports:", len(reports))

    print("Customer-level Parquet files: 1")

    print("JSON manifests: 1")

    print("Parquet persistence: PASSED")

    print("Model retrained: NO")

    print("Threshold changed: NO")

    print("Future outcomes available: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("CUSTOMER INTELLIGENCE COMPLETED")


if __name__ == "__main__":
    main()
