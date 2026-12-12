
"""Unsupervised customer clustering using existing RFM features."""

import json

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

from src.customer.rfm_segmentation import (
    CUSTOMER_ID_COLUMN,
    RFM_COLUMNS,
    OUTPUT_DIR,
    REPORT_DIR,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR = PROJECT_ROOT / "models" / "customer"

INPUT_PATH = (
    OUTPUT_DIR / "rfm_customer_segments.parquet"
)

RANDOM_STATE = 42

K_VALUES = range(2, 11)

MINIMUM_CLUSTER_SHARE = 0.01


# ==========================================================
# LOAD EXISTING CUSTOMER SEGMENTS
# ==========================================================


def load_customer_segments():

    data = pd.read_parquet(INPUT_PATH)

    required = {
        CUSTOMER_ID_COLUMN,
        "CutoffDate",
        "Customer_Segment",
        "RFM_Score",
        *RFM_COLUMNS,
    }

    if not required.issubset(data.columns):
        raise ValueError("Missing customer columns.")

    if len(data) <= max(K_VALUES):
        raise ValueError("Insufficient customer records.")

    if not data[CUSTOMER_ID_COLUMN].is_unique:
        raise ValueError("Duplicate customer identifiers.")

    if data["CutoffDate"].nunique() != 1:
        raise ValueError("Multiple snapshot dates.")

    if data[list(required)].isna().any().any():
        raise ValueError("Missing customer values.")

    return data


# ==========================================================
# FEATURE PREPROCESSING
# ==========================================================


def prepare_clustering_features(data):

    values = data[RFM_COLUMNS].to_numpy(
        dtype="float64",
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite RFM features.")

    if (values <= 0).any():
        raise ValueError("Nonpositive RFM features.")

    # Logarithmic transformation reduces skewness.

    transformed = np.log1p(values)

    # Standardization prevents monetary values from
    # dominating Euclidean distance.

    scaler = StandardScaler()

    scaled = scaler.fit_transform(transformed)

    return scaled, scaler


# ==========================================================
# K-MEANS EXPERIMENTS
# ==========================================================


def build_kmeans_model(k):

    return KMeans(
        n_clusters=int(k),
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=RANDOM_STATE,
        algorithm="lloyd",
    )


def evaluate_cluster_configuration(X, k):

    model = build_kmeans_model(k)

    labels = model.fit_predict(X)

    unique_labels, counts = np.unique(
        labels,
        return_counts=True,
    )

    if len(unique_labels) != k:
        raise ValueError(
            f"Expected {k} distinct clusters."
        )

    minimum_share = counts.min() / len(X)

    metrics = {
        "Clusters": int(k),

        "Inertia": float(model.inertia_),

        "SilhouetteScore": float(
            silhouette_score(X, labels)
        ),

        "DaviesBouldinIndex": float(
            davies_bouldin_score(X, labels)
        ),

        "CalinskiHarabaszScore": float(
            calinski_harabasz_score(X, labels)
        ),

        "MinimumClusterSize": int(counts.min()),

        "MaximumClusterSize": int(counts.max()),

        "MinimumClusterSharePct":
            float(minimum_share * 100),

        "Iterations": int(model.n_iter_),

        "Eligible": bool(
            minimum_share >= MINIMUM_CLUSTER_SHARE
        ),
    }

    return model, labels, metrics


def run_clustering_experiments(X):

    records = []

    configurations = {}

    for k in K_VALUES:

        print(f"\nEvaluating K={k}")

        model, labels, metrics = (
            evaluate_cluster_configuration(X, k)
        )

        records.append(metrics)

        configurations[k] = {
            "model": model,
            "labels": labels,
        }

        print(
            "Silhouette:",
            round(metrics["SilhouetteScore"], 6),
        )

        print(
            "Minimum cluster share:",
            round(metrics["MinimumClusterSharePct"], 2),
            "%",
        )

    results = pd.DataFrame(records)

    return results, configurations


# ==========================================================
# MODEL SELECTION
# ==========================================================


def select_best_configuration(results):

    eligible = results.loc[
        results["Eligible"]
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No clustering configuration meets "
            "the minimum cluster size requirement."
        )

    ranking = eligible.sort_values(
        [
            "SilhouetteScore",
            "DaviesBouldinIndex",
            "Clusters",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    ranking["SelectionRank"] = (
        np.arange(len(ranking)) + 1
    )

    best_k = int(ranking.iloc[0]["Clusters"])

    return best_k, ranking


# ==========================================================
# CUSTOMER CLUSTER ASSIGNMENT
# ==========================================================


def assign_customer_clusters(data, labels):

    if len(data) != len(labels):
        raise ValueError("Cluster assignment mismatch.")

    result = data.copy()

    result["ClusterID"] = np.asarray(
        labels,
        dtype="int64",
    )

    result["ClusteringMethod"] = (
        "KMeansLogRFMStandardized"
    )

    return result


# ==========================================================
# CLUSTER PROFILES
# ==========================================================


def build_cluster_profiles(data):

    profiles = (
        data.groupby(
            "ClusterID",
            as_index=False,
        )
        .agg(
            CustomerCount=(
                CUSTOMER_ID_COLUMN, "size"
            ),

            MeanRecency=("Recency", "mean"),

            MedianRecency=("Recency", "median"),

            MeanFrequency=("Frequency", "mean"),

            MedianFrequency=("Frequency", "median"),

            MeanMonetary=("Monetary", "mean"),

            MedianMonetary=("Monetary", "median"),

            TotalRevenue=("Monetary", "sum"),

            MeanRFMScore=("RFM_Score", "mean"),
        )
    )

    profiles["CustomerSharePct"] = (
        profiles["CustomerCount"] / len(data) * 100
    )

    profiles["RevenueSharePct"] = (
        profiles["TotalRevenue"]
        / data["Monetary"].sum()
        * 100
    )

    # Interpret cluster medians relative to the
    # complete customer snapshot.

    recency_reference = data["Recency"].median()

    frequency_reference = data["Frequency"].median()

    monetary_reference = data["Monetary"].median()

    profiles["RecencyProfile"] = np.where(
        profiles["MedianRecency"] <= recency_reference,
        "More Recent",
        "Less Recent",
    )

    profiles["FrequencyProfile"] = np.where(
        profiles["MedianFrequency"] >= frequency_reference,
        "Higher Frequency",
        "Lower Frequency",
    )

    profiles["MonetaryProfile"] = np.where(
        profiles["MedianMonetary"] >= monetary_reference,
        "Higher Spending",
        "Lower Spending",
    )

    profiles["ClusterProfile"] = (
        profiles["RecencyProfile"]
        + " | "
        + profiles["FrequencyProfile"]
        + " | "
        + profiles["MonetaryProfile"]
    )

    return profiles.sort_values(
        "ClusterID"
    ).reset_index(drop=True)


# ==========================================================
# RFM SEGMENT COMPARISON
# ==========================================================


def compare_with_rfm(data):

    counts = pd.crosstab(
        data["ClusterID"],
        data["Customer_Segment"],
    )

    percentages = (
        counts.div(counts.sum(axis=1), axis=0)
        * 100
    )

    agreement = adjusted_rand_score(
        data["Customer_Segment"],
        data["ClusterID"],
    )

    comparison = pd.DataFrame([{
        "Customers": len(data),

        "RFMGroups":
            data["Customer_Segment"].nunique(),

        "KMeansClusters":
            data["ClusterID"].nunique(),

        "AdjustedRandIndex": float(agreement),
    }])

    return (
        counts.reset_index(),
        percentages.reset_index(),
        comparison,
    )


# ==========================================================
# VISUALIZATION
# ==========================================================


def save_figure(fig, filename):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def create_visualizations(
    results,
    data,
    profiles,
    counts,
    best_k,
):

    # 1. Elbow analysis

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        results["Clusters"],
        results["Inertia"],
        marker="o",
    )

    ax.axvline(
        best_k,
        linestyle="--",
        label="Selected K",
    )

    ax.set_title("K-Means Elbow Analysis")

    ax.set_xlabel("Number of clusters")

    ax.set_ylabel("Inertia")

    ax.set_xticks(list(K_VALUES))

    ax.legend()

    save_figure(fig, "kmeans_elbow.png")

    # 2. Silhouette comparison

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        results["Clusters"],
        results["SilhouetteScore"],
        marker="o",
    )

    ax.axvline(
        best_k,
        linestyle="--",
        label="Selected K",
    )

    ax.set_title("Silhouette Score Comparison")

    ax.set_xlabel("Number of clusters")

    ax.set_ylabel("Silhouette score")

    ax.set_xticks(list(K_VALUES))

    ax.legend()

    save_figure(fig, "kmeans_silhouette.png")

    # 3. Customer cluster distribution

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        profiles["ClusterID"].astype(str),
        profiles["CustomerCount"],
    )

    ax.set_title("Customer Cluster Distribution")

    ax.set_xlabel("Cluster ID")

    ax.set_ylabel("Customers")

    save_figure(fig, "kmeans_cluster_distribution.png")

    # 4. Revenue contribution

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        profiles["ClusterID"].astype(str),
        profiles["RevenueSharePct"],
    )

    ax.set_title("Revenue Contribution by Cluster")

    ax.set_xlabel("Cluster ID")

    ax.set_ylabel("Revenue share (%)")

    save_figure(fig, "kmeans_cluster_revenue.png")

    # 5. RFM segment comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    counts.set_index("ClusterID").plot(
        kind="bar",
        stacked=True,
        ax=ax,
    )

    ax.set_title("K-Means Clusters vs RFM Segments")

    ax.set_xlabel("Cluster ID")

    ax.set_ylabel("Customers")

    ax.legend(
        title="RFM segment",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    save_figure(fig, "kmeans_rfm_comparison.png")

    # 6. Aggregate cluster profile visualization.
    # Avoid publishing individual customer points.

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        profiles["MedianFrequency"],
        profiles["MedianMonetary"],
        s=profiles["CustomerSharePct"] * 15,
        alpha=0.7,
    )

    for row in profiles.itertuples():

        ax.annotate(
            f"Cluster {row.ClusterID}",
            (
                row.MedianFrequency,
                row.MedianMonetary,
            ),
        )

    ax.set_title("Customer Cluster Median Profiles")

    ax.set_xlabel("Median purchase frequency")

    ax.set_ylabel("Median monetary value (GBP)")

    save_figure(fig, "kmeans_customer_profiles.png")


# ==========================================================
# VALIDATION
# ==========================================================


def validate_clustering(
    original,
    data,
    X,
    results,
    profiles,
    counts,
    percentages,
    model,
    best_k,
):

    selected = results.loc[
        results["Clusters"].eq(best_k)
    ].iloc[0]

    checks = {
        "Customer count preserved":
            len(original) == len(data),

        "Unique customer identifiers":
            data[CUSTOMER_ID_COLUMN].is_unique,

        "Original features preserved":
            data[original.columns].equals(original),

        "Correct transformed feature dimensions":
            X.shape == (len(data), 3),

        "Finite transformed features":
            np.isfinite(X).all(),

        "All configurations evaluated":
            set(results["Clusters"]) == set(K_VALUES),

        "Valid silhouette scores":
            results["SilhouetteScore"].between(-1, 1).all(),

        "Nonnegative inertia":
            results["Inertia"].ge(0).all(),

        "Nonnegative Davies-Bouldin index":
            results["DaviesBouldinIndex"].ge(0).all(),

        "Finite evaluation metrics":
            np.isfinite(
                results[[
                    "Inertia",
                    "SilhouetteScore",
                    "DaviesBouldinIndex",
                    "CalinskiHarabaszScore",
                ]].to_numpy()
            ).all(),

        "Selected configuration eligible":
            bool(selected["Eligible"]),

        "Correct selected cluster count":
            data["ClusterID"].nunique() == best_k,

        "Valid cluster identifiers":
            data["ClusterID"].between(0, best_k - 1).all(),

        "Cluster prediction reproducible":
            np.array_equal(
                model.predict(X),
                data["ClusterID"].to_numpy(),
            ),

        "Cluster profiles reconciled":
            profiles["CustomerCount"].sum() == len(data),

        "Cluster revenue reconciled":
            np.isclose(
                profiles["TotalRevenue"].sum(),
                data["Monetary"].sum(),
            ),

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

        "Minimum cluster size respected":
            profiles["CustomerSharePct"].ge(
                MINIMUM_CLUSTER_SHARE * 100 - 1e-10
            ).all(),

        "RFM comparison counts reconciled":
            counts.drop(columns="ClusterID")
            .to_numpy().sum() == len(data),

        "RFM comparison percentages reconciled":
            np.allclose(
                percentages.drop(columns="ClusterID")
                .sum(axis=1),
                100,
            ),

        "Cluster interpretations available":
            profiles["ClusterProfile"].notna().all(),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nCLUSTERING VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():
        raise AssertionError("Clustering validation failed.")

    return validation


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    original = load_customer_segments()

    X, scaler = prepare_clustering_features(original)

    results, configurations = (
        run_clustering_experiments(X)
    )

    best_k, ranking = select_best_configuration(results)

    selected = configurations[best_k]

    model = selected["model"]

    data = assign_customer_clusters(
        original,
        selected["labels"],
    )

    profiles = build_cluster_profiles(data)

    data = data.merge(
        profiles[["ClusterID", "ClusterProfile"]],
        on="ClusterID",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    counts, percentages, comparison = (
        compare_with_rfm(data)
    )

    validation = validate_clustering(
        original,
        data,
        X,
        results,
        profiles,
        counts,
        percentages,
        model,
        best_k,
    )

    for directory in (
        REPORT_DIR,
        OUTPUT_DIR,
        MODEL_DIR,
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    reports = {
        "kmeans_model_comparison.csv": results,

        "kmeans_model_ranking.csv": ranking,

        "kmeans_cluster_profiles.csv": profiles,

        "kmeans_rfm_segment_counts.csv": counts,

        "kmeans_rfm_segment_percentages.csv":
            percentages,

        "kmeans_rfm_agreement.csv": comparison,

        "kmeans_validation.csv": validation,
    }

    for filename, frame in reports.items():

        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    output_path = (
        OUTPUT_DIR / "clustered_customers.parquet"
    )

    data.to_parquet(
        output_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    pd.testing.assert_frame_equal(
        data,
        pd.read_parquet(output_path),
    )

    artifact = {
        "schema_version": 1,

        "model": model,

        "scaler": scaler,

        "features": RFM_COLUMNS,

        "transformation": "log1p",

        "clusters": best_k,

        "random_state": RANDOM_STATE,

        "cutoff_date": str(
            data["CutoffDate"].iloc[0].date()
        ),
    }

    model_path = (
        MODEL_DIR / "customer_kmeans.joblib"
    )

    joblib.dump(artifact, model_path)

    restored = joblib.load(model_path)

    restored_X = restored["scaler"].transform(
        np.log1p(
            data[RFM_COLUMNS].to_numpy(dtype="float64")
        )
    )

    if not np.array_equal(
        restored["model"].predict(restored_X),
        data["ClusterID"].to_numpy(),
    ):
        raise AssertionError("Model persistence failed.")

    create_visualizations(
        results,
        data,
        profiles,
        counts,
        best_k,
    )

    selected_metrics = ranking.iloc[0]

    manifest = {
        "schema_version": 1,

        "cutoff_date": artifact["cutoff_date"],

        "customers": len(data),

        "configurations_evaluated": len(results),

        "selected_clusters": best_k,

        "silhouette_score": float(
            selected_metrics["SilhouetteScore"]
        ),

        "davies_bouldin_index": float(
            selected_metrics["DaviesBouldinIndex"]
        ),

        "calinski_harabasz_score": float(
            selected_metrics["CalinskiHarabaszScore"]
        ),

        "adjusted_rand_index": float(
            comparison["AdjustedRandIndex"].iloc[0]
        ),

        "selection_metric": "SilhouetteScore",

        "minimum_cluster_share":
            MINIMUM_CLUSTER_SHARE,

        "features": RFM_COLUMNS,

        "validation_checks": len(validation),

        "evaluation_basis": "SameSnapshotInternal",

        "independent_temporal_validation": False,

        "churn_model_retrained": False,
    }

    (
        REPORT_DIR / "kmeans_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nK-MEANS MODEL COMPARISON")

    print(results.round(4).to_string(index=False))

    print("\nSELECTED CLUSTER PROFILES")

    print(
        profiles[[
            "ClusterID",
            "CustomerCount",
            "CustomerSharePct",
            "MedianRecency",
            "MedianFrequency",
            "MedianMonetary",
            "RevenueSharePct",
            "ClusterProfile",
        ]].round(2).to_string(index=False)
    )

    print("\nSelected K:", best_k)

    print(
        "Silhouette score:",
        round(manifest["silhouette_score"], 6),
    )

    print(
        "Adjusted Rand index:",
        round(manifest["adjusted_rand_index"], 6),
    )

    print("Customers clustered:", len(data))

    print("Configurations evaluated:", len(results))

    print("Validation checks passed:", len(validation))

    print("CSV reports generated:", len(reports))

    print("Figures generated: 6")

    print("Model persistence: PASSED")

    print("Parquet persistence: PASSED")

    print("Churn model retrained: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("K-MEANS CUSTOMER CLUSTERING COMPLETED")


if __name__ == "__main__":
    main()
