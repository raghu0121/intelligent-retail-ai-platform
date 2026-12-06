"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Exploratory Data Analysis

Purpose:
    Analyse feature distributions, outliers,
    correlations, redundancy and temporal drift.
"""

from pathlib import Path
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.churn.churn_config import TARGET_COLUMN

from src.churn.dataset_builder import (
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    ML_FEATURE_COLUMNS
)


# ============================================================
# OUTPUT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "churn"
)

FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD MACHINE LEARNING DATASETS
# ============================================================

def load_datasets():

    train_df = pd.read_parquet(TRAIN_DATA_PATH)

    validation_df = pd.read_parquet(
        VALIDATION_DATA_PATH
    )

    print("\nDATASET LOADING")
    print("-" * 60)

    print(f"Training dataset: {train_df.shape}")

    print(
        f"Validation dataset: "
        f"{validation_df.shape}"
    )

    return train_df, validation_df


# ============================================================
# 2. DESCRIPTIVE STATISTICS
# ============================================================

def analyze_feature_statistics(train_df):

    features = train_df[ML_FEATURE_COLUMNS]

    statistics = features.describe().T

    statistics["Skewness"] = features.skew()

    statistics["Kurtosis"] = features.kurtosis()

    statistics["MissingValues"] = (
        features.isna().sum()
    )

    statistics["ZeroPercentage"] = (
        features.eq(0).mean() * 100
    )

    statistics["UniqueValues"] = (
        features.nunique()
    )

    statistics.to_csv(
        REPORT_DIR / "feature_statistics.csv"
    )

    print("\nFEATURE STATISTICS")
    print("-" * 60)

    print(
        statistics.round(3).to_string()
    )

    print("\nHIGHLY SKEWED FEATURES")

    highly_skewed = statistics.loc[
        statistics["Skewness"].abs() > 1
    ]

    print(
        highly_skewed["Skewness"]
        .round(3)
        .to_string()
    )

    return statistics


# ============================================================
# 3. IQR OUTLIER DETECTION
# ============================================================

def analyze_outliers(train_df):

    results = []

    for feature in ML_FEATURE_COLUMNS:

        values = train_df[feature]

        q1 = values.quantile(0.25)

        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr

        upper_bound = q3 + 1.5 * iqr

        if iqr == 0:

            outlier_count = np.nan

            outlier_percentage = np.nan

            status = "Zero IQR - not assessed"

        else:

            outliers = (
                (values < lower_bound)
                | (values > upper_bound)
            )

            outlier_count = int(outliers.sum())

            outlier_percentage = (
                outlier_count / len(values) * 100
            )

            status = "Assessed"

        results.append({
            "Feature": feature,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "LowerBound": lower_bound,
            "UpperBound": upper_bound,
            "OutlierCount": outlier_count,
            "OutlierPercentage": outlier_percentage,
            "Status": status
        })

    outlier_report = pd.DataFrame(results)

    outlier_report = outlier_report.sort_values(
        "OutlierPercentage",
        ascending=False
    )

    outlier_report.to_csv(
        REPORT_DIR / "outlier_analysis.csv",
        index=False
    )

    print("\nIQR OUTLIER ANALYSIS")
    print("-" * 60)

    print(
        outlier_report.round(3)
        .to_string(index=False)
    )

    return outlier_report


# ============================================================
# 4. FEATURE CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(train_df):

    features = train_df[ML_FEATURE_COLUMNS]

    pearson = features.corr(
        method="pearson"
    )

    spearman = features.corr(
        method="spearman"
    )

    pearson.to_csv(
        REPORT_DIR / "pearson_correlation.csv"
    )

    spearman.to_csv(
        REPORT_DIR / "spearman_correlation.csv"
    )

    redundant_pairs = []

    for feature_a, feature_b in combinations(
        ML_FEATURE_COLUMNS,
        2
    ):

        pearson_value = pearson.loc[
            feature_a, feature_b
        ]

        spearman_value = spearman.loc[
            feature_a, feature_b
        ]

        if (
            abs(pearson_value) >= 0.85
            or abs(spearman_value) >= 0.85
        ):

            redundant_pairs.append({
                "FeatureA": feature_a,
                "FeatureB": feature_b,
                "Pearson": pearson_value,
                "Spearman": spearman_value
            })

    redundancy_report = pd.DataFrame(
        redundant_pairs,
        columns=[
            "FeatureA",
            "FeatureB",
            "Pearson",
            "Spearman"
        ]
    )

    redundancy_report.to_csv(
        REPORT_DIR / "feature_redundancy.csv",
        index=False
    )

    print("\nHIGHLY CORRELATED FEATURE PAIRS")
    print("-" * 60)

    if redundancy_report.empty:

        print("No highly correlated pairs found")

    else:

        print(
            redundancy_report.round(3)
            .to_string(index=False)
        )

    return pearson, spearman


# ============================================================
# 5. FEATURE RELATIONSHIP WITH CHURN
# ============================================================

def analyze_target_relationships(train_df):

    analysis_df = train_df[
        [*ML_FEATURE_COLUMNS, TARGET_COLUMN]
    ]

    pearson_target = (
        analysis_df.corr(method="pearson")
        [TARGET_COLUMN]
        .drop(TARGET_COLUMN)
    )

    spearman_target = (
        analysis_df.corr(method="spearman")
        [TARGET_COLUMN]
        .drop(TARGET_COLUMN)
    )

    target_report = pd.DataFrame({
        "Pearson": pearson_target,
        "Spearman": spearman_target
    })

    target_report["AbsolutePearson"] = (
        target_report["Pearson"].abs()
    )

    target_report = target_report.sort_values(
        "AbsolutePearson",
        ascending=False
    )

    target_report.to_csv(
        REPORT_DIR / "target_correlation.csv"
    )

    group_statistics = (
        train_df.groupby(TARGET_COLUMN)
        [ML_FEATURE_COLUMNS]
        .median()
        .T
    )

    group_statistics.columns = [
        "ReturningMedian",
        "ChurnedMedian"
    ]

    group_statistics.to_csv(
        REPORT_DIR / "churn_group_statistics.csv"
    )

    print("\nFEATURE RELATIONSHIPS WITH CHURN")
    print("-" * 60)

    print(
        target_report.round(4).to_string()
    )

    print("\nMEDIAN FEATURE VALUES BY CHURN CLASS")

    print(
        group_statistics.round(3).to_string()
    )

    return target_report


# ============================================================
# 6. POPULATION STABILITY INDEX
# ============================================================

def calculate_psi(
    expected,
    actual,
    bins=10,
    epsilon=1e-6
):

    expected = np.asarray(
        expected,
        dtype=float
    )

    actual = np.asarray(
        actual,
        dtype=float
    )

    unique_values = np.unique(expected)

    # Preserve categories for discrete features
    if len(unique_values) <= bins:

        expected_counts = np.array([
            (expected == value).sum()
            for value in unique_values
        ], dtype=float)

        actual_counts = np.array([
            (actual == value).sum()
            for value in unique_values
        ], dtype=float)

        # Include previously unseen values
        expected_counts = np.append(
            expected_counts,
            0
        )

        actual_counts = np.append(
            actual_counts,
            (~np.isin(actual, unique_values)).sum()
        )

    else:

        # Calculate bin boundaries using training data only
        quantiles = np.linspace(
            0,
            1,
            bins + 1
        )

        edges = np.unique(
            np.quantile(expected, quantiles)
        )

        edges = np.concatenate([
            [-np.inf],
            edges[1:-1],
            [np.inf]
        ])

        expected_counts = np.histogram(
            expected,
            bins=edges
        )[0].astype(float)

        actual_counts = np.histogram(
            actual,
            bins=edges
        )[0].astype(float)

    expected_proportions = (
        expected_counts / len(expected)
    )

    actual_proportions = (
        actual_counts / len(actual)
    )

    # Smooth zero proportions
    expected_proportions = np.maximum(
        expected_proportions,
        epsilon
    )

    actual_proportions = np.maximum(
        actual_proportions,
        epsilon
    )

    expected_proportions /= (
        expected_proportions.sum()
    )

    actual_proportions /= (
        actual_proportions.sum()
    )

    psi = np.sum(
        (
            actual_proportions
            - expected_proportions
        )
        * np.log(
            actual_proportions
            / expected_proportions
        )
    )

    return float(psi)


def analyze_feature_drift(
    train_df,
    validation_df
):

    results = []

    for feature in ML_FEATURE_COLUMNS:

        psi = calculate_psi(
            train_df[feature],
            validation_df[feature]
        )

        if psi < 0.10:

            status = "Low drift"

        elif psi < 0.25:

            status = "Moderate drift"

        else:

            status = "High drift"

        results.append({
            "Feature": feature,
            "TrainMean": train_df[feature].mean(),
            "ValidationMean":
                validation_df[feature].mean(),
            "PSI": psi,
            "DriftStatus": status
        })

    drift_report = pd.DataFrame(results)

    drift_report = drift_report.sort_values(
        "PSI",
        ascending=False
    )

    drift_report.to_csv(
        REPORT_DIR / "feature_drift.csv",
        index=False
    )

    print("\nTEMPORAL FEATURE DRIFT")
    print("-" * 60)

    print(
        drift_report.round(4)
        .to_string(index=False)
    )

    print("\nDRIFT STATUS SUMMARY")

    print(
        drift_report["DriftStatus"]
        .value_counts()
        .to_string()
    )

    return drift_report


# ============================================================
# 7. VISUALIZATION FUNCTIONS
# ============================================================

def save_figure(fig, filename):

    output_path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved: {filename}")


def plot_feature_distributions(train_df):

    for feature in ML_FEATURE_COLUMNS:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.hist(
            train_df[feature],
            bins=40,
            edgecolor="white"
        )

        ax.set_title(
            f"Training Distribution: {feature}"
        )

        ax.set_xlabel(feature)

        ax.set_ylabel("Customer Count")

        save_figure(
            fig,
            f"distribution_{feature}.png"
        )


def plot_correlation_matrix(
    correlation,
    method
):

    fig, ax = plt.subplots(
        figsize=(15, 13)
    )

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    positions = np.arange(
        len(correlation.columns)
    )

    ax.set_xticks(positions)

    ax.set_yticks(positions)

    ax.set_xticklabels(
        correlation.columns,
        rotation=90,
        fontsize=8
    )

    ax.set_yticklabels(
        correlation.columns,
        fontsize=8
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    ax.set_title(
        f"{method} Feature Correlation Matrix"
    )

    save_figure(
        fig,
        f"{method.lower()}_correlation.png"
    )


def plot_target_correlation(target_report):

    values = (
        target_report["Pearson"]
        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    ax.barh(
        values.index,
        values.values
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Pearson Correlation with Churn"
    )

    ax.set_title(
        "Training Feature Relationships with Churn"
    )

    save_figure(
        fig,
        "target_correlation.png"
    )


def plot_feature_drift(drift_report):

    data = drift_report.sort_values("PSI")

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    ax.barh(
        data["Feature"],
        data["PSI"]
    )

    ax.axvline(
        0.10,
        linestyle="--",
        label="Moderate drift threshold"
    )

    ax.axvline(
        0.25,
        linestyle=":",
        label="High drift threshold"
    )

    ax.set_xlabel(
        "Population Stability Index"
    )

    ax.set_title(
        "Training vs Validation Feature Drift"
    )

    ax.legend()

    save_figure(
        fig,
        "feature_drift.png"
    )


def plot_churn_distribution(
    train_df,
    validation_df
):

    churn_rates = [
        train_df[TARGET_COLUMN].mean() * 100,
        validation_df[TARGET_COLUMN].mean() * 100
    ]

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    bars = ax.bar(
        ["Training", "Validation"],
        churn_rates
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%"
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Churn Rate (%)")

    ax.set_title(
        "Temporal Churn Prevalence Comparison"
    )

    save_figure(
        fig,
        "churn_distribution.png"
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    start_time = perf_counter()

    print("=" * 60)
    print("CUSTOMER CHURN EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    train_df, validation_df = load_datasets()

    statistics = analyze_feature_statistics(
        train_df
    )

    outliers = analyze_outliers(
        train_df
    )

    pearson, spearman = analyze_correlations(
        train_df
    )

    target_report = analyze_target_relationships(
        train_df
    )

    drift_report = analyze_feature_drift(
        train_df,
        validation_df
    )

    print("\nGENERATING EDA VISUALIZATIONS")
    print("-" * 60)

    plot_feature_distributions(train_df)

    plot_correlation_matrix(
        pearson,
        "Pearson"
    )

    plot_correlation_matrix(
        spearman,
        "Spearman"
    )

    plot_target_correlation(target_report)

    plot_feature_drift(drift_report)

    plot_churn_distribution(
        train_df,
        validation_df
    )

    print("\n" + "=" * 60)
    print("FINAL EDA SUMMARY")
    print("=" * 60)

    print(
        f"Features analysed: "
        f"{len(ML_FEATURE_COLUMNS)}"
    )

    print(
        f"Training customers: "
        f"{len(train_df):,}"
    )

    print(
        f"Validation customers: "
        f"{len(validation_df):,}"
    )

    print(
        f"CSV reports available: "
        f"{len(list(REPORT_DIR.glob('*.csv')))}"
    )

    print(
        f"PNG figures available: "
        f"{len(list(FIGURE_DIR.glob('*.png')))}"
    )

    print(
        f"Execution time: "
        f"{perf_counter() - start_time:.2f} seconds"
    )

    print(f"\nReport directory: {REPORT_DIR}")

    print("\nExploratory data analysis completed successfully!")
    