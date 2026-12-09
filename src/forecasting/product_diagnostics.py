
"""Product-level diagnostics for locked demand forecasting models."""

from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

from src.forecasting.final_model_refit import (
    calculate_hash,
    load_model_artifact,
)

from src.forecasting.final_test_evaluation import (
    PREDICTION_DIR,
    verify_refit_fingerprint,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

FIGURE_DIR = REPORT_DIR / "figures"

FREQUENCY_NAMES = {
    "D": "daily",
    "W-MON": "weekly",
}

DATE_COLUMNS = {
    "D": "DemandDate",
    "W-MON": "WeekStart",
}

BIAS_THRESHOLD_PCT = 20.0

HIGH_WAPE_THRESHOLD_PCT = 100.0

TOP_PRODUCTS = 20

REQUIRED_COLUMNS = [
    "StockCode",
    "DemandQuantity",
    "PredictedDemand",
    "NaivePrediction",
    "Error",
    "AbsoluteError",
    "SquaredError",
    "NaiveAbsoluteError",
    "Model",
    "Frequency",
]


# ==========================================================
# SAFE DIVISION
# ==========================================================


def safe_divide(numerator, denominator):
    """Return NaN when a denominator is zero."""

    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, dtype=np.float64),
        np.asarray(denominator, dtype=np.float64),
    )

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=denominator != 0,
    )

    return result


# ==========================================================
# LOAD VERIFIED PREDICTIONS
# ==========================================================


def load_verified_predictions(frequency):
    """Load previously evaluated predictions without retraining."""

    name = FREQUENCY_NAMES[frequency]

    path = (
        PREDICTION_DIR
        / f"{name}_test_predictions.parquet"
    )

    manifest = pd.read_csv(
        REPORT_DIR
        / "final_test_prediction_manifest.csv"
    )

    rows = manifest.loc[
        manifest["Frequency"].eq(frequency)
    ]

    if len(rows) != 1:
        raise ValueError(
            "Missing prediction manifest record."
        )

    record = rows.iloc[0]

    if calculate_hash(path) != record["SHA256"]:
        raise RuntimeError(
            "Prediction fingerprint mismatch."
        )

    model_hash = verify_refit_fingerprint(
        frequency
    )

    if model_hash != record["ModelArtifactSHA256"]:
        raise RuntimeError(
            "Prediction model fingerprint mismatch."
        )

    date_column = DATE_COLUMNS[frequency]

    data = pd.read_parquet(
        path,
        columns=[
            *REQUIRED_COLUMNS,
            date_column,
        ],
    )

    if len(data) != int(record["Rows"]):
        raise ValueError(
            "Prediction row count mismatch."
        )

    if not data["Frequency"].eq(frequency).all():
        raise ValueError("Frequency mismatch.")

    if not data["Model"].eq(record["Model"]).all():
        raise ValueError("Model mismatch.")

    if data.empty:
        raise ValueError("Empty prediction dataset.")

    if data.isna().any().any():
        raise ValueError("Missing prediction values.")

    if data.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError(
            "Duplicate product-period predictions."
        )

    numeric = [
        "DemandQuantity",
        "PredictedDemand",
        "NaivePrediction",
        "Error",
        "AbsoluteError",
        "SquaredError",
        "NaiveAbsoluteError",
    ]

    if not np.isfinite(
        data[numeric].to_numpy()
    ).all():
        raise ValueError("Nonfinite prediction values.")

    if data[[
        "DemandQuantity",
        "PredictedDemand",
        "NaivePrediction",
    ]].lt(0).any().any():
        raise ValueError("Negative demand or forecasts.")

    np.testing.assert_allclose(
        data["Error"],
        data["PredictedDemand"] - data["DemandQuantity"],
    )

    np.testing.assert_allclose(
        data["AbsoluteError"],
        data["Error"].abs(),
    )

    np.testing.assert_allclose(
        data["SquaredError"],
        data["Error"] ** 2,
    )

    np.testing.assert_allclose(
        data["NaiveAbsoluteError"],
        (
            data["NaivePrediction"]
            - data["DemandQuantity"]
        ).abs(),
    )

    return data


# ==========================================================
# PRODUCT-LEVEL METRICS
# ==========================================================


def calculate_product_diagnostics(
    predictions,
    frequency,
    training_scales,
):
    """Calculate forecasting performance for each product."""

    data = predictions.copy()

    data["ZeroDemand"] = (
        data["DemandQuantity"].eq(0)
    )

    data["Underforecast"] = data["Error"].lt(0)

    data["Overforecast"] = data["Error"].gt(0)

    data["UnderforecastQuantity"] = (
        -data["Error"].clip(upper=0)
    )

    data["OverforecastQuantity"] = (
        data["Error"].clip(lower=0)
    )

    data["NaiveSquaredError"] = (
        data["NaivePrediction"]
        - data["DemandQuantity"]
    ) ** 2

    products = (
        data.groupby(
            "StockCode",
            as_index=False,
        )
        .agg(
            Observations=(
                "DemandQuantity", "size"
            ),
            ActualQuantity=(
                "DemandQuantity", "sum"
            ),
            PredictedQuantity=(
                "PredictedDemand", "sum"
            ),
            NaiveQuantity=(
                "NaivePrediction", "sum"
            ),
            TotalError=(
                "Error", "sum"
            ),
            TotalAbsoluteError=(
                "AbsoluteError", "sum"
            ),
            TotalSquaredError=(
                "SquaredError", "sum"
            ),
            NaiveTotalAbsoluteError=(
                "NaiveAbsoluteError", "sum"
            ),
            NaiveTotalSquaredError=(
                "NaiveSquaredError", "sum"
            ),
            ZeroDemandPeriods=(
                "ZeroDemand", "sum"
            ),
            UnderforecastPeriods=(
                "Underforecast", "sum"
            ),
            OverforecastPeriods=(
                "Overforecast", "sum"
            ),
            UnderforecastQuantity=(
                "UnderforecastQuantity", "sum"
            ),
            OverforecastQuantity=(
                "OverforecastQuantity", "sum"
            ),
        )
    )

    products["MAE"] = safe_divide(
        products["TotalAbsoluteError"],
        products["Observations"],
    )

    products["RMSE"] = np.sqrt(
        safe_divide(
            products["TotalSquaredError"],
            products["Observations"],
        )
    )

    products["NaiveMAE"] = safe_divide(
        products["NaiveTotalAbsoluteError"],
        products["Observations"],
    )

    products["NaiveRMSE"] = np.sqrt(
        safe_divide(
            products["NaiveTotalSquaredError"],
            products["Observations"],
        )
    )

    products["WAPE"] = 100 * safe_divide(
        products["TotalAbsoluteError"],
        products["ActualQuantity"],
    )

    products["Bias"] = safe_divide(
        products["TotalError"],
        products["Observations"],
    )

    products["BiasPct"] = 100 * safe_divide(
        products["TotalError"],
        products["ActualQuantity"],
    )

    products["ZeroDemandPct"] = 100 * safe_divide(
        products["ZeroDemandPeriods"],
        products["Observations"],
    )

    products["UnderforecastPct"] = 100 * safe_divide(
        products["UnderforecastPeriods"],
        products["Observations"],
    )

    products["OverforecastPct"] = 100 * safe_divide(
        products["OverforecastPeriods"],
        products["Observations"],
    )

    products["MAEImprovementVsNaivePct"] = (
        100 * safe_divide(
            products["NaiveMAE"] - products["MAE"],
            products["NaiveMAE"],
        )
    )

    scales = training_scales.copy()

    if "StockCode" not in scales.columns:
        scales = scales.reset_index()

    scales = scales[[
        "StockCode",
        "Scale",
        "ValidScale",
    ]]

    products = products.merge(
        scales,
        on="StockCode",
        how="left",
        validate="one_to_one",
    )

    valid_scale = (
        products["ValidScale"].eq(True)
        & products["Scale"].gt(0)
    )

    products["MASE"] = np.where(
        valid_scale,
        safe_divide(
            products["MAE"],
            products["Scale"],
        ),
        np.nan,
    )

    products["NaiveMASE"] = np.where(
        valid_scale,
        safe_divide(
            products["NaiveMAE"],
            products["Scale"],
        ),
        np.nan,
    )

    products["ErrorContributionPct"] = (
        100 * safe_divide(
            products["TotalAbsoluteError"],
            products["TotalAbsoluteError"].sum(),
        )
    )

    products["DemandContributionPct"] = (
        100 * safe_divide(
            products["ActualQuantity"],
            products["ActualQuantity"].sum(),
        )
    )

    products["Frequency"] = frequency

    products["Model"] = predictions["Model"].iloc[0]

    return products


# ==========================================================
# DIAGNOSTIC CLASSIFICATION
# ==========================================================


def classify_products(products):
    """Assign descriptive diagnostic categories."""

    result = products.copy()

    zero_demand = result["ActualQuantity"].eq(0)

    result["BiasCategory"] = np.select(
        [
            zero_demand
            & result["PredictedQuantity"].gt(0),

            zero_demand,

            result["BiasPct"].lt(
                -BIAS_THRESHOLD_PCT
            ),

            result["BiasPct"].gt(
                BIAS_THRESHOLD_PCT
            ),
        ],
        [
            "ZeroDemandWithForecast",
            "ZeroDemandNoForecast",
            "Underforecasting",
            "Overforecasting",
        ],
        default="WithinBiasThreshold",
    )

    tied = np.isclose(
        result["MAE"],
        result["NaiveMAE"],
        rtol=1e-9,
        atol=1e-9,
    )

    result["BenchmarkComparison"] = np.select(
        [
            tied,
            result["MAE"].lt(
                result["NaiveMAE"]
            ),
        ],
        [
            "Tie",
            "BetterThanNaive",
        ],
        default="WorseThanNaive",
    )

    result["ErrorCategory"] = np.select(
        [
            zero_demand,

            result["WAPE"].ge(
                HIGH_WAPE_THRESHOLD_PCT
            ),
        ],
        [
            "UndefinedWAPE",
            "HighRelativeError",
        ],
        default="BelowWAPEThreshold",
    )

    result["DemandSparsity"] = np.select(
        [
            result["ZeroDemandPct"].eq(100),

            result["ZeroDemandPct"].ge(75),

            result["ZeroDemandPct"].ge(50),

            result["ZeroDemandPct"].ge(25),
        ],
        [
            "AllZero",
            "VerySparse",
            "Sparse",
            "ModeratelySparse",
        ],
        default="LowSparsity",
    )

    return result


# ==========================================================
# FREQUENCY SUMMARY
# ==========================================================


def summarize_products(products):
    """Summarize product-level forecasting performance."""

    observations = products["Observations"].sum()

    actual = products["ActualQuantity"].sum()

    total_error = products["TotalAbsoluteError"].sum()

    naive_error = (
        products["NaiveTotalAbsoluteError"].sum()
    )

    valid_mase = products["MASE"].notna()

    mase_observations = products.loc[
        valid_mase,
        "Observations",
    ].sum()

    weighted_mase = safe_divide(
        (
            products.loc[valid_mase, "MASE"]
            * products.loc[
                valid_mase, "Observations"
            ]
        ).sum(),
        mase_observations,
    ).item()

    top20_error = (
        products.nlargest(
            TOP_PRODUCTS,
            "TotalAbsoluteError",
        )["TotalAbsoluteError"].sum()
    )

    better = products[
        "BenchmarkComparison"
    ].eq("BetterThanNaive").sum()

    worse = products[
        "BenchmarkComparison"
    ].eq("WorseThanNaive").sum()

    tied = products[
        "BenchmarkComparison"
    ].eq("Tie").sum()

    return {
        "Frequency":
            products["Frequency"].iloc[0],

        "Model":
            products["Model"].iloc[0],

        "Products": len(products),

        "Observations": observations,

        "ActualQuantity": actual,

        "PredictedQuantity":
            products["PredictedQuantity"].sum(),

        "MAE":
            total_error / observations,

        "RMSE": np.sqrt(
            products["TotalSquaredError"].sum()
            / observations
        ),

        "WAPE":
            100 * safe_divide(
                total_error,
                actual,
            ).item(),

        "BiasPct":
            100 * safe_divide(
                products["TotalError"].sum(),
                actual,
            ).item(),

        "MASE": weighted_mase,

        "MASECoveragePct":
            100 * mase_observations / observations,

        "NaiveMAE":
            naive_error / observations,

        "MedianProductMAE":
            products["MAE"].median(),

        "BetterThanNaiveProducts": better,

        "WorseThanNaiveProducts": worse,

        "TiedProducts": tied,

        "BetterThanNaivePct":
            100 * better / len(products),

        "ZeroDemandProducts":
            products["ActualQuantity"].eq(0).sum(),

        "UnderforecastingProducts":
            products["BiasCategory"]
            .eq("Underforecasting").sum(),

        "OverforecastingProducts":
            products["BiasCategory"]
            .eq("Overforecasting").sum(),

        "HighRelativeErrorProducts":
            products["ErrorCategory"]
            .eq("HighRelativeError").sum(),

        "Top20ErrorContributionPct":
            100 * safe_divide(
                top20_error,
                total_error,
            ).item(),
    }


# ==========================================================
# CATEGORY SUMMARIES
# ==========================================================


def summarize_categories(products):
    """Summarize diagnostic groups and their error contribution."""

    records = []

    category_columns = [
        "BiasCategory",
        "BenchmarkComparison",
        "ErrorCategory",
        "DemandSparsity",
    ]

    for category_column in category_columns:

        grouped = products.groupby(
            category_column,
            sort=True,
        )

        for category, group in grouped:

            actual = group["ActualQuantity"].sum()

            error = group["TotalAbsoluteError"].sum()

            records.append({
                "Frequency":
                    group["Frequency"].iloc[0],

                "CategoryType": category_column,

                "Category": category,

                "Products": len(group),

                "ProductPct":
                    100 * len(group) / len(products),

                "Observations":
                    group["Observations"].sum(),

                "ActualQuantity": actual,

                "PredictedQuantity":
                    group["PredictedQuantity"].sum(),

                "TotalAbsoluteError": error,

                "MAE":
                    error / group["Observations"].sum(),

                "WAPE":
                    100 * safe_divide(
                        error,
                        actual,
                    ).item(),

                "ErrorContributionPct":
                    100 * safe_divide(
                        error,
                        products[
                            "TotalAbsoluteError"
                        ].sum(),
                    ).item(),
            })

    return pd.DataFrame(records)


# ==========================================================
# PRIORITY PRODUCT REPORT
# ==========================================================


def create_priority_report(products):
    """Identify products with the largest absolute errors."""

    priority = products.sort_values(
        ["TotalAbsoluteError", "StockCode"],
        ascending=[False, True],
    ).head(TOP_PRODUCTS).copy()

    priority["ErrorRank"] = np.arange(
        1,
        len(priority) + 1,
    )

    priority["CumulativeErrorContributionPct"] = (
        priority["ErrorContributionPct"].cumsum()
    )

    return priority


# ==========================================================
# VALIDATION
# ==========================================================


def validate_diagnostics(
    predictions,
    products,
    summary,
    categories,
    priority,
    frequency,
):
    """Reconcile diagnostics with original test metrics."""

    metrics = pd.read_csv(
        REPORT_DIR / "final_test_metrics.csv"
    )

    reference = metrics.loc[
        metrics["Frequency"].eq(frequency)
        & metrics["Role"].eq("Selected")
    ].iloc[0]

    naive = metrics.loc[
        metrics["Frequency"].eq(frequency)
        & metrics["Role"].eq("Benchmark")
    ].iloc[0]

    checks = {
        "Correct product count":
            len(products)
            == predictions["StockCode"].nunique(),

        "Unique product records":
            products["StockCode"].is_unique,

        "All observations preserved":
            products["Observations"].sum()
            == len(predictions),

        "Actual quantity preserved":
            np.isclose(
                products["ActualQuantity"].sum(),
                predictions["DemandQuantity"].sum(),
            ),

        "Predicted quantity preserved":
            np.isclose(
                products["PredictedQuantity"].sum(),
                predictions["PredictedDemand"].sum(),
            ),

        "Naive quantity preserved":
            np.isclose(
                products["NaiveQuantity"].sum(),
                predictions["NaivePrediction"].sum(),
            ),

        "Absolute errors preserved":
            np.isclose(
                products["TotalAbsoluteError"].sum(),
                predictions["AbsoluteError"].sum(),
            ),

        "Squared errors preserved":
            np.isclose(
                products["TotalSquaredError"].sum(),
                predictions["SquaredError"].sum(),
            ),

        "Finite product MAE":
            np.isfinite(products["MAE"]).all(),

        "Nonnegative product MAE":
            products["MAE"].ge(0).all(),

        "Finite product RMSE":
            np.isfinite(products["RMSE"]).all(),

        "RMSE not below MAE":
            (
                products["RMSE"] + 1e-9
                >= products["MAE"]
            ).all(),

        "Undefined zero-demand WAPE":
            products.loc[
                products["ActualQuantity"].eq(0),
                "WAPE",
            ].isna().all(),

        "Undefined zero-demand percentage bias":
            products.loc[
                products["ActualQuantity"].eq(0),
                "BiasPct",
            ].isna().all(),

        "Valid zero-demand percentages":
            products["ZeroDemandPct"]
            .between(0, 100).all(),

        "Valid underforecast percentages":
            products["UnderforecastPct"]
            .between(0, 100).all(),

        "Valid overforecast percentages":
            products["OverforecastPct"]
            .between(0, 100).all(),

        "Directional period counts valid":
            (
                products["UnderforecastPeriods"]
                + products["OverforecastPeriods"]
                <= products["Observations"]
            ).all(),

        "Directional errors reconcile":
            np.allclose(
                products["UnderforecastQuantity"]
                + products["OverforecastQuantity"],
                products["TotalAbsoluteError"],
            ),

        "Signed errors reconcile":
            np.allclose(
                products["OverforecastQuantity"]
                - products["UnderforecastQuantity"],
                products["TotalError"],
            ),

        "Benchmark categories reconcile":
            (
                summary["BetterThanNaiveProducts"]
                + summary["WorseThanNaiveProducts"]
                + summary["TiedProducts"]
            ) == len(products),

        "Category groups reconcile":
            categories.groupby(
                "CategoryType"
            )["Products"].sum().eq(
                len(products)
            ).all(),

        "Correct priority count":
            len(priority)
            == min(TOP_PRODUCTS, len(products)),

        "Priority ranking descending":
            priority["TotalAbsoluteError"]
            .is_monotonic_decreasing,

        "Priority error contribution valid":
            priority["CumulativeErrorContributionPct"]
            .between(0, 100 + 1e-8).all(),

        "Overall MAE reconciled":
            np.isclose(
                summary["MAE"],
                reference["MAE"],
            ),

        "Overall RMSE reconciled":
            np.isclose(
                summary["RMSE"],
                reference["RMSE"],
            ),

        "Overall WAPE reconciled":
            np.isclose(
                summary["WAPE"],
                reference["WAPE"],
                equal_nan=True,
            ),

        "Overall bias reconciled":
            np.isclose(
                summary["BiasPct"],
                reference["BiasPct"],
                equal_nan=True,
            ),

        "Overall MASE reconciled":
            np.isclose(
                summary["MASE"],
                reference["MASE"],
                equal_nan=True,
            ),

        "MASE coverage reconciled":
            np.isclose(
                summary["MASECoveragePct"],
                reference["MASECoveragePct"],
            ),

        "Naive MAE reconciled":
            np.isclose(
                summary["NaiveMAE"],
                naive["MAE"],
            ),

        "Error contribution reconciled":
            np.isclose(
                products["ErrorContributionPct"].sum(),
                100,
            ),

        "Correct frequency":
            products["Frequency"].eq(
                frequency
            ).all(),
    }

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
            "Frequency": frequency,
            "Check": name,
            "Status": status,
        })

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Diagnostics validation failed: {failures}"
        )

    return records


# ==========================================================
# VISUALIZATIONS
# ==========================================================


def save_figure(fig, name):
    """Save a visualization and verify its integrity."""

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / name

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    with Image.open(path) as image:

        image.verify()

    with Image.open(path) as image:

        image.load()

        width, height = image.size

    if width < 800 or height < 400:
        raise ValueError(
            f"Unexpected image dimensions: {path}"
        )

    return {
        "Figure": name,
        "Width": width,
        "Height": height,
        "SizeKiB": path.stat().st_size / 1024,
        "Status": "PASSED",
    }


def create_visualizations(
    products,
    priority,
    frequency,
):
    """Generate product-level forecasting diagnostics."""

    name = FREQUENCY_NAMES[frequency]

    label = name.capitalize()

    model = products["Model"].iloc[0]

    records = []

    # 1. Largest absolute forecasting errors

    top = priority.sort_values(
        "TotalAbsoluteError"
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    ax.barh(
        top["StockCode"].astype(str),
        top["TotalAbsoluteError"],
        color="#3978b5",
    )

    ax.set_title(
        f"{label}: Top Products by Absolute Error"
    )

    ax.set_xlabel("Total absolute error (units)")

    ax.set_ylabel("Stock code")

    records.append(
        save_figure(
            fig,
            f"{name}_product_error_priority.png",
        )
    )

    # 2. Comparison against naive

    counts = (
        products["BenchmarkComparison"]
        .value_counts()
        .reindex(
            [
                "BetterThanNaive",
                "Tie",
                "WorseThanNaive",
            ],
            fill_value=0,
        )
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        ["Better", "Tie", "Worse"],
        counts.to_numpy(),
        color=[
            "#438c78",
            "#94a3b8",
            "#d97706",
        ],
    )

    ax.bar_label(bars)

    ax.set_title(
        f"{label}: {model} vs Naive by Product"
    )

    ax.set_ylabel("Number of products")

    records.append(
        save_figure(
            fig,
            f"{name}_product_benchmark_comparison.png",
        )
    )

    # 3. Bias categories

    bias_counts = (
        products["BiasCategory"]
        .value_counts()
        .sort_values()
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        bias_counts.index,
        bias_counts.to_numpy(),
        color="#3978b5",
    )

    ax.bar_label(bars, padding=3)

    ax.margins(x=0.15)

    ax.set_title(
        f"{label}: Product Forecast Bias Categories"
    )

    ax.set_xlabel("Number of products")

    records.append(
        save_figure(
            fig,
            f"{name}_product_bias_categories.png",
        )
    )

    # 4. Error concentration

    sorted_errors = products.sort_values(
        "TotalAbsoluteError",
        ascending=False,
    )

    cumulative = (
        sorted_errors["ErrorContributionPct"]
        .cumsum()
    )

    product_percentage = (
        np.arange(
            1,
            len(products) + 1,
        )
        / len(products) * 100
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(
        product_percentage,
        cumulative,
        color="#3978b5",
        linewidth=2,
        label="Observed error concentration",
    )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="#94a3b8",
        label="Equal error contribution",
    )

    ax.set_title(
        f"{label}: Forecast Error Concentration"
    )

    ax.set_xlabel("Products (%)")

    ax.set_ylabel("Cumulative absolute error (%)")

    ax.set_xlim(0, 100)

    ax.set_ylim(0, 101)

    ax.legend()

    records.append(
        save_figure(
            fig,
            f"{name}_product_error_concentration.png",
        )
    )

    # 5. Demand sparsity versus relative error

    valid = products.loc[
        products["WAPE"].notna()
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.scatter(
        valid["ZeroDemandPct"],
        valid["WAPE"],
        alpha=0.3,
        s=12,
        color="#3978b5",
    )

    ax.set_yscale(
        "symlog",
        linthresh=1,
    )

    ax.axhline(
        HIGH_WAPE_THRESHOLD_PCT,
        linestyle="--",
        color="#d97706",
        label="100% WAPE threshold",
    )

    ax.set_title(
        f"{label}: Demand Sparsity vs Forecast Error"
    )

    ax.set_xlabel("Zero-demand periods (%)")

    ax.set_ylabel("Product WAPE (%)")

    ax.legend()

    records.append(
        save_figure(
            fig,
            f"{name}_product_sparsity_vs_error.png",
        )
    )

    return records


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("PRODUCT-LEVEL FORECAST ERROR DIAGNOSTICS")

    print("=" * 70)

    all_products = []

    all_summaries = []

    all_categories = []

    all_priorities = []

    all_validation = []

    all_figures = []

    for frequency in FREQUENCY_NAMES:

        print("\n" + "=" * 70)

        print(f"PRODUCT DIAGNOSTICS: {frequency}")

        print("=" * 70)

        predictions = load_verified_predictions(
            frequency
        )

        artifact = load_model_artifact(
            frequency
        )

        products = calculate_product_diagnostics(
            predictions,
            frequency,
            artifact["training_scales"],
        )

        products = classify_products(
            products
        )

        summary = summarize_products(
            products
        )

        categories = summarize_categories(
            products
        )

        priority = create_priority_report(
            products
        )

        all_validation.extend(
            validate_diagnostics(
                predictions,
                products,
                summary,
                categories,
                priority,
                frequency,
            )
        )

        all_figures.extend(
            create_visualizations(
                products,
                priority,
                frequency,
            )
        )

        all_products.append(products)

        all_summaries.append(summary)

        all_categories.append(categories)

        all_priorities.append(priority)

        del predictions, artifact

    products = pd.concat(
        all_products,
        ignore_index=True,
    )

    summary = pd.DataFrame(
        all_summaries
    )

    categories = pd.concat(
        all_categories,
        ignore_index=True,
    )

    priority = pd.concat(
        all_priorities,
        ignore_index=True,
    )

    validation = pd.DataFrame(
        all_validation
    )

    figures = pd.DataFrame(
        all_figures
    )

    reports = {
        "final_product_diagnostics.csv":
            products,

        "final_product_diagnostic_summary.csv":
            summary,

        "final_product_category_summary.csv":
            categories,

        "final_product_error_priority.csv":
            priority,

        "product_diagnostics_validation.csv":
            validation,

        "product_diagnostics_figure_validation.csv":
            figures,
    }

    assert len(validation) == 68

    assert len(figures) == 10

    assert validation["Status"].eq("PASSED").all()

    assert figures["Status"].eq("PASSED").all()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, report in reports.items():

        report.to_csv(
            REPORT_DIR / name,
            index=False,
        )

    print("\nPRODUCT DIAGNOSTICS SUMMARY")

    columns = [
        "Frequency",
        "Model",
        "Products",
        "BetterThanNaiveProducts",
        "WorseThanNaiveProducts",
        "BetterThanNaivePct",
        "UnderforecastingProducts",
        "OverforecastingProducts",
        "Top20ErrorContributionPct",
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Product-frequency records: {len(products):,}"
    )

    print(
        f"Observations analysed: "
        f"{products['Observations'].sum():,}"
    )

    print(
        f"Priority product records: {len(priority)}"
    )

    print(
        f"Validation checks passed: {len(validation)}"
    )

    print(
        f"Figures verified: {len(figures)}"
    )

    print(
        f"CSV reports generated: {len(reports)}"
    )

    print("Models retrained: NO")

    print("Model configurations changed: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("PRODUCT DIAGNOSTICS COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
