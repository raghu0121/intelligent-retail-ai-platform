
"""Consolidated baseline and statistical forecast evaluation."""

import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.forecasting.exponential_smoothing import (
    run_ses_forecasting,
    ALPHA_VALUES,
)

from src.forecasting.croston_forecast import (
    run_croston_forecasting,
    CROSTON_ALPHA_VALUES,
)

from src.forecasting.sba_forecast import (
    run_sba_forecasting,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "forecasting"
)

FIGURE_DIR = REPORT_DIR / "figures"

FREQUENCY_NAMES = {
    "D": "Daily",
    "W-MON": "Weekly",
}

EXPECTED_CONFIGURATIONS = {
    "D": 16,
    "W-MON": 15,
}

PRIMARY_METRIC = "MAE"

REQUIRED_METRICS = [
    "Frequency",
    "Dataset",
    "Model",
    "Products",
    "Observations",
    "ActualQuantity",
    "PredictedQuantity",
    "ZeroDemandPct",
    "MAE",
    "RMSE",
    "WAPE",
    "MASE",
    "MASECoveragePct",
    "Bias",
    "BiasPct",
]


# ==========================================================
# MODEL FAMILY IDENTIFICATION
# ==========================================================


def identify_model_family(model):
    """Identify the forecasting technique."""

    if model.startswith("SES_"):
        return "SES"

    if model.startswith("Croston_"):
        return "Croston"

    if model.startswith("SBA_"):
        return "SBA"

    if model.startswith("MovingAverage_"):
        return "MovingAverage"

    if model == "SeasonalNaive":
        return "SeasonalNaive"

    if model == "Naive":
        return "Naive"

    raise ValueError(
        f"Unknown forecasting model: {model}"
    )


# ==========================================================
# EXISTING BASELINE RESULTS
# ==========================================================


def load_baseline_results():
    """Reuse existing baseline evaluation results."""

    path = (
        REPORT_DIR
        / "baseline_model_metrics.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    baseline = pd.read_csv(path)

    missing = set(REQUIRED_METRICS).difference(
        baseline.columns
    )

    if missing:
        raise ValueError(
            f"Missing baseline columns: {missing}"
        )

    baseline = baseline[
        REQUIRED_METRICS
    ].copy()

    baseline["Dataset"] = (
        baseline["Dataset"]
        .str.capitalize()
    )

    if set(baseline["Dataset"]) != {
        "Train",
        "Validation",
    }:
        raise ValueError(
            "Unexpected baseline partitions."
        )

    if len(baseline) != 18:
        raise ValueError(
            "Expected 18 existing baseline results."
        )

    baseline["Source"] = "Baseline"

    baseline["Alpha"] = np.nan

    print(
        f"Existing baseline results loaded: "
        f"{len(baseline)}"
    )

    return baseline


# ==========================================================
# STATISTICAL MODEL EVALUATION
# ==========================================================


def evaluate_statistical_models():
    """Execute the existing statistical forecasting modules."""

    records = []

    total_checks = 0

    for frequency in FREQUENCY_NAMES:

        for runner in [
            run_ses_forecasting,
            run_croston_forecasting,
            run_sba_forecasting,
        ]:

            metrics, checks = runner(
                frequency
            )

            records.extend(metrics)

            total_checks += checks

            gc.collect()

    results = pd.DataFrame(records)

    results["Source"] = "Statistical"

    if len(results) != 44:
        raise AssertionError(
            "Expected 44 statistical evaluation results."
        )

    return results, total_checks


# ==========================================================
# CONSOLIDATED RESULTS
# ==========================================================


def combine_results(baseline, statistical):
    """Combine baseline and statistical metrics."""

    columns = [
        *REQUIRED_METRICS,
        "Source",
        "Alpha",
    ]

    combined = pd.concat(
        [
            baseline[columns],
            statistical[columns],
        ],
        ignore_index=True,
    )

    combined["ModelFamily"] = (
        combined["Model"]
        .map(identify_model_family)
    )

    combined["AbsoluteBiasPct"] = (
        combined["BiasPct"].abs()
    )

    combined = combined.sort_values(
        [
            "Frequency",
            "Dataset",
            "Model",
        ]
    ).reset_index(drop=True)

    return combined


# ==========================================================
# VALIDATION RANKING
# ==========================================================


def rank_models(combined):
    """Rank models using validation data only."""

    ranking = combined.loc[
        combined["Dataset"].eq("Validation")
    ].copy()

    ranking = ranking.sort_values(
        [
            "Frequency",
            "MAE",
            "RMSE",
            "Model",
        ]
    ).reset_index(drop=True)

    ranking["PrimaryRank"] = (
        ranking.groupby(
            "Frequency",
            sort=False,
        ).cumcount() + 1
    )

    for metric in [
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "AbsoluteBiasPct",
    ]:

        ranking[f"{metric}Rank"] = (
            ranking.groupby("Frequency")[metric]
            .rank(
                method="min",
                ascending=True,
            )
        )

    return ranking


# ==========================================================
# IMPROVEMENT AGAINST BASELINES
# ==========================================================


def calculate_improvements(ranking):
    """Measure improvement against existing benchmarks."""

    ranking = ranking.copy()

    naive = ranking.loc[
        ranking["Model"].eq("Naive"),
        ["Frequency", "MAE"],
    ].set_index("Frequency")["MAE"]

    best_baseline = ranking.loc[
        ranking["Source"].eq("Baseline")
    ].groupby("Frequency")["MAE"].min()

    ranking["NaiveMAE"] = (
        ranking["Frequency"].map(naive)
    )

    ranking["BestBaselineMAE"] = (
        ranking["Frequency"].map(
            best_baseline
        )
    )

    naive_denominator = ranking[
        "NaiveMAE"
    ].replace(0, np.nan)

    baseline_denominator = ranking[
        "BestBaselineMAE"
    ].replace(0, np.nan)

    ranking["MAEImprovementVsNaivePct"] = (
        (
            ranking["NaiveMAE"]
            - ranking["MAE"]
        )
        / naive_denominator
        * 100
    )

    ranking["MAEImprovementVsBestBaselinePct"] = (
        (
            ranking["BestBaselineMAE"]
            - ranking["MAE"]
        )
        / baseline_denominator
        * 100
    )

    return ranking


# ==========================================================
# MODEL LEADERS
# ==========================================================


def select_leaders(ranking):
    """Identify leading configurations by frequency."""

    return ranking.groupby(
        "Frequency",
        sort=False,
    ).head(1).reset_index(drop=True)


def select_family_leaders(ranking):
    """Identify the strongest configuration per technique."""

    return ranking.groupby(
        ["Frequency", "ModelFamily"],
        sort=False,
    ).head(1).reset_index(drop=True)


# ==========================================================
# CROSTON AND SBA COMPARISON
# ==========================================================


def compare_croston_sba(ranking):
    """Compare identical-alpha intermittent demand models."""

    columns = [
        "Frequency",
        "Alpha",
        "MAE",
        "RMSE",
        "WAPE",
        "BiasPct",
        "PredictedQuantity",
    ]

    croston = ranking.loc[
        ranking["ModelFamily"].eq("Croston"),
        columns,
    ]

    sba = ranking.loc[
        ranking["ModelFamily"].eq("SBA"),
        columns,
    ]

    comparison = croston.merge(
        sba,
        on=["Frequency", "Alpha"],
        suffixes=("_Croston", "_SBA"),
        validate="one_to_one",
    )

    comparison["CorrectionFactor"] = (
        1 - comparison["Alpha"] / 2
    )

    comparison["ExpectedSBAQuantity"] = (
        comparison["PredictedQuantity_Croston"]
        * comparison["CorrectionFactor"]
    )

    comparison["MAEImprovementPct"] = (
        (
            comparison["MAE_Croston"]
            - comparison["MAE_SBA"]
        )
        / comparison["MAE_Croston"]
        .replace(0, np.nan)
        * 100
    )

    comparison["AbsoluteBiasReduction"] = (
        comparison["BiasPct_Croston"].abs()
        - comparison["BiasPct_SBA"].abs()
    )

    return comparison


# ==========================================================
# COMPARISON VALIDATION
# ==========================================================


def validate_comparison(
    combined,
    ranking,
    leaders,
    family_leaders,
    intermittent,
):
    """Validate completeness and evaluation comparability."""

    checks = {
        "Total evaluation results":
            len(combined) == 62,

        "Total validation configurations":
            len(ranking) == 31,

        "Baseline results preserved":
            combined["Source"]
            .eq("Baseline").sum() == 18,

        "Statistical results complete":
            combined["Source"]
            .eq("Statistical").sum() == 44,

        "Only train and validation partitions":
            set(combined["Dataset"])
            == {"Train", "Validation"},

        "Validation ranking contains validation only":
            ranking["Dataset"]
            .eq("Validation").all(),

        "Unique evaluation configurations":
            not combined.duplicated(
                ["Frequency", "Dataset", "Model"]
            ).any(),

        "Unique validation configurations":
            not ranking.duplicated(
                ["Frequency", "Model"]
            ).any(),

        "Two overall leaders":
            len(leaders) == 2,

        "Eleven frequency-family leaders":
            len(family_leaders) == 11,

        "Six Croston-SBA pairs":
            len(intermittent) == 6,

        "SBA correction verified on real predictions":
            np.allclose(
                intermittent[
                    "PredictedQuantity_SBA"
                ],
                intermittent[
                    "ExpectedSBAQuantity"
                ],
            ),

        "Positive observation counts":
            combined["Observations"].gt(0).all(),

        "Positive product counts":
            combined["Products"].gt(0).all(),

        "Finite MAE":
            np.isfinite(combined["MAE"]).all(),

        "Finite RMSE":
            np.isfinite(combined["RMSE"]).all(),

        "Nonnegative MAE":
            combined["MAE"].ge(0).all(),

        "Nonnegative RMSE":
            combined["RMSE"].ge(0).all(),

        "RMSE at least MAE":
            (
                combined["RMSE"] + 1e-10
                >= combined["MAE"]
            ).all(),

        "Nonnegative actual demand":
            combined["ActualQuantity"].ge(0).all(),

        "Nonnegative predicted demand":
            combined["PredictedQuantity"].ge(0).all(),

        "MASE coverage within bounds":
            combined["MASECoveragePct"]
            .between(0, 100).all(),

        "Zero demand percentage within bounds":
            combined["ZeroDemandPct"]
            .between(0, 100).all(),
    }

    for frequency, expected in (
        EXPECTED_CONFIGURATIONS.items()
    ):

        group = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ]

        prefix = FREQUENCY_NAMES[frequency]

        checks[f"{prefix}: configuration count"] = (
            len(group) == expected
        )

        checks[f"{prefix}: same observation counts"] = (
            group["Observations"].nunique() == 1
        )

        checks[f"{prefix}: same product counts"] = (
            group["Products"].nunique() == 1
        )

        checks[f"{prefix}: same actual demand totals"] = (
            np.allclose(
                group["ActualQuantity"],
                group["ActualQuantity"].iloc[0],
            )
        )

        checks[f"{prefix}: same zero-demand percentage"] = (
            np.allclose(
                group["ZeroDemandPct"],
                group["ZeroDemandPct"].iloc[0],
            )
        )

        checks[f"{prefix}: same MASE coverage"] = (
            np.allclose(
                group["MASECoveragePct"],
                group["MASECoveragePct"].iloc[0],
            )
        )

        checks[f"{prefix}: consecutive ranks"] = (
            group["PrimaryRank"].tolist()
            == list(range(1, expected + 1))
        )

        checks[f"{prefix}: MAE ranking correct"] = (
            group["MAE"].is_monotonic_increasing
        )

        checks[f"{prefix}: one naive benchmark"] = (
            group["Model"].eq("Naive").sum() == 1
        )

        checks[f"{prefix}: naive improvement zero"] = (
            np.allclose(
                group.loc[
                    group["Model"].eq("Naive"),
                    "MAEImprovementVsNaivePct",
                ],
                0,
            )
        )

        checks[f"{prefix}: SES candidates complete"] = (
            group["ModelFamily"].eq("SES").sum()
            == len(ALPHA_VALUES)
        )

        checks[f"{prefix}: Croston candidates complete"] = (
            group["ModelFamily"].eq("Croston").sum()
            == len(CROSTON_ALPHA_VALUES)
        )

        checks[f"{prefix}: SBA candidates complete"] = (
            group["ModelFamily"].eq("SBA").sum()
            == len(CROSTON_ALPHA_VALUES)
        )

        checks[f"{prefix}: correct leading MAE"] = (
            np.isclose(
                leaders.loc[
                    leaders["Frequency"].eq(frequency),
                    "MAE",
                ].iloc[0],
                group["MAE"].min(),
            )
        )

    validation = pd.DataFrame({
        "Check": list(checks.keys()),
        "Status": [
            "PASSED" if passed else "FAILED"
            for passed in checks.values()
        ],
    })

    failures = validation.loc[
        validation["Status"].eq("FAILED")
    ]

    if not failures.empty:
        raise AssertionError(
            failures.to_string(index=False)
        )

    print(
        f"Comparison checks passed: "
        f"{len(validation)}/{len(validation)}"
    )

    return validation


# ==========================================================
# REPORT STORAGE
# ==========================================================


def save_reports(reports):
    """Persist comparison reports without replacing baselines."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, data in reports.items():

        path = REPORT_DIR / filename

        data.to_csv(
            path,
            index=False,
        )

        restored = pd.read_csv(path)

        if restored.shape != data.shape:
            raise AssertionError(
                f"Report shape mismatch: {path}"
            )

        print(
            f"Saved: {path.name} | "
            f"Rows: {len(data)}"
        )


# ==========================================================
# VISUALIZATION UTILITIES
# ==========================================================

MODEL_COLORS = {
    "Naive": "#64748b",
    "SeasonalNaive": "#94a3b8",
    "MovingAverage": "#3b82f6",
    "SES": "#16a34a",
    "Croston": "#d97706",
    "SBA": "#9333ea",
}


def save_figure(fig, filename):
    """Save and close a forecasting figure."""

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    return path


def plot_metric_comparison(
    ranking,
    metric,
    filename,
):
    """Plot model performance separately by frequency."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 8),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        data = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ].dropna(
            subset=[metric]
        ).sort_values(
            metric,
            ascending=False,
        )

        colors = data["ModelFamily"].map(
            MODEL_COLORS
        )

        ax.barh(
            data["Model"],
            data[metric],
            color=colors,
        )

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel(metric)

        ax.grid(
            axis="x",
            alpha=0.2,
        )

    fig.suptitle(
        f"Validation Forecast Comparison: {metric}",
        fontsize=15,
    )

    return save_figure(
        fig,
        filename,
    )


def plot_baseline_improvement(ranking):
    """Plot improvement relative to the strongest baseline."""

    metric = "MAEImprovementVsBestBaselinePct"

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 8),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        data = ranking.loc[
            ranking["Frequency"].eq(frequency)
            & ranking["Source"].eq("Statistical")
        ].dropna(
            subset=[metric]
        ).sort_values(metric)

        colors = [
            "#16a34a" if value >= 0 else "#dc2626"
            for value in data[metric]
        ]

        ax.barh(
            data["Model"],
            data[metric],
            color=colors,
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1,
        )

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel(
            "MAE improvement (%)"
        )

        ax.grid(
            axis="x",
            alpha=0.2,
        )

    fig.suptitle(
        "Statistical Models vs Best Existing Baseline"
    )

    return save_figure(
        fig,
        "statistical_baseline_improvement.png",
    )


def plot_alpha_sensitivity(ranking):
    """Show sensitivity to smoothing parameters."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    for ax, frequency in zip(
        axes,
        FREQUENCY_NAMES,
    ):

        for family in [
            "SES",
            "Croston",
            "SBA",
        ]:

            data = ranking.loc[
                ranking["Frequency"].eq(frequency)
                & ranking["ModelFamily"].eq(family)
            ].sort_values("Alpha")

            ax.plot(
                data["Alpha"],
                data["MAE"],
                marker="o",
                label=family,
                color=MODEL_COLORS[family],
            )

        ax.set_title(
            FREQUENCY_NAMES[frequency]
        )

        ax.set_xlabel("Alpha")

        ax.set_ylabel("Validation MAE")

        ax.legend()

        ax.grid(alpha=0.2)

    fig.suptitle(
        "Statistical Forecast Parameter Sensitivity"
    )

    return save_figure(
        fig,
        "statistical_alpha_sensitivity.png",
    )


def create_visualizations(ranking):
    """Generate consolidated forecasting visualizations."""

    paths = []

    for metric in [
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
    ]:

        paths.append(
            plot_metric_comparison(
                ranking,
                metric,
                f"statistical_{metric.lower()}_comparison.png",
            )
        )

    paths.append(
        plot_baseline_improvement(ranking)
    )

    paths.append(
        plot_alpha_sensitivity(ranking)
    )

    return paths


def validate_figures(paths):
    """Verify image integrity and minimum dimensions."""

    records = []

    for path in paths:

        with Image.open(path) as image:

            image.verify()

        with Image.open(path) as image:

            image.load()

            width, height = image.size

        if width < 800 or height < 400:
            raise AssertionError(
                f"Invalid image dimensions: {path}"
            )

        records.append({
            "Figure": path.name,
            "Width": width,
            "Height": height,
            "Status": "PASSED",
        })

    return pd.DataFrame(records)


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("CONSOLIDATED STATISTICAL FORECAST COMPARISON")

    print("=" * 70)

    baseline = load_baseline_results()

    statistical, model_checks = (
        evaluate_statistical_models()
    )

    combined = combine_results(
        baseline,
        statistical,
    )

    ranking = rank_models(combined)

    ranking = calculate_improvements(
        ranking
    )

    leaders = select_leaders(ranking)

    family_leaders = select_family_leaders(
        ranking
    )

    intermittent = compare_croston_sba(
        ranking
    )

    validation = validate_comparison(
        combined,
        ranking,
        leaders,
        family_leaders,
        intermittent,
    )

    figures = create_visualizations(
        ranking
    )

    figure_validation = validate_figures(
        figures
    )

    reports = {
        "statistical_model_metrics.csv":
            statistical,

        "consolidated_forecast_metrics.csv":
            combined,

        "consolidated_validation_ranking.csv":
            ranking,

        "consolidated_forecast_leaders.csv":
            leaders,

        "forecast_family_leaders.csv":
            family_leaders,

        "croston_sba_comparison.csv":
            intermittent,

        "statistical_comparison_validation.csv":
            validation,

        "statistical_visualization_validation.csv":
            figure_validation,
    }

    save_reports(reports)

    display_columns = [
        "Frequency",
        "PrimaryRank",
        "Model",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
        "MAEImprovementVsBestBaselinePct",
    ]

    print("\nCOMPLETE VALIDATION RANKING")

    print(
        ranking[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nOVERALL FORECAST LEADERS")

    print(
        leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nFORECAST FAMILY LEADERS")

    print(
        family_leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nCROSTON VS SBA")

    print(
        intermittent[
            [
                "Frequency",
                "Alpha",
                "MAE_Croston",
                "MAE_SBA",
                "MAEImprovementPct",
                "AbsoluteBiasReduction",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Candidate configurations: "
        f"{len(ranking)}"
    )

    print(
        f"Evaluation results: {len(combined)}"
    )

    print(
        f"Model validation checks: {model_checks}"
    )

    print(
        f"Comparison checks: {len(validation)}"
    )

    print(
        f"Figure checks: {len(figure_validation)}"
    )

    print(
        f"Total checks passed: "
        f"{model_checks + len(validation) + len(figure_validation)}"
    )

    print(f"Reports generated: {len(reports)}")

    print(f"Figures generated: {len(figures)}")

    print("Test dataset used: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("STATISTICAL FORECAST COMPARISON COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
