
"""Consolidated statistical and ML forecasting comparison."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

FIGURE_DIR = REPORT_DIR / "figures"

FREQUENCY_NAMES = {
    "D": "Daily",
    "W-MON": "Weekly",
}

SOURCE_REPORTS = {
    "consolidated_forecast_metrics.csv": (62, None),
    "ridge_model_metrics.csv": (20, "Ridge"),
    "random_forest_model_metrics.csv": (12, "RandomForest"),
    "xgboost_model_metrics.csv": (12, "XGBoost"),
    "lightgbm_model_metrics.csv": (12, "LightGBM"),
}

EXPECTED_CONFIGURATIONS = {
    "D": 30,
    "W-MON": 29,
}

REQUIRED_COLUMNS = [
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

METRIC_COLUMNS = [
    "MAE",
    "RMSE",
    "WAPE",
    "MASE",
    "Bias",
    "BiasPct",
]


# ==========================================================
# MODEL FAMILY IDENTIFICATION
# ==========================================================


def identify_model_family(model):
    """Identify forecasting family from configuration name."""

    name = str(model).lower()

    prefixes = {
        "seasonalnaive": "SeasonalNaive",
        "naive": "Naive",
        "movingaverage": "MovingAverage",
        "ses_": "SES",
        "croston_": "Croston",
        "sba_": "SBA",
        "ridge": "Ridge",
        "rf_": "RandomForest",
        "randomforest": "RandomForest",
        "random_forest": "RandomForest",
        "xgb": "XGBoost",
        "lgbm": "LightGBM",
    }

    for prefix, family in prefixes.items():

        if name.startswith(prefix):
            return family

    raise ValueError(
        f"Unknown forecasting model: {model}"
    )


# ==========================================================
# LOAD EXISTING REPORTS
# ==========================================================


def load_existing_results():
    """Load reports without accessing forecasting datasets."""

    frames = []

    for filename, (
        expected_rows,
        family_override,
    ) in SOURCE_REPORTS.items():

        path = REPORT_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        data = pd.read_csv(path)

        if len(data) != expected_rows:
            raise AssertionError(
                f"{filename}: unexpected row count."
            )

        missing = set(REQUIRED_COLUMNS) - set(data.columns)

        if missing:
            raise ValueError(
                f"{filename}: missing columns {missing}"
            )

        result = data[REQUIRED_COLUMNS].copy()

        result["Dataset"] = (
            result["Dataset"]
            .astype(str)
            .str.strip()
            .str.capitalize()
        )

        if family_override is None:

            result["ModelFamily"] = (
                result["Model"]
                .map(identify_model_family)
            )

            result["Source"] = np.where(
                result["ModelFamily"].isin([
                    "Naive",
                    "SeasonalNaive",
                    "MovingAverage",
                ]),
                "Baseline",
                "Statistical",
            )

        else:

            result["ModelFamily"] = family_override

            result["Source"] = "MachineLearning"

        result["SourceReport"] = filename

        for column in [
            "TrainingSeconds",
            "PredictionSeconds",
        ]:

            result[column] = (
                data[column]
                if column in data.columns
                else np.nan
            )

        frames.append(result)

        print(
            f"Loaded {filename}: {len(result)} rows"
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    combined["AbsoluteBiasPct"] = (
        combined["BiasPct"].abs()
    )

    return combined.sort_values(
        ["Frequency", "Dataset", "Model"]
    ).reset_index(drop=True)


# ==========================================================
# VALIDATION RANKING
# ==========================================================


def rank_validation_models(combined):
    """Rank models independently for each frequency."""

    ranking = combined.loc[
        combined["Dataset"].eq("Validation")
    ].copy()

    ranking = ranking.sort_values(
        ["Frequency", "MAE", "RMSE", "Model"]
    ).reset_index(drop=True)

    ranking["PrimaryRank"] = (
        ranking.groupby("Frequency")
        .cumcount() + 1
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
            .rank(method="min", ascending=True)
        )

    return ranking


# ==========================================================
# IMPROVEMENT CALCULATIONS
# ==========================================================


def calculate_percentage_improvement(reference, candidate):
    """Return percentage error reduction."""

    reference = np.asarray(
        reference,
        dtype=np.float64,
    )

    candidate = np.asarray(
        candidate,
        dtype=np.float64,
    )

    reference, candidate = np.broadcast_arrays(
        reference,
        candidate,
    )

    improvement = np.full(
        reference.shape,
        np.nan,
        dtype=np.float64,
    )

    np.divide(
        reference - candidate,
        reference,
        out=improvement,
        where=reference > 0,
    )

    return improvement * 100


def calculate_improvements(ranking):
    """Compare models with naive and statistical references."""

    result = ranking.copy()

    naive = result.loc[
        result["ModelFamily"].eq("Naive")
    ].set_index("Frequency")

    traditional = result.loc[
        result["Source"].ne("MachineLearning")
    ]

    best_traditional = traditional.groupby(
        "Frequency"
    )["MAE"].min()

    result["NaiveMAE"] = (
        result["Frequency"].map(naive["MAE"])
    )

    result["BestTraditionalMAE"] = (
        result["Frequency"].map(best_traditional)
    )

    result["MAEImprovementVsNaivePct"] = (
        calculate_percentage_improvement(
            result["NaiveMAE"],
            result["MAE"],
        )
    )

    result["MAEImprovementVsTraditionalPct"] = (
        calculate_percentage_improvement(
            result["BestTraditionalMAE"],
            result["MAE"],
        )
    )

    return result


# ==========================================================
# TRAINING AND VALIDATION GAP
# ==========================================================


def calculate_generalization_gap(combined):
    """Compare training and validation errors."""

    keys = ["Frequency", "Model"]

    train = combined.loc[
        combined["Dataset"].eq("Train"),
        keys + ["MAE", "RMSE", "Observations"],
    ]

    validation = combined.loc[
        combined["Dataset"].eq("Validation"),
        keys + ["MAE", "RMSE", "Observations"],
    ]

    gaps = train.merge(
        validation,
        on=keys,
        suffixes=("_Train", "_Validation"),
        validate="one_to_one",
    )

    gaps["MAEGap"] = (
        gaps["MAE_Validation"]
        - gaps["MAE_Train"]
    )

    gaps["RMSEGap"] = (
        gaps["RMSE_Validation"]
        - gaps["RMSE_Train"]
    )

    gaps["MAEGapPct"] = (
        calculate_percentage_improvement(
            gaps["MAE_Train"],
            gaps["MAE_Validation"],
        ) * -1
    )

    return gaps.sort_values(
        ["Frequency", "MAE_Validation"]
    ).reset_index(drop=True)


# ==========================================================
# MODEL SELECTION
# ==========================================================


def select_model_leaders(ranking):
    """Select overall and family-level validation leaders."""

    leaders = ranking.groupby(
        "Frequency",
        sort=False,
    ).head(1).reset_index(drop=True)

    family_leaders = ranking.groupby(
        ["Frequency", "ModelFamily"],
        sort=False,
    ).head(1).reset_index(drop=True)

    source_leaders = ranking.groupby(
        ["Frequency", "Source"],
        sort=False,
    ).head(1).reset_index(drop=True)

    return leaders, family_leaders, source_leaders


# ==========================================================
# COMPARISON INTEGRITY VALIDATION
# ==========================================================


def validate_comparison(
    combined,
    ranking,
    leaders,
    family_leaders,
    source_leaders,
    gaps,
):
    """Verify report integrity and comparable validation cohorts."""

    checks = {}

    checks["Expected evaluation records"] = (
        len(combined) == 118
    )

    checks["Expected validation configurations"] = (
        len(ranking) == 59
    )

    checks["Ten forecasting families"] = (
        combined["ModelFamily"].nunique() == 10
    )

    checks["Three forecasting sources"] = (
        combined["Source"].nunique() == 3
    )

    checks["Only training and validation"] = (
        set(combined["Dataset"])
        == {"Train", "Validation"}
    )

    checks["No duplicate evaluation records"] = (
        not combined.duplicated([
            "Frequency",
            "Dataset",
            "Model",
        ]).any()
    )

    checks["No missing model identities"] = (
        not combined[
            ["Frequency", "Dataset", "Model", "ModelFamily"]
        ].isna().any().any()
    )

    checks["Finite MAE and RMSE"] = (
        np.isfinite(
            combined[["MAE", "RMSE"]].to_numpy()
        ).all()
    )

    checks["Nonnegative MAE and RMSE"] = (
        combined[["MAE", "RMSE"]]
        .ge(0).all().all()
    )

    checks["RMSE not smaller than MAE"] = (
        combined["RMSE"]
        .ge(combined["MAE"] - 1e-8).all()
    )

    checks["Positive observation counts"] = (
        combined["Observations"].gt(0).all()
    )

    checks["Positive product counts"] = (
        combined["Products"].gt(0).all()
    )

    checks["Nonnegative demand quantities"] = (
        combined[["ActualQuantity", "PredictedQuantity"]]
        .ge(0).all().all()
    )

    checks["Valid zero-demand percentages"] = (
        combined["ZeroDemandPct"]
        .between(0, 100).all()
    )

    checks["Valid MASE coverage"] = (
        combined["MASECoveragePct"]
        .between(0, 100).all()
    )

    checks["Two overall leaders"] = (
        len(leaders) == 2
    )

    checks["Nineteen family leaders"] = (
        len(family_leaders) == 19
    )

    checks["Six source leaders"] = (
        len(source_leaders) == 6
    )

    checks["Complete generalization gap report"] = (
        len(gaps) == 59
    )

    checks["Leaders ranked first"] = (
        leaders["PrimaryRank"].eq(1).all()
    )

    checks["Finite validation metrics"] = (
        np.isfinite(
            ranking[METRIC_COLUMNS].to_numpy()
        ).all()
    )

    checks["Correct bias arithmetic"] = (
        np.allclose(
            ranking["Bias"],
            (
                ranking["PredictedQuantity"]
                - ranking["ActualQuantity"]
            ) / ranking["Observations"],
            rtol=1e-6,
            atol=1e-7,
        )
    )

    for frequency, expected in EXPECTED_CONFIGURATIONS.items():

        group = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ]

        prefix = FREQUENCY_NAMES[frequency]

        checks[f"{prefix}: configuration count"] = (
            len(group) == expected
        )

        checks[f"{prefix}: unique models"] = (
            group["Model"].nunique() == expected
        )

        checks[f"{prefix}: equal validation observations"] = (
            group["Observations"].nunique() == 1
        )

        checks[f"{prefix}: equal validation products"] = (
            group["Products"].nunique() == 1
        )

        checks[f"{prefix}: equal actual quantity"] = (
            np.allclose(
                group["ActualQuantity"],
                group["ActualQuantity"].iloc[0],
                rtol=0,
                atol=1e-6,
            )
        )

        checks[f"{prefix}: equal zero-demand rate"] = (
            np.allclose(
                group["ZeroDemandPct"],
                group["ZeroDemandPct"].iloc[0],
                atol=1e-6,
                rtol=0,
            )
        )

        checks[f"{prefix}: equal MASE coverage"] = (
            np.allclose(
                group["MASECoveragePct"],
                group["MASECoveragePct"].iloc[0],
                atol=1e-6,
                rtol=0,
            )
        )

        checks[f"{prefix}: correct ranking sequence"] = (
            np.array_equal(
                group["PrimaryRank"].to_numpy(),
                np.arange(1, expected + 1),
            )
        )

        checks[f"{prefix}: ascending MAE"] = (
            group["MAE"].is_monotonic_increasing
        )

        naive = group.loc[
            group["ModelFamily"].eq("Naive")
        ]

        checks[f"{prefix}: one naive reference"] = (
            len(naive) == 1
        )

        checks[f"{prefix}: naive improvement zero"] = (
            np.allclose(
                naive["MAEImprovementVsNaivePct"],
                0,
            )
        )

        checks[f"{prefix}: correct selected leader"] = (
            np.isclose(
                leaders.loc[
                    leaders["Frequency"].eq(frequency),
                    "MAE",
                ].iloc[0],
                group["MAE"].min(),
            )
        )

        checks[f"{prefix}: correct WAPE arithmetic"] = (
            np.allclose(
                group["WAPE"],
                group["MAE"]
                * group["Observations"]
                / group["ActualQuantity"]
                * 100,
                rtol=1e-6,
                atol=1e-6,
            )
        )

        checks[f"{prefix}: correct bias percentage"] = (
            np.allclose(
                group["BiasPct"],
                (
                    group["PredictedQuantity"]
                    - group["ActualQuantity"]
                ) / group["ActualQuantity"] * 100,
                rtol=1e-6,
                atol=1e-6,
            )
        )

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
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
            f"Comparison validation failed: {failures}"
        )

    return pd.DataFrame(records)


# ==========================================================
# VISUALIZATION UTILITIES
# ==========================================================


def save_figure(fig, filename):
    """Save a professional evaluation visualization."""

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


def create_metric_comparison(
    ranking,
    metric,
    filename,
    label,
    ascending=True,
):
    """Visualize the best ten configurations per frequency."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7),
    )

    colors = {
        "Baseline": "#94a3b8",
        "Statistical": "#438c78",
        "MachineLearning": "#3978b5",
    }

    for ax, (
        frequency,
        name,
    ) in zip(axes, FREQUENCY_NAMES.items()):

        data = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ].dropna(subset=[metric])

        data = data.sort_values(
            [metric, "Model"],
            ascending=[ascending, True],
        ).head(10)

        data = data.iloc[::-1]

        ax.barh(
            data["Model"],
            data[metric],
            color=data["Source"].map(colors),
        )

        ax.set_title(f"{name} forecasting")

        ax.set_xlabel(label)

        ax.grid(
            axis="x",
            alpha=0.2,
        )

    fig.suptitle(
        f"Validation comparison: {label}",
        fontsize=16,
    )

    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(color=color, label=source)
            for source, color in colors.items()
        ],
        loc="lower center",
        ncol=3,
    )

    fig.subplots_adjust(bottom=0.12)

    return save_figure(fig, filename)


# ==========================================================
# CREATE EVALUATION FIGURES
# ==========================================================


def create_visualizations(
    ranking,
    family_leaders,
    gaps,
):
    """Create consolidated forecasting evaluation figures."""

    paths = []

    specifications = [
        (
            "MAE",
            "all_models_mae.png",
            "Mean absolute error",
            True,
        ),
        (
            "RMSE",
            "all_models_rmse.png",
            "Root mean squared error",
            True,
        ),
        (
            "WAPE",
            "all_models_wape.png",
            "WAPE (%)",
            True,
        ),
        (
            "MASE",
            "all_models_mase.png",
            "Mean absolute scaled error",
            True,
        ),
        (
            "AbsoluteBiasPct",
            "all_models_bias.png",
            "Absolute bias (%)",
            True,
        ),
        (
            "MAEImprovementVsNaivePct",
            "all_models_naive_improvement.png",
            "MAE improvement over naive (%)",
            False,
        ),
    ]

    for metric, filename, label, ascending in specifications:

        paths.append(
            create_metric_comparison(
                ranking,
                metric,
                filename,
                label,
                ascending,
            )
        )

    paths.append(
        create_metric_comparison(
            family_leaders,
            "MAE",
            "forecast_family_comparison.png",
            "Best validation MAE by model family",
        )
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    for ax, (
        frequency,
        name,
    ) in zip(axes, FREQUENCY_NAMES.items()):

        data = gaps.loc[
            gaps["Frequency"].eq(frequency)
        ]

        ax.scatter(
            data["MAE_Train"],
            data["MAE_Validation"],
            alpha=0.75,
        )

        low = min(
            data["MAE_Train"].min(),
            data["MAE_Validation"].min(),
        )

        high = max(
            data["MAE_Train"].max(),
            data["MAE_Validation"].max(),
        )

        ax.plot(
            [low, high],
            [low, high],
            linestyle="--",
            color="gray",
            label="Equal MAE",
        )

        ax.set_title(name)

        ax.set_xlabel("Training MAE")

        ax.set_ylabel("Validation MAE")

        ax.legend()

        ax.grid(alpha=0.2)

    fig.suptitle(
        "Training versus validation error",
        fontsize=16,
    )

    paths.append(
        save_figure(
            fig,
            "forecast_generalization_gap.png",
        )
    )

    return paths


# ==========================================================
# FIGURE VALIDATION
# ==========================================================


def validate_figures(paths):
    """Verify that every generated image is readable."""

    records = []

    for path in paths:

        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:

            image.load()

            width, height = image.size

        if width < 800 or height < 400:

            raise AssertionError(
                f"Unexpected image dimensions: {path}"
            )

        records.append({
            "Figure": path.name,
            "Width": width,
            "Height": height,
            "Status": "PASSED",
        })

    return pd.DataFrame(records)


# ==========================================================
# REPORT STORAGE
# ==========================================================


def save_reports(reports):
    """Save CSV reports and verify their dimensions."""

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
                f"Report verification failed: {filename}"
            )

        print(
            f"Saved {filename}: {len(data)} rows"
        )


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("CONSOLIDATED FORECASTING MODEL COMPARISON")

    print("=" * 70)

    combined = load_existing_results()

    ranking = rank_validation_models(combined)

    ranking = calculate_improvements(ranking)

    gaps = calculate_generalization_gap(combined)

    (
        leaders,
        family_leaders,
        source_leaders,
    ) = select_model_leaders(ranking)

    validation_results = validate_comparison(
        combined,
        ranking,
        leaders,
        family_leaders,
        source_leaders,
        gaps,
    )

    figure_paths = create_visualizations(
        ranking,
        family_leaders,
        gaps,
    )

    figure_results = validate_figures(
        figure_paths
    )

    reports = {
        "all_forecast_model_metrics.csv":
            combined,

        "all_forecast_validation_ranking.csv":
            ranking,

        "all_forecast_leaders.csv":
            leaders,

        "all_forecast_family_leaders.csv":
            family_leaders,

        "all_forecast_source_leaders.csv":
            source_leaders,

        "all_forecast_generalization_gap.csv":
            gaps,

        "all_forecast_comparison_validation.csv":
            validation_results,

        "all_forecast_visualization_validation.csv":
            figure_results,
    }

    save_reports(reports)

    display_columns = [
        "Frequency",
        "Model",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
        "MAEImprovementVsNaivePct",
    ]

    print("\nTOP FIVE CONFIGURATIONS PER FREQUENCY")

    print(
        ranking.groupby("Frequency")
        .head(5)[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nOVERALL VALIDATION LEADERS")

    print(
        leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBEST CONFIGURATION BY MODEL FAMILY")

    print(
        family_leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Forecasting techniques: "
        f"{combined['ModelFamily'].nunique()}"
    )

    print(
        f"Candidate configurations: {len(ranking)}"
    )

    print(
        f"Evaluation records: {len(combined)}"
    )

    print(
        f"Comparison checks passed: "
        f"{len(validation_results)}"
    )

    print(
        f"Visualizations verified: {len(figure_results)}"
    )

    print(
        f"Reports generated: {len(reports)}"
    )

    print("Models retrained: NO")

    print("Test dataset used: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("CONSOLIDATED FORECASTING COMPARISON COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
