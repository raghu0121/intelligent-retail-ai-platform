
"""Consolidated validation comparison of customer churn models."""

import re

from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

FIGURE_DIR = REPORT_DIR / "figures"

SOURCE_PATH = REPORT_DIR / "model_comparison_v5.csv"

EXPECTED_MODELS = 7

METRIC_DIRECTIONS = {

    "ROC_AUC": False,

    "AveragePrecision": False,

    "Accuracy": False,

    "BalancedAccuracy": False,

    "Precision": False,

    "Recall": False,

    "F1": False,

    "BrierScore": True,
}

METRIC_LABELS = {

    "ROC_AUC": "ROC-AUC",

    "AveragePrecision": "Average Precision",

    "Accuracy": "Accuracy",

    "BalancedAccuracy": "Balanced Accuracy",

    "Precision": "Precision",

    "Recall": "Recall",

    "F1": "F1-score",

    "BrierScore": "Brier Score",
}

COLUMN_ALIASES = {

    "Model": [
        "model",
        "modelname",
        "classifier",
        "algorithm",
    ],

    "Dataset": [
        "dataset",
        "split",
        "partition",
        "datasetname",
    ],

    "ROC_AUC": [
        "rocauc",
        "auc",
        "rocaucscore",
    ],

    "AveragePrecision": [
        "averageprecision",
        "averageprecisionscore",
        "ap",
    ],

    "Accuracy": [
        "accuracy",
        "accuracyscore",
    ],

    "BalancedAccuracy": [
        "balancedaccuracy",
        "balancedaccuracyscore",
    ],

    "Precision": [
        "precision",
        "precisionscore",
    ],

    "Recall": [
        "recall",
        "recallscore",
        "sensitivity",
    ],

    "F1": [
        "f1",
        "f1score",
    ],

    "BrierScore": [
        "brier",
        "brierscore",
        "brierscoreloss",
        "brierloss",
    ],
}


# ==========================================================
# NORMALIZE REPORT SCHEMA
# ==========================================================


def normalize_name(value):
    """Normalize a column or model name."""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def identify_model_family(model):
    """Identify a supported churn classifier."""

    name = normalize_name(model)

    if "dummy" in name:
        return "Dummy"

    if "logistic" in name:
        return "LogisticRegression"

    if "randomforest" in name:
        return "RandomForest"

    if "decisiontree" in name:
        return "DecisionTree"

    if "xgboost" in name or name.startswith("xgb"):
        return "XGBoost"

    if "lightgbm" in name or name.startswith("lgbm"):
        return "LightGBM"

    if "gradientboost" in name:
        return "GradientBoosting"

    raise ValueError(
        f"Unknown classifier: {model}"
    )


def normalize_report_columns(data):
    """Resolve supported column naming conventions."""

    lookup = {}

    for column in data.columns:

        normalized = normalize_name(column)

        if normalized in lookup:
            raise ValueError(
                f"Ambiguous column name: {column}"
            )

        lookup[normalized] = column

    rename = {}

    for canonical, aliases in COLUMN_ALIASES.items():

        matches = [

            lookup[alias]

            for alias in aliases

            if alias in lookup
        ]

        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous metric: {canonical}"
            )

        if matches:

            rename[matches[0]] = canonical

    return data.rename(
        columns=rename
    )


def extract_validation_metrics(data):
    """Support long-format or validation-prefixed reports."""

    normalized = normalize_report_columns(data)

    required = [
        "Model",
        *METRIC_DIRECTIONS,
    ]

    # Long format:
    # Model, Dataset, ROC_AUC, ...

    if "Dataset" in normalized.columns:

        split = (
            normalized["Dataset"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        result = normalized.loc[
            split.isin(["validation", "val"])
        ].copy()

        missing = [

            column

            for column in required

            if column not in result.columns
        ]

        if missing:
            raise ValueError(
                f"Missing validation metrics: {missing}"
            )

        return result[required].copy()

    # Wide format:
    # Model, ValidationROC_AUC, ValAccuracy, ...

    lookup = {

        normalize_name(column): column

        for column in normalized.columns
    }

    selected = {}

    for metric in METRIC_DIRECTIONS:

        aliases = COLUMN_ALIASES[metric]

        candidates = [

            prefix + alias

            for prefix in ["validation", "val"]

            for alias in aliases
        ]

        candidates.extend([

            alias + suffix

            for suffix in ["validation", "val"]

            for alias in aliases
        ])

        matches = [

            lookup[name]

            for name in candidates

            if name in lookup
        ]

        matches = list(dict.fromkeys(matches))

        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous validation metric: {metric}"
            )

        if matches:

            selected[metric] = matches[0]

    if len(selected) == len(METRIC_DIRECTIONS):

        if "Model" not in normalized.columns:
            raise ValueError("Missing model column.")

        result = pd.DataFrame({

            "Model": normalized["Model"],

            **{

                metric: normalized[column]

                for metric, column in selected.items()
            },
        })

        return result

    raise ValueError(

        "Unable to identify validation metrics safely. "

        f"Available columns: {data.columns.tolist()}"
    )


# ==========================================================
# LOAD EXISTING MODEL RESULTS
# ==========================================================


def load_validation_results():
    """Load previously generated validation metrics."""

    if not SOURCE_PATH.exists():

        raise FileNotFoundError(
            SOURCE_PATH
        )

    source = pd.read_csv(SOURCE_PATH)

    data = extract_validation_metrics(
        source
    )

    if data.empty:
        raise ValueError(
            "No validation results found."
        )

    data["ModelFamily"] = (
        data["Model"]
        .map(identify_model_family)
    )

    for metric in METRIC_DIRECTIONS:

        data[metric] = pd.to_numeric(
            data[metric],
            errors="raise",
        )

    if len(data) != EXPECTED_MODELS:
        raise ValueError(
            f"Expected seven models, found {len(data)}"
        )

    if data["ModelFamily"].duplicated().any():
        raise ValueError(
            "Duplicate classifier families."
        )

    metrics = data[
        list(METRIC_DIRECTIONS)
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(metrics).all():
        raise ValueError(
            "Nonfinite evaluation metrics."
        )

    if ((metrics < 0) | (metrics > 1)).any():
        raise ValueError(
            "Metrics must be between zero and one."
        )

    data["Dataset"] = "Validation"

    return data.reset_index(drop=True)


# ==========================================================
# MODEL RANKING
# ==========================================================


def rank_models(data):
    """Rank classifiers using predefined validation metrics."""

    result = data.copy()

    for metric, ascending in METRIC_DIRECTIONS.items():

        result[f"{metric}_Rank"] = (

            result[metric]

            .rank(
                method="min",
                ascending=ascending,
            )

            .astype(int)
        )

    result = result.sort_values(

        [
            "ROC_AUC",
            "AveragePrecision",
            "BrierScore",
            "Model",
        ],

        ascending=[
            False,
            False,
            True,
            True,
        ],

    ).reset_index(drop=True)

    result["PrimaryRank"] = np.arange(
        1,
        len(result) + 1,
    )

    return result


def calculate_benchmark_improvement(ranking):
    """Compare classifiers against the Dummy baseline."""

    result = ranking.copy()

    baseline = result.loc[
        result["ModelFamily"].eq("Dummy")
    ]

    if len(baseline) != 1:
        raise ValueError(
            "Exactly one Dummy baseline is required."
        )

    baseline = baseline.iloc[0]

    result["ROC_AUC_Gain"] = (

        result["ROC_AUC"]

        - baseline["ROC_AUC"]
    )

    result["AveragePrecision_Gain"] = (

        result["AveragePrecision"]

        - baseline["AveragePrecision"]
    )

    result["BrierScore_Reduction"] = (

        baseline["BrierScore"]

        - result["BrierScore"]
    )

    if baseline["BrierScore"] > 0:

        result["BrierSkillScore"] = (

            1

            - result["BrierScore"]
            / baseline["BrierScore"]
        )

    else:

        result["BrierSkillScore"] = np.nan

    best_auc = result["ROC_AUC"].max()

    result["ROC_AUC_GapFromLeader"] = (

        best_auc

        - result["ROC_AUC"]
    )

    return result


# ==========================================================
# METRIC LEADERS
# ==========================================================


def select_metric_leaders(ranking):
    """Identify the best model for each metric."""

    records = []

    for metric, ascending in METRIC_DIRECTIONS.items():

        ordered = ranking.sort_values(

            [metric, "Model"],

            ascending=[ascending, True],
        )

        best = ordered.iloc[0]

        tied = ordered.loc[

            np.isclose(

                ordered[metric],

                best[metric],

                rtol=0,

                atol=1e-12,
            )
        ]

        records.append({

            "Metric": metric,

            "BestModel": best["Model"],

            "ModelFamily": best["ModelFamily"],

            "BestValue": best[metric],

            "Direction": (
                "Lower" if ascending else "Higher"
            ),

            "TiedModels": len(tied),
        })

    return pd.DataFrame(records)


# ==========================================================
# PARETO ANALYSIS
# ==========================================================


def calculate_pareto_frontier(ranking):
    """Identify nondominated classifiers on three metrics."""

    result = ranking.copy()

    values = result[[
        "ROC_AUC",
        "AveragePrecision",
        "BrierScore",
    ]].to_numpy(dtype=np.float64)

    # Convert all objectives to maximization.

    values = values.copy(); values[:, 2] *= -1

    dominated = []

    for i in range(len(values)):

        no_worse = (
            values >= values[i]
        ).all(axis=1)

        strictly_better = (
            values > values[i]
        ).any(axis=1)

        dominated.append(

            bool(
                (no_worse & strictly_better).any()
            )
        )

    result["ParetoOptimal"] = (
        ~np.asarray(dominated, dtype=bool)
    )

    return result


# ==========================================================
# VALIDATION
# ==========================================================


def validate_comparison(
    source,
    ranking,
    leaders,
):
    """Validate consolidated comparison results."""

    expected_families = {

        "Dummy",

        "LogisticRegression",

        "DecisionTree",

        "RandomForest",

        "GradientBoosting",

        "XGBoost",

        "LightGBM",
    }

    baseline = ranking.loc[
        ranking["ModelFamily"].eq("Dummy")
    ].iloc[0]

    checks = {

        "Seven source models":
            len(source) == 7,

        "Seven ranked models":
            len(ranking) == 7,

        "Expected classifier families":
            set(ranking["ModelFamily"])
            == expected_families,

        "Unique model families":
            ranking["ModelFamily"].is_unique,

        "Validation results only":
            ranking["Dataset"].eq(
                "Validation"
            ).all(),

        "Primary ranks consecutive":
            ranking["PrimaryRank"].tolist()
            == list(range(1, 8)),

        "ROC-AUC sorted descending":
            ranking["ROC_AUC"]
            .is_monotonic_decreasing,

        "Correct primary leader":
            np.isclose(
                ranking.iloc[0]["ROC_AUC"],
                source["ROC_AUC"].max(),
            ),

        "Dummy ROC-AUC equals 0.5":
            np.isclose(
                baseline["ROC_AUC"],
                0.5,
            ),

        "Dummy ROC-AUC gain zero":
            np.isclose(
                baseline["ROC_AUC_Gain"],
                0,
            ),

        "Dummy AP gain zero":
            np.isclose(
                baseline["AveragePrecision_Gain"],
                0,
            ),

        "Dummy Brier reduction zero":
            np.isclose(
                baseline["BrierScore_Reduction"],
                0,
            ),

        "Dummy Brier skill zero":
            np.isclose(
                baseline["BrierSkillScore"],
                0,
            ),

        "Eight metric leaders":
            len(leaders) == 8,

        "Unique leader metrics":
            leaders["Metric"].is_unique,

        "Nonnegative leader gaps":
            ranking[
                "ROC_AUC_GapFromLeader"
            ].ge(0).all(),

        "At least one Pareto-optimal model":
            ranking["ParetoOptimal"].any(),

        "Original metrics preserved":
            np.allclose(

                source.sort_values("Model")[
                    list(METRIC_DIRECTIONS)
                ].to_numpy(),

                ranking.sort_values("Model")[
                    list(METRIC_DIRECTIONS)
                ].to_numpy(),
            ),
    }

    for metric, ascending in METRIC_DIRECTIONS.items():

        values = ranking[metric]

        expected = (
            values.min()
            if ascending
            else values.max()
        )

        actual = leaders.loc[
            leaders["Metric"].eq(metric),
            "BestValue",
        ].iloc[0]

        checks[f"{metric}: valid range"] = (

            values.between(0, 1).all()
        )

        checks[f"{metric}: correct leader"] = (

            np.isclose(actual, expected)
        )

        checks[f"{metric}: rank range"] = (

            ranking[f"{metric}_Rank"]
            .between(1, 7)
            .all()
        )

    records = []

    for name, passed in checks.items():

        status = (
            "PASSED" if passed else "FAILED"
        )

        print(f"{status} | {name}")

        records.append({

            "Check": name,

            "Status": status,
        })

        if not passed:

            raise AssertionError(name)

    return pd.DataFrame(records)


# ==========================================================
# VISUALIZATIONS
# ==========================================================


def save_figure(fig, filename):
    """Save and verify a generated figure."""

    path = FIGURE_DIR / filename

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
            f"Unexpected figure size: {path}"
        )

    return {

        "Figure": filename,

        "Width": width,

        "Height": height,

        "SizeBytes": path.stat().st_size,

        "Status": "PASSED",
    }


def create_metric_chart(ranking, metric):
    """Create a horizontal metric comparison chart."""

    ascending = METRIC_DIRECTIONS[metric]

    ordered = ranking.sort_values(
        metric,
        ascending=not ascending,
    )

    fig, ax = plt.subplots(
        figsize=(10, 5),
    )

    bars = ax.barh(

        ordered["ModelFamily"],

        ordered[metric],
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
    )

    ax.set_xlim(0, 1.12)

    ax.set_xlabel(
        METRIC_LABELS[metric]
    )

    ax.set_title(

        "Validation Model Comparison: "

        + METRIC_LABELS[metric]
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    filename = (

        "consolidated_churn_"

        + metric.lower()

        + ".png"
    )

    return save_figure(
        fig,
        filename,
    )


def create_tradeoff_chart(ranking):
    """Visualize validation precision-recall tradeoffs."""

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    ax.scatter(

        ranking["Recall"],

        ranking["Precision"],

        s=70,
    )

    for row in ranking.itertuples():

        ax.annotate(

            row.ModelFamily,

            (row.Recall, row.Precision),

            xytext=(5, 5),

            textcoords="offset points",

            fontsize=8,
        )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Validation Precision-Recall Tradeoff"
    )

    ax.set_xlim(-0.05, 1.15)

    ax.set_ylim(-0.05, 1.10)

    ax.grid(alpha=0.2)

    return save_figure(

        fig,

        "consolidated_churn_precision_recall.png",
    )


def create_pareto_chart(ranking):
    """Visualize discrimination and probability error."""

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    for optimal, group in ranking.groupby(
        "ParetoOptimal"
    ):

        ax.scatter(

            group["ROC_AUC"],

            group["BrierScore"],

            s=80,

            label=(
                "Pareto optimal"
                if optimal
                else "Dominated"
            ),
        )

        for row in group.itertuples():

            ax.annotate(

                row.ModelFamily,

                (row.ROC_AUC, row.BrierScore),

                xytext=(5, 5),

                textcoords="offset points",

                fontsize=8,
            )

    ax.set_xlabel(
        "ROC-AUC (higher is better)"
    )

    ax.set_ylabel(
        "Brier Score (lower is better)"
    )

    ax.set_title(
        "Validation Discrimination and Probability Error"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    return save_figure(

        fig,

        "consolidated_churn_pareto.png",
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("CONSOLIDATED CHURN MODEL COMPARISON")

    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    source = load_validation_results()

    ranking = rank_models(source)

    ranking = calculate_benchmark_improvement(
        ranking
    )

    ranking = calculate_pareto_frontier(
        ranking
    )

    leaders = select_metric_leaders(
        ranking
    )

    validation = validate_comparison(

        source,

        ranking,

        leaders,
    )

    figure_records = []

    for metric in METRIC_DIRECTIONS:

        figure_records.append(

            create_metric_chart(
                ranking,
                metric,
            )
        )

    figure_records.append(
        create_tradeoff_chart(ranking)
    )

    figure_records.append(
        create_pareto_chart(ranking)
    )

    figure_validation = pd.DataFrame(
        figure_records
    )

    pareto = ranking.loc[
        ranking["ParetoOptimal"]
    ].copy()

    reports = {

        "consolidated_churn_model_ranking.csv":
            ranking,

        "consolidated_churn_metric_leaders.csv":
            leaders,

        "consolidated_churn_pareto_models.csv":
            pareto,

        "consolidated_churn_validation.csv":
            validation,

        "consolidated_churn_figure_validation.csv":
            figure_validation,
    }

    for filename, report in reports.items():

        report.to_csv(

            REPORT_DIR / filename,

            index=False,
        )

    print("\nVALIDATION MODEL RANKING")

    columns = [

        "PrimaryRank",

        "ModelFamily",

        "ROC_AUC",

        "AveragePrecision",

        "F1",

        "Recall",

        "BrierScore",

        "ParetoOptimal",
    ]

    print(

        ranking[columns]

        .round(6)

        .to_string(index=False)
    )

    print("\nMETRIC LEADERS")

    print(

        leaders.round(6)

        .to_string(index=False)
    )

    print("\nPARETO-OPTIMAL MODELS")

    print(

        pareto[columns]

        .round(6)

        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(f"Models compared: {len(ranking)}")

    print(
        f"Metrics evaluated: "
        f"{len(METRIC_DIRECTIONS)}"
    )

    print(
        f"Validation checks passed: "
        f"{len(validation)}"
    )

    print(
        f"CSV reports generated: "
        f"{len(reports)}"
    )

    print(
        f"Figures verified: "
        f"{len(figure_validation)}"
    )

    print("Models retrained: NO")

    print("Test dataset accessed: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("CHURN MODEL COMPARISON COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
