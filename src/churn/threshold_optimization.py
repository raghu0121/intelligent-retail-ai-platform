
"""Validation-only classification threshold optimization."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

from sklearn.metrics import confusion_matrix

from src.churn.hyperparameter_tuning import (
    REPORT_DIR,
    load_datasets,
    prepare_inputs,
    build_model,
    evaluate_probabilities,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

FIGURE_DIR = REPORT_DIR / "figures"

LEADERS_PATH = (
    REPORT_DIR / "churn_tuning_family_leaders.csv"
)

THRESHOLDS = np.arange(5, 96) / 100

MINIMUM_RECALL = 0.80

MINIMUM_PRECISION = 0.80

EXPECTED_MODELS = 5


# ==========================================================
# LOAD TUNED CONFIGURATIONS
# ==========================================================

def load_family_leaders():

    leaders = pd.read_csv(LEADERS_PATH)

    required = {
        "CandidateID",
        "ModelFamily",
        "Parameters",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
    }

    missing = required - set(leaders.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if len(leaders) != EXPECTED_MODELS:
        raise ValueError(
            "Expected five tuned family leaders."
        )

    if not leaders["ModelFamily"].is_unique:
        raise ValueError(
            "Duplicate model families."
        )

    return leaders


# ==========================================================
# THRESHOLD METRICS
# ==========================================================

def evaluate_threshold(
    actual,
    probabilities,
    threshold,
):

    actual = np.asarray(actual)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between zero and one."
        )

    metrics = evaluate_probabilities(
        actual,
        probabilities,
        threshold=threshold,
    )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    return {
        "Threshold": float(threshold),
        **metrics,
        "TrueNegative": int(tn),
        "FalsePositive": int(fp),
        "FalseNegative": int(fn),
        "TruePositive": int(tp),
        "Specificity": specificity,
        "PredictedChurners": int(predicted.sum()),
        "PredictedChurnRate": predicted.mean(),
        "FalsePositiveRate": 1 - specificity,
    }


def sweep_thresholds(
    actual,
    probabilities,
):

    records = []

    for threshold in THRESHOLDS:

        records.append(
            evaluate_threshold(
                actual,
                probabilities,
                threshold,
            )
        )

    return pd.DataFrame(records)


# ==========================================================
# OPERATING POLICY SELECTION
# ==========================================================

def select_operating_thresholds(results):

    records = []

    def add_policy(policy, candidates, columns):

        if candidates.empty:

            records.append({
                "Policy": policy,
                "Feasible": False,
            })

            return

        candidates = candidates.copy()

        candidates["DistanceFromDefault"] = (
            candidates["Threshold"] - 0.5
        ).abs()

        ordered = candidates.sort_values(
            columns + [
                "DistanceFromDefault",
                "Threshold",
            ],
            ascending=(
                [False] * len(columns)
                + [True, True]
            ),
        )

        best = ordered.iloc[0].to_dict()

        best.pop(
            "DistanceFromDefault",
            None,
        )

        records.append({
            "Policy": policy,
            "Feasible": True,
            **best,
        })

    add_policy(
        "Default",
        results.loc[
            np.isclose(
                results["Threshold"],
                0.5,
            )
        ],
        ["F1"],
    )

    add_policy(
        "MaximumF1",
        results,
        ["F1", "BalancedAccuracy"],
    )

    add_policy(
        "MaximumBalancedAccuracy",
        results,
        ["BalancedAccuracy", "F1"],
    )

    add_policy(
        "RecallFocused",
        results.loc[
            results["Recall"].ge(
                MINIMUM_RECALL
            )
        ],
        ["Precision", "Recall"],
    )

    add_policy(
        "PrecisionFocused",
        results.loc[
            results["Precision"].ge(
                MINIMUM_PRECISION
            )
            & results["PredictedChurners"].gt(0)
        ],
        ["Recall", "Precision"],
    )

    return pd.DataFrame(records)


# ==========================================================
# EVALUATE TUNED MODELS
# ==========================================================

def evaluate_family_leaders(
    leaders,
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    all_results = []

    all_policies = []

    reproduction_records = []

    for row in leaders.itertuples(index=False):

        started = perf_counter()

        family = row.ModelFamily

        parameters = json.loads(row.Parameters)

        print(
            f"\nEvaluating {family}",
            flush=True,
        )

        model = build_model(
            family,
            parameters,
            X_train,
        )

        model.fit(
            X_train,
            y_train,
        )

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        reproduced = evaluate_probabilities(
            y_validation,
            probabilities,
        )

        # Confirm that the selected configuration
        # reproduces its tuning-stage results.

        for metric in [
            "ROC_AUC",
            "AveragePrecision",
            "BrierScore",
        ]:

            expected = getattr(
                row,
                f"Validation_{metric}",
            )

            actual = reproduced[metric]

            passed = np.isclose(
                expected,
                actual,
                rtol=1e-6,
                atol=1e-8,
            )

            reproduction_records.append({
                "ModelFamily": family,
                "Metric": metric,
                "Expected": expected,
                "Reproduced": actual,
                "Status": (
                    "PASSED"
                    if passed
                    else "FAILED"
                ),
            })

            if not passed:
                raise AssertionError(
                    f"{family}: {metric} "
                    "could not be reproduced."
                )

        results = sweep_thresholds(
            y_validation,
            probabilities,
        )

        policies = select_operating_thresholds(
            results
        )

        for frame in [results, policies]:

            frame["ModelFamily"] = family

            frame["CandidateID"] = (
                row.CandidateID
            )

        all_results.append(results)

        all_policies.append(policies)

        print(
            f"Thresholds evaluated: {len(results)}"
        )

        print(
            f"Time: "
            f"{perf_counter() - started:.2f}s"
        )

    return (
        pd.concat(
            all_results,
            ignore_index=True,
        ),
        pd.concat(
            all_policies,
            ignore_index=True,
        ),
        pd.DataFrame(reproduction_records),
    )


# ==========================================================
# DEFAULT VS OPTIMIZED COMPARISON
# ==========================================================

def compare_with_default(policies):

    records = []

    metrics = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
        "FalsePositive",
        "FalseNegative",
        "PredictedChurners",
    ]

    for family, group in policies.groupby(
        "ModelFamily"
    ):

        default = group.loc[
            group["Policy"].eq("Default")
        ].iloc[0]

        feasible = group.loc[
            group["Feasible"]
            & group["Policy"].ne("Default")
        ]

        for row in feasible.itertuples(
            index=False
        ):

            record = {
                "ModelFamily": family,
                "Policy": row.Policy,
                "DefaultThreshold": (
                    default["Threshold"]
                ),
                "OptimizedThreshold": (
                    row.Threshold
                ),
            }

            for metric in metrics:

                original = default[metric]

                optimized = getattr(
                    row,
                    metric,
                )

                record[f"Default_{metric}"] = (
                    original
                )

                record[f"Optimized_{metric}"] = (
                    optimized
                )

                record[f"Change_{metric}"] = (
                    optimized - original
                )

            records.append(record)

    return pd.DataFrame(records)


# ==========================================================
# VALIDATION
# ==========================================================

def validate_results(
    results,
    policies,
    reproduction,
    actual,
):

    checks = {}

    total = len(actual)

    positives = int(np.sum(actual))

    negatives = total - positives

    checks["455 threshold evaluations"] = (
        len(results) == 455
    )

    checks["25 operating policies"] = (
        len(policies) == 25
    )

    checks["Five classifier families"] = (
        results["ModelFamily"].nunique() == 5
    )

    checks["15 reproduction checks"] = (
        len(reproduction) == 15
    )

    checks["Original metrics reproduced"] = (
        reproduction["Status"]
        .eq("PASSED").all()
    )

    checks["Unique threshold evaluations"] = (
        not results.duplicated(
            ["ModelFamily", "Threshold"]
        ).any()
    )

    checks["Correct confusion matrix totals"] = (

        results[[
            "TruePositive",
            "TrueNegative",
            "FalsePositive",
            "FalseNegative",
        ]].sum(axis=1).eq(total).all()
    )

    checks["Correct positive population"] = (

        (
            results["TruePositive"]
            + results["FalseNegative"]
        ).eq(positives).all()
    )

    checks["Correct negative population"] = (

        (
            results["TrueNegative"]
            + results["FalsePositive"]
        ).eq(negatives).all()
    )

    checks["Correct predicted churn counts"] = (

        (
            results["TruePositive"]
            + results["FalsePositive"]
        ).eq(
            results["PredictedChurners"]
        ).all()
    )

    feasible = policies.loc[
        policies["Feasible"]
    ]

    checks["Feasible threshold range"] = (
        feasible["Threshold"]
        .between(0.05, 0.95).all()
    )

    recall_policy = feasible.loc[
        feasible["Policy"].eq(
            "RecallFocused"
        )
    ]

    precision_policy = feasible.loc[
        feasible["Policy"].eq(
            "PrecisionFocused"
        )
    ]

    checks["Recall policy constraint"] = (
        recall_policy["Recall"]
        .ge(MINIMUM_RECALL).all()
    )

    checks["Precision policy constraint"] = (
        precision_policy["Precision"]
        .ge(MINIMUM_PRECISION).all()
    )

    checks["Precision policy predicts churners"] = (
        precision_policy["PredictedChurners"]
        .gt(0).all()
    )

    for family, group in results.groupby(
        "ModelFamily"
    ):

        group = group.sort_values(
            "Threshold"
        )

        selected = feasible.loc[
            feasible["ModelFamily"].eq(
                family
            )
        ]

        default = selected.loc[
            selected["Policy"].eq("Default")
        ].iloc[0]

        best_f1 = selected.loc[
            selected["Policy"].eq(
                "MaximumF1"
            )
        ].iloc[0]

        best_balanced = selected.loc[
            selected["Policy"].eq(
                "MaximumBalancedAccuracy"
            )
        ].iloc[0]

        checks[f"{family}: 91 thresholds"] = (
            len(group) == 91
        )

        checks[f"{family}: correct threshold grid"] = (
            np.allclose(
                group["Threshold"],
                THRESHOLDS,
            )
        )

        checks[f"{family}: recall monotonic"] = (
            group["Recall"]
            .is_monotonic_decreasing
        )

        checks[f"{family}: specificity monotonic"] = (
            group["Specificity"]
            .is_monotonic_increasing
        )

        checks[f"{family}: predicted count monotonic"] = (
            group["PredictedChurners"]
            .is_monotonic_decreasing
        )

        checks[f"{family}: ROC-AUC unchanged"] = (
            group["ROC_AUC"].nunique() == 1
        )

        checks[f"{family}: AP unchanged"] = (
            group["AveragePrecision"]
            .nunique() == 1
        )

        checks[f"{family}: Brier unchanged"] = (
            group["BrierScore"]
            .nunique() == 1
        )

        checks[f"{family}: default threshold"] = (
            np.isclose(
                default["Threshold"],
                0.5,
            )
        )

        checks[f"{family}: maximum F1"] = (
            np.isclose(
                best_f1["F1"],
                group["F1"].max(),
            )
        )

        checks[f"{family}: maximum balanced accuracy"] = (
            np.isclose(
                best_balanced["BalancedAccuracy"],
                group["BalancedAccuracy"].max(),
            )
        )

        checks[f"{family}: F1 not worse than default"] = (
            best_f1["F1"] >= default["F1"]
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
            f"Invalid figure dimensions: {path}"
        )

    return {
        "Figure": filename,
        "Width": width,
        "Height": height,
        "SizeBytes": path.stat().st_size,
        "Status": "PASSED",
    }


def create_visualizations(
    results,
    policies,
):

    records = []

    for family, group in results.groupby(
        "ModelFamily"
    ):

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        for metric in [
            "Precision",
            "Recall",
            "F1",
            "BalancedAccuracy",
        ]:

            ax.plot(
                group["Threshold"],
                group[metric],
                label=metric,
            )

        best = policies.loc[
            policies["ModelFamily"].eq(family)
            & policies["Policy"].eq(
                "MaximumF1"
            )
        ].iloc[0]

        ax.axvline(
            0.5,
            linestyle="--",
            label="Default threshold",
        )

        ax.axvline(
            best["Threshold"],
            linestyle=":",
            label="Maximum F1 threshold",
        )

        ax.set_xlabel(
            "Classification threshold"
        )

        ax.set_ylabel("Metric value")

        ax.set_title(
            f"{family}: Threshold Optimization"
        )

        ax.set_ylim(0, 1.05)

        ax.legend()

        ax.grid(alpha=0.2)

        records.append(
            save_figure(
                fig,
                f"churn_threshold_{family.lower()}.png",
            )
        )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for family, group in results.groupby(
        "ModelFamily"
    ):

        ax.plot(
            group["Threshold"],
            group["F1"],
            label=family,
        )

    ax.set_xlabel("Threshold")

    ax.set_ylabel("F1-score")

    ax.set_title(
        "Churn Threshold F1 Comparison"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    records.append(
        save_figure(
            fig,
            "churn_threshold_f1_comparison.png",
        )
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for family, group in results.groupby(
        "ModelFamily"
    ):

        ax.plot(
            group["Threshold"],
            group["PredictedChurnRate"] * 100,
            label=family,
        )

    ax.set_xlabel("Threshold")

    ax.set_ylabel(
        "Customers flagged for churn (%)"
    )

    ax.set_title(
        "Threshold Impact on Retention Workload"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    records.append(
        save_figure(
            fig,
            "churn_threshold_campaign_workload.png",
        )
    )

    return pd.DataFrame(records)


# ==========================================================
# MAIN
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("CHURN CLASSIFICATION THRESHOLD OPTIMIZATION")

    print("=" * 70)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    leaders = load_family_leaders()

    train, validation = load_datasets()

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        features,
    ) = prepare_inputs(
        train,
        validation,
    )

    (
        results,
        policies,
        reproduction,
    ) = evaluate_family_leaders(
        leaders,
        X_train,
        X_validation,
        y_train,
        y_validation,
    )

    comparison = compare_with_default(
        policies
    )

    checks = validate_results(
        results,
        policies,
        reproduction,
        y_validation,
    )

    figures = create_visualizations(
        results,
        policies,
    )

    reports = {
        "churn_threshold_all_results.csv":
            results,

        "churn_threshold_operating_policies.csv":
            policies,

        "churn_threshold_default_comparison.csv":
            comparison,

        "churn_threshold_reproduction.csv":
            reproduction,

        "churn_threshold_validation.csv":
            checks,

        "churn_threshold_figure_validation.csv":
            figures,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    print("\nSELECTED OPERATING POLICIES")

    print(
        policies[[
            "ModelFamily",
            "Policy",
            "Feasible",
            "Threshold",
            "Precision",
            "Recall",
            "F1",
            "BalancedAccuracy",
        ]].round(6).to_string(index=False)
    )

    print("\nMAXIMUM F1 COMPARISON")

    best_f1 = comparison.loc[
        comparison["Policy"].eq(
            "MaximumF1"
        )
    ]

    print(
        best_f1[[
            "ModelFamily",
            "DefaultThreshold",
            "OptimizedThreshold",
            "Default_F1",
            "Optimized_F1",
            "Change_F1",
        ]].round(6).to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Models evaluated:", len(leaders))

    print(
        "Thresholds per model:",
        len(THRESHOLDS),
    )

    print(
        "Total threshold evaluations:",
        len(results),
    )

    print(
        "Operating policies:",
        len(policies),
    )

    print(
        "Reproduction checks passed:",
        len(reproduction),
    )

    print(
        "Validation checks passed:",
        len(checks),
    )

    print(
        "CSV reports generated:",
        len(reports),
    )

    print(
        "Figures verified:",
        len(figures),
    )

    print("Test dataset accessed: NO")

    print("Final threshold locked: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("THRESHOLD OPTIMIZATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
