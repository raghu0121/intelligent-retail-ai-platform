
"""Cross-fitted probability calibration for customer churn."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss

from src.churn.hyperparameter_tuning import (
    REPORT_DIR,
    load_datasets,
    prepare_inputs,
    evaluate_probabilities,
)

from src.churn.class_imbalance import (
    fit_weighted_model,
)

from src.churn.threshold_optimization import (
    sweep_thresholds,
    select_operating_thresholds,
    save_figure,
)

from src.churn.feature_ablation import (
    FEATURE_GROUP_PATH,
    validate_feature_groups,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

FIGURE_DIR = REPORT_DIR / "figures"

LEADERS_PATH = (
    REPORT_DIR / "churn_ablation_family_leaders.csv"
)

CALIBRATION_METHODS = [
    "Uncalibrated",
    "Sigmoid",
    "Isotonic",
]

RANDOM_STATE = 42

N_SPLITS = 5

N_BINS = 10

EPSILON = 1e-7


# ==========================================================
# PROBABILITY VALIDATION
# ==========================================================

def validate_probabilities(probabilities):

    values = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if values.ndim != 1 or len(values) == 0:
        raise ValueError(
            "Expected nonempty one-dimensional probabilities."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Nonfinite probabilities."
        )

    if not np.all(
        (values >= 0) & (values <= 1)
    ):
        raise ValueError(
            "Probabilities outside valid range."
        )

    return values


def probability_to_logit(probabilities):

    probabilities = validate_probabilities(
        probabilities
    )

    clipped = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    return np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)


# ==========================================================
# CALIBRATOR TRAINING
# ==========================================================

def fit_calibrator(
    method,
    probabilities,
    actual,
):

    probabilities = validate_probabilities(
        probabilities
    )

    actual = np.asarray(actual)

    if len(probabilities) != len(actual):
        raise ValueError(
            "Calibration length mismatch."
        )

    if set(np.unique(actual)) != {0, 1}:
        raise ValueError(
            "Both target classes required."
        )

    if method == "Uncalibrated":

        return None

    if method == "Sigmoid":

        calibrator = LogisticRegression(
            C=1000.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=RANDOM_STATE,
        )

        calibrator.fit(
            probability_to_logit(probabilities),
            actual,
        )

        return calibrator

    if method == "Isotonic":

        calibrator = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            increasing=True,
            out_of_bounds="clip",
        )

        calibrator.fit(
            probabilities,
            actual,
        )

        return calibrator

    raise ValueError(
        f"Unknown calibration method: {method}"
    )


def apply_calibrator(
    method,
    calibrator,
    probabilities,
):

    probabilities = validate_probabilities(
        probabilities
    )

    if method == "Uncalibrated":

        return probabilities.copy()

    if method == "Sigmoid":

        calibrated = calibrator.predict_proba(
            probability_to_logit(probabilities)
        )[:, 1]

    elif method == "Isotonic":

        calibrated = calibrator.predict(
            probabilities
        )

    else:

        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    return validate_probabilities(
        calibrated
    )


# ==========================================================
# CROSS-FITTED CALIBRATION
# ==========================================================

def cross_fit_calibration(
    method,
    probabilities,
    actual,
):

    probabilities = validate_probabilities(
        probabilities
    )

    actual = np.asarray(actual)

    if len(probabilities) != len(actual):
        raise ValueError(
            "Cross-fitting length mismatch."
        )

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    calibrated = np.full(
        len(actual),
        np.nan,
        dtype=np.float64,
    )

    assignment_count = np.zeros(
        len(actual),
        dtype=int,
    )

    fold_records = []

    for fold, (fit_indices, evaluation_indices) in enumerate(
        splitter.split(probabilities, actual),
        start=1,
    ):

        if np.intersect1d(
            fit_indices,
            evaluation_indices,
        ).size:

            raise AssertionError(
                "Calibration fold overlap detected."
            )

        calibrator = fit_calibrator(
            method,
            probabilities[fit_indices],
            actual[fit_indices],
        )

        fold_predictions = apply_calibrator(
            method,
            calibrator,
            probabilities[evaluation_indices],
        )

        calibrated[evaluation_indices] = (
            fold_predictions
        )

        assignment_count[evaluation_indices] += 1

        fold_records.append({
            "Fold": fold,
            "CalibrationRows": len(fit_indices),
            "EvaluationRows": len(evaluation_indices),
            "OverlapRows": 0,
            "Status": "PASSED",
        })

    if not np.all(assignment_count == 1):
        raise AssertionError(
            "Each observation must be evaluated exactly once."
        )

    return (
        validate_probabilities(calibrated),
        pd.DataFrame(fold_records),
    )


# ==========================================================
# CALIBRATION METRICS
# ==========================================================

def calculate_reliability_bins(
    actual,
    probabilities,
    n_bins=N_BINS,
):

    probabilities = validate_probabilities(
        probabilities
    )

    actual = np.asarray(actual)

    if len(actual) != len(probabilities):
        raise ValueError(
            "Reliability bin length mismatch."
        )

    if n_bins < 2:
        raise ValueError(
            "At least two bins required."
        )

    indices = np.minimum(
        (probabilities * n_bins).astype(int),
        n_bins - 1,
    )

    records = []

    for index in range(n_bins):

        selected = indices == index

        count = int(selected.sum())

        if count == 0:
            continue

        mean_probability = probabilities[
            selected
        ].mean()

        observed_rate = actual[
            selected
        ].mean()

        gap = abs(
            mean_probability - observed_rate
        )

        records.append({
            "Bin": index + 1,
            "LowerBound": index / n_bins,
            "UpperBound": (index + 1) / n_bins,
            "Customers": count,
            "MeanProbability": mean_probability,
            "ObservedChurnRate": observed_rate,
            "AbsoluteCalibrationGap": gap,
            "PopulationWeight": count / len(actual),
        })

    return pd.DataFrame(records)


def calculate_calibration_metrics(
    actual,
    probabilities,
):

    bins = calculate_reliability_bins(
        actual,
        probabilities,
    )

    ece = (
        bins["AbsoluteCalibrationGap"]
        * bins["PopulationWeight"]
    ).sum()

    metrics = evaluate_probabilities(
        actual,
        probabilities,
    )

    metrics.update({
        "LogLoss": log_loss(
            actual,
            probabilities,
            labels=[0, 1],
        ),

        "ExpectedCalibrationError": ece,

        "MaximumCalibrationError": (
            bins["AbsoluteCalibrationGap"].max()
        ),

        "MeanPredictedProbability": (
            np.mean(probabilities)
        ),

        "ObservedChurnRate": np.mean(actual),

        "CalibrationBias": (
            np.mean(probabilities)
            - np.mean(actual)
        ),
    })

    return metrics, bins


# ==========================================================
# LOAD ABLATION LEADERS
# ==========================================================

def load_calibration_inputs(features):

    leaders = pd.read_csv(LEADERS_PATH)

    required = {
        "ModelFamily",
        "CandidateID",
        "Parameters",
        "Strategy",
        "FeatureGroup",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
    }

    if not required.issubset(leaders.columns):
        raise ValueError(
            "Ablation leader schema is incomplete."
        )

    if len(leaders) != 5:
        raise ValueError(
            "Expected five classifier leaders."
        )

    if not leaders["ModelFamily"].is_unique:
        raise ValueError(
            "Duplicate classifier families."
        )

    groups = json.loads(
        FEATURE_GROUP_PATH.read_text(
            encoding="utf-8"
        )
    )

    validate_feature_groups(
        groups,
        features,
    )

    return leaders, groups


# ==========================================================
# CALIBRATION EXPERIMENTS
# ==========================================================

def run_calibration(
    leaders,
    groups,
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    records = []

    bin_records = []

    fold_records = []

    policy_records = []

    reproduction_records = []

    index = 0

    total = (
        len(leaders)
        * len(CALIBRATION_METHODS)
    )

    for row in leaders.itertuples(index=False):

        family = row.ModelFamily

        columns = groups[row.FeatureGroup]

        model = fit_weighted_model(
            family,
            json.loads(row.Parameters),
            X_train[columns],
            y_train,
            row.Strategy,
        )

        raw_probability = model.predict_proba(
            X_validation[columns]
        )[:, 1]

        original = evaluate_probabilities(
            y_validation,
            raw_probability,
        )

        for metric in [
            "ROC_AUC",
            "AveragePrecision",
            "BrierScore",
        ]:

            expected = getattr(
                row,
                f"Validation_{metric}",
            )

            passed = np.isclose(
                original[metric],
                expected,
                rtol=1e-6,
                atol=1e-8,
            )

            reproduction_records.append({
                "ModelFamily": family,
                "Metric": metric,
                "Expected": expected,
                "Reproduced": original[metric],
                "Status": (
                    "PASSED"
                    if passed
                    else "FAILED"
                ),
            })

            if not passed:
                raise AssertionError(
                    f"{family}: {metric} reproduction failed."
                )

        for method in CALIBRATION_METHODS:

            index += 1

            started = perf_counter()

            calibrated, folds = cross_fit_calibration(
                method,
                raw_probability,
                y_validation,
            )

            metrics, bins = calculate_calibration_metrics(
                y_validation,
                calibrated,
            )

            policies = select_operating_thresholds(
                sweep_thresholds(
                    y_validation,
                    calibrated,
                )
            )

            best_f1 = policies.loc[
                policies["Policy"].eq("MaximumF1")
            ].iloc[0]

            metadata = {
                "ModelFamily": family,
                "CandidateID": row.CandidateID,
                "Parameters": row.Parameters,
                "Strategy": row.Strategy,
                "FeatureGroup": row.FeatureGroup,
                "CalibrationMethod": method,
            }

            for frame in [
                bins,
                folds,
                policies,
            ]:

                frame["ModelFamily"] = family

                frame["CalibrationMethod"] = method

            record = {
                **metadata,

                "Features": len(columns),

                "TrainingRows": len(y_train),

                "ValidationRows": len(y_validation),

                "OptimizedThreshold": (
                    best_f1["Threshold"]
                ),

                "OptimizedF1": best_f1["F1"],

                "OptimizedPrecision": (
                    best_f1["Precision"]
                ),

                "OptimizedRecall": best_f1["Recall"],
            }

            record.update({
                f"Validation_{metric}": value
                for metric, value in metrics.items()
            })

            record["ExecutionSeconds"] = (
                perf_counter() - started
            )

            records.append(record)

            bin_records.append(bins)

            fold_records.append(folds)

            policy_records.append(policies)

            print(
                f"[{index:02d}/{total}] "
                f"{family:<20} "
                f"{method:<15} "
                f"Brier={metrics['BrierScore']:.6f} "
                f"ECE={metrics['ExpectedCalibrationError']:.6f} "
                f"AUC={metrics['ROC_AUC']:.6f}",
                flush=True,
            )

    return (
        pd.DataFrame(records),
        pd.concat(bin_records, ignore_index=True),
        pd.concat(fold_records, ignore_index=True),
        pd.concat(policy_records, ignore_index=True),
        pd.DataFrame(reproduction_records),
    )


# ==========================================================
# CALIBRATION COMPARISON
# ==========================================================

def rank_calibration_methods(results):

    metrics = [
        "Validation_BrierScore",
        "Validation_LogLoss",
        "Validation_ExpectedCalibrationError",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "OptimizedF1",
    ]

    baseline = results.loc[
        results["CalibrationMethod"].eq("Uncalibrated"),
        ["ModelFamily", *metrics],
    ].rename(columns={
        metric: f"Raw_{metric}"
        for metric in metrics
    })

    ranking = results.merge(
        baseline,
        on="ModelFamily",
        how="left",
        validate="many_to_one",
    )

    ranking["BrierScoreReduction"] = (
        ranking["Raw_Validation_BrierScore"]
        - ranking["Validation_BrierScore"]
    )

    ranking["ECEReduction"] = (
        ranking[
            "Raw_Validation_ExpectedCalibrationError"
        ]
        - ranking[
            "Validation_ExpectedCalibrationError"
        ]
    )

    ranking["ROC_AUC_Change"] = (
        ranking["Validation_ROC_AUC"]
        - ranking["Raw_Validation_ROC_AUC"]
    )

    ranking = ranking.sort_values(
        [
            "Validation_BrierScore",
            "Validation_LogLoss",
            "Validation_ROC_AUC",
            "ModelFamily",
            "CalibrationMethod",
        ],
        ascending=[
            True,
            True,
            False,
            True,
            True,
        ],
    ).reset_index(drop=True)

    ranking["PrimaryRank"] = np.arange(
        1,
        len(ranking) + 1,
    )

    ranking["FamilyRank"] = (
        ranking.groupby("ModelFamily")
        .cumcount() + 1
    )

    return ranking


# ==========================================================
# VALIDATION
# ==========================================================

def validate_calibration_results(
    results,
    bins,
    folds,
    policies,
    reproduction,
    ranking,
    leaders,
    validation_rows,
):

    checks = {
        "15 calibration experiments":
            len(results) == 15,

        "Five classifier families":
            results["ModelFamily"].nunique() == 5,

        "Three calibration methods":
            set(results["CalibrationMethod"])
            == set(CALIBRATION_METHODS),

        "Unique experiments":
            not results.duplicated([
                "ModelFamily",
                "CalibrationMethod",
            ]).any(),

        "Validation population unchanged":
            results["ValidationRows"]
            .eq(validation_rows).all(),

        "75 fold records":
            len(folds) == 75,

        "No fold overlap":
            folds["OverlapRows"].eq(0).all(),

        "All fold checks passed":
            folds["Status"].eq("PASSED").all(),

        "75 operating policies":
            len(policies) == 75,

        "15 reproduction checks":
            len(reproduction) == 15,

        "Original metrics reproduced":
            reproduction["Status"]
            .eq("PASSED").all(),

        "Complete ranking":
            len(ranking) == 15,

        "Consecutive ranks":
            ranking["PrimaryRank"].tolist()
            == list(range(1, 16)),

        "Brier ranking correct":
            ranking["Validation_BrierScore"]
            .is_monotonic_increasing,

        "Five family leaders":
            len(leaders) == 5,

        "Unique family leaders":
            leaders["ModelFamily"].is_unique,

        "Correct family ranks":
            leaders["FamilyRank"].eq(1).all(),

        "Nonnegative log loss":
            results["Validation_LogLoss"].ge(0).all(),

        "Finite log loss":
            np.isfinite(
                results["Validation_LogLoss"]
            ).all(),

        "Valid reliability bin counts":
            bins["Customers"].gt(0).all(),

        "Optimized F1 not below default":
            results["OptimizedF1"]
            .ge(results["Validation_F1"]).all(),
    }

    for metric in [
        "ROC_AUC",
        "AveragePrecision",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "BrierScore",
        "ExpectedCalibrationError",
        "MaximumCalibrationError",
        "MeanPredictedProbability",
        "ObservedChurnRate",
    ]:

        column = f"Validation_{metric}"

        checks[f"{metric}: finite and valid"] = (
            np.isfinite(results[column]).all()
            and results[column].between(0, 1).all()
        )

    for (family, method), group in bins.groupby([
        "ModelFamily",
        "CalibrationMethod",
    ]):

        checks[f"{family}/{method}: bin population"] = (
            group["Customers"].sum()
            == validation_rows
        )

        checks[f"{family}/{method}: bin weights"] = (
            np.isclose(
                group["PopulationWeight"].sum(),
                1,
            )
        )

    for (family, method), group in folds.groupby([
        "ModelFamily",
        "CalibrationMethod",
    ]):

        checks[f"{family}/{method}: fold coverage"] = (
            group["EvaluationRows"].sum()
            == validation_rows
        )

        checks[f"{family}/{method}: five folds"] = (
            len(group) == N_SPLITS
        )

    for family, group in ranking.groupby("ModelFamily"):

        selected = leaders.loc[
            leaders["ModelFamily"].eq(family)
        ].iloc[0]

        checks[f"{family}: minimum Brier leader"] = (
            np.isclose(
                selected["Validation_BrierScore"],
                group["Validation_BrierScore"].min(),
            )
        )

    raw = ranking.loc[
        ranking["CalibrationMethod"].eq(
            "Uncalibrated"
        )
    ]

    checks["Raw Brier reduction equals zero"] = (
        np.allclose(
            raw["BrierScoreReduction"],
            0,
        )
    )

    checks["Raw ECE reduction equals zero"] = (
        np.allclose(
            raw["ECEReduction"],
            0,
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

        if not passed:
            raise AssertionError(name)

    return pd.DataFrame(records)


# ==========================================================
# VISUALIZATIONS
# ==========================================================

def create_visualizations(
    ranking,
    bins,
):

    records = []

    for family, group in bins.groupby("ModelFamily"):

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Perfect calibration",
        )

        for method in CALIBRATION_METHODS:

            selected = group.loc[
                group["CalibrationMethod"].eq(method)
            ].sort_values("MeanProbability")

            ax.plot(
                selected["MeanProbability"],
                selected["ObservedChurnRate"],
                marker="o",
                label=method,
            )

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1)

        ax.set_xlabel(
            "Mean predicted probability"
        )

        ax.set_ylabel(
            "Observed churn frequency"
        )

        ax.set_title(
            f"{family}: Cross-fitted Reliability Diagram"
        )

        ax.legend()

        ax.grid(alpha=0.2)

        records.append(
            save_figure(
                fig,
                f"churn_calibration_{family.lower()}.png",
            )
        )

    metrics = {
        "Validation_BrierScore": "Brier Score",
        "Validation_LogLoss": "Log Loss",
        "Validation_ExpectedCalibrationError": "ECE",
        "Validation_ROC_AUC": "ROC-AUC",
    }

    for metric, label in metrics.items():

        pivot = ranking.pivot(
            index="ModelFamily",
            columns="CalibrationMethod",
            values=metric,
        ).reindex(
            columns=CALIBRATION_METHODS
        )

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        pivot.plot.bar(
            ax=ax,
            rot=15,
        )

        ax.set_ylabel(label)

        ax.set_title(
            f"Probability Calibration: {label}"
        )

        ax.legend(fontsize=9)

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        records.append(
            save_figure(
                fig,
                f"churn_calibration_{metric.lower()}.png",
            )
        )

    return pd.DataFrame(records)


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("CUSTOMER CHURN PROBABILITY CALIBRATION")

    print("=" * 70)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    leaders, groups = load_calibration_inputs(
        features
    )

    (
        results,
        bins,
        folds,
        policies,
        reproduction,
    ) = run_calibration(
        leaders,
        groups,
        X_train,
        X_validation,
        y_train,
        y_validation,
    )

    ranking = rank_calibration_methods(
        results
    )

    selected = ranking.loc[
        ranking["FamilyRank"].eq(1)
    ].copy()

    checks = validate_calibration_results(
        results,
        bins,
        folds,
        policies,
        reproduction,
        ranking,
        selected,
        len(y_validation),
    )

    figures = create_visualizations(
        ranking,
        bins,
    )

    reports = {
        "churn_calibration_all_results.csv":
            results,

        "churn_calibration_reliability_bins.csv":
            bins,

        "churn_calibration_fold_validation.csv":
            folds,

        "churn_calibration_operating_policies.csv":
            policies,

        "churn_calibration_ranking.csv":
            ranking,

        "churn_calibration_family_leaders.csv":
            selected,

        "churn_calibration_reproduction.csv":
            reproduction,

        "churn_calibration_validation.csv":
            checks,

        "churn_calibration_figure_validation.csv":
            figures,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    columns = [
        "PrimaryRank",
        "ModelFamily",
        "CalibrationMethod",
        "Validation_BrierScore",
        "Validation_LogLoss",
        "Validation_ExpectedCalibrationError",
        "Validation_ROC_AUC",
        "BrierScoreReduction",
        "OptimizedF1",
    ]

    print("\nCALIBRATION METHOD RANKING")

    print(
        ranking[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nBEST CALIBRATION METHOD PER FAMILY")

    print(
        selected[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Classifier families:", len(leaders))

    print("Calibration methods:", len(CALIBRATION_METHODS))

    print("Total experiments:", len(results))

    print("Cross-fitting fold records:", len(folds))

    print("Operating policies:", len(policies))

    print("Reproduction checks passed:", len(reproduction))

    print("Validation checks passed:", len(checks))

    print("CSV reports generated:", len(reports))

    print("Figures verified:", len(figures))

    print("Test dataset accessed: NO")

    print("Final calibrator persisted: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("PROBABILITY CALIBRATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()

