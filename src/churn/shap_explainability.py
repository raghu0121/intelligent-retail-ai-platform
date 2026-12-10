
"""Model-agnostic SHAP explanations for customer churn."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.churn.hyperparameter_tuning import (
    REPORT_DIR,
    load_datasets,
    prepare_inputs,
    evaluate_probabilities,
)

from src.churn.class_imbalance import (
    fit_weighted_model,
)

from src.churn.feature_ablation import (
    FEATURE_GROUP_PATH,
    validate_feature_groups,
)

from src.churn.threshold_optimization import (
    save_figure,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

FIGURE_DIR = REPORT_DIR / "figures"

LEADERS_PATH = (
    REPORT_DIR / "churn_calibration_family_leaders.csv"
)

RANDOM_STATE = 42

BACKGROUND_SIZE = 50

EXPLANATION_SIZE = 200

PERMUTATION_ROUNDS = 5

ADDITIVITY_TOLERANCE = 1e-5


# ==========================================================
# LOAD CONFIGURATIONS
# ==========================================================

def load_explanation_configurations(features):

    leaders = pd.read_csv(LEADERS_PATH)

    required = {
        "ModelFamily",
        "CandidateID",
        "Parameters",
        "Strategy",
        "FeatureGroup",
        "CalibrationMethod",
        "Raw_Validation_ROC_AUC",
        "Raw_Validation_BrierScore",
    }

    missing = required - set(leaders.columns)

    if missing:
        raise ValueError(
            f"Missing configuration columns: {missing}"
        )

    if len(leaders) != 5:
        raise ValueError(
            "Expected five classifier families."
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
# PREDICTION WRAPPER
# ==========================================================

def create_prediction_function(model, columns):

    def predict(values):

        frame = pd.DataFrame(
            np.asarray(values),
            columns=columns,
        )

        probabilities = np.asarray(
            model.predict_proba(frame)[:, 1],
            dtype=np.float64,
        )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Nonfinite predicted probabilities."
            )

        if not np.all(
            (probabilities >= 0)
            & (probabilities <= 1)
        ):
            raise ValueError(
                "Probabilities outside valid range."
            )

        return probabilities

    return predict


# ==========================================================
# REPRODUCIBLE SAMPLING
# ==========================================================

def sample_positions(
    population_size,
    sample_size,
    seed=RANDOM_STATE,
):

    if population_size <= 0:
        raise ValueError(
            "Population must be positive."
        )

    if sample_size <= 0:
        raise ValueError(
            "Sample size must be positive."
        )

    generator = np.random.default_rng(seed)

    positions = generator.choice(
        population_size,
        size=min(
            population_size,
            sample_size,
        ),
        replace=False,
    )

    return np.sort(positions)


# ==========================================================
# SHAP EXPLANATIONS
# ==========================================================

def calculate_shap_explanations(
    model,
    background,
    observations,
    columns,
):

    predict = create_prediction_function(
        model,
        columns,
    )

    masker = shap.maskers.Independent(
        background,
        max_samples=len(background),
    )

    explainer = shap.Explainer(
        predict,
        masker,
        algorithm="permutation",
        feature_names=list(columns),
        seed=RANDOM_STATE,
    )

    max_evals = (
        PERMUTATION_ROUNDS
        * (2 * len(columns) + 1)
    )

    explanation = explainer(
        observations,
        max_evals=max_evals,
        silent=True,
    )

    return explanation


# ==========================================================
# ADDITIVITY VALIDATION
# ==========================================================

def validate_shap_additivity(
    explanation,
    predicted,
):

    values = np.asarray(
        explanation.values,
        dtype=np.float64,
    )

    base_values = np.asarray(
        explanation.base_values,
        dtype=np.float64,
    ).reshape(-1)

    predicted = np.asarray(
        predicted,
        dtype=np.float64,
    ).reshape(-1)

    if values.ndim != 2:
        raise ValueError(
            "Expected two-dimensional SHAP values."
        )

    if len(values) != len(predicted):
        raise ValueError(
            "SHAP observation count mismatch."
        )

    if len(base_values) == 1:
        base_values = np.repeat(
            base_values,
            len(predicted),
        )

    if len(base_values) != len(predicted):
        raise ValueError(
            "SHAP base value count mismatch."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Nonfinite SHAP contributions."
        )

    if not np.isfinite(base_values).all():
        raise ValueError(
            "Nonfinite SHAP base values."
        )

    reconstructed = (
        base_values
        + values.sum(axis=1)
    )

    errors = np.abs(
        reconstructed - predicted
    )

    if errors.max() > ADDITIVITY_TOLERANCE:

        raise AssertionError(
            "SHAP additivity failed: "
            f"{errors.max():.10f}"
        )

    return pd.DataFrame({
        "BaseProbability": base_values,
        "TotalSHAPContribution": values.sum(axis=1),
        "ReconstructedProbability": reconstructed,
        "PredictedProbability": predicted,
        "AbsoluteAdditivityError": errors,
        "Status": "PASSED",
    })


# ==========================================================
# GLOBAL FEATURE IMPORTANCE
# ==========================================================

def calculate_global_importance(
    explanation,
    columns,
    family,
):

    values = np.asarray(
        explanation.values
    )

    importance = pd.DataFrame({
        "ModelFamily": family,
        "Feature": columns,
        "MeanAbsoluteSHAP": np.abs(values).mean(axis=0),
        "MeanSHAP": values.mean(axis=0),
        "SHAPStd": values.std(axis=0),
        "PositiveContributionPct": (
            (values > 0).mean(axis=0) * 100
        ),
        "NegativeContributionPct": (
            (values < 0).mean(axis=0) * 100
        ),
    })

    importance = importance.sort_values(
        ["MeanAbsoluteSHAP", "Feature"],
        ascending=[False, True],
    ).reset_index(drop=True)

    importance["FeatureRank"] = np.arange(
        1,
        len(importance) + 1,
    )

    total = importance[
        "MeanAbsoluteSHAP"
    ].sum()

    importance["ImportanceSharePct"] = (
        importance["MeanAbsoluteSHAP"]
        / total * 100
        if total > 0
        else 0.0
    )

    return importance


# ==========================================================
# CUSTOMER-LEVEL EXPLANATIONS
# ==========================================================

def create_local_explanations(
    explanation,
    observations,
    positions,
    predicted,
    actual,
    family,
):

    records = []

    values = np.asarray(
        explanation.values
    )

    for row_index, position in enumerate(positions):

        for feature_index, feature in enumerate(
            observations.columns
        ):

            contribution = values[
                row_index,
                feature_index,
            ]

            records.append({
                "ModelFamily": family,
                "ValidationRowPosition": int(position),
                "ActualChurn": int(actual[row_index]),
                "PredictedProbability": (
                    predicted[row_index]
                ),
                "Feature": feature,
                "FeatureValue": observations.iloc[
                    row_index,
                    feature_index,
                ],
                "SHAPContribution": contribution,
                "AbsoluteSHAP": abs(contribution),
                "Direction": (
                    "IncreasesRisk"
                    if contribution > 0
                    else "DecreasesRisk"
                    if contribution < 0
                    else "Neutral"
                ),
            })

    return pd.DataFrame(records)


# ==========================================================
# VISUALIZATIONS
# ==========================================================

def create_model_visualizations(
    explanation,
    importance,
    predicted,
    family,
):

    records = []

    name = family.lower()

    # Global feature importance.

    selected = importance.head(15).sort_values(
        "MeanAbsoluteSHAP"
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        selected["Feature"],
        selected["MeanAbsoluteSHAP"],
    )

    ax.set_xlabel(
        "Mean absolute SHAP contribution"
    )

    ax.set_title(
        f"{family}: Global Feature Importance"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    records.append(
        save_figure(
            fig,
            f"churn_shap_{name}_importance.png",
        )
    )

    # Beeswarm plot.

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False,
        plot_size=(11, 7),
    )

    fig = plt.gcf()

    records.append(
        save_figure(
            fig,
            f"churn_shap_{name}_beeswarm.png",
        )
    )

    # Explain the highest-risk sampled customer.

    high_index = int(
        np.argmax(predicted)
    )

    plt.figure(figsize=(11, 7))

    shap.plots.waterfall(
        explanation[high_index],
        max_display=12,
        show=False,
    )

    fig = plt.gcf()

    records.append(
        save_figure(
            fig,
            f"churn_shap_{name}_high_risk.png",
        )
    )

    # Explain the lowest-risk sampled customer.

    low_index = int(
        np.argmin(predicted)
    )

    plt.figure(figsize=(11, 7))

    shap.plots.waterfall(
        explanation[low_index],
        max_display=12,
        show=False,
    )

    fig = plt.gcf()

    records.append(
        save_figure(
            fig,
            f"churn_shap_{name}_low_risk.png",
        )
    )

    plt.close("all")

    return records


# ==========================================================
# RUN EXPLANATIONS
# ==========================================================

def run_explainability(
    leaders,
    groups,
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    global_records = []

    local_records = []

    additivity_records = []

    reproduction_records = []

    summary_records = []

    figure_records = []

    background_positions = sample_positions(
        len(X_train),
        BACKGROUND_SIZE,
    )

    validation_positions = sample_positions(
        len(X_validation),
        EXPLANATION_SIZE,
    )

    actual_sample = np.asarray(
        y_validation
    )[validation_positions]

    for index, row in enumerate(
        leaders.itertuples(index=False),
        start=1,
    ):

        started = perf_counter()

        family = row.ModelFamily

        columns = groups[row.FeatureGroup]

        print(
            f"\n[{index}/5] Explaining {family}",
            flush=True,
        )

        model = fit_weighted_model(
            family,
            json.loads(row.Parameters),
            X_train[columns],
            y_train,
            row.Strategy,
        )

        # Reproduce the underlying classifier.

        raw_probability = model.predict_proba(
            X_validation[columns]
        )[:, 1]

        metrics = evaluate_probabilities(
            y_validation,
            raw_probability,
        )

        for metric in [
            "ROC_AUC",
            "BrierScore",
        ]:

            expected = getattr(
                row,
                f"Raw_Validation_{metric}",
            )

            reproduced = metrics[metric]

            passed = np.isclose(
                expected,
                reproduced,
                rtol=1e-6,
                atol=1e-8,
            )

            reproduction_records.append({
                "ModelFamily": family,
                "Metric": metric,
                "Expected": expected,
                "Reproduced": reproduced,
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

        background = X_train.iloc[
            background_positions
        ][columns].copy()

        observations = X_validation.iloc[
            validation_positions
        ][columns].copy()

        predicted = model.predict_proba(
            observations
        )[:, 1]

        explanation = calculate_shap_explanations(
            model,
            background,
            observations,
            columns,
        )

        additivity = validate_shap_additivity(
            explanation,
            predicted,
        )

        additivity["ModelFamily"] = family

        additivity["ValidationRowPosition"] = (
            validation_positions
        )

        importance = calculate_global_importance(
            explanation,
            columns,
            family,
        )

        local = create_local_explanations(
            explanation,
            observations,
            validation_positions,
            predicted,
            actual_sample,
            family,
        )

        figures = create_model_visualizations(
            explanation,
            importance,
            predicted,
            family,
        )

        global_records.append(importance)

        local_records.append(local)

        additivity_records.append(additivity)

        figure_records.extend(figures)

        summary_records.append({
            "ModelFamily": family,
            "CandidateID": row.CandidateID,
            "FeatureGroup": row.FeatureGroup,
            "CalibrationMethod": row.CalibrationMethod,
            "ExplainedOutput": "UncalibratedProbability",
            "Features": len(columns),
            "BackgroundRows": len(background),
            "ExplainedCustomers": len(observations),
            "TopFeature": importance.iloc[0]["Feature"],
            "TopFeatureMeanAbsoluteSHAP": (
                importance.iloc[0]["MeanAbsoluteSHAP"]
            ),
            "MeanPredictedProbability": predicted.mean(),
            "MaximumAdditivityError": (
                additivity[
                    "AbsoluteAdditivityError"
                ].max()
            ),
            "ExecutionSeconds": (
                perf_counter() - started
            ),
        })

        print(
            "Top feature:",
            importance.iloc[0]["Feature"],
        )

        print(
            "Maximum additivity error:",
            f"{additivity['AbsoluteAdditivityError'].max():.10f}",
        )

        print(
            f"{family} explanations completed.",
            flush=True,
        )

    return (
        pd.concat(global_records, ignore_index=True),
        pd.concat(local_records, ignore_index=True),
        pd.concat(additivity_records, ignore_index=True),
        pd.DataFrame(reproduction_records),
        pd.DataFrame(summary_records),
        pd.DataFrame(figure_records),
    )


# ==========================================================
# CROSS-MODEL FEATURE COMPARISON
# ==========================================================

def compare_feature_importance(importance):

    summary = importance.groupby(
        "Feature",
        as_index=False,
    ).agg(
        ModelsUsingFeature=("ModelFamily", "nunique"),
        MeanAbsoluteSHAP=("MeanAbsoluteSHAP", "mean"),
        MeanImportanceSharePct=("ImportanceSharePct", "mean"),
        MeanFeatureRank=("FeatureRank", "mean"),
    )

    return summary.sort_values(
        [
            "MeanImportanceSharePct",
            "ModelsUsingFeature",
        ],
        ascending=[False, False],
    ).reset_index(drop=True)


def create_comparison_figure(comparison):

    selected = comparison.head(15).sort_values(
        "MeanImportanceSharePct"
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    ax.barh(
        selected["Feature"],
        selected["MeanImportanceSharePct"],
    )

    ax.set_xlabel(
        "Mean importance share among models using feature (%)"
    )

    ax.set_title(
        "Cross-Model SHAP Feature Importance"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    return save_figure(
        fig,
        "churn_shap_cross_model_importance.png",
    )


# ==========================================================
# VALIDATION
# ==========================================================

def validate_results(
    importance,
    local,
    additivity,
    reproduction,
    summary,
    figures,
):

    expected_local_rows = int(
        (
            summary["Features"]
            * summary["ExplainedCustomers"]
        ).sum()
    )

    checks = {
        "Five model families":
            len(summary) == 5,

        "Unique model families":
            summary["ModelFamily"].is_unique,

        "200 explained customers per model":
            summary["ExplainedCustomers"].eq(200).all(),

        "50 background customers per model":
            summary["BackgroundRows"].eq(50).all(),

        "1000 additivity records":
            len(additivity) == 1000,

        "Correct local explanation count":
            len(local) == expected_local_rows,

        "Correct global importance count":
            len(importance) == summary["Features"].sum(),

        "Unique global feature records":
            not importance.duplicated(
                ["ModelFamily", "Feature"]
            ).any(),

        "Unique local explanation records":
            not local.duplicated([
                "ModelFamily",
                "ValidationRowPosition",
                "Feature",
            ]).any(),

        "Finite SHAP contributions":
            np.isfinite(local["SHAPContribution"]).all(),

        "Nonnegative absolute SHAP":
            local["AbsoluteSHAP"].ge(0).all(),

        "Valid predicted probabilities":
            local["PredictedProbability"].between(0, 1).all(),

        "All additivity checks passed":
            additivity["Status"].eq("PASSED").all(),

        "Additivity error within tolerance":
            additivity["AbsoluteAdditivityError"]
            .le(ADDITIVITY_TOLERANCE).all(),

        "Ten reproduction records":
            len(reproduction) == 10,

        "All reproduction checks passed":
            reproduction["Status"].eq("PASSED").all(),

        "Correct explanation output":
            summary["ExplainedOutput"]
            .eq("UncalibratedProbability").all(),

        "21 visualization records":
            len(figures) == 21,

        "All visualizations verified":
            figures["Status"].eq("PASSED").all(),
    }

    reference_positions = None

    for family, group in importance.groupby(
        "ModelFamily"
    ):

        model_summary = summary.loc[
            summary["ModelFamily"].eq(family)
        ].iloc[0]

        feature_count = int(
            model_summary["Features"]
        )

        checks[f"{family}: correct feature count"] = (
            len(group) == feature_count
        )

        checks[f"{family}: consecutive ranks"] = (
            group["FeatureRank"].tolist()
            == list(range(1, feature_count + 1))
        )

        checks[f"{family}: importance order"] = (
            group["MeanAbsoluteSHAP"]
            .is_monotonic_decreasing
        )

        total = group["MeanAbsoluteSHAP"].sum()

        checks[f"{family}: importance shares"] = (
            np.isclose(
                group["ImportanceSharePct"].sum(),
                100 if total > 0 else 0,
            )
        )

        selected = local.loc[
            local["ModelFamily"].eq(family)
        ]

        checks[f"{family}: complete local explanations"] = (
            selected.groupby(
                "ValidationRowPosition"
            ).size().eq(feature_count).all()
        )

        positions = set(
            selected["ValidationRowPosition"]
        )

        if reference_positions is None:
            reference_positions = positions

        checks[f"{family}: identical sample positions"] = (
            positions == reference_positions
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
# MAIN EXECUTION
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("CUSTOMER CHURN SHAP EXPLAINABILITY")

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

    leaders, groups = load_explanation_configurations(
        features
    )

    (
        importance,
        local,
        additivity,
        reproduction,
        summary,
        figures,
    ) = run_explainability(
        leaders,
        groups,
        X_train,
        X_validation,
        y_train,
        y_validation,
    )

    comparison = compare_feature_importance(
        importance
    )

    comparison_figure = create_comparison_figure(
        comparison
    )

    figures = pd.concat(
        [
            figures,
            pd.DataFrame([comparison_figure]),
        ],
        ignore_index=True,
    )

    checks = validate_results(
        importance,
        local,
        additivity,
        reproduction,
        summary,
        figures,
    )

    reports = {
        "churn_shap_global_importance.csv":
            importance,

        "churn_shap_local_explanations.csv":
            local,

        "churn_shap_additivity.csv":
            additivity,

        "churn_shap_reproduction.csv":
            reproduction,

        "churn_shap_model_summary.csv":
            summary,

        "churn_shap_feature_comparison.csv":
            comparison,

        "churn_shap_validation.csv":
            checks,

        "churn_shap_figure_validation.csv":
            figures,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    print("\nMODEL EXPLANATION SUMMARY")

    columns = [
        "ModelFamily",
        "Features",
        "ExplainedCustomers",
        "TopFeature",
        "TopFeatureMeanAbsoluteSHAP",
        "MaximumAdditivityError",
    ]

    print(
        summary[columns]
        .round(8)
        .to_string(index=False)
    )

    print("\nCROSS-MODEL FEATURE IMPORTANCE")

    print(
        comparison.head(10)
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Models explained:", len(summary))

    print(
        "Customer-model explanations:",
        len(additivity),
    )

    print(
        "Individual feature contributions:",
        len(local),
    )

    print(
        "Additivity checks passed:",
        len(additivity),
    )

    print(
        "Reproduction checks passed:",
        len(reproduction),
    )

    print(
        "Validation checks passed:",
        len(checks),
    )

    print("CSV reports generated:", len(reports))

    print("Figures verified:", len(figures))

    print("Test dataset accessed: NO")

    print(
        "Explained output: "
        "Uncalibrated churn probability"
    )

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("SHAP EXPLAINABILITY COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
