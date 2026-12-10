
"""Training-only class weighting experiments for customer churn."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.churn.hyperparameter_tuning import (
    REPORT_DIR,
    load_datasets,
    prepare_inputs,
    build_model,
    evaluate_probabilities,
)

from src.churn.threshold_optimization import (
    load_family_leaders,
    sweep_thresholds,
    select_operating_thresholds,
    save_figure,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

FIGURE_DIR = REPORT_DIR / "figures"

STRATEGIES = [
    "Unweighted",
    "Balanced",
    "ChurnWeighted_1.5",
    "ChurnWeighted_2.0",
]

EXPECTED_MODELS = 5

EXPECTED_CONFIGURATIONS = 20


# ==========================================================
# CLASS DISTRIBUTION
# ==========================================================

def summarize_class_distribution(
    y_train,
    y_validation,
):

    records = []

    for partition, actual in [
        ("Train", y_train),
        ("Validation", y_validation),
    ]:

        actual = np.asarray(actual)

        for label in [0, 1]:

            count = int(
                np.sum(actual == label)
            )

            records.append({
                "Dataset": partition,
                "Class": label,
                "ClassName": (
                    "Churned"
                    if label == 1
                    else "Returning"
                ),
                "Customers": count,
                "Percentage": (
                    count / len(actual) * 100
                ),
            })

    return pd.DataFrame(records)


# ==========================================================
# SAMPLE WEIGHTS
# ==========================================================

def create_sample_weights(
    actual,
    strategy,
):

    actual = np.asarray(actual)

    if actual.ndim != 1:
        raise ValueError(
            "Target must be one-dimensional."
        )

    if set(np.unique(actual)) != {0, 1}:
        raise ValueError(
            "Both binary classes are required."
        )

    if strategy == "Unweighted":

        weights = np.ones(
            len(actual),
            dtype=np.float64,
        )

    elif strategy == "Balanced":

        weights = compute_sample_weight(
            class_weight="balanced",
            y=actual,
        )

    elif strategy == "ChurnWeighted_1.5":

        weights = np.where(
            actual == 1,
            1.5,
            1.0,
        )

    elif strategy == "ChurnWeighted_2.0":

        weights = np.where(
            actual == 1,
            2.0,
            1.0,
        )

    else:

        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    if not np.isfinite(weights).all():
        raise ValueError(
            "Nonfinite sample weights."
        )

    if not (weights > 0).all():
        raise ValueError(
            "Weights must be positive."
        )

    return weights


def summarize_weights(
    actual,
    weights,
    strategy,
):

    records = []

    for label in [0, 1]:

        selected = weights[
            actual == label
        ]

        records.append({
            "Strategy": strategy,
            "Class": label,
            "Customers": len(selected),
            "MeanWeight": selected.mean(),
            "TotalWeight": selected.sum(),
            "EffectiveWeightPct": (
                selected.sum()
                / weights.sum()
                * 100
            ),
        })

    return records


# ==========================================================
# WEIGHTED MODEL TRAINING
# ==========================================================

def fit_weighted_model(
    family,
    parameters,
    X_train,
    y_train,
    strategy,
):

    model = build_model(
        family,
        parameters,
        X_train,
    )

    weights = create_sample_weights(
        y_train,
        strategy,
    )

    # Preserve the original unweighted fitting
    # procedure for exact baseline reproduction.

    if strategy == "Unweighted":

        model.fit(
            X_train,
            y_train,
        )

    elif isinstance(model, Pipeline):

        model.fit(
            X_train,
            y_train,
            classifier__sample_weight=weights,
        )

    else:

        model.fit(
            X_train,
            y_train,
            sample_weight=weights,
        )

    return model


# ==========================================================
# EXPERIMENTS
# ==========================================================

def run_experiments(
    leaders,
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    records = []

    policy_records = []

    reproduction_records = []

    total = len(leaders) * len(STRATEGIES)

    index = 0

    for row in leaders.itertuples(
        index=False
    ):

        family = row.ModelFamily

        parameters = json.loads(
            row.Parameters
        )

        for strategy in STRATEGIES:

            index += 1

            started = perf_counter()

            model = fit_weighted_model(
                family,
                parameters,
                X_train,
                y_train,
                strategy,
            )

            train_probability = (
                model.predict_proba(
                    X_train
                )[:, 1]
            )

            validation_probability = (
                model.predict_proba(
                    X_validation
                )[:, 1]
            )

            train_metrics = (
                evaluate_probabilities(
                    y_train,
                    train_probability,
                )
            )

            validation_metrics = (
                evaluate_probabilities(
                    y_validation,
                    validation_probability,
                )
            )

            if strategy == "Unweighted":

                for metric in [
                    "ROC_AUC",
                    "AveragePrecision",
                    "BrierScore",
                ]:

                    expected = getattr(
                        row,
                        f"Validation_{metric}",
                    )

                    actual = (
                        validation_metrics[metric]
                    )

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
                            f"{family}: "
                            f"{metric} reproduction failed."
                        )

            # Re-optimize thresholds because weighting
            # can change predicted probabilities.

            threshold_results = sweep_thresholds(
                y_validation,
                validation_probability,
            )

            policies = select_operating_thresholds(
                threshold_results
            )

            policies["ModelFamily"] = family

            policies["Strategy"] = strategy

            policies["CandidateID"] = (
                row.CandidateID
            )

            policy_records.append(
                policies
            )

            best_f1 = policies.loc[
                policies["Policy"].eq(
                    "MaximumF1"
                )
            ].iloc[0]

            best_balanced = policies.loc[
                policies["Policy"].eq(
                    "MaximumBalancedAccuracy"
                )
            ].iloc[0]

            record = {
                "ModelFamily": family,
                "CandidateID": row.CandidateID,
                "Parameters": row.Parameters,
                "Strategy": strategy,
                "TrainingRows": len(y_train),
                "ValidationRows": len(y_validation),
                "Features": X_train.shape[1],
                "DefaultThreshold": 0.5,
                "OptimizedF1Threshold": (
                    best_f1["Threshold"]
                ),
                "OptimizedF1": best_f1["F1"],
                "OptimizedPrecision": (
                    best_f1["Precision"]
                ),
                "OptimizedRecall": (
                    best_f1["Recall"]
                ),
                "OptimizedBalancedThreshold": (
                    best_balanced["Threshold"]
                ),
                "OptimizedBalancedAccuracy": (
                    best_balanced[
                        "BalancedAccuracy"
                    ]
                ),
            }

            record.update({
                f"Train_{metric}": value
                for metric, value
                in train_metrics.items()
            })

            record.update({
                f"Validation_{metric}": value
                for metric, value
                in validation_metrics.items()
            })

            record["ROC_AUC_Gap"] = (
                train_metrics["ROC_AUC"]
                - validation_metrics["ROC_AUC"]
            )

            record["ExecutionSeconds"] = (
                perf_counter() - started
            )

            records.append(record)

            print(
                f"[{index:02d}/{total}] "
                f"{family:<20} "
                f"{strategy:<20} "
                f"AUC={validation_metrics['ROC_AUC']:.6f} "
                f"F1={best_f1['F1']:.6f} "
                f"Time={record['ExecutionSeconds']:.2f}s",
                flush=True,
            )

    return (
        pd.DataFrame(records),
        pd.concat(
            policy_records,
            ignore_index=True,
        ),
        pd.DataFrame(
            reproduction_records
        ),
    )


# ==========================================================
# COMPARE WEIGHTING STRATEGIES
# ==========================================================

def compare_strategies(results):

    metrics = [
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "Validation_Precision",
        "Validation_Recall",
        "Validation_F1",
        "OptimizedF1",
        "OptimizedBalancedAccuracy",
    ]

    baseline = results.loc[
        results["Strategy"].eq(
            "Unweighted"
        ),
        ["ModelFamily", *metrics],
    ].copy()

    baseline = baseline.rename(
        columns={
            metric: f"Unweighted_{metric}"
            for metric in metrics
        }
    )

    comparison = results.merge(
        baseline,
        on="ModelFamily",
        how="left",
        validate="many_to_one",
    )

    for metric in metrics:

        comparison[f"Change_{metric}"] = (
            comparison[metric]
            - comparison[
                f"Unweighted_{metric}"
            ]
        )

    comparison["BrierScoreReduction"] = (
        -comparison[
            "Change_Validation_BrierScore"
        ]
    )

    return comparison


def rank_strategies(comparison):

    ranking = comparison.sort_values(
        [
            "Validation_ROC_AUC",
            "Validation_AveragePrecision",
            "Validation_BrierScore",
            "ModelFamily",
            "Strategy",
        ],
        ascending=[
            False,
            False,
            True,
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
        .cumcount()
        + 1
    )

    return ranking


# ==========================================================
# VALIDATION
# ==========================================================

def validate_experiments(
    distribution,
    weights,
    results,
    policies,
    reproduction,
    ranking,
    leaders,
    y_train,
    y_validation,
):

    checks = {
        "Four class distribution records":
            len(distribution) == 4,

        "Training population preserved":
            distribution.loc[
                distribution["Dataset"].eq("Train"),
                "Customers",
            ].sum() == len(y_train),

        "Validation population preserved":
            distribution.loc[
                distribution["Dataset"].eq("Validation"),
                "Customers",
            ].sum() == len(y_validation),

        "Eight class weight records":
            len(weights) == 8,

        "Positive class weights":
            weights["MeanWeight"].gt(0).all(),

        "20 experiment configurations":
            len(results) == 20,

        "Five model families":
            results["ModelFamily"].nunique() == 5,

        "Four weighting strategies":
            set(results["Strategy"])
            == set(STRATEGIES),

        "Unique experiments":
            not results.duplicated(
                ["ModelFamily", "Strategy"]
            ).any(),

        "Training rows unchanged":
            results["TrainingRows"]
            .eq(len(y_train)).all(),

        "Validation rows unchanged":
            results["ValidationRows"]
            .eq(len(y_validation)).all(),

        "20 features preserved":
            results["Features"].eq(20).all(),

        "100 operating policies":
            len(policies) == 100,

        "15 reproduction checks":
            len(reproduction) == 15,

        "Unweighted metrics reproduced":
            reproduction["Status"]
            .eq("PASSED").all(),

        "Complete ranking":
            len(ranking) == 20,

        "Consecutive ranks":
            ranking["PrimaryRank"].tolist()
            == list(range(1, 21)),

        "ROC-AUC ranking correct":
            ranking["Validation_ROC_AUC"]
            .is_monotonic_decreasing,

        "Five family leaders":
            len(leaders) == 5,

        "Unique family leaders":
            leaders["ModelFamily"].is_unique,

        "Family leader ranks correct":
            leaders["FamilyRank"].eq(1).all(),

        "Optimized F1 not below default":
            results["OptimizedF1"]
            .ge(results["Validation_F1"]).all(),

        "Optimized balanced accuracy not below default":
            results["OptimizedBalancedAccuracy"]
            .ge(
                results[
                    "Validation_BalancedAccuracy"
                ]
            ).all(),
    }

    balanced = weights.loc[
        weights["Strategy"].eq(
            "Balanced"
        )
    ]

    checks["Balanced total class weights equal"] = (
        np.allclose(
            balanced["TotalWeight"],
            len(y_train) / 2,
        )
    )

    unweighted = weights.loc[
        weights["Strategy"].eq(
            "Unweighted"
        )
    ]

    checks["Unweighted sample weights equal one"] = (
        unweighted["MeanWeight"].eq(1).all()
    )

    for strategy in STRATEGIES:

        selected = weights.loc[
            weights["Strategy"].eq(strategy)
        ]

        checks[f"{strategy}: weight shares sum to 100"] = (
            np.isclose(
                selected["EffectiveWeightPct"].sum(),
                100,
            )
        )

        checks[f"{strategy}: five experiments"] = (
            results["Strategy"].eq(strategy).sum()
            == 5
        )

    metrics = [
        "ROC_AUC",
        "AveragePrecision",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "BrierScore",
    ]

    for partition in ["Train", "Validation"]:

        for metric in metrics:

            column = f"{partition}_{metric}"

            checks[f"{column}: finite and valid"] = (
                np.isfinite(results[column]).all()
                and results[column].between(0, 1).all()
            )

    for family, group in results.groupby(
        "ModelFamily"
    ):

        checks[f"{family}: four strategies"] = (
            len(group) == 4
        )

        selected = leaders.loc[
            leaders["ModelFamily"].eq(family)
        ].iloc[0]

        checks[f"{family}: correct leader"] = (
            np.isclose(
                selected["Validation_ROC_AUC"],
                group["Validation_ROC_AUC"].max(),
            )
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

def create_visualizations(
    distribution,
    weights,
    ranking,
):

    records = []

    distribution_pivot = distribution.pivot(
        index="Dataset",
        columns="ClassName",
        values="Percentage",
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    distribution_pivot.plot.bar(
        stacked=True,
        ax=ax,
        rot=0,
    )

    ax.set_ylabel("Customers (%)")

    ax.set_title(
        "Churn Class Distribution Across Time"
    )

    records.append(
        save_figure(
            fig,
            "churn_imbalance_distribution.png",
        )
    )

    weight_pivot = weights.pivot(
        index="Strategy",
        columns="Class",
        values="EffectiveWeightPct",
    ).reindex(STRATEGIES)

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    weight_pivot.plot.bar(
        stacked=True,
        ax=ax,
        rot=15,
    )

    ax.set_ylabel(
        "Effective training weight (%)"
    )

    ax.set_title(
        "Class Weighting Strategies"
    )

    ax.legend(
        ["Returning", "Churned"]
    )

    records.append(
        save_figure(
            fig,
            "churn_imbalance_weights.png",
        )
    )

    metrics = {
        "Validation_ROC_AUC": "ROC-AUC",
        "Validation_Recall": "Recall at 0.5",
        "Validation_BrierScore": "Brier Score",
        "OptimizedF1": "Optimized F1",
    }

    for metric, label in metrics.items():

        pivot = ranking.pivot(
            index="ModelFamily",
            columns="Strategy",
            values=metric,
        ).reindex(
            columns=STRATEGIES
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
            f"Class Weighting Comparison: {label}"
        )

        ax.legend(fontsize=8)

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        records.append(
            save_figure(
                fig,
                f"churn_imbalance_{metric.lower()}.png",
            )
        )

    return pd.DataFrame(records)


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("CUSTOMER CHURN CLASS IMBALANCE ANALYSIS")

    print("=" * 70)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tuned_leaders = load_family_leaders()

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

    distribution = summarize_class_distribution(
        y_train,
        y_validation,
    )

    print("\nCLASS DISTRIBUTION")

    print(
        distribution.round(4)
        .to_string(index=False)
    )

    weight_records = []

    for strategy in STRATEGIES:

        sample_weights = create_sample_weights(
            y_train,
            strategy,
        )

        weight_records.extend(
            summarize_weights(
                y_train,
                sample_weights,
                strategy,
            )
        )

    weights = pd.DataFrame(
        weight_records
    )

    (
        results,
        policies,
        reproduction,
    ) = run_experiments(
        tuned_leaders,
        X_train,
        X_validation,
        y_train,
        y_validation,
    )

    comparison = compare_strategies(
        results
    )

    ranking = rank_strategies(
        comparison
    )

    leaders = ranking.loc[
        ranking["FamilyRank"].eq(1)
    ].copy()

    checks = validate_experiments(
        distribution,
        weights,
        results,
        policies,
        reproduction,
        ranking,
        leaders,
        y_train,
        y_validation,
    )

    figures = create_visualizations(
        distribution,
        weights,
        ranking,
    )

    reports = {
        "churn_imbalance_class_distribution.csv":
            distribution,

        "churn_imbalance_sample_weights.csv":
            weights,

        "churn_imbalance_all_results.csv":
            results,

        "churn_imbalance_operating_policies.csv":
            policies,

        "churn_imbalance_strategy_ranking.csv":
            ranking,

        "churn_imbalance_family_leaders.csv":
            leaders,

        "churn_imbalance_reproduction.csv":
            reproduction,

        "churn_imbalance_validation.csv":
            checks,

        "churn_imbalance_figure_validation.csv":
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
        "Strategy",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "Validation_Recall",
        "OptimizedF1",
        "Change_Validation_ROC_AUC",
    ]

    print("\nWEIGHTING STRATEGY RANKING")

    print(
        ranking[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nBEST STRATEGY PER FAMILY")

    print(
        leaders[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Models evaluated:", len(tuned_leaders))

    print("Weighting strategies:", len(STRATEGIES))

    print("Experiment configurations:", len(results))

    print("Threshold evaluations:", len(results) * 91)

    print("Operating policies:", len(policies))

    print("Reproduction checks passed:", len(reproduction))

    print("Validation checks passed:", len(checks))

    print("CSV reports generated:", len(reports))

    print("Figures verified:", len(figures))

    print("Synthetic customers generated: NO")

    print("Test dataset accessed: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("CLASS IMBALANCE ANALYSIS COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
