
"""Feature group ablation for customer churn classification."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


# ==========================================================
# CONFIGURATION
# ==========================================================

FIGURE_DIR = REPORT_DIR / "figures"

LEADERS_PATH = (
    REPORT_DIR / "churn_imbalance_family_leaders.csv"
)

FEATURE_GROUP_PATH = (
    REPORT_DIR / "churn_ablation_feature_groups.json"
)

EXPECTED_FEATURE_COUNTS = {
    "AllFeatures": 20,
    "RFMOnly": 7,
    "BehavioralOnly": 13,
}


# ==========================================================
# FEATURE GROUP VALIDATION
# ==========================================================

def validate_feature_groups(groups, features):

    if set(groups) != set(EXPECTED_FEATURE_COUNTS):
        raise ValueError("Unexpected feature groups.")

    for name, expected in EXPECTED_FEATURE_COUNTS.items():

        selected = groups[name]

        if len(selected) != expected:
            raise ValueError(
                f"{name}: expected {expected} features."
            )

        if len(set(selected)) != expected:
            raise ValueError(
                f"{name}: duplicate features."
            )

        if not set(selected).issubset(features):
            raise ValueError(
                f"{name}: unknown feature names."
            )

    rfm = set(groups["RFMOnly"])

    behavioral = set(groups["BehavioralOnly"])

    if rfm & behavioral:
        raise ValueError("Feature groups overlap.")

    if rfm | behavioral != set(features):
        raise ValueError("Incomplete feature coverage.")

    if groups["AllFeatures"] != list(features):
        raise ValueError("Original feature order changed.")

    return True


# ==========================================================
# BUILD FEATURE GROUPS
# ==========================================================

def build_feature_groups(features, rfm_features):

    rfm_features = set(rfm_features)

    if len(rfm_features) != 7:
        raise ValueError(
            "Exactly seven unique RFM features required."
        )

    if not rfm_features.issubset(features):
        raise ValueError("Unknown RFM feature.")

    groups = {
        "AllFeatures": list(features),

        "RFMOnly": [
            feature
            for feature in features
            if feature in rfm_features
        ],

        "BehavioralOnly": [
            feature
            for feature in features
            if feature not in rfm_features
        ],
    }

    validate_feature_groups(groups, features)

    return groups


# ==========================================================
# LOAD OR CONFIGURE FEATURE GROUPS
# ==========================================================

def load_or_configure_groups(features):

    if FEATURE_GROUP_PATH.exists():

        groups = json.loads(
            FEATURE_GROUP_PATH.read_text(
                encoding="utf-8"
            )
        )

        validate_feature_groups(groups, features)

        print("Existing feature group manifest loaded.")

        return groups

    print("\nAVAILABLE FEATURES")

    for index, feature in enumerate(
        features,
        start=1,
    ):

        print(f"{index:02d}: {feature}")

    print(
        "\nUse rfm_features.py to identify "
        "the seven RFM features."
    )

    selection = input(
        "Enter seven RFM feature numbers "
        "separated by commas: "
    )

    indices = [
        int(value.strip())
        for value in selection.split(",")
    ]

    if len(indices) != 7:
        raise ValueError(
            "Enter exactly seven feature numbers."
        )

    if len(set(indices)) != 7:
        raise ValueError(
            "Duplicate feature numbers."
        )

    if any(
        index < 1 or index > len(features)
        for index in indices
    ):

        raise ValueError(
            "Feature number outside valid range."
        )

    selected = [
        features[index - 1]
        for index in indices
    ]

    groups = build_feature_groups(
        features,
        selected,
    )

    for name, columns in groups.items():

        print(f"\n{name}: {len(columns)}")

        for column in columns:
            print(f"  {column}")

    confirmation = input(
        "\nConfirm feature groups (y/n): "
    ).strip().lower()

    if confirmation != "y":
        raise ValueError(
            "Feature grouping not confirmed."
        )

    FEATURE_GROUP_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    FEATURE_GROUP_PATH.write_text(
        json.dumps(groups, indent=4),
        encoding="utf-8",
    )

    return groups


# ==========================================================
# LOAD WEIGHTED MODEL LEADERS
# ==========================================================

def load_weighted_leaders():

    if not LEADERS_PATH.exists():
        raise FileNotFoundError(
            f"Missing class imbalance report: {LEADERS_PATH}"
        )

    leaders = pd.read_csv(LEADERS_PATH)

    required = {
        "ModelFamily",
        "CandidateID",
        "Parameters",
        "Strategy",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
    }

    missing = required - set(leaders.columns)

    if missing:
        raise ValueError(
            f"Missing leader columns: {missing}"
        )

    if len(leaders) != 5:
        raise ValueError(
            "Expected five classifier families."
        )

    if not leaders["ModelFamily"].is_unique:
        raise ValueError(
            "Duplicate classifier families."
        )

    return leaders


# ==========================================================
# ABLATION EXPERIMENTS
# ==========================================================

def run_ablation(
    leaders,
    groups,
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    records = []

    policy_records = []

    reproduction_records = []

    total = len(leaders) * len(groups)

    index = 0

    for row in leaders.itertuples(index=False):

        family = row.ModelFamily

        parameters = json.loads(row.Parameters)

        strategy = row.Strategy

        for group_name, columns in groups.items():

            index += 1

            started = perf_counter()

            train_features = X_train[columns]

            validation_features = X_validation[columns]

            model = fit_weighted_model(
                family,
                parameters,
                train_features,
                y_train,
                strategy,
            )

            train_probability = model.predict_proba(
                train_features
            )[:, 1]

            validation_probability = model.predict_proba(
                validation_features
            )[:, 1]

            train_metrics = evaluate_probabilities(
                y_train,
                train_probability,
            )

            validation_metrics = evaluate_probabilities(
                y_validation,
                validation_probability,
            )

            # Verify full-feature baseline reproduction.

            if group_name == "AllFeatures":

                for metric in [
                    "ROC_AUC",
                    "AveragePrecision",
                    "BrierScore",
                ]:

                    expected = getattr(
                        row,
                        f"Validation_{metric}",
                    )

                    actual = validation_metrics[metric]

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
                            "baseline reproduction failed."
                        )

            # Optimize thresholds for each feature group.

            thresholds = sweep_thresholds(
                y_validation,
                validation_probability,
            )

            policies = select_operating_thresholds(
                thresholds
            )

            policies["ModelFamily"] = family

            policies["FeatureGroup"] = group_name

            policies["Strategy"] = strategy

            policies["CandidateID"] = row.CandidateID

            policy_records.append(policies)

            best_f1 = policies.loc[
                policies["Policy"].eq("MaximumF1")
            ].iloc[0]

            record = {
                "ModelFamily": family,
                "CandidateID": row.CandidateID,
                "Parameters": row.Parameters,
                "Strategy": strategy,
                "FeatureGroup": group_name,
                "Features": len(columns),
                "TrainingRows": len(y_train),
                "ValidationRows": len(y_validation),
                "OptimizedThreshold": best_f1["Threshold"],
                "OptimizedF1": best_f1["F1"],
                "OptimizedPrecision": best_f1["Precision"],
                "OptimizedRecall": best_f1["Recall"],
            }

            record.update({
                f"Train_{metric}": value
                for metric, value in train_metrics.items()
            })

            record.update({
                f"Validation_{metric}": value
                for metric, value in validation_metrics.items()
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
                f"{group_name:<16} "
                f"Features={len(columns):02d} "
                f"AUC={validation_metrics['ROC_AUC']:.6f} "
                f"Time={record['ExecutionSeconds']:.2f}s",
                flush=True,
            )

    return (
        pd.DataFrame(records),
        pd.concat(
            policy_records,
            ignore_index=True,
        ),
        pd.DataFrame(reproduction_records),
    )


# ==========================================================
# COMPARE FEATURE GROUPS
# ==========================================================

def compare_feature_groups(results):

    metrics = [
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "Validation_F1",
        "OptimizedF1",
        "ROC_AUC_Gap",
    ]

    baseline = results.loc[
        results["FeatureGroup"].eq("AllFeatures"),
        ["ModelFamily", *metrics],
    ].copy()

    baseline = baseline.rename(
        columns={
            metric: f"Full_{metric}"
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
            - comparison[f"Full_{metric}"]
        )

    comparison["ROC_AUC_Loss"] = (
        -comparison["Change_Validation_ROC_AUC"]
    )

    comparison["BrierScoreReduction"] = (
        -comparison["Change_Validation_BrierScore"]
    )

    comparison["FeatureReductionPct"] = (
        (20 - comparison["Features"])
        / 20 * 100
    )

    return comparison


# ==========================================================
# RANK FEATURE CONFIGURATIONS
# ==========================================================

def rank_configurations(comparison):

    ranking = comparison.sort_values(
        [
            "Validation_ROC_AUC",
            "Validation_AveragePrecision",
            "Validation_BrierScore",
            "Features",
            "ModelFamily",
            "FeatureGroup",
        ],
        ascending=[
            False,
            False,
            True,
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
        .cumcount() + 1
    )

    return ranking


# ==========================================================
# FEATURE GROUP SUMMARY
# ==========================================================

def summarize_feature_groups(results):

    summary = results.groupby(
        "FeatureGroup",
        as_index=False,
    ).agg(
        Models=("ModelFamily", "nunique"),
        Features=("Features", "first"),
        MeanROC_AUC=("Validation_ROC_AUC", "mean"),
        MeanAP=("Validation_AveragePrecision", "mean"),
        MeanBrier=("Validation_BrierScore", "mean"),
        MeanOptimizedF1=("OptimizedF1", "mean"),
        MeanROC_AUC_Gap=("ROC_AUC_Gap", "mean"),
    )

    return summary.sort_values(
        "MeanROC_AUC",
        ascending=False,
    ).reset_index(drop=True)


# ==========================================================
# VALIDATION
# ==========================================================

def validate_ablation(
    results,
    policies,
    reproduction,
    ranking,
    leaders,
    groups,
    features,
    y_train,
    y_validation,
):

    checks = {
        "Valid feature group definitions":
            validate_feature_groups(groups, features),

        "15 model configurations":
            len(results) == 15,

        "Five classifier families":
            results["ModelFamily"].nunique() == 5,

        "Three feature configurations":
            results["FeatureGroup"].nunique() == 3,

        "Unique experiments":
            not results.duplicated(
                ["ModelFamily", "FeatureGroup"]
            ).any(),

        "Training population unchanged":
            results["TrainingRows"].eq(len(y_train)).all(),

        "Validation population unchanged":
            results["ValidationRows"]
            .eq(len(y_validation)).all(),

        "75 operating policies":
            len(policies) == 75,

        "15 reproduction checks":
            len(reproduction) == 15,

        "Full-feature results reproduced":
            reproduction["Status"].eq("PASSED").all(),

        "Complete ranking":
            len(ranking) == 15,

        "Consecutive primary ranks":
            ranking["PrimaryRank"].tolist()
            == list(range(1, 16)),

        "Correct ROC-AUC ranking":
            ranking["Validation_ROC_AUC"]
            .is_monotonic_decreasing,

        "Five family leaders":
            len(leaders) == 5,

        "Unique family leaders":
            leaders["ModelFamily"].is_unique,

        "Correct family ranks":
            leaders["FamilyRank"].eq(1).all(),

        "Optimized F1 not below default":
            results["OptimizedF1"]
            .ge(results["Validation_F1"]).all(),
    }

    for name, count in EXPECTED_FEATURE_COUNTS.items():

        selected = results.loc[
            results["FeatureGroup"].eq(name)
        ]

        checks[f"{name}: five experiments"] = (
            len(selected) == 5
        )

        checks[f"{name}: correct feature count"] = (
            selected["Features"].eq(count).all()
        )

    for family, group in results.groupby("ModelFamily"):

        checks[f"{family}: three configurations"] = (
            len(group) == 3
        )

        checks[f"{family}: parameters unchanged"] = (
            group["Parameters"].nunique() == 1
        )

        checks[f"{family}: weighting unchanged"] = (
            group["Strategy"].nunique() == 1
        )

        selected = leaders.loc[
            leaders["ModelFamily"].eq(family)
        ].iloc[0]

        checks[f"{family}: correct family leader"] = (
            np.isclose(
                selected["Validation_ROC_AUC"],
                group["Validation_ROC_AUC"].max(),
            )
        )

    for partition in ["Train", "Validation"]:

        for metric in [
            "ROC_AUC",
            "AveragePrecision",
            "Accuracy",
            "BalancedAccuracy",
            "Precision",
            "Recall",
            "F1",
            "BrierScore",
        ]:

            column = f"{partition}_{metric}"

            checks[f"{column}: valid metric"] = (
                np.isfinite(results[column]).all()
                and results[column].between(0, 1).all()
            )

    baseline = ranking.loc[
        ranking["FeatureGroup"].eq("AllFeatures")
    ]

    checks["Full-feature ROC-AUC changes equal zero"] = (
        np.allclose(
            baseline["Change_Validation_ROC_AUC"],
            0,
        )
    )

    checks["Full-feature reduction equals zero"] = (
        baseline["FeatureReductionPct"].eq(0).all()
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

def create_visualizations(ranking):

    records = []

    metrics = {
        "Validation_ROC_AUC": "ROC-AUC",
        "Validation_AveragePrecision": "Average Precision",
        "Validation_BrierScore": "Brier Score",
        "OptimizedF1": "Optimized F1",
        "ROC_AUC_Loss": "ROC-AUC Loss vs Full Features",
    }

    for metric, label in metrics.items():

        pivot = ranking.pivot(
            index="ModelFamily",
            columns="FeatureGroup",
            values=metric,
        ).reindex(
            columns=list(EXPECTED_FEATURE_COUNTS)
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
            f"Customer Churn Feature Ablation: {label}"
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.legend(fontsize=9)

        records.append(
            save_figure(
                fig,
                f"churn_ablation_{metric.lower()}.png",
            )
        )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for family, group in ranking.groupby("ModelFamily"):

        group = group.sort_values("Features")

        ax.scatter(
            group["Features"],
            group["Validation_ROC_AUC"],
            label=family,
            s=65,
        )

    ax.set_xlabel("Number of features")

    ax.set_ylabel("Validation ROC-AUC")

    ax.set_title(
        "Feature Count vs Predictive Performance"
    )

    ax.set_xticks([7, 13, 20])

    ax.legend()

    ax.grid(alpha=0.2)

    records.append(
        save_figure(
            fig,
            "churn_ablation_feature_efficiency.png",
        )
    )

    return pd.DataFrame(records)


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("CUSTOMER CHURN FEATURE ABLATION ANALYSIS")

    print("=" * 70)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    weighted_leaders = load_weighted_leaders()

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

    groups = load_or_configure_groups(features)

    (
        results,
        policies,
        reproduction,
    ) = run_ablation(
        weighted_leaders,
        groups,
        X_train,
        X_validation,
        y_train,
        y_validation,
    )

    comparison = compare_feature_groups(results)

    ranking = rank_configurations(comparison)

    leaders = ranking.loc[
        ranking["FamilyRank"].eq(1)
    ].copy()

    summary = summarize_feature_groups(results)

    checks = validate_ablation(
        results,
        policies,
        reproduction,
        ranking,
        leaders,
        groups,
        features,
        y_train,
        y_validation,
    )

    figures = create_visualizations(ranking)

    reports = {
        "churn_ablation_all_results.csv":
            results,

        "churn_ablation_operating_policies.csv":
            policies,

        "churn_ablation_ranking.csv":
            ranking,

        "churn_ablation_family_leaders.csv":
            leaders,

        "churn_ablation_group_summary.csv":
            summary,

        "churn_ablation_reproduction.csv":
            reproduction,

        "churn_ablation_validation.csv":
            checks,

        "churn_ablation_figure_validation.csv":
            figures,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    print("\nFEATURE CONFIGURATION RANKING")

    columns = [
        "PrimaryRank",
        "ModelFamily",
        "FeatureGroup",
        "Features",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "OptimizedF1",
        "ROC_AUC_Loss",
    ]

    print(
        ranking[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nBEST FEATURE GROUP PER FAMILY")

    print(
        leaders[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nFEATURE GROUP SUMMARY")

    print(
        summary.round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        "Classifier families:",
        len(weighted_leaders),
    )

    print(
        "Feature configurations:",
        len(groups),
    )

    print(
        "Total experiments:",
        len(results),
    )

    print(
        "Threshold evaluations:",
        len(results) * 91,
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
        "JSON feature manifest available:",
        FEATURE_GROUP_PATH.exists(),
    )

    print(
        "Figures verified:",
        len(figures),
    )

    print("Test dataset accessed: NO")

    print("Final features locked: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("FEATURE ABLATION ANALYSIS COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
