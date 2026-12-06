
"""
Customer Churn Intelligence Platform
Decision Tree Classification and Interpretability
"""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text,
)

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from src.churn.churn_config import RANDOM_STATE

from src.churn.dataset_builder import ML_FEATURE_COLUMNS

from src.churn.baseline_models import (
    load_ml_datasets,
    evaluate_model,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR = PROJECT_ROOT / "models" / "churn"

MODEL_PATH = MODEL_DIR / "decisiontreeclassifier.joblib"

MODEL_NAME = "DecisionTreeClassifier"

PREDICTION_THRESHOLD = 0.50


# ============================================================
# MODEL CREATION
# ============================================================

def create_decision_tree():
    """Create a complexity-controlled Decision Tree."""

    return DecisionTreeClassifier(
        criterion="gini",
        splitter="best",
        max_depth=5,
        min_samples_split=40,
        min_samples_leaf=20,
        max_features=None,
        class_weight=None,
        random_state=RANDOM_STATE,
    )


# ============================================================
# TRAINING
# ============================================================

def train_decision_tree(model, X_train, y_train):

    print("\n" + "=" * 70)
    print("DECISION TREE TRAINING")
    print("=" * 70)

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    print(f"Training samples: {len(X_train):,}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Training time: {training_time:.6f} seconds")
    print(f"Actual tree depth: {model.get_depth()}")
    print(f"Number of leaves: {model.get_n_leaves()}")
    print(f"Total nodes: {model.tree_.node_count}")

    return training_time


# ============================================================
# EVALUATION
# ============================================================

def evaluate_decision_tree(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    training_time,
):

    training_metrics = evaluate_model(
        model,
        MODEL_NAME,
        X_train,
        y_train,
        "Training",
    )

    validation_metrics = evaluate_model(
        model,
        MODEL_NAME,
        X_validation,
        y_validation,
        "Validation",
    )

    metrics_df = pd.DataFrame(
        [training_metrics, validation_metrics]
    )

    metrics_df["TrainingTimeSeconds"] = training_time

    metrics_df.to_csv(
        REPORT_DIR / "decision_tree_metrics.csv",
        index=False,
    )

    print("\nDECISION TREE PERFORMANCE")

    columns = [
        "Dataset",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
        "BrierScore",
    ]

    print(
        metrics_df[columns]
        .round(4)
        .to_string(index=False)
    )

    return metrics_df


# ============================================================
# FOUR-MODEL COMPARISON
# ============================================================

def compare_models(decision_tree_metrics):

    baseline_metrics = pd.read_csv(
        REPORT_DIR / "model_metrics.csv"
    )

    forest_metrics = pd.read_csv(
        REPORT_DIR / "random_forest_metrics.csv"
    )

    combined = pd.concat(
        [
            baseline_metrics,
            forest_metrics,
            decision_tree_metrics,
        ],
        ignore_index=True,
    )

    comparison = combined.loc[
        combined["Dataset"] == "Validation"
    ].copy()

    comparison = comparison.sort_values(
        "ROC_AUC",
        ascending=False,
    ).reset_index(drop=True)

    comparison.to_csv(
        REPORT_DIR / "model_comparison_v2.csv",
        index=False,
    )

    columns = [
        "Model",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
        "BrierScore",
    ]

    print("\n" + "=" * 70)
    print("FOUR-MODEL VALIDATION COMPARISON")
    print("=" * 70)

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nHighest observed validation ROC-AUC:",
        comparison.iloc[0]["Model"],
    )

    return comparison


# ============================================================
# TREE STRUCTURE ANALYSIS
# ============================================================

def analyze_tree_structure(model):

    tree = model.tree_

    root_feature_index = int(tree.feature[0])

    root_feature = (
        ML_FEATURE_COLUMNS[root_feature_index]
        if root_feature_index >= 0
        else "No split"
    )

    leaf_mask = tree.children_left == -1

    structure = {
        "TreeDepth": model.get_depth(),
        "TotalNodes": tree.node_count,
        "LeafNodes": model.get_n_leaves(),
        "InternalNodes": (
            tree.node_count - model.get_n_leaves()
        ),
        "RootFeature": root_feature,
        "RootThreshold": (
            float(tree.threshold[0])
            if root_feature_index >= 0
            else np.nan
        ),
        "RootGiniImpurity": float(tree.impurity[0]),
        "RootSamples": int(tree.n_node_samples[0]),
        "MinimumLeafSamples": int(
            tree.n_node_samples[leaf_mask].min()
        ),
        "MaximumLeafSamples": int(
            tree.n_node_samples[leaf_mask].max()
        ),
    }

    structure_df = pd.DataFrame([structure])

    structure_df.to_csv(
        REPORT_DIR / "decision_tree_structure.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("DECISION TREE STRUCTURE")
    print("=" * 70)

    for key, value in structure.items():
        print(f"{key}: {value}")

    return structure_df


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def analyze_feature_importance(model):

    importance_df = pd.DataFrame(
        {
            "Feature": ML_FEATURE_COLUMNS,
            "Importance": model.feature_importances_,
        }
    )

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["Rank"] = importance_df.index + 1

    importance_df.to_csv(
        REPORT_DIR / "decision_tree_feature_importance.csv",
        index=False,
    )

    print("\nDECISION TREE FEATURE IMPORTANCE")

    print(
        importance_df.round(6).to_string(index=False)
    )

    return importance_df


# ============================================================
# HUMAN-READABLE RULES
# ============================================================

def extract_decision_rules(model):

    rules = export_text(
        model,
        feature_names=list(ML_FEATURE_COLUMNS),
        decimals=4,
        show_weights=True,
        max_depth=model.get_depth(),
    )

    rules_path = REPORT_DIR / "decision_tree_rules.txt"

    rules_path.write_text(
        rules,
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("HUMAN-READABLE DECISION RULES")
    print("=" * 70)

    print(rules)

    print("Decision rules saved:", rules_path.name)

    return rules


# ============================================================
# LEAF-LEVEL RISK ANALYSIS
# ============================================================

def analyze_leaf_risk(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    train_leaf_ids = model.apply(X_train)

    validation_leaf_ids = model.apply(X_validation)

    train_leaf_data = pd.DataFrame(
        {
            "LeafID": train_leaf_ids,
            "Churn": np.asarray(y_train),
            "Probability": model.predict_proba(X_train)[:, 1],
        }
    )

    validation_leaf_data = pd.DataFrame(
        {
            "LeafID": validation_leaf_ids,
            "Churn": np.asarray(y_validation),
        }
    )

    train_summary = train_leaf_data.groupby(
        "LeafID"
    ).agg(
        TrainingCustomers=("Churn", "size"),
        TrainingChurners=("Churn", "sum"),
        TrainingChurnRate=("Churn", "mean"),
        PredictedChurnProbability=("Probability", "mean"),
    )

    validation_summary = validation_leaf_data.groupby(
        "LeafID"
    ).agg(
        ValidationCustomers=("Churn", "size"),
        ValidationChurners=("Churn", "sum"),
        ValidationChurnRate=("Churn", "mean"),
    )

    leaf_df = train_summary.join(
        validation_summary,
        how="left",
    )

    count_columns = [
        "ValidationCustomers",
        "ValidationChurners",
    ]

    leaf_df[count_columns] = (
        leaf_df[count_columns]
        .fillna(0)
        .astype(int)
    )

    # Leaves with no validation customers retain
    # NaN for their observed validation churn rate.

    leaf_df["ProbabilityGap"] = (
        leaf_df["ValidationChurnRate"]
        - leaf_df["PredictedChurnProbability"]
    )

    leaf_df = leaf_df.reset_index()

    leaf_df = leaf_df.sort_values(
        "PredictedChurnProbability",
        ascending=False,
    ).reset_index(drop=True)

    leaf_df.to_csv(
        REPORT_DIR / "decision_tree_leaf_analysis.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("LEAF-LEVEL CUSTOMER CHURN ANALYSIS")
    print("=" * 70)

    print(
        leaf_df.round(4).to_string(index=False)
    )

    return leaf_df


# ============================================================
# GENERALIZATION ANALYSIS
# ============================================================

def analyze_generalization(metrics_df):

    training = metrics_df.loc[
        metrics_df["Dataset"] == "Training"
    ].iloc[0]

    validation = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ].iloc[0]

    metrics = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
    ]

    gap_df = pd.DataFrame(
        {
            "Metric": metrics,
            "Training": [training[m] for m in metrics],
            "Validation": [validation[m] for m in metrics],
        }
    )

    gap_df["TrainingValidationGap"] = (
        gap_df["Training"] - gap_df["Validation"]
    )

    gap_df.to_csv(
        REPORT_DIR / "decision_tree_generalization.csv",
        index=False,
    )

    print("\nGENERALIZATION ANALYSIS")

    print(gap_df.round(4).to_string(index=False))

    return gap_df


# ============================================================
# VISUALIZATION UTILITIES
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Figure saved: {filename}")


# ============================================================
# DECISION TREE VISUALIZATION
# ============================================================

def visualize_decision_tree(model):

    fig, ax = plt.subplots(figsize=(26, 13))

    plot_tree(
        model,
        feature_names=list(ML_FEATURE_COLUMNS),
        class_names=["Returning", "Churned"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        precision=3,
        fontsize=9,
        max_depth=3,
        ax=ax,
    )

    ax.set_title(
        "Customer Churn Decision Tree - First Four Levels",
        fontsize=18,
    )

    save_figure(
        fig,
        "decision_tree_structure.png",
    )

    # Full tree visualization

    fig, ax = plt.subplots(figsize=(40, 18))

    plot_tree(
        model,
        feature_names=list(ML_FEATURE_COLUMNS),
        class_names=["Returning", "Churned"],
        filled=True,
        rounded=True,
        impurity=True,
        precision=3,
        fontsize=7,
        ax=ax,
    )

    ax.set_title(
        "Customer Churn - Complete Decision Tree",
        fontsize=20,
    )

    save_figure(
        fig,
        "decision_tree_full_structure.png",
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    model,
    X_validation,
    y_validation,
):

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    predictions = (
        probabilities >= PREDICTION_THRESHOLD
    ).astype(int)

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_validation,
        predictions,
        labels=[0, 1],
        display_labels=["Returning", "Churned"],
        cmap="Blues",
        ax=ax,
    )

    ax.set_title(
        "Decision Tree - Validation Confusion Matrix"
    )

    save_figure(
        fig,
        "decision_tree_confusion_matrix.png",
    )


# ============================================================
# ROC CURVE
# ============================================================

def plot_roc_curve(model, X_validation, y_validation):

    fig, ax = plt.subplots(figsize=(8, 6))

    RocCurveDisplay.from_estimator(
        model,
        X_validation,
        y_validation,
        name="Decision Tree",
        ax=ax,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    ax.set_title("Decision Tree - ROC Curve")

    save_figure(
        fig,
        "decision_tree_roc_curve.png",
    )


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

def plot_precision_recall(
    model,
    X_validation,
    y_validation,
):

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_estimator(
        model,
        X_validation,
        y_validation,
        name="Decision Tree",
        ax=ax,
    )

    ax.axhline(
        float(y_validation.mean()),
        linestyle="--",
        color="gray",
        label="Validation prevalence",
    )

    ax.set_title("Decision Tree - Precision-Recall Curve")

    ax.legend()

    save_figure(
        fig,
        "decision_tree_precision_recall.png",
    )


# ============================================================
# FEATURE IMPORTANCE VISUALIZATION
# ============================================================

def plot_feature_importance(importance_df):

    plot_df = importance_df.sort_values(
        "Importance",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    ax.barh(
        plot_df["Feature"],
        plot_df["Importance"],
        color="steelblue",
    )

    ax.set_xlabel("Impurity-based importance")

    ax.set_title("Decision Tree - Feature Importance")

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        "decision_tree_feature_importance.png",
    )


# ============================================================
# LEAF RISK VISUALIZATION
# ============================================================

def plot_leaf_risk(leaf_df):

    fig, ax = plt.subplots(figsize=(14, 7))

    positions = np.arange(len(leaf_df))

    ax.bar(
        positions - 0.2,
        leaf_df["PredictedChurnProbability"],
        width=0.4,
        label="Training-based probability",
    )

    ax.bar(
        positions + 0.2,
        leaf_df["ValidationChurnRate"],
        width=0.4,
        label="Observed validation churn rate",
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        leaf_df["LeafID"].astype(str),
        rotation=45,
    )

    ax.set_xlabel("Decision tree leaf ID")

    ax.set_ylabel("Churn probability / rate")

    ax.set_ylim(0, 1)

    ax.set_title("Decision Tree - Leaf-Level Churn Risk")

    ax.legend()

    save_figure(
        fig,
        "decision_tree_leaf_risk.png",
    )


# ============================================================
# FOUR-MODEL COMPARISON VISUALIZATION
# ============================================================

def plot_model_comparison(comparison_df):

    columns = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
    ]

    plot_df = comparison_df.set_index(
        "Model"
    )[columns].T

    ax = plot_df.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8,
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("Validation score")

    ax.set_title(
        "Customer Churn - Four-Model Comparison"
    )

    ax.tick_params(axis="x", rotation=30)

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "advanced_model_comparison_v2.png",
    )


# ============================================================
# MODEL PERSISTENCE
# ============================================================

def save_decision_tree(model, X_validation):

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    reloaded_model = joblib.load(MODEL_PATH)

    np.testing.assert_allclose(
        model.predict_proba(X_validation),
        reloaded_model.predict_proba(X_validation),
        rtol=0,
        atol=1e-12,
    )

    print("\nModel saved:", MODEL_PATH)

    print(
        f"Model size: "
        f"{MODEL_PATH.stat().st_size / 1024:.2f} KiB"
    )

    print("Model persistence verification: PASSED")

    return reloaded_model


# ============================================================
# INTEGRITY VALIDATION
# ============================================================

def validate_decision_tree(
    model,
    X_train,
    X_validation,
    y_validation,
    metrics_df,
    importance_df,
    comparison_df,
    leaf_df,
    rules,
    reloaded_model,
):

    probabilities = model.predict_proba(X_validation)

    predictions = (
        probabilities[:, 1] >= PREDICTION_THRESHOLD
    ).astype(int)

    tree = model.tree_

    leaf_mask = tree.children_left == -1

    validation = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ].iloc[0]

    confusion_total = sum(
        int(validation[column])
        for column in [
            "TrueNegatives",
            "FalsePositives",
            "FalseNegatives",
            "TruePositives",
        ]
    )

    checks = {
        "Correct training feature count":
            X_train.shape[1] == 20,

        "Correct validation feature count":
            X_validation.shape[1] == 20,

        "Correct training feature order":
            list(X_train.columns) == ML_FEATURE_COLUMNS,

        "Correct validation feature order":
            list(X_validation.columns) == ML_FEATURE_COLUMNS,

        "Correct model feature names":
            list(model.feature_names_in_) == ML_FEATURE_COLUMNS,

        "Correct model feature count":
            model.n_features_in_ == 20,

        "Maximum tree depth respected":
            model.get_depth() <= 5,

        "Minimum leaf size respected":
            tree.n_node_samples[leaf_mask].min() >= 20,

        "Valid binary classes":
            np.array_equal(model.classes_, [0, 1]),

        "Correct probability dimensions":
            probabilities.shape == (len(X_validation), 2),

        "Finite probabilities":
            np.isfinite(probabilities).all(),

        "Valid probability range":
            ((probabilities >= 0) & (probabilities <= 1)).all(),

        "Probability rows sum to one":
            np.allclose(probabilities.sum(axis=1), 1),

        "Valid binary predictions":
            set(np.unique(predictions)).issubset({0, 1}),

        "Correct feature importance count":
            len(importance_df) == 20,

        "Finite feature importance":
            np.isfinite(importance_df["Importance"]).all(),

        "Nonnegative feature importance":
            (importance_df["Importance"] >= 0).all(),

        "Feature importance normalization":
            np.isclose(
                importance_df["Importance"].sum(),
                1 if model.get_n_leaves() > 1 else 0,
            ),

        "Correct confusion matrix total":
            confusion_total == len(y_validation),

        "Valid validation ROC-AUC":
            0 <= validation["ROC_AUC"] <= 1,

        "Correct four-model comparison":
            len(comparison_df) == 4
            and comparison_df["Model"].nunique() == 4,

        "Correct leaf count":
            len(leaf_df) == model.get_n_leaves(),

        "Complete training leaf population":
            leaf_df["TrainingCustomers"].sum() == len(X_train),

        "Complete validation leaf population":
            leaf_df["ValidationCustomers"].sum()
            == len(X_validation),

        "Leaf probabilities match training rates":
            np.allclose(
                leaf_df["PredictedChurnProbability"],
                leaf_df["TrainingChurnRate"],
            ),

        "Human-readable rules generated":
            len(rules.strip()) > 0,

        "Saved model exists":
            MODEL_PATH.is_file()
            and MODEL_PATH.stat().st_size > 0,

        "Reloaded probabilities match":
            np.allclose(
                probabilities,
                reloaded_model.predict_proba(X_validation),
                rtol=0,
                atol=1e-12,
            ),
    }

    results = []

    print("\n" + "=" * 70)
    print("DECISION TREE VALIDATION CHECKS")
    print("=" * 70)

    for name, result in checks.items():

        status = "PASSED" if result else "FAILED"

        results.append(
            {
                "Check": name,
                "Status": status,
            }
        )

        print(f"{status}: {name}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "decision_tree_validation.csv",
        index=False,
    )

    passed = int(
        results_df["Status"].eq("PASSED").sum()
    )

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(checks)}"
    )

    if passed != len(checks):
        raise ValueError(
            "Decision Tree validation checks failed"
        )

    return results_df


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    start_time = perf_counter()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CUSTOMER CHURN - DECISION TREE CLASSIFICATION")
    print("=" * 70)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = load_ml_datasets()

    model = create_decision_tree()

    training_time = train_decision_tree(
        model,
        X_train,
        y_train,
    )

    metrics_df = evaluate_decision_tree(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        training_time,
    )

    comparison_df = compare_models(metrics_df)

    analyze_tree_structure(model)

    importance_df = analyze_feature_importance(model)

    rules = extract_decision_rules(model)

    leaf_df = analyze_leaf_risk(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    analyze_generalization(metrics_df)

    reloaded_model = save_decision_tree(
        model,
        X_validation,
    )

    validate_decision_tree(
        model,
        X_train,
        X_validation,
        y_validation,
        metrics_df,
        importance_df,
        comparison_df,
        leaf_df,
        rules,
        reloaded_model,
    )

    visualize_decision_tree(model)

    plot_confusion_matrix(
        model,
        X_validation,
        y_validation,
    )

    plot_roc_curve(
        model,
        X_validation,
        y_validation,
    )

    plot_precision_recall(
        model,
        X_validation,
        y_validation,
    )

    plot_feature_importance(importance_df)

    plot_leaf_risk(leaf_df)

    plot_model_comparison(comparison_df)

    elapsed_time = perf_counter() - start_time

    print("\n" + "=" * 70)
    print("DECISION TREE EXECUTION SUMMARY")
    print("=" * 70)

    print(f"Training snapshots: {len(X_train):,}")
    print(f"Validation snapshots: {len(X_validation):,}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Tree depth: {model.get_depth()}")
    print(f"Leaf nodes: {model.get_n_leaves()}")
    print(f"Total nodes: {model.tree_.node_count}")
    print("New CSV reports: 7")
    print("New visualizations: 8")
    print("New decision rules file: 1")
    print("New trained models: 1")
    print("Final test dataset: NOT USED")
    print(f"Total execution time: {elapsed_time:.4f} seconds")
    print("Decision Tree classification: COMPLETED")


if __name__ == "__main__":
    main()
