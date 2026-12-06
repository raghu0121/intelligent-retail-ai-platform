
"""
Customer Churn Intelligence Platform
LightGBM Classification
"""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from lightgbm import LGBMClassifier, Booster

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    roc_auc_score,
    log_loss,
)

from src.churn.churn_config import RANDOM_STATE

from src.churn.dataset_builder import ML_FEATURE_COLUMNS

from src.churn.baseline_models import (
    load_ml_datasets,
    evaluate_model,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_DIR = PROJECT_ROOT / "models" / "churn"

MODEL_PATH = MODEL_DIR / "lgbmclassifier.joblib"
NATIVE_MODEL_PATH = MODEL_DIR / "lgbmclassifier.txt"

MODEL_NAME = "LGBMClassifier"

N_ESTIMATORS = 200
PREDICTION_THRESHOLD = 0.50

PERFORMANCE_COLUMNS = [
    "Accuracy",
    "BalancedAccuracy",
    "Precision",
    "Recall",
    "F1Score",
    "ROC_AUC",
    "AveragePrecision",
    "BrierScore",
]


# ==========================================================
# MODEL CREATION
# ==========================================================

def create_lightgbm_model():

    return LGBMClassifier(
        boosting_type="gbdt",
        objective="binary",
        n_estimators=N_ESTIMATORS,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=8,
        min_child_samples=30,
        min_child_weight=0.001,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        max_bin=63,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


# ==========================================================
# MODEL TRAINING
# ==========================================================

def train_lightgbm_model(X_train, y_train):

    print("\n" + "=" * 70)
    print("LIGHTGBM TRAINING")
    print("=" * 70)

    model = create_lightgbm_model()

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    print(f"Training snapshots: {len(X_train):,}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Requested boosting rounds: {N_ESTIMATORS}")
    print(f"Actual boosting rounds: {model.n_estimators_}")
    print(f"Training time: {training_time:.4f} seconds")

    return model, training_time


# ==========================================================
# MODEL EVALUATION
# ==========================================================

def evaluate_lightgbm(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    training_time,
):

    results = []

    for dataset_name, X, y in [
        ("Training", X_train, y_train),
        ("Validation", X_validation, y_validation),
    ]:

        metrics = evaluate_model(
            model,
            MODEL_NAME,
            X,
            y,
            dataset_name,
        )

        metrics["TrainingTimeSeconds"] = training_time

        results.append(metrics)

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        REPORT_DIR / "lightgbm_metrics.csv",
        index=False,
    )

    print("\nLIGHTGBM PERFORMANCE")

    print(
        metrics_df[
            ["Dataset", *PERFORMANCE_COLUMNS]
        ].round(4).to_string(index=False)
    )

    return metrics_df


# ==========================================================
# SEVEN-MODEL COMPARISON
# ==========================================================

def compare_models(metrics_df):

    previous = pd.read_csv(
        REPORT_DIR / "model_comparison_v4.csv"
    )

    current = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ].copy()

    comparison = pd.concat(
        [previous, current],
        ignore_index=True,
    )

    comparison = comparison.sort_values(
        "ROC_AUC",
        ascending=False,
    ).reset_index(drop=True)

    comparison.to_csv(
        REPORT_DIR / "model_comparison_v5.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("SEVEN-MODEL VALIDATION COMPARISON")
    print("=" * 70)

    print(
        comparison[
            ["Model", *PERFORMANCE_COLUMNS]
        ].round(4).to_string(index=False)
    )

    print(
        "\nHighest observed validation ROC-AUC:",
        comparison.iloc[0]["Model"],
    )

    return comparison


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

def analyze_feature_importance(model):

    booster = model.booster_

    importance_df = pd.DataFrame(
        {
            "Feature": ML_FEATURE_COLUMNS,

            "SplitCount": booster.feature_importance(
                importance_type="split"
            ),

            "TotalGain": booster.feature_importance(
                importance_type="gain"
            ),
        }
    )

    total_gain = importance_df["TotalGain"].sum()

    total_splits = importance_df["SplitCount"].sum()

    importance_df["NormalizedGain"] = (
        importance_df["TotalGain"] / total_gain
        if total_gain > 0
        else 0.0
    )

    importance_df["NormalizedSplit"] = (
        importance_df["SplitCount"] / total_splits
        if total_splits > 0
        else 0.0
    )

    importance_df = importance_df.sort_values(
        "NormalizedGain",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["Rank"] = importance_df.index + 1

    importance_df.to_csv(
        REPORT_DIR / "lightgbm_feature_importance.csv",
        index=False,
    )

    print("\nLIGHTGBM FEATURE IMPORTANCE")

    print(
        importance_df.round(6).to_string(index=False)
    )

    return importance_df


# ==========================================================
# LEARNING STAGE ANALYSIS
# ==========================================================

def analyze_learning_stages(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    results = []

    actual_rounds = model.booster_.current_iteration()

    for stage in range(1, actual_rounds + 1):

        train_probabilities = model.predict_proba(
            X_train,
            num_iteration=stage,
        )

        validation_probabilities = model.predict_proba(
            X_validation,
            num_iteration=stage,
        )

        results.append(
            {
                "Stage": stage,

                "TrainingLogLoss": log_loss(
                    y_train,
                    train_probabilities,
                    labels=[0, 1],
                ),

                "ValidationLogLoss": log_loss(
                    y_validation,
                    validation_probabilities,
                    labels=[0, 1],
                ),

                "TrainingROC_AUC": roc_auc_score(
                    y_train,
                    train_probabilities[:, 1],
                ),

                "ValidationROC_AUC": roc_auc_score(
                    y_validation,
                    validation_probabilities[:, 1],
                ),
            }
        )

    learning_df = pd.DataFrame(results)

    learning_df.to_csv(
        REPORT_DIR / "lightgbm_learning_stages.csv",
        index=False,
    )

    print("\nHighest observed validation ROC-AUC:")

    print(
        learning_df.loc[
            learning_df["ValidationROC_AUC"].idxmax()
        ].round(6).to_string()
    )

    print("\nLowest observed validation log loss:")

    print(
        learning_df.loc[
            learning_df["ValidationLogLoss"].idxmin()
        ].round(6).to_string()
    )

    print("\nFinal boosting stage:")

    print(
        learning_df.iloc[-1].round(6).to_string()
    )

    print(
        "\nStage analysis is diagnostic only. "
        "No validation-based early stopping was applied."
    )

    return learning_df


# ==========================================================
# GENERALIZATION ANALYSIS
# ==========================================================

def analyze_generalization(metrics_df):

    training = metrics_df.loc[
        metrics_df["Dataset"] == "Training"
    ].iloc[0]

    validation = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ].iloc[0]

    metrics = [
        m for m in PERFORMANCE_COLUMNS
        if m != "BrierScore"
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
        REPORT_DIR / "lightgbm_generalization.csv",
        index=False,
    )

    print("\nGENERALIZATION ANALYSIS")

    print(gap_df.round(4).to_string(index=False))

    return gap_df


# ==========================================================
# TREE STRUCTURE ANALYSIS
# ==========================================================

def get_tree_depth(node):

    if "leaf_index" in node or "leaf_value" in node:
        return 0

    return 1 + max(
        get_tree_depth(node["left_child"]),
        get_tree_depth(node["right_child"]),
    )


def analyze_tree_structure(model):

    model_dump = model.booster_.dump_model()

    results = []

    for tree in model_dump["tree_info"]:

        results.append(
            {
                "Tree": tree["tree_index"] + 1,
                "Leaves": tree["num_leaves"],
                "Depth": get_tree_depth(
                    tree["tree_structure"]
                ),
                "Shrinkage": tree["shrinkage"],
            }
        )

    tree_df = pd.DataFrame(results)

    tree_df.to_csv(
        REPORT_DIR / "lightgbm_tree_structure.csv",
        index=False,
    )

    print("\nTREE STRUCTURE ANALYSIS")

    print(f"Total trees: {len(tree_df)}")

    print(
        f"Average leaves: "
        f"{tree_df['Leaves'].mean():.2f}"
    )

    print(
        f"Maximum leaves: "
        f"{tree_df['Leaves'].max()}"
    )

    print(
        f"Maximum depth: "
        f"{tree_df['Depth'].max()}"
    )

    return tree_df


# ==========================================================
# MODEL PERSISTENCE
# ==========================================================

def save_models(model, X_validation):

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    model.booster_.save_model(
        str(NATIVE_MODEL_PATH)
    )

    joblib_model = joblib.load(MODEL_PATH)

    native_model = Booster(
        model_file=str(NATIVE_MODEL_PATH)
    )

    original = model.predict_proba(
        X_validation
    )[:, 1]

    np.testing.assert_allclose(
        original,
        joblib_model.predict_proba(X_validation)[:, 1],
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        original,
        native_model.predict(
            X_validation,
            validate_features=True,
        ),
        rtol=0,
        atol=1e-10,
    )

    print("\nMODEL PERSISTENCE")

    print(
        f"Joblib model size: "
        f"{MODEL_PATH.stat().st_size / 1024:.2f} KiB"
    )

    print(
        f"Native model size: "
        f"{NATIVE_MODEL_PATH.stat().st_size / 1024:.2f} KiB"
    )

    print("Joblib persistence: PASSED")
    print("Native LightGBM persistence: PASSED")

    return joblib_model, native_model


# ==========================================================
# MODEL VALIDATION
# ==========================================================

def validate_lightgbm(
    model,
    joblib_model,
    native_model,
    X_train,
    X_validation,
    y_validation,
    metrics_df,
    comparison,
    importance_df,
    learning_df,
    tree_df,
):

    probabilities = model.predict_proba(
        X_validation
    )

    predictions = (
        probabilities[:, 1] >= PREDICTION_THRESHOLD
    ).astype(int)

    actual_rounds = model.booster_.current_iteration()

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

    expected_models = {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForestClassifier",
        "DecisionTreeClassifier",
        "GradientBoostingClassifier",
        "XGBClassifier",
        MODEL_NAME,
    }

    checks = {
        "Correct training feature count":
            X_train.shape[1] == 20,

        "Correct validation feature count":
            X_validation.shape[1] == 20,

        "Correct training feature order":
            list(X_train.columns) == ML_FEATURE_COLUMNS,

        "Correct validation feature order":
            list(X_validation.columns) == ML_FEATURE_COLUMNS,

        "Correct model feature count":
            model.n_features_in_ == 20,

        "Correct model feature names":
            model.booster_.feature_name() == ML_FEATURE_COLUMNS,

        "Valid boosting round count":
            1 <= actual_rounds <= N_ESTIMATORS,

        "Correct binary classes":
            np.array_equal(model.classes_, [0, 1]),

        "Correct probability dimensions":
            probabilities.shape == (len(X_validation), 2),

        "Finite probabilities":
            np.isfinite(probabilities).all(),

        "Valid probability range":
            (
                (probabilities >= 0) &
                (probabilities <= 1)
            ).all(),

        "Probability rows sum to one":
            np.allclose(probabilities.sum(axis=1), 1),

        "Valid binary predictions":
            np.isin(predictions, [0, 1]).all(),

        "Correct feature importance count":
            len(importance_df) == 20,

        "Finite feature importance":
            np.isfinite(
                importance_df["NormalizedGain"]
            ).all(),

        "Nonnegative feature importance":
            (importance_df["NormalizedGain"] >= 0).all(),

        "Normalized gain importance":
            np.isclose(
                importance_df["NormalizedGain"].sum(),
                1,
            ),

        "Normalized split importance":
            np.isclose(
                importance_df["NormalizedSplit"].sum(),
                1,
            ),

        "Correct confusion matrix total":
            confusion_total == len(y_validation),

        "Valid validation ROC-AUC":
            0 <= validation["ROC_AUC"] <= 1,

        "Correct seven-model comparison":
            len(comparison) == 7
            and set(comparison["Model"]) == expected_models,

        "Correct learning stage count":
            len(learning_df) == actual_rounds,

        "Correct stage sequence":
            np.array_equal(
                learning_df["Stage"],
                np.arange(1, actual_rounds + 1),
            ),

        "Finite learning stage metrics":
            np.isfinite(learning_df.to_numpy()).all(),

        "Nonnegative log loss":
            (
                learning_df[
                    ["TrainingLogLoss", "ValidationLogLoss"]
                ] >= 0
            ).all().all(),

        "Final stage ROC-AUC matches":
            np.isclose(
                learning_df.iloc[-1]["ValidationROC_AUC"],
                validation["ROC_AUC"],
            ),

        "Correct tree structure count":
            len(tree_df) == actual_rounds,

        "Maximum leaf constraint respected":
            tree_df["Leaves"].max() <= 8,

        "Maximum depth constraint respected":
            tree_df["Depth"].max() <= 3,

        "Joblib model exists":
            MODEL_PATH.is_file()
            and MODEL_PATH.stat().st_size > 0,

        "Native model exists":
            NATIVE_MODEL_PATH.is_file()
            and NATIVE_MODEL_PATH.stat().st_size > 0,

        "Joblib probabilities match":
            np.allclose(
                probabilities,
                joblib_model.predict_proba(X_validation),
                rtol=0,
                atol=1e-10,
            ),

        "Native probabilities match":
            np.allclose(
                probabilities[:, 1],
                native_model.predict(
                    X_validation,
                    validate_features=True,
                ),
                rtol=0,
                atol=1e-10,
            ),
    }

    results = []

    print("\n" + "=" * 70)
    print("LIGHTGBM VALIDATION CHECKS")
    print("=" * 70)

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status}: {name}")

        results.append(
            {"Check": name, "Status": status}
        )

    validation_df = pd.DataFrame(results)

    validation_df.to_csv(
        REPORT_DIR / "lightgbm_validation.csv",
        index=False,
    )

    passed_count = sum(
        bool(value) for value in checks.values()
    )

    print(
        f"\nValidation checks passed: "
        f"{passed_count}/{len(checks)}"
    )

    if not all(checks.values()):

        raise ValueError(
            "LightGBM validation checks failed"
        )

    return validation_df


# ==========================================================
# VISUALIZATION UTILITIES
# ==========================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Figure saved: {filename}")


def plot_learning_stages(learning_df):

    for train_col, val_col, label, filename in [
        (
            "TrainingLogLoss",
            "ValidationLogLoss",
            "Log Loss",
            "lightgbm_learning_loss.png",
        ),
        (
            "TrainingROC_AUC",
            "ValidationROC_AUC",
            "ROC-AUC",
            "lightgbm_learning_auc.png",
        ),
    ]:

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            learning_df["Stage"],
            learning_df[train_col],
            label="Training",
        )

        ax.plot(
            learning_df["Stage"],
            learning_df[val_col],
            label="Validation",
        )

        ax.set_title(f"LightGBM Learning Curve - {label}")
        ax.set_xlabel("Boosting Round")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.2)

        save_figure(fig, filename)


def plot_feature_importance(importance_df):

    for column, label, filename in [
        (
            "NormalizedGain",
            "Normalized Total Gain",
            "lightgbm_gain_importance.png",
        ),
        (
            "SplitCount",
            "Number of Splits",
            "lightgbm_split_importance.png",
        ),
    ]:

        plot_df = importance_df.sort_values(column)

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.barh(
            plot_df["Feature"],
            plot_df[column],
        )

        ax.set_title(f"LightGBM Feature Importance - {label}")

        ax.set_xlabel(label)

        save_figure(fig, filename)


def plot_classification_results(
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

    ax.set_title("LightGBM Validation Confusion Matrix")

    save_figure(
        fig,
        "lightgbm_confusion_matrix.png",
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    RocCurveDisplay.from_predictions(
        y_validation,
        probabilities,
        name="LightGBM",
        ax=ax,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    ax.set_title("LightGBM ROC Curve")

    save_figure(
        fig,
        "lightgbm_roc_curve.png",
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_predictions(
        y_validation,
        probabilities,
        name="LightGBM",
        ax=ax,
    )

    ax.axhline(
        y_validation.mean(),
        linestyle="--",
        label="Validation churn prevalence",
    )

    ax.set_title("LightGBM Precision-Recall Curve")

    ax.legend()

    save_figure(
        fig,
        "lightgbm_precision_recall.png",
    )


def plot_model_comparison(comparison):

    columns = [
        "ROC_AUC",
        "AveragePrecision",
        "F1Score",
        "BalancedAccuracy",
    ]

    ax = comparison.set_index("Model")[columns].plot(
        kind="bar",
        figsize=(15, 7),
    )

    ax.set_title("Seven-Model Validation Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "advanced_model_comparison_v5.png",
    )


def plot_generalization(gap_df):

    ax = gap_df.set_index("Metric")[
        ["Training", "Validation"]
    ].plot(
        kind="bar",
        figsize=(11, 6),
    )

    ax.set_title("LightGBM Generalization Analysis")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)

    save_figure(
        ax.get_figure(),
        "lightgbm_generalization.png",
    )


def plot_tree_structure(tree_df):

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        tree_df["Tree"],
        tree_df["Leaves"],
        label="Leaves per tree",
    )

    ax.axhline(
        8,
        linestyle="--",
        label="Maximum allowed leaves",
    )

    ax.set_title("LightGBM Tree Complexity")
    ax.set_xlabel("Tree Number")
    ax.set_ylabel("Number of Leaves")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "lightgbm_tree_complexity.png",
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    start_time = perf_counter()

    for directory in [
        REPORT_DIR,
        FIGURE_DIR,
        MODEL_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    print("=" * 70)
    print("CUSTOMER CHURN - LIGHTGBM CLASSIFICATION")
    print("=" * 70)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = load_ml_datasets()

    model, training_time = train_lightgbm_model(
        X_train,
        y_train,
    )

    metrics_df = evaluate_lightgbm(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        training_time,
    )

    comparison = compare_models(metrics_df)

    importance_df = analyze_feature_importance(model)

    learning_df = analyze_learning_stages(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    gap_df = analyze_generalization(metrics_df)

    tree_df = analyze_tree_structure(model)

    joblib_model, native_model = save_models(
        model,
        X_validation,
    )

    validate_lightgbm(
        model,
        joblib_model,
        native_model,
        X_train,
        X_validation,
        y_validation,
        metrics_df,
        comparison,
        importance_df,
        learning_df,
        tree_df,
    )

    plot_learning_stages(learning_df)

    plot_feature_importance(importance_df)

    plot_classification_results(
        model,
        X_validation,
        y_validation,
    )

    plot_model_comparison(comparison)

    plot_generalization(gap_df)

    plot_tree_structure(tree_df)

    elapsed_time = perf_counter() - start_time

    print("\n" + "=" * 70)
    print("LIGHTGBM EXECUTION SUMMARY")
    print("=" * 70)

    print(f"Training snapshots: {len(X_train):,}")
    print(f"Validation snapshots: {len(X_validation):,}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Boosting rounds: {model.n_estimators_}")
    print("New CSV reports: 7")
    print("New visualizations: 10")
    print("New trained models: 1")
    print("Model serialization formats: 2")
    print("Final test dataset: NOT USED")
    print(f"Total execution time: {elapsed_time:.4f} seconds")
    print("LightGBM classification: COMPLETED")


if __name__ == "__main__":

    main()
