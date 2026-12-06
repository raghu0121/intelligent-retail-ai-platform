
"""
Customer Churn Intelligence Platform
Random Forest Classification

Train and evaluate an initial Random Forest model using
chronologically separated customer datasets.
"""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from src.churn.churn_config import RANDOM_STATE

from src.churn.dataset_builder import (
    ML_FEATURE_COLUMNS,
)

from src.churn.baseline_models import (
    load_ml_datasets,
    evaluate_model,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR = PROJECT_ROOT / "models" / "churn"

MODEL_PATH = MODEL_DIR / "randomforestclassifier.joblib"

BASELINE_METRICS_PATH = REPORT_DIR / "model_metrics.csv"

MODEL_NAME = "RandomForestClassifier"

PREDICTION_THRESHOLD = 0.50


# ============================================================
# MODEL CREATION
# ============================================================

def create_random_forest():
    """Create the initial Random Forest classifier."""

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# ============================================================
# MODEL TRAINING
# ============================================================

def train_random_forest(model, X_train, y_train):
    """Train the model using historical training data only."""

    print("\n" + "=" * 70)
    print("RANDOM FOREST TRAINING")
    print("=" * 70)

    print(f"Training samples: {len(X_train):,}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Number of trees: {model.n_estimators}")

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    print(f"Training time: {training_time:.4f} seconds")
    print("Random Forest training: COMPLETED")

    return training_time


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_random_forest(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    training_time,
):
    """Evaluate training and validation performance."""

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
        REPORT_DIR / "random_forest_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("RANDOM FOREST PERFORMANCE")
    print("=" * 70)

    display_columns = [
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
        metrics_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return metrics_df


# ============================================================
# BASELINE COMPARISON
# ============================================================

def compare_with_baselines(random_forest_metrics):
    """Compare all three models without modifying baseline reports."""

    baseline_metrics = pd.read_csv(
        BASELINE_METRICS_PATH
    )

    combined_metrics = pd.concat(
        [
            baseline_metrics,
            random_forest_metrics,
        ],
        ignore_index=True,
    )

    validation_metrics = combined_metrics.loc[
        combined_metrics["Dataset"] == "Validation"
    ].copy()

    validation_metrics = validation_metrics.sort_values(
        "ROC_AUC",
        ascending=False,
    ).reset_index(drop=True)

    validation_metrics.to_csv(
        REPORT_DIR / "model_comparison_v1.csv",
        index=False,
    )

    comparison_columns = [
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
    print("VALIDATION MODEL COMPARISON")
    print("=" * 70)

    print(
        validation_metrics[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    logistic = validation_metrics.loc[
        validation_metrics["Model"] == "LogisticRegression"
    ].iloc[0]

    forest = validation_metrics.loc[
        validation_metrics["Model"] == MODEL_NAME
    ].iloc[0]

    improvement_columns = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
        "BrierScore",
    ]

    improvement_df = pd.DataFrame(
        {
            "Metric": improvement_columns,
            "LogisticRegression": [
                logistic[column]
                for column in improvement_columns
            ],
            "RandomForest": [
                forest[column]
                for column in improvement_columns
            ],
        }
    )

    improvement_df["Difference"] = (
        improvement_df["RandomForest"]
        - improvement_df["LogisticRegression"]
    )

    improvement_df.to_csv(
        REPORT_DIR / "random_forest_improvement.csv",
        index=False,
    )

    print("\nRandom Forest versus Logistic Regression:")

    print(
        improvement_df.round(4).to_string(index=False)
    )

    print(
        "\nPositive differences indicate higher scores, "
        "except for Brier score where lower is better."
    )

    return validation_metrics


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def analyze_feature_importance(model):
    """Extract impurity-based Random Forest feature importance."""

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

    importance_df["Rank"] = (
        importance_df.index + 1
    )

    importance_df.to_csv(
        REPORT_DIR / "random_forest_feature_importance.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("RANDOM FOREST FEATURE IMPORTANCE")
    print("=" * 70)

    print(
        importance_df.round(6).to_string(index=False)
    )

    return importance_df


# ============================================================
# GENERALIZATION ANALYSIS
# ============================================================

def analyze_generalization(metrics_df):
    """Measure training-validation performance differences."""

    training = metrics_df.loc[
        metrics_df["Dataset"] == "Training"
    ].iloc[0]

    validation = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ].iloc[0]

    metric_names = [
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
            "Metric": metric_names,
            "Training": [
                training[name]
                for name in metric_names
            ],
            "Validation": [
                validation[name]
                for name in metric_names
            ],
        }
    )

    gap_df["TrainingValidationGap"] = (
        gap_df["Training"] - gap_df["Validation"]
    )

    gap_df.to_csv(
        REPORT_DIR / "random_forest_generalization.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("GENERALIZATION ANALYSIS")
    print("=" * 70)

    print(
        gap_df.round(4).to_string(index=False)
    )

    return gap_df


# ============================================================
# VISUALIZATION UTILITIES
# ============================================================

def save_figure(fig, filename):
    """Save and close a Matplotlib figure."""

    fig.tight_layout()

    output_path = FIGURE_DIR / filename

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Figure saved: {filename}")


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(model, X_validation, y_validation):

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
        "Random Forest - Validation Confusion Matrix"
    )

    save_figure(
        fig,
        "random_forest_confusion_matrix.png",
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
        name="Random Forest",
        ax=ax,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random baseline",
    )

    ax.set_title("Random Forest - Validation ROC Curve")

    ax.legend()

    save_figure(
        fig,
        "random_forest_roc_curve.png",
    )


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

def plot_precision_recall_curve(
    model,
    X_validation,
    y_validation,
):

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_estimator(
        model,
        X_validation,
        y_validation,
        name="Random Forest",
        ax=ax,
    )

    ax.axhline(
        y=float(y_validation.mean()),
        linestyle="--",
        color="gray",
        label="Validation prevalence",
    )

    ax.set_title(
        "Random Forest - Precision-Recall Curve"
    )

    ax.legend()

    save_figure(
        fig,
        "random_forest_precision_recall.png",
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

    ax.set_title(
        "Random Forest - Customer Feature Importance"
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        "random_forest_feature_importance.png",
    )


# ============================================================
# MODEL COMPARISON VISUALIZATION
# ============================================================

def plot_model_comparison(validation_metrics):

    columns = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
    ]

    plot_df = validation_metrics.set_index(
        "Model"
    )[columns].T

    ax = plot_df.plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8,
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("Validation score")

    ax.set_title(
        "Customer Churn - Baseline and Random Forest Comparison"
    )

    ax.tick_params(axis="x", rotation=30)

    ax.legend(title="Model")

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "advanced_model_comparison_v1.png",
    )


# ============================================================
# GENERALIZATION VISUALIZATION
# ============================================================

def plot_generalization(gap_df):

    plot_df = gap_df.set_index("Metric")[
        ["Training", "Validation"]
    ]

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 6),
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("Score")

    ax.set_title(
        "Random Forest - Training vs Validation Performance"
    )

    ax.tick_params(axis="x", rotation=30)

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.get_figure(),
        "random_forest_generalization.png",
    )


# ============================================================
# MODEL PERSISTENCE
# ============================================================

def save_random_forest(model, X_validation):
    """Save the trained model and verify serialization."""

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    reloaded_model = joblib.load(MODEL_PATH)

    original_probabilities = model.predict_proba(
        X_validation
    )

    reloaded_probabilities = (
        reloaded_model.predict_proba(X_validation)
    )

    np.testing.assert_allclose(
        original_probabilities,
        reloaded_probabilities,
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
# MODEL VALIDATION
# ============================================================

def validate_random_forest(
    model,
    X_train,
    X_validation,
    y_validation,
    metrics_df,
    importance_df,
    comparison_df,
    reloaded_model,
):

    probabilities = model.predict_proba(
        X_validation
    )

    predictions = (
        probabilities[:, 1] >= PREDICTION_THRESHOLD
    ).astype(int)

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

        "Correct model feature count":
            model.n_features_in_ == 20,

        "Correct learned feature names":
            list(model.feature_names_in_) == ML_FEATURE_COLUMNS,

        "Correct number of fitted trees":
            len(model.estimators_) == 300,

        "Correct binary classes":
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

        "Finite feature importances":
            np.isfinite(importance_df["Importance"]).all(),

        "Nonnegative feature importances":
            (importance_df["Importance"] >= 0).all(),

        "Feature importances sum to one":
            np.isclose(importance_df["Importance"].sum(), 1),

        "Correct confusion matrix total":
            confusion_total == len(y_validation),

        "Valid validation ROC-AUC":
            0 <= validation["ROC_AUC"] <= 1,

        "Correct comparison model count":
            len(comparison_df) == 3
            and comparison_df["Model"].nunique() == 3,

        "Saved model exists":
            MODEL_PATH.is_file()
            and MODEL_PATH.stat().st_size > 0,

        "Reloaded model probabilities match":
            np.allclose(
                probabilities,
                reloaded_model.predict_proba(X_validation),
                rtol=0,
                atol=1e-12,
            ),
    }

    results = []

    print("\n" + "=" * 70)
    print("RANDOM FOREST VALIDATION CHECKS")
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
        REPORT_DIR / "random_forest_validation.csv",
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
            "Random Forest validation checks failed"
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
    print("CUSTOMER CHURN - RANDOM FOREST CLASSIFICATION")
    print("=" * 70)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = load_ml_datasets()

    model = create_random_forest()

    training_time = train_random_forest(
        model,
        X_train,
        y_train,
    )

    metrics_df = evaluate_random_forest(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        training_time,
    )

    comparison_df = compare_with_baselines(
        metrics_df
    )

    importance_df = analyze_feature_importance(
        model
    )

    gap_df = analyze_generalization(
        metrics_df
    )

    reloaded_model = save_random_forest(
        model,
        X_validation,
    )

    validate_random_forest(
        model,
        X_train,
        X_validation,
        y_validation,
        metrics_df,
        importance_df,
        comparison_df,
        reloaded_model,
    )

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

    plot_precision_recall_curve(
        model,
        X_validation,
        y_validation,
    )

    plot_feature_importance(
        importance_df
    )

    plot_model_comparison(
        comparison_df
    )

    plot_generalization(
        gap_df
    )

    elapsed_time = perf_counter() - start_time

    print("\n" + "=" * 70)
    print("RANDOM FOREST EXECUTION SUMMARY")
    print("=" * 70)

    print(f"Training snapshots: {len(X_train):,}")
    print(f"Validation snapshots: {len(X_validation):,}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Decision trees: {len(model.estimators_)}")
    print("New CSV reports: 6")
    print("New visualizations: 6")
    print("New trained models: 1")
    print("Final test dataset: NOT USED")
    print(f"Total execution time: {elapsed_time:.4f} seconds")
    print("Random Forest classification: COMPLETED")


if __name__ == "__main__":
    main()
