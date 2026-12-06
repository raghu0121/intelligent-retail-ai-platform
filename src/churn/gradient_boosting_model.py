
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    log_loss,
    roc_curve,
    precision_recall_curve,
)

from src.churn.churn_config import RANDOM_STATE

from src.churn.dataset_builder import (
    ML_FEATURE_COLUMNS,
)

from src.churn.baseline_models import (
    load_ml_datasets,
    evaluate_model,
)


# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR = PROJECT_ROOT / "models" / "churn"

MODEL_PATH = MODEL_DIR / "gradientboostingclassifier.joblib"

MODEL_NAME = "GradientBoostingClassifier"

PREDICTION_THRESHOLD = 0.50

N_ESTIMATORS = 200

LEARNING_RATE = 0.05

MAX_DEPTH = 3

MIN_SAMPLES_SPLIT = 40

MIN_SAMPLES_LEAF = 20

SUBSAMPLE = 0.8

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
# CREATE OUTPUT DIRECTORIES
# ==========================================================

def create_output_directories():

    for directory in [
        REPORT_DIR,
        FIGURE_DIR,
        MODEL_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# ==========================================================
# CREATE GRADIENT BOOSTING MODEL
# ==========================================================

def create_gradient_boosting_model():

    return GradientBoostingClassifier(
        loss="log_loss",
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        subsample=SUBSAMPLE,
        random_state=RANDOM_STATE,
    )


# ==========================================================
# TRAIN MODEL
# ==========================================================

def train_gradient_boosting_model(
    X_train,
    y_train,
):

    print("\n" + "=" * 70)
    print("GRADIENT BOOSTING TRAINING")
    print("=" * 70)

    model = create_gradient_boosting_model()

    start_time = perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    training_time = (
        perf_counter() - start_time
    )

    print(
        f"Training samples: "
        f"{len(X_train):,}"
    )

    print(
        f"Input features: "
        f"{X_train.shape[1]}"
    )

    print(
        f"Boosting stages: "
        f"{model.n_estimators_}"
    )

    print(
        f"Learning rate: "
        f"{model.learning_rate}"
    )

    print(
        f"Training time: "
        f"{training_time:.4f} seconds"
    )

    print(
        "Gradient Boosting training: "
        "COMPLETED"
    )

    return model, training_time


# ==========================================================
# EVALUATE MODEL
# ==========================================================

def evaluate_gradient_boosting(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    training_time,
):

    results = []

    datasets = [
        (
            "Training",
            X_train,
            y_train,
        ),
        (
            "Validation",
            X_validation,
            y_validation,
        ),
    ]

    for dataset_name, X, y in datasets:

        metrics = evaluate_model(
            model,
            MODEL_NAME,
            X,
            y,
            dataset_name,
        )

        metrics["TrainingTimeSeconds"] = (
            training_time
        )

        results.append(metrics)

        probabilities = (
            model.predict_proba(X)[:, 1]
        )

        predictions = (
            probabilities
            >= PREDICTION_THRESHOLD
        ).astype(int)

        print("\n" + "=" * 70)

        print(
            f"GRADIENT BOOSTING - "
            f"{dataset_name.upper()}"
        )

        print("=" * 70)

        for name, value in metrics.items():

            if isinstance(
                value,
                (float, np.floating),
            ):

                print(
                    f"{name}: {value:.4f}"
                )

            else:

                print(
                    f"{name}: {value}"
                )

        print("\nCLASSIFICATION REPORT")

        print(
            classification_report(
                y,
                predictions,
                labels=[0, 1],
                target_names=[
                    "Returning",
                    "Churned",
                ],
                zero_division=0,
            )
        )

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        REPORT_DIR
        / "gradient_boosting_metrics.csv",
        index=False,
    )

    return metrics_df


# ==========================================================
# FIVE-MODEL COMPARISON
# ==========================================================

def compare_models(metrics_df):

    previous_comparison = pd.read_csv(
        REPORT_DIR
        / "model_comparison_v2.csv"
    )

    gradient_validation = metrics_df.loc[
        metrics_df["Dataset"]
        == "Validation"
    ].copy()

    comparison = pd.concat(
        [
            previous_comparison,
            gradient_validation,
        ],
        ignore_index=True,
    )

    comparison = (
        comparison.sort_values(
            "ROC_AUC",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    comparison.to_csv(
        REPORT_DIR
        / "model_comparison_v3.csv",
        index=False,
    )

    print("\n" + "=" * 70)

    print(
        "FIVE-MODEL VALIDATION COMPARISON"
    )

    print("=" * 70)

    print(
        comparison[
            [
                "Model",
                *PERFORMANCE_COLUMNS,
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nHighest observed validation "
        "ROC-AUC:",
        comparison.iloc[0]["Model"],
    )

    return comparison


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

def analyze_feature_importance(model):

    importance_df = pd.DataFrame(
        {
            "Feature": ML_FEATURE_COLUMNS,
            "Importance": (
                model.feature_importances_
            ),
        }
    )

    importance_df = (
        importance_df.sort_values(
            "Importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance_df["Rank"] = (
        np.arange(
            1,
            len(importance_df) + 1,
        )
    )

    importance_df.to_csv(
        REPORT_DIR
        / "gradient_boosting_feature_importance.csv",
        index=False,
    )

    print("\n" + "=" * 70)

    print(
        "GRADIENT BOOSTING FEATURE IMPORTANCE"
    )

    print("=" * 70)

    print(
        importance_df.round(6)
        .to_string(index=False)
    )

    return importance_df


# ==========================================================
# STAGED LEARNING ANALYSIS
# ==========================================================

def analyze_learning_stages(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    from sklearn.metrics import (
        roc_auc_score,
    )

    results = []

    training_stages = (
        model.staged_predict_proba(
            X_train
        )
    )

    validation_stages = (
        model.staged_predict_proba(
            X_validation
        )
    )

    for stage, (
        train_proba,
        validation_proba,
    ) in enumerate(
        zip(
            training_stages,
            validation_stages,
        ),
        start=1,
    ):

        results.append(
            {
                "Stage": stage,

                "TrainingLogLoss": log_loss(
                    y_train,
                    train_proba,
                    labels=[0, 1],
                ),

                "ValidationLogLoss": log_loss(
                    y_validation,
                    validation_proba,
                    labels=[0, 1],
                ),

                "TrainingROC_AUC": (
                    roc_auc_score(
                        y_train,
                        train_proba[:, 1],
                    )
                ),

                "ValidationROC_AUC": (
                    roc_auc_score(
                        y_validation,
                        validation_proba[:, 1],
                    )
                ),
            }
        )

    learning_df = pd.DataFrame(results)

    learning_df.to_csv(
        REPORT_DIR
        / "gradient_boosting_learning_stages.csv",
        index=False,
    )

    best_loss_stage = learning_df.loc[
        learning_df[
            "ValidationLogLoss"
        ].idxmin()
    ]

    best_auc_stage = learning_df.loc[
        learning_df[
            "ValidationROC_AUC"
        ].idxmax()
    ]

    print("\n" + "=" * 70)

    print(
        "GRADIENT BOOSTING LEARNING STAGES"
    )

    print("=" * 70)

    print(
        "Lowest observed validation "
        "log loss:"
    )

    print(
        best_loss_stage.round(6)
        .to_string()
    )

    print(
        "\nHighest observed validation "
        "ROC-AUC:"
    )

    print(
        best_auc_stage.round(6)
        .to_string()
    )

    print("\nFINAL BOOSTING STAGE")

    print(
        learning_df.iloc[-1]
        .round(6)
        .to_string()
    )

    print(
        "\nNote: Stage analysis is "
        "diagnostic only. The saved model "
        "retains all configured stages."
    )

    return learning_df


# ==========================================================
# GENERALIZATION ANALYSIS
# ==========================================================

def analyze_generalization(metrics_df):

    training = metrics_df.loc[
        metrics_df["Dataset"]
        == "Training"
    ].iloc[0]

    validation = metrics_df.loc[
        metrics_df["Dataset"]
        == "Validation"
    ].iloc[0]

    results = []

    for metric in PERFORMANCE_COLUMNS:

        if metric == "BrierScore":

            continue

        results.append(
            {
                "Metric": metric,

                "Training": (
                    training[metric]
                ),

                "Validation": (
                    validation[metric]
                ),

                "TrainingValidationGap": (
                    training[metric]
                    - validation[metric]
                ),
            }
        )

    generalization_df = pd.DataFrame(
        results
    )

    generalization_df.to_csv(
        REPORT_DIR
        / "gradient_boosting_generalization.csv",
        index=False,
    )

    print("\n" + "=" * 70)

    print("GENERALIZATION ANALYSIS")

    print("=" * 70)

    print(
        generalization_df.round(4)
        .to_string(index=False)
    )

    return generalization_df


# ==========================================================
# SAVE MODEL
# ==========================================================

def save_gradient_boosting_model(
    model,
    X_validation,
):

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    loaded_model = joblib.load(
        MODEL_PATH
    )

    original_probabilities = (
        model.predict_proba(
            X_validation
        )
    )

    loaded_probabilities = (
        loaded_model.predict_proba(
            X_validation
        )
    )

    np.testing.assert_allclose(
        original_probabilities,
        loaded_probabilities,
        rtol=0,
        atol=1e-12,
    )

    print(
        f"\nModel saved: {MODEL_PATH}"
    )

    print(
        f"Model size: "
        f"{MODEL_PATH.stat().st_size / 1024:.2f}"
        f" KiB"
    )

    print(
        "Model persistence verification: "
        "PASSED"
    )

    return loaded_model


# ==========================================================
# VALIDATION CHECKS
# ==========================================================

def validate_gradient_boosting(
    model,
    loaded_model,
    X_train,
    X_validation,
    y_validation,
    metrics_df,
    comparison,
    importance_df,
    learning_df,
):

    probabilities = (
        model.predict_proba(
            X_validation
        )
    )

    predictions = (
        probabilities[:, 1]
        >= PREDICTION_THRESHOLD
    ).astype(int)

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    )

    validation_metrics = (
        metrics_df.loc[
            metrics_df["Dataset"]
            == "Validation"
        ].iloc[0]
    )

    expected_models = {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForestClassifier",
        "DecisionTreeClassifier",
        MODEL_NAME,
    }

    fitted_trees = [
        tree
        for stage in model.estimators_
        for tree in stage
    ]

    checks = {

        "Correct training feature count":
            X_train.shape[1] == 20,

        "Correct validation feature count":
            X_validation.shape[1] == 20,

        "Correct training feature order":
            list(X_train.columns)
            == ML_FEATURE_COLUMNS,

        "Correct validation feature order":
            list(X_validation.columns)
            == ML_FEATURE_COLUMNS,

        "Correct model feature count":
            model.n_features_in_ == 20,

        "Correct learned feature names":
            list(model.feature_names_in_)
            == ML_FEATURE_COLUMNS,

        "Correct boosting stage count":
            model.n_estimators_
            == N_ESTIMATORS,

        "Correct fitted tree count":
            len(fitted_trees)
            == N_ESTIMATORS,

        "Maximum tree depth respected":
            all(
                tree.get_depth()
                <= MAX_DEPTH
                for tree in fitted_trees
            ),

        "Correct binary classes":
            np.array_equal(
                model.classes_,
                [0, 1],
            ),

        "Correct probability dimensions":
            probabilities.shape
            == (len(X_validation), 2),

        "Finite probabilities":
            np.isfinite(
                probabilities
            ).all(),

        "Valid probability range":
            (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all(),

        "Probability rows sum to one":
            np.allclose(
                probabilities.sum(axis=1),
                1,
            ),

        "Valid binary predictions":
            np.isin(
                predictions,
                [0, 1],
            ).all(),

        "Correct feature importance count":
            len(importance_df) == 20,

        "Finite feature importance":
            np.isfinite(
                importance_df["Importance"]
            ).all(),

        "Nonnegative feature importance":
            (
                importance_df["Importance"]
                >= 0
            ).all(),

        "Feature importance normalization":
            np.isclose(
                importance_df[
                    "Importance"
                ].sum(),
                1,
            ),

        "Correct confusion matrix total":
            matrix.sum()
            == len(y_validation),

        "Valid validation ROC-AUC":
            0 <= validation_metrics[
                "ROC_AUC"
            ] <= 1,

        "Correct five-model comparison":
            len(comparison) == 5
            and set(comparison["Model"])
            == expected_models,

        "Correct learning stage count":
            len(learning_df)
            == N_ESTIMATORS,

        "Correct stage sequence":
            np.array_equal(
                learning_df["Stage"],
                np.arange(
                    1,
                    N_ESTIMATORS + 1,
                ),
            ),

        "Finite learning stage metrics":
            np.isfinite(
                learning_df.to_numpy()
            ).all(),

        "Nonnegative log loss":
            (
                learning_df[
                    [
                        "TrainingLogLoss",
                        "ValidationLogLoss",
                    ]
                ] >= 0
            ).all().all(),

        "Final stage ROC-AUC matches":
            np.isclose(
                learning_df.iloc[-1][
                    "ValidationROC_AUC"
                ],
                validation_metrics[
                    "ROC_AUC"
                ],
            ),

        "Saved model exists":
            MODEL_PATH.is_file(),

        "Reloaded probabilities match":
            np.allclose(
                probabilities,
                loaded_model.predict_proba(
                    X_validation
                ),
                rtol=0,
                atol=1e-12,
            ),
    }

    results = []

    print("\n" + "=" * 70)

    print(
        "GRADIENT BOOSTING VALIDATION CHECKS"
    )

    print("=" * 70)

    for name, passed in checks.items():

        status = (
            "PASSED"
            if passed
            else "FAILED"
        )

        print(
            f"{status}: {name}"
        )

        results.append(
            {
                "Check": name,
                "Status": status,
            }
        )

    validation_df = pd.DataFrame(
        results
    )

    validation_df.to_csv(
        REPORT_DIR
        / "gradient_boosting_validation.csv",
        index=False,
    )

    passed_count = sum(
        bool(value)
        for value in checks.values()
    )

    print(
        f"\nValidation checks passed: "
        f"{passed_count}/{len(checks)}"
    )

    if not all(checks.values()):

        raise ValueError(
            "Gradient Boosting "
            "validation failed."
        )

    return validation_df


# ==========================================================
# FIGURE STORAGE
# ==========================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Figure saved: {filename}"
    )


# ==========================================================
# PLOT LEARNING STAGES
# ==========================================================

def plot_learning_stages(learning_df):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        learning_df["Stage"],
        learning_df["TrainingLogLoss"],
        label="Training",
    )

    ax.plot(
        learning_df["Stage"],
        learning_df["ValidationLogLoss"],
        label="Validation",
    )

    ax.set_title(
        "Gradient Boosting Learning Curve"
        " - Log Loss"
    )

    ax.set_xlabel("Boosting Stage")

    ax.set_ylabel("Log Loss")

    ax.legend()

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "gradient_boosting_learning_loss.png",
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        learning_df["Stage"],
        learning_df["TrainingROC_AUC"],
        label="Training",
    )

    ax.plot(
        learning_df["Stage"],
        learning_df["ValidationROC_AUC"],
        label="Validation",
    )

    ax.set_title(
        "Gradient Boosting Learning Curve"
        " - ROC-AUC"
    )

    ax.set_xlabel("Boosting Stage")

    ax.set_ylabel("ROC-AUC")

    ax.set_ylim(0.5, 1.0)

    ax.legend()

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "gradient_boosting_learning_auc.png",
    )


# ==========================================================
# PLOT FEATURE IMPORTANCE
# ==========================================================

def plot_feature_importance(importance_df):

    plot_df = importance_df.sort_values(
        "Importance"
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(
        plot_df["Feature"],
        plot_df["Importance"],
    )

    ax.set_title(
        "Gradient Boosting Feature Importance"
    )

    ax.set_xlabel(
        "Impurity-Based Importance"
    )

    save_figure(
        fig,
        "gradient_boosting_feature_importance.png",
    )


# ==========================================================
# PLOT CONFUSION MATRIX
# ==========================================================

def plot_confusion_matrix(
    model,
    X_validation,
    y_validation,
):

    probabilities = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )

    predictions = (
        probabilities
        >= PREDICTION_THRESHOLD
    ).astype(int)

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(
        image,
        ax=ax,
    )

    labels = [
        "Returning",
        "Churned",
    ]

    ax.set_xticks(
        [0, 1],
        labels=labels,
    )

    ax.set_yticks(
        [0, 1],
        labels=labels,
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}",
                ha="center",
                va="center",
                fontsize=16,
                color=(
                    "white"
                    if matrix[i, j]
                    > matrix.max() / 2
                    else "black"
                ),
            )

    ax.set_title(
        "Gradient Boosting Confusion Matrix"
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    save_figure(
        fig,
        "gradient_boosting_confusion_matrix.png",
    )


# ==========================================================
# PLOT ROC AND PRECISION-RECALL CURVES
# ==========================================================

def plot_probability_curves(
    model,
    X_validation,
    y_validation,
    metrics_df,
):

    probabilities = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )

    validation_metrics = (
        metrics_df.loc[
            metrics_df["Dataset"]
            == "Validation"
        ].iloc[0]
    )

    fpr, tpr, _ = roc_curve(
        y_validation,
        probabilities,
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        fpr,
        tpr,
        label=(
            f"Gradient Boosting "
            f"(AUC = "
            f"{validation_metrics['ROC_AUC']:.4f})"
        ),
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random ranking",
    )

    ax.set_title(
        "Gradient Boosting ROC Curve"
    )

    ax.set_xlabel(
        "False Positive Rate"
    )

    ax.set_ylabel(
        "True Positive Rate"
    )

    ax.legend()

    save_figure(
        fig,
        "gradient_boosting_roc_curve.png",
    )

    precision, recall, _ = (
        precision_recall_curve(
            y_validation,
            probabilities,
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        recall,
        precision,
        label=(
            f"Gradient Boosting "
            f"(AP = "
            f"{validation_metrics['AveragePrecision']:.4f})"
        ),
    )

    ax.axhline(
        y_validation.mean(),
        linestyle="--",
        label="Validation churn prevalence",
    )

    ax.set_title(
        "Gradient Boosting Precision-Recall Curve"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.legend()

    save_figure(
        fig,
        "gradient_boosting_precision_recall.png",
    )


# ==========================================================
# PLOT FIVE-MODEL COMPARISON
# ==========================================================

def plot_model_comparison(comparison):

    columns = [
        "ROC_AUC",
        "AveragePrecision",
        "F1Score",
        "BalancedAccuracy",
    ]

    plot_df = comparison.set_index(
        "Model"
    )[columns]

    ax = plot_df.plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8,
    )

    ax.set_title(
        "Five-Model Validation Comparison"
    )

    ax.set_ylabel("Score")

    ax.set_xlabel("Model")

    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    ax.legend(
        loc="upper right"
    )

    save_figure(
        ax.get_figure(),
        "advanced_model_comparison_v3.png",
    )


# ==========================================================
# PLOT GENERALIZATION
# ==========================================================

def plot_generalization(
    generalization_df,
):

    plot_df = (
        generalization_df.set_index(
            "Metric"
        )[
            [
                "Training",
                "Validation",
            ]
        ]
    )

    ax = plot_df.plot(
        kind="bar",
        figsize=(11, 6),
    )

    ax.set_title(
        "Gradient Boosting Generalization"
    )

    ax.set_ylabel("Score")

    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=25,
    )

    save_figure(
        ax.get_figure(),
        "gradient_boosting_generalization.png",
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    total_start = perf_counter()

    create_output_directories()

    print("=" * 70)

    print(
        "CUSTOMER CHURN - "
        "GRADIENT BOOSTING CLASSIFICATION"
    )

    print("=" * 70)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = load_ml_datasets()

    print(
        f"\nX_train: {X_train.shape}"
    )

    print(
        f"X_validation: "
        f"{X_validation.shape}"
    )

    model, training_time = (
        train_gradient_boosting_model(
            X_train,
            y_train,
        )
    )

    metrics_df = (
        evaluate_gradient_boosting(
            model,
            X_train,
            y_train,
            X_validation,
            y_validation,
            training_time,
        )
    )

    comparison = compare_models(
        metrics_df
    )

    importance_df = (
        analyze_feature_importance(
            model
        )
    )

    learning_df = (
        analyze_learning_stages(
            model,
            X_train,
            y_train,
            X_validation,
            y_validation,
        )
    )

    generalization_df = (
        analyze_generalization(
            metrics_df
        )
    )

    loaded_model = (
        save_gradient_boosting_model(
            model,
            X_validation,
        )
    )

    validate_gradient_boosting(
        model,
        loaded_model,
        X_train,
        X_validation,
        y_validation,
        metrics_df,
        comparison,
        importance_df,
        learning_df,
    )

    plot_learning_stages(
        learning_df
    )

    plot_feature_importance(
        importance_df
    )

    plot_confusion_matrix(
        model,
        X_validation,
        y_validation,
    )

    plot_probability_curves(
        model,
        X_validation,
        y_validation,
        metrics_df,
    )

    plot_model_comparison(
        comparison
    )

    plot_generalization(
        generalization_df
    )

    total_time = (
        perf_counter() - total_start
    )

    print("\n" + "=" * 70)

    print(
        "GRADIENT BOOSTING EXECUTION SUMMARY"
    )

    print("=" * 70)

    print(
        f"Training snapshots: "
        f"{len(X_train):,}"
    )

    print(
        f"Validation snapshots: "
        f"{len(X_validation):,}"
    )

    print(
        f"Input features: "
        f"{X_train.shape[1]}"
    )

    print(
        f"Boosting stages: "
        f"{model.n_estimators_}"
    )

    print("New CSV reports: 6")

    print("New visualizations: 8")

    print("New trained models: 1")

    print("Final test dataset: NOT USED")

    print(
        f"Total execution time: "
        f"{total_time:.4f} seconds"
    )

    print(
        "Gradient Boosting classification: "
        "COMPLETED"
    )


if __name__ == "__main__":

    main()
