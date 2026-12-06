"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Baseline Models and Logistic Regression

Purpose:
    Train baseline and regularized Logistic Regression
    models using temporally separated customer snapshots.
"""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from src.churn.churn_config import RANDOM_STATE

from src.churn.dataset_builder import (
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    ML_FEATURE_COLUMNS,
    get_ml_inputs
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR = PROJECT_ROOT / "models" / "churn"

PREDICTION_THRESHOLD = 0.50

LOG_FEATURE_COLUMNS = [
    "Frequency",
    "Monetary",
    "AverageOrderValue",
    "TotalQuantity",
    "UniqueProducts",
    "PurchaseDays",
    "AveragePurchaseInterval",
    "PurchaseIntervalStd",
    "MaxPurchaseInterval",
    "AverageBasketSize",
    "OrderValueStd",
    "Recent30DayOrders",
    "Recent60DayOrders",
    "Recent30DayRevenue",
    "Recent60DayRevenue"
]

OTHER_FEATURE_COLUMNS = [
    feature
    for feature in ML_FEATURE_COLUMNS
    if feature not in LOG_FEATURE_COLUMNS
]


# ============================================================
# 2. LOAD MACHINE LEARNING DATA
# ============================================================

def load_ml_datasets():

    train_df = pd.read_parquet(
        TRAIN_DATA_PATH
    )

    validation_df = pd.read_parquet(
        VALIDATION_DATA_PATH
    )

    X_train, y_train = get_ml_inputs(
        train_df
    )

    X_validation, y_validation = get_ml_inputs(
        validation_df
    )

    assert X_train.columns.equals(
        X_validation.columns
    )

    assert X_train.shape[1] == 20

    assert np.isfinite(
        X_train.to_numpy(dtype=float)
    ).all()

    assert np.isfinite(
        X_validation.to_numpy(dtype=float)
    ).all()

    assert set(y_train.unique()) == {0, 1}

    assert set(y_validation.unique()) == {0, 1}

    assert (
        X_train[LOG_FEATURE_COLUMNS] >= 0
    ).all().all()

    assert (
        X_validation[LOG_FEATURE_COLUMNS] >= 0
    ).all().all()

    print("\nMACHINE LEARNING DATASETS")
    print("-" * 60)

    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")

    print(f"X_validation: {X_validation.shape}")
    print(f"y_validation: {y_validation.shape}")

    print(
        f"Training churn rate: "
        f"{y_train.mean():.2%}"
    )

    print(
        f"Validation churn rate: "
        f"{y_validation.mean():.2%}"
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ============================================================
# 3. PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor():

    log_pipeline = Pipeline([
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "log_scaled",
                log_pipeline,
                LOG_FEATURE_COLUMNS
            ),
            (
                "standard_scaled",
                StandardScaler(),
                OTHER_FEATURE_COLUMNS
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


# ============================================================
# 4. CREATE MACHINE LEARNING MODELS
# ============================================================

def create_models():

    dummy_model = DummyClassifier(
        strategy="prior",
        random_state=RANDOM_STATE
    )

    logistic_model = Pipeline([
        (
            "preprocessor",
            create_preprocessor()
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ])

    models = {
        "DummyClassifier": dummy_model,
        "LogisticRegression": logistic_model
    }

    return models


# ============================================================
# 5. TRAIN MODELS
# ============================================================

def train_models(models, X_train, y_train):

    training_times = {}

    print("\nMODEL TRAINING")
    print("-" * 60)

    for name, model in models.items():

        start = perf_counter()

        model.fit(
            X_train,
            y_train
        )

        elapsed = perf_counter() - start

        training_times[name] = elapsed

        print(f"{name}: Training completed")

        print(
            f"Training time: "
            f"{elapsed:.4f} seconds"
        )

    return training_times


# ============================================================
# 6. MODEL PERFORMANCE EVALUATION
# ============================================================

def evaluate_model(
    model,
    model_name,
    X,
    y,
    dataset_name
):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= PREDICTION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            y,
            probabilities
        )
    )

    metrics = {
        "Model": model_name,
        "Dataset": dataset_name,
        "Threshold": PREDICTION_THRESHOLD,

        "Accuracy":
            accuracy_score(y, predictions),

        "BalancedAccuracy":
            balanced_accuracy_score(
                y, predictions
            ),

        "Precision":
            precision_score(
                y, predictions,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y, predictions,
                zero_division=0
            ),

        "F1Score":
            f1_score(
                y, predictions,
                zero_division=0
            ),

        "ROC_AUC":
            roc_auc_score(
                y, probabilities
            ),

        "AveragePrecision":
            average_precision_score(
                y, probabilities
            ),

        "PR_AUC":
            auc(
                recall_curve,
                precision_curve
            ),

        "BrierScore":
            brier_score_loss(
                y, probabilities
            ),

        "TrueNegatives": int(tn),
        "FalsePositives": int(fp),
        "FalseNegatives": int(fn),
        "TruePositives": int(tp)
    }

    print(
        f"\n{model_name.upper()} "
        f"- {dataset_name.upper()}"
    )

    print("-" * 60)

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=[
                "Returning",
                "Churned"
            ],
            zero_division=0
        )
    )

    return metrics


# ============================================================
# 7. MODEL COEFFICIENT ANALYSIS
# ============================================================

def analyze_coefficients(logistic_model):

    preprocessor = logistic_model.named_steps[
        "preprocessor"
    ]

    classifier = logistic_model.named_steps[
        "classifier"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = classifier.coef_[0]

    coefficient_report = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients,
        "AbsoluteCoefficient":
            np.abs(coefficients),
        "OddsRatio":
            np.exp(coefficients)
    })

    coefficient_report = (
        coefficient_report.sort_values(
            "AbsoluteCoefficient",
            ascending=False
        )
    )

    coefficient_report.to_csv(
        REPORT_DIR / "logistic_coefficients.csv",
        index=False
    )

    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print("-" * 60)

    print(
        coefficient_report.round(4)
        .to_string(index=False)
    )

    return coefficient_report


# ============================================================
# 8. VISUALIZATION UTILITIES
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved: {filename}")


def plot_confusion_matrices(
    models,
    X_validation,
    y_validation
):

    for name, model in models.items():

        probabilities = (
            model.predict_proba(
                X_validation
            )[:, 1]
        )

        predictions = (
            probabilities >= PREDICTION_THRESHOLD
        ).astype(int)

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        ConfusionMatrixDisplay.from_predictions(
            y_validation,
            predictions,
            labels=[0, 1],
            display_labels=[
                "Returning",
                "Churned"
            ],
            cmap="Blues",
            ax=ax
        )

        ax.set_title(
            f"{name}: Validation Confusion Matrix"
        )

        save_figure(
            fig,
            f"{name.lower()}_confusion_matrix.png"
        )


def plot_roc_curves(
    models,
    X_validation,
    y_validation
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for name, model in models.items():

        RocCurveDisplay.from_predictions(
            y_validation,
            model.predict_proba(
                X_validation
            )[:, 1],
            name=name,
            ax=ax
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random ranking"
    )

    ax.set_title(
        "Validation ROC Curve Comparison"
    )

    ax.legend()

    save_figure(
        fig,
        "model_roc_comparison.png"
    )


def plot_precision_recall_curves(
    models,
    X_validation,
    y_validation
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for name, model in models.items():

        PrecisionRecallDisplay.from_predictions(
            y_validation,
            model.predict_proba(
                X_validation
            )[:, 1],
            name=name,
            ax=ax
        )

    ax.axhline(
        y_validation.mean(),
        linestyle="--",
        label="Validation prevalence"
    )

    ax.set_title(
        "Validation Precision-Recall Comparison"
    )

    ax.legend()

    save_figure(
        fig,
        "model_precision_recall_comparison.png"
    )


def plot_coefficients(coefficient_report):

    data = coefficient_report.sort_values(
        "Coefficient"
    )

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    ax.barh(
        data["Feature"],
        data["Coefficient"]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Coefficient in Transformed Feature Space"
    )

    ax.set_title(
        "Logistic Regression Coefficients"
    )

    save_figure(
        fig,
        "logistic_coefficients.png"
    )


def plot_model_comparison(metrics_df):

    validation_metrics = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ]

    comparison = validation_metrics.set_index(
        "Model"
    )[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1Score",
            "ROC_AUC",
            "AveragePrecision"
        ]
    ].T

    ax = comparison.plot(
        kind="bar",
        figsize=(11, 6),
        rot=20
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("Score")

    ax.set_title(
        "Validation Model Performance Comparison"
    )

    save_figure(
        ax.get_figure(),
        "model_performance_comparison.png"
    )


# ============================================================
# 9. SAVE AND VERIFY TRAINED MODELS
# ============================================================

def save_models(models, X_validation):

    results = []

    for name, model in models.items():

        model_path = (
            MODEL_DIR / f"{name.lower()}.joblib"
        )

        joblib.dump(
            model,
            model_path,
            compress=3
        )

        loaded_model = joblib.load(
            model_path
        )

        original_probabilities = (
            model.predict_proba(X_validation)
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
            atol=1e-12
        )

        np.testing.assert_array_equal(
            model.predict(X_validation),
            loaded_model.predict(X_validation)
        )

        size_kib = (
            model_path.stat().st_size / 1024
        )

        results.append({
            "Model": name,
            "Filename": model_path.name,
            "SizeKiB": size_kib,
            "ScikitLearnVersion":
                sklearn.__version__,
            "JoblibVersion":
                joblib.__version__,
            "Threshold":
                PREDICTION_THRESHOLD,
            "Verification": "PASSED"
        })

        print(
            f"{name}: Saved and reloaded successfully"
        )

        print(
            f"Model size: {size_kib:.2f} KiB"
        )

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "model_persistence.csv",
        index=False
    )


# ============================================================
# 10. VERIFY MODEL INTEGRITY
# ============================================================

def validate_models(
    models,
    X_train,
    X_validation,
    y_validation,
    metrics_df
):

    checks = {}

    logistic_model = models[
        "LogisticRegression"
    ]

    preprocessor = logistic_model.named_steps[
        "preprocessor"
    ]

    classifier = logistic_model.named_steps[
        "classifier"
    ]

    transformed_train = (
        preprocessor.transform(X_train)
    )

    transformed_validation = (
        preprocessor.transform(X_validation)
    )

    checks["Correct training feature shape"] = (
        transformed_train.shape == X_train.shape
    )

    checks["Correct validation feature shape"] = (
        transformed_validation.shape
        == X_validation.shape
    )

    checks["Finite transformed training values"] = (
        np.isfinite(transformed_train).all()
    )

    checks["Finite transformed validation values"] = (
        np.isfinite(transformed_validation).all()
    )

    checks["Correct coefficient count"] = (
        classifier.coef_.shape == (1, 20)
    )

    checks["Finite model coefficients"] = (
        np.isfinite(classifier.coef_).all()
    )

    checks["Correct transformed feature names"] = (
        set(preprocessor.get_feature_names_out())
        == set(ML_FEATURE_COLUMNS)
    )

    checks["Model converged before iteration limit"] = (
        classifier.n_iter_.max()
        < classifier.max_iter
    )

    for name, model in models.items():

        probabilities = model.predict_proba(
            X_validation
        )

        checks[f"{name}: Probability shape"] = (
            probabilities.shape
            == (len(X_validation), 2)
        )

        checks[f"{name}: Valid probabilities"] = (
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities <= 1).all()
        )

        checks[f"{name}: Probability sums"] = (
            np.allclose(
                probabilities.sum(axis=1),
                1
            )
        )

        checks[f"{name}: Valid predictions"] = (
            np.isin(
                model.predict(X_validation),
                [0, 1]
            ).all()
        )

        row = metrics_df.loc[
            (metrics_df["Model"] == name)
            & (
                metrics_df["Dataset"]
                == "Validation"
            )
        ].iloc[0]

        checks[f"{name}: Confusion matrix total"] = (
            row["TrueNegatives"]
            + row["FalsePositives"]
            + row["FalseNegatives"]
            + row["TruePositives"]
            == len(y_validation)
        )

    checks["Four evaluation records available"] = (
        len(metrics_df) == 4
    )

    metric_columns = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1Score",
        "ROC_AUC",
        "AveragePrecision",
        "PR_AUC",
        "BrierScore"
    ]

    checks["Evaluation metrics within bounds"] = (
        metrics_df[metric_columns]
        .ge(0).all().all()
        and metrics_df[metric_columns]
        .le(1 + 1e-12).all().all()
    )

    results = pd.DataFrame([
        {
            "Check": name,
            "Status":
                "PASSED" if passed else "FAILED"
        }
        for name, passed in checks.items()
    ])

    results.to_csv(
        REPORT_DIR / "model_validation.csv",
        index=False
    )

    print("\nMODEL INTEGRITY VALIDATION")
    print("-" * 60)

    print(
        results.to_string(index=False)
    )

    passed = int(
        results["Status"].eq("PASSED").sum()
    )

    failed = len(results) - passed

    print(f"\nTotal checks: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed:

        raise ValueError(
            "Model integrity validation failed"
        )

    print("\nAll model integrity checks: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    start_time = perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("BASELINE MODELS AND LOGISTIC REGRESSION")
    print("=" * 60)

    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_ml_datasets()

    models = create_models()

    training_times = train_models(
        models,
        X_train,
        y_train
    )

    results = []

    for name, model in models.items():

        results.append(
            evaluate_model(
                model,
                name,
                X_train,
                y_train,
                "Training"
            )
        )

        results.append(
            evaluate_model(
                model,
                name,
                X_validation,
                y_validation,
                "Validation"
            )
        )

    metrics_df = pd.DataFrame(results)

    metrics_df["TrainingTimeSeconds"] = (
        metrics_df["Model"].map(training_times)
    )

    metrics_df.to_csv(
        REPORT_DIR / "model_metrics.csv",
        index=False
    )

    coefficient_report = analyze_coefficients(
        models["LogisticRegression"]
    )

    validate_models(
        models,
        X_train,
        X_validation,
        y_validation,
        metrics_df
    )

    print("\nGENERATING MODEL VISUALIZATIONS")
    print("-" * 60)

    plot_confusion_matrices(
        models,
        X_validation,
        y_validation
    )

    plot_roc_curves(
        models,
        X_validation,
        y_validation
    )

    plot_precision_recall_curves(
        models,
        X_validation,
        y_validation
    )

    plot_coefficients(
        coefficient_report
    )

    plot_model_comparison(
        metrics_df
    )

    print("\nMODEL PERSISTENCE")
    print("-" * 60)

    save_models(
        models,
        X_validation
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL TRAINING SUMMARY")
    print("=" * 60)

    validation_results = metrics_df.loc[
        metrics_df["Dataset"] == "Validation"
    ]

    print(
        validation_results[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1Score",
                "ROC_AUC",
                "AveragePrecision"
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nModels trained: {len(models)}")

    print(
        f"ML features: "
        f"{len(ML_FEATURE_COLUMNS)}"
    )

    print(
        f"CSV reports available: "
        f"{len(list(REPORT_DIR.glob('*.csv')))}"
    )

    print(
        f"PNG figures available: "
        f"{len(list(FIGURE_DIR.glob('*.png')))}"
    )

    print(
        f"Saved models: "
        f"{len(list(MODEL_DIR.glob('*.joblib')))}"
    )

    print(
        f"Total execution time: "
        f"{perf_counter() - start_time:.2f} seconds"
    )

    print("\nTest dataset remains reserved.")

    print(
        "\nBaseline model training completed successfully!"
    )


if __name__ == "__main__":

    main()