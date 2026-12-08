
"""Global XGBoost Regression demand forecasting."""

import gc

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from src.forecasting.ml_utils import (
    SUPPORTED_FREQUENCIES,
    load_ml_partition,
    extract_ml_inputs,
    validate_ml_partitions,
    create_ml_predictions,
    validate_ml_predictions,
    evaluate_ml_model,
    get_ml_training_scales,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

N_JOBS = 2

SUBSAMPLE = 0.8

COLSAMPLE_BYTREE = 0.8

REG_ALPHA = 0.1

REG_LAMBDA = 1.0

MAX_BIN = 128

XGB_CONFIGURATIONS = [
    {
        "Model": "XGB_Small",
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
    },
    {
        "Model": "XGB_Medium",
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
    },
    {
        "Model": "XGB_Deep",
        "n_estimators": 200,
        "max_depth": 7,
        "learning_rate": 0.05,
    },
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "forecasting"
)


# ==========================================================
# MODEL CONSTRUCTION
# ==========================================================


def build_xgboost_model(configuration):
    """Construct a resource-controlled XGBoost regressor."""

    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        booster="gbtree",
        tree_method="hist",
        device="cpu",
        n_estimators=configuration["n_estimators"],
        max_depth=configuration["max_depth"],
        learning_rate=configuration["learning_rate"],
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        max_bin=MAX_BIN,
        min_child_weight=5,
        importance_type="gain",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=1,
    )


# ==========================================================
# FITTED MODEL VALIDATION
# ==========================================================


def validate_xgboost_model(
    model,
    configuration,
    feature_count=29,
):
    """Verify fitted model structure and configuration."""

    importance = model.feature_importances_

    booster = model.get_booster()

    parameters = model.get_params()

    checks = {
        "Correct feature count":
            model.n_features_in_ == feature_count,

        "Correct booster feature count":
            booster.num_features() == feature_count,

        "Correct boosting rounds":
            booster.num_boosted_rounds()
            == configuration["n_estimators"],

        "Correct estimator configuration":
            parameters["n_estimators"]
            == configuration["n_estimators"],

        "Correct maximum depth":
            parameters["max_depth"]
            == configuration["max_depth"],

        "Correct learning rate":
            parameters["learning_rate"]
            == configuration["learning_rate"],

        "Correct importance count":
            len(importance) == feature_count,

        "Finite importance values":
            np.isfinite(importance).all(),

        "Nonnegative importance values":
            (importance >= 0).all(),

        "Valid importance sum":
            np.isclose(importance.sum(), 1)
            or np.isclose(importance.sum(), 0),

        "Histogram construction enabled":
            parameters["tree_method"] == "hist",

        "Correct row subsampling":
            parameters["subsample"] == SUBSAMPLE,

        "Correct feature subsampling":
            parameters["colsample_bytree"]
            == COLSAMPLE_BYTREE,

        "Correct random state":
            parameters["random_state"] == RANDOM_STATE,

        "Controlled parallel workers":
            parameters["n_jobs"] == N_JOBS,

        "Correct regularization":
            parameters["reg_alpha"] == REG_ALPHA
            and parameters["reg_lambda"] == REG_LAMBDA,
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"XGBoost validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def validate_xgboost_algorithm():
    """Verify nonlinear learning and repeatability."""

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    X = rng.uniform(
        -5,
        5,
        size=(2000, 3),
    ).astype(np.float32)

    y = (
        X[:, 0] ** 2
        + 2 * np.abs(X[:, 1])
        + 5
    ).astype(np.float64)

    configuration = {
        "Model": "XGB_Synthetic",
        "n_estimators": 80,
        "max_depth": 4,
        "learning_rate": 0.1,
    }

    first = build_xgboost_model(
        configuration
    )

    second = build_xgboost_model(
        configuration
    )

    first.fit(X, y)

    second.fit(X, y)

    predicted = first.predict(X)

    repeated = second.predict(X)

    constant_model = build_xgboost_model(
        configuration
    )

    constant_model.fit(
        X,
        np.full(len(X), 10.0),
    )

    constant_predictions = (
        constant_model.predict(X)
    )

    zero_model = build_xgboost_model(
        configuration
    )

    zero_model.fit(
        X,
        np.zeros(len(X)),
    )

    zero_predictions = zero_model.predict(X)

    baseline = np.full(
        len(y),
        y.mean(),
    )

    partial_predictions = first.predict(
        X,
        iteration_range=(0, 1),
    )

    checks = {
        "Correct synthetic prediction count":
            len(predicted) == len(y),

        "Finite synthetic predictions":
            np.isfinite(predicted).all(),

        "Deterministic repeated training":
            np.allclose(
                predicted,
                repeated,
                atol=1e-6,
            ),

        "Nonlinear relationship learned":
            np.mean(np.abs(predicted - y))
            < np.mean(np.abs(baseline - y)),

        "Boosting improves synthetic fit":
            np.mean(np.abs(predicted - y))
            < np.mean(np.abs(partial_predictions - y)),

        "Constant demand learned":
            np.allclose(
                constant_predictions,
                10,
                atol=1e-3,
            ),

        "Zero demand learned":
            np.allclose(
                zero_predictions,
                0,
                atol=1e-3,
            ),

        "Finite partial ensemble predictions":
            np.isfinite(partial_predictions).all(),
    }

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "Synthetic XGBoost verification failed."
        )

    model_checks = validate_xgboost_model(
        first,
        configuration,
        feature_count=3,
    )

    return len(checks) + model_checks


# ==========================================================
# LEARNING CURVE DIAGNOSTICS
# ==========================================================


def extract_learning_curve(
    model,
    frequency,
    model_name,
):
    """Extract training and validation MAE per iteration."""

    history = model.evals_result()

    train_errors = history[
        "validation_0"
    ]["mae"]

    validation_errors = history[
        "validation_1"
    ]["mae"]

    expected_rounds = model.get_booster().num_boosted_rounds()

    if not (
        len(train_errors)
        == len(validation_errors)
        == expected_rounds
    ):
        raise AssertionError(
            "Learning curve length mismatch."
        )

    if not np.isfinite(train_errors).all():
        raise AssertionError(
            "Nonfinite training learning curve."
        )

    if not np.isfinite(validation_errors).all():
        raise AssertionError(
            "Nonfinite validation learning curve."
        )

    records = []

    for iteration, (
        train_mae,
        validation_mae,
    ) in enumerate(
        zip(
            train_errors,
            validation_errors,
        ),
        start=1,
    ):

        records.append({
            "Frequency": frequency,
            "Model": model_name,
            "Iteration": iteration,
            "TrainMAE": float(train_mae),
            "ValidationMAE": float(validation_mae),
        })

    return records


# ==========================================================
# FORECASTING EXPERIMENT
# ==========================================================


def run_xgboost_forecasting(frequency):
    """Train and evaluate global XGBoost models."""

    print("\n" + "=" * 70)

    print(
        f"XGBOOST FORECASTING: {frequency}"
    )

    print("=" * 70)

    train = load_ml_partition(
        frequency,
        "train",
    )

    validation = load_ml_partition(
        frequency,
        "validation",
    )

    total_checks = validate_ml_partitions(
        train,
        validation,
        frequency,
    )

    training_scales = get_ml_training_scales(
        train,
        frequency,
    )

    (
        X_train,
        y_train,
        train_keys,
        features,
    ) = extract_ml_inputs(
        train,
        frequency,
    )

    (
        X_validation,
        y_validation,
        validation_keys,
        validation_features,
    ) = extract_ml_inputs(
        validation,
        frequency,
    )

    if features != validation_features:
        raise AssertionError(
            "Training and validation feature mismatch."
        )

    del train, validation

    gc.collect()

    print(
        f"Training matrix: {X_train.shape}"
    )

    print(
        f"Validation matrix: {X_validation.shape}"
    )

    print(
        f"Feature matrix memory: "
        f"{(X_train.nbytes + X_validation.nbytes) / 1024**2:.2f} MiB"
    )

    results = []

    importance_records = []

    learning_records = []

    for configuration in XGB_CONFIGURATIONS:

        model_name = configuration["Model"]

        print("\n" + "-" * 70)

        print(
            f"Training {model_name}",
            flush=True,
        )

        print(
            f"Configuration: {configuration}",
            flush=True,
        )

        model = build_xgboost_model(
            configuration
        )

        started = perf_counter()

        model.fit(
            X_train,
            y_train,
            eval_set=[
                (X_train, y_train),
                (X_validation, y_validation),
            ],
            verbose=25,
        )

        training_seconds = (
            perf_counter() - started
        )

        print(
            f"Training completed in "
            f"{training_seconds:.4f} seconds"
        )

        total_checks += validate_xgboost_model(
            model,
            configuration,
        )

        learning_records.extend(
            extract_learning_curve(
                model,
                frequency,
                model_name,
            )
        )

        for dataset_name, X, y, keys in [
            (
                "Train",
                X_train,
                y_train,
                train_keys,
            ),
            (
                "Validation",
                X_validation,
                y_validation,
                validation_keys,
            ),
        ]:

            started = perf_counter()

            raw_predictions = model.predict(X)

            prediction_seconds = (
                perf_counter() - started
            )

            predictions = create_ml_predictions(
                keys,
                y,
                raw_predictions,
            )

            total_checks += validate_ml_predictions(
                keys,
                y,
                predictions,
            )

            metrics = evaluate_ml_model(
                predictions=predictions,
                training_scales=training_scales,
                frequency=frequency,
                model_name=model_name,
                dataset_name=dataset_name,
            )

            metrics.update({
                "ModelFamily": "XGBoost",

                "Source": "MachineLearning",

                "NEstimators":
                    configuration["n_estimators"],

                "MaxDepth":
                    configuration["max_depth"],

                "LearningRate":
                    configuration["learning_rate"],

                "Subsample": SUBSAMPLE,

                "ColsampleBytree":
                    COLSAMPLE_BYTREE,

                "RegAlpha": REG_ALPHA,

                "RegLambda": REG_LAMBDA,

                "MaxBin": MAX_BIN,

                "TrainingSeconds":
                    training_seconds,

                "PredictionSeconds":
                    prediction_seconds,

                "NegativeRawPredictionPct":
                    float(
                        np.mean(raw_predictions < 0)
                        * 100
                    ),
            })

            results.append(metrics)

            print(
                f"{dataset_name} | "
                f"MAE: {metrics['MAE']:.6f} | "
                f"RMSE: {metrics['RMSE']:.6f} | "
                f"WAPE: {metrics['WAPE']:.4f}%"
            )

            del raw_predictions, predictions

        for feature, importance in zip(
            features,
            model.feature_importances_,
        ):

            importance_records.append({
                "Frequency": frequency,

                "Model": model_name,

                "Feature": feature,

                "Importance": float(importance),
            })

        del model

        gc.collect()

    del (
        X_train,
        X_validation,
        y_train,
        y_validation,
        train_keys,
        validation_keys,
        training_scales,
    )

    gc.collect()

    return (
        results,
        importance_records,
        learning_records,
        total_checks,
    )


# ==========================================================
# REPORT STORAGE
# ==========================================================


def save_xgboost_reports(reports):
    """Save and verify XGBoost evaluation reports."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, data in reports.items():

        path = REPORT_DIR / filename

        data.to_csv(
            path,
            index=False,
        )

        restored = pd.read_csv(path)

        if restored.shape != data.shape:
            raise AssertionError(
                f"Report shape mismatch: {path}"
            )

        print(
            f"Saved: {filename} | "
            f"Rows: {len(data)}"
        )

    return len(reports)


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("XGBOOST REGRESSION DEMAND FORECASTING")

    print("=" * 70)

    total_checks = validate_xgboost_algorithm()

    all_results = []

    all_importance = []

    all_learning = []

    for frequency in SUPPORTED_FREQUENCIES:

        (
            results,
            importance,
            learning,
            checks,
        ) = run_xgboost_forecasting(
            frequency
        )

        all_results.extend(results)

        all_importance.extend(importance)

        all_learning.extend(learning)

        total_checks += checks

    metrics = pd.DataFrame(
        all_results
    )

    importance = pd.DataFrame(
        all_importance
    )

    learning = pd.DataFrame(
        all_learning
    )

    ranking = metrics.loc[
        metrics["Dataset"].eq("Validation")
    ].sort_values(
        [
            "Frequency",
            "MAE",
            "RMSE",
            "Model",
        ]
    ).reset_index(drop=True)

    ranking["PrimaryRank"] = (
        ranking.groupby("Frequency")
        .cumcount() + 1
    )

    leaders = ranking.groupby(
        "Frequency",
        sort=False,
    ).head(1).reset_index(drop=True)

    if len(metrics) != 12:
        raise AssertionError(
            "Expected 12 evaluation records."
        )

    if len(ranking) != 6:
        raise AssertionError(
            "Expected six validation configurations."
        )

    if len(leaders) != 2:
        raise AssertionError(
            "Expected two frequency leaders."
        )

    if len(importance) != 174:
        raise AssertionError(
            "Expected 174 importance records."
        )

    expected_learning_rows = (
        sum(
            c["n_estimators"]
            for c in XGB_CONFIGURATIONS
        )
        * len(SUPPORTED_FREQUENCIES)
    )

    if len(learning) != expected_learning_rows:
        raise AssertionError(
            "Unexpected learning curve count."
        )

    reports = {
        "xgboost_model_metrics.csv":
            metrics,

        "xgboost_validation_ranking.csv":
            ranking,

        "xgboost_forecast_leaders.csv":
            leaders,

        "xgboost_feature_importance.csv":
            importance,

        "xgboost_learning_curves.csv":
            learning,
    }

    report_count = save_xgboost_reports(
        reports
    )

    display_columns = [
        "Frequency",
        "Model",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
        "TrainingSeconds",
    ]

    print("\nXGBOOST VALIDATION RANKING")

    print(
        ranking[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nLEADING XGBOOST CONFIGURATIONS")

    print(
        leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Candidate configurations: {len(ranking)}"
    )

    print(
        f"Evaluation results: {len(metrics)}"
    )

    print(
        f"Feature importance records: {len(importance)}"
    )

    print(
        f"Learning curve records: {len(learning)}"
    )

    print(
        f"Validation checks passed: {total_checks}"
    )

    print(
        f"Reports generated: {report_count}"
    )

    print("Test dataset used: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("XGBOOST REGRESSION FORECASTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
