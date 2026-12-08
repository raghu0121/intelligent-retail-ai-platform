
"""Global LightGBM Regression demand forecasting."""

import gc

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from lightgbm import (
    LGBMRegressor,
    record_evaluation,
    log_evaluation,
)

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

LGBM_CONFIGURATIONS = [
    {
        "Model": "LGBM_Small",
        "n_estimators": 100,
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_child_samples": 50,
    },
    {
        "Model": "LGBM_Medium",
        "n_estimators": 200,
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_child_samples": 30,
    },
    {
        "Model": "LGBM_Deep",
        "n_estimators": 200,
        "max_depth": 7,
        "num_leaves": 63,
        "learning_rate": 0.05,
        "min_child_samples": 20,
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


def build_lightgbm_model(configuration):
    """Construct a resource-controlled LightGBM regressor."""

    if configuration["num_leaves"] > (
        2 ** configuration["max_depth"]
    ):
        raise ValueError(
            "Number of leaves exceeds depth capacity."
        )

    return LGBMRegressor(
        objective="regression",
        boosting_type="gbdt",
        metric="l1",
        n_estimators=configuration["n_estimators"],
        max_depth=configuration["max_depth"],
        num_leaves=configuration["num_leaves"],
        learning_rate=configuration["learning_rate"],
        min_child_samples=configuration["min_child_samples"],
        subsample=SUBSAMPLE,
        subsample_freq=1,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        max_bin=MAX_BIN,
        importance_type="gain",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        deterministic=True,
        force_col_wise=True,
        device_type="cpu",
        verbosity=-1,
    )


# ==========================================================
# FEATURE NAMING
# ==========================================================


def create_named_features(X, features):
    """Preserve feature names without unnecessary matrix copies."""

    if X.ndim != 2:
        raise ValueError(
            "Feature matrix must be two-dimensional."
        )

    if X.shape[1] != len(features):
        raise ValueError(
            "Feature name count mismatch."
        )

    if len(set(features)) != len(features):
        raise ValueError(
            "Duplicate feature names."
        )

    return pd.DataFrame(
        X,
        columns=features,
        copy=False,
    )


# ==========================================================
# FITTED MODEL VALIDATION
# ==========================================================


def validate_lightgbm_model(
    model,
    configuration,
    features,
):
    """Verify fitted model configuration and integrity."""

    parameters = model.get_params()

    importance = model.feature_importances_

    rounds = model.booster_.current_iteration()

    checks = {
        "Correct feature count":
            model.n_features_in_ == len(features),

        "Correct feature names":
            list(model.feature_name_) == list(features),

        "Correct booster feature count":
            model.booster_.num_feature()
            == len(features),

        "Valid boosting rounds":
            1 <= rounds <= configuration["n_estimators"],

        "Correct estimator configuration":
            parameters["n_estimators"]
            == configuration["n_estimators"],

        "Correct maximum depth":
            parameters["max_depth"]
            == configuration["max_depth"],

        "Correct maximum leaves":
            parameters["num_leaves"]
            == configuration["num_leaves"],

        "Correct learning rate":
            parameters["learning_rate"]
            == configuration["learning_rate"],

        "Correct minimum child samples":
            parameters["min_child_samples"]
            == configuration["min_child_samples"],

        "Correct importance count":
            len(importance) == len(features),

        "Finite importance values":
            np.isfinite(importance).all(),

        "Nonnegative importance values":
            (importance >= 0).all(),

        "Correct row subsampling":
            parameters["subsample"] == SUBSAMPLE,

        "Row subsampling enabled":
            parameters["subsample_freq"] == 1,

        "Correct feature subsampling":
            parameters["colsample_bytree"]
            == COLSAMPLE_BYTREE,

        "Correct random state":
            parameters["random_state"] == RANDOM_STATE,

        "Controlled parallel workers":
            parameters["n_jobs"] == N_JOBS,

        "Deterministic mode enabled":
            parameters["deterministic"],

        "Column-wise histogram construction":
            parameters["force_col_wise"],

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
            f"LightGBM validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def validate_lightgbm_algorithm():
    """Verify nonlinear learning and reproducibility."""

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    raw = rng.uniform(
        -5,
        5,
        size=(2000, 3),
    ).astype(np.float32)

    features = [
        "Feature1",
        "Feature2",
        "Feature3",
    ]

    X = create_named_features(
        raw,
        features,
    )

    y = (
        raw[:, 0] ** 2
        + 2 * np.abs(raw[:, 1])
        + 5
    ).astype(np.float64)

    configuration = {
        "Model": "LGBM_Synthetic",
        "n_estimators": 80,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_child_samples": 10,
    }

    first = build_lightgbm_model(
        configuration
    )

    second = build_lightgbm_model(
        configuration
    )

    first.fit(X, y)

    second.fit(X, y)

    predicted = first.predict(X)

    repeated = second.predict(X)

    constant_model = build_lightgbm_model(
        configuration
    )

    constant_model.fit(
        X,
        np.full(len(X), 10.0),
    )

    constant_predictions = (
        constant_model.predict(X)
    )

    zero_model = build_lightgbm_model(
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
        num_iteration=1,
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

        "Feature names preserved":
            list(X.columns) == features,

        "Feature values preserved":
            np.array_equal(
                X.to_numpy(),
                raw,
            ),
    }

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "Synthetic LightGBM verification failed."
        )

    model_checks = validate_lightgbm_model(
        first,
        configuration,
        features,
    )

    return len(checks) + model_checks


# ==========================================================
# LEARNING CURVE DIAGNOSTICS
# ==========================================================


def extract_learning_curve(
    history,
    frequency,
    model_name,
):
    """Extract recorded training and validation MAE."""

    train_errors = history["train"]["l1"]

    validation_errors = history["validation"]["l1"]

    if not (
        len(train_errors)
        == len(validation_errors)
        > 0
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


def run_lightgbm_forecasting(frequency):
    """Train and evaluate global LightGBM models."""

    print("\n" + "=" * 70)

    print(
        f"LIGHTGBM FORECASTING: {frequency}"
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

    X_train = create_named_features(
        X_train,
        features,
    )

    X_validation = create_named_features(
        X_validation,
        features,
    )

    results = []

    importance_records = []

    learning_records = []

    for configuration in LGBM_CONFIGURATIONS:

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

        model = build_lightgbm_model(
            configuration
        )

        history = {}

        started = perf_counter()

        model.fit(
            X_train,
            y_train,
            eval_X=(X_train, X_validation),
            eval_y=(y_train, y_validation),
            eval_names=[
                "train",
                "validation",
            ],
            eval_metric="l1",
            callbacks=[
                record_evaluation(history),
                log_evaluation(period=25),
            ],
        )

        training_seconds = (
            perf_counter() - started
        )

        actual_rounds = (
            model.booster_.current_iteration()
        )

        print(
            f"Training completed in "
            f"{training_seconds:.4f} seconds"
        )

        print(
            f"Actual boosting rounds: {actual_rounds}"
        )

        total_checks += validate_lightgbm_model(
            model,
            configuration,
            features,
        )

        learning_records.extend(
            extract_learning_curve(
                history,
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

            raw_predictions = model.predict(
                X,
                validate_features=True,
            )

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
                "ModelFamily": "LightGBM",

                "Source": "MachineLearning",

                "NEstimators":
                    configuration["n_estimators"],

                "ActualBoostingRounds":
                    actual_rounds,

                "MaxDepth":
                    configuration["max_depth"],

                "NumLeaves":
                    configuration["num_leaves"],

                "LearningRate":
                    configuration["learning_rate"],

                "MinChildSamples":
                    configuration["min_child_samples"],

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

        importance = np.asarray(
            model.feature_importances_,
            dtype=np.float64,
        )

        total_gain = importance.sum()

        if total_gain > 0:

            normalized = (
                importance / total_gain
            )

        else:

            normalized = np.zeros_like(
                importance
            )

        for feature, gain, value in zip(
            features,
            importance,
            normalized,
        ):

            importance_records.append({
                "Frequency": frequency,

                "Model": model_name,

                "Feature": feature,

                "Gain": float(gain),

                "Importance": float(value),
            })

        del model, history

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


def save_lightgbm_reports(reports):
    """Save and verify LightGBM evaluation reports."""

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

    print("LIGHTGBM REGRESSION DEMAND FORECASTING")

    print("=" * 70)

    total_checks = validate_lightgbm_algorithm()

    all_results = []

    all_importance = []

    all_learning = []

    for frequency in SUPPORTED_FREQUENCIES:

        (
            results,
            importance,
            learning,
            checks,
        ) = run_lightgbm_forecasting(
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

    maximum_learning_rows = (
        sum(
            c["n_estimators"]
            for c in LGBM_CONFIGURATIONS
        )
        * len(SUPPORTED_FREQUENCIES)
    )

    if not (
        6 <= len(learning) <= maximum_learning_rows
    ):
        raise AssertionError(
            "Unexpected learning curve count."
        )

    if learning.duplicated(
        ["Frequency", "Model", "Iteration"]
    ).any():
        raise AssertionError(
            "Duplicate learning curve observations."
        )

    if learning.groupby(
        ["Frequency", "Model"]
    ).ngroups != 6:
        raise AssertionError(
            "Missing model learning curves."
        )

    importance_sums = importance.groupby(
        ["Frequency", "Model"]
    )["Importance"].sum().to_numpy()

    if not (
        np.isclose(importance_sums, 1)
        | np.isclose(importance_sums, 0)
    ).all():
        raise AssertionError(
            "Invalid normalized importance values."
        )

    reports = {
        "lightgbm_model_metrics.csv":
            metrics,

        "lightgbm_validation_ranking.csv":
            ranking,

        "lightgbm_forecast_leaders.csv":
            leaders,

        "lightgbm_feature_importance.csv":
            importance,

        "lightgbm_learning_curves.csv":
            learning,
    }

    report_count = save_lightgbm_reports(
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
        "ActualBoostingRounds",
        "TrainingSeconds",
    ]

    print("\nLIGHTGBM VALIDATION RANKING")

    print(
        ranking[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nLEADING LIGHTGBM CONFIGURATIONS")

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

    print("LIGHTGBM REGRESSION FORECASTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
