
"""Global Ridge Regression demand forecasting."""

import gc

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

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

RIDGE_ALPHA_VALUES = [
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0,
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "forecasting"
)


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================


def validate_ridge_alpha(alpha):
    """Validate Ridge regularization strength."""

    alpha = float(alpha)

    if not np.isfinite(alpha):
        raise ValueError(
            "Alpha must be finite."
        )

    if alpha <= 0:
        raise ValueError(
            "Alpha must be positive."
        )

    return alpha


def get_ridge_model_name(alpha):

    alpha = validate_ridge_alpha(
        alpha
    )

    return f"Ridge_{alpha:g}"


def build_ridge_model(alpha):
    """Construct a regularized linear regression model."""

    alpha = validate_ridge_alpha(
        alpha
    )

    return Ridge(
        alpha=alpha,
        fit_intercept=True,
        solver="svd",
        copy_X=True,
    )


# ==========================================================
# TRAINING-ONLY STANDARDIZATION
# ==========================================================


def scale_features(
    X_train,
    X_validation,
):
    """Fit scaling exclusively on training observations."""

    scaler = StandardScaler(
        copy=False
    )

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_validation_scaled = scaler.transform(
        X_validation
    )

    return (
        scaler,
        X_train_scaled,
        X_validation_scaled,
    )


def validate_scaling(
    scaler,
    X_train,
    X_validation,
):
    """Verify scaled feature integrity."""

    training_means = np.mean(
        X_train,
        axis=0,
        dtype=np.float64,
    )

    training_variances = np.var(
        X_train,
        axis=0,
        dtype=np.float64,
    )

    nonconstant = scaler.var_ > 0

    checks = {
        "Training feature count correct":
            X_train.shape[1] == 29,

        "Validation feature count correct":
            X_validation.shape[1] == 29,

        "Scaler feature count correct":
            scaler.n_features_in_ == 29,

        "Scaler fitted on training rows":
            np.all(
                scaler.n_samples_seen_
                == len(X_train)
            ),

        "Finite scaler means":
            np.isfinite(scaler.mean_).all(),

        "Finite scaler variances":
            np.isfinite(scaler.var_).all(),

        "Positive scaling factors":
            (scaler.scale_ > 0).all(),

        "Finite scaled training features":
            np.isfinite(X_train).all(),

        "Finite scaled validation features":
            np.isfinite(X_validation).all(),

        "Training means approximately zero":
            np.allclose(
                training_means,
                0,
                atol=1e-4,
            ),

        "Nonconstant training variance approximately one":
            np.allclose(
                training_variances[nonconstant],
                1,
                atol=1e-3,
            ),

        "Constant features remain zero":
            np.allclose(
                X_train[:, ~nonconstant],
                0,
                atol=1e-6,
            ),
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Scaling validation failed: {failures}"
        )

    print(
        f"Scaling checks passed: "
        f"{len(checks)}/{len(checks)}"
    )

    return len(checks)


# ==========================================================
# MODEL VALIDATION
# ==========================================================


def validate_ridge_model(
    model,
    alpha,
):
    """Verify fitted Ridge model integrity."""

    checks = {
        "Correct regularization strength":
            model.alpha == alpha,

        "Correct feature count":
            model.n_features_in_ == 29,

        "Correct coefficient count":
            len(model.coef_) == 29,

        "Finite coefficients":
            np.isfinite(model.coef_).all(),

        "Finite intercept":
            np.isfinite(model.intercept_),

        "Intercept enabled":
            model.fit_intercept,
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Ridge model validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SYNTHETIC VERIFICATION
# ==========================================================


def validate_ridge_algorithm():
    """Verify mathematical and preprocessing behaviour."""

    X = np.array(
        [
            [1, 2],
            [2, 4],
            [3, 6],
            [4, 8],
            [5, 10],
        ],
        dtype=np.float64,
    )

    y = np.array(
        [3, 5, 7, 9, 11],
        dtype=np.float64,
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X
    )

    weak = build_ridge_model(
        0.1
    )

    strong = build_ridge_model(
        1000
    )

    weak.fit(
        X_scaled,
        y,
    )

    strong.fit(
        X_scaled,
        y,
    )

    predictions = weak.predict(
        X_scaled
    )

    constant_model = build_ridge_model(
        1.0
    )

    constant_model.fit(
        X_scaled,
        np.full(len(X), 10.0),
    )

    constant_predictions = (
        constant_model.predict(X_scaled)
    )

    validation_a = np.array(
        [[6, 12], [7, 14]],
        dtype=np.float64,
    )

    validation_b = validation_a + 10000

    scaler_a, train_a, _ = scale_features(
        X.copy(),
        validation_a.copy(),
    )

    scaler_b, train_b, _ = scale_features(
        X.copy(),
        validation_b.copy(),
    )

    checks = {
        "Synthetic predictions finite":
            np.isfinite(predictions).all(),

        "Synthetic prediction count correct":
            len(predictions) == len(y),

        "Linear relationship learned":
            np.mean(
                np.abs(predictions - y)
            ) < 0.1,

        "Regularization shrinks coefficients":
            np.linalg.norm(strong.coef_)
            < np.linalg.norm(weak.coef_),

        "Constant demand learned":
            np.allclose(
                constant_predictions,
                10,
            ),

        "Training scaling independent of validation":
            np.allclose(
                train_a,
                train_b,
            ),

        "Scaler means independent of validation":
            np.array_equal(
                scaler_a.mean_,
                scaler_b.mean_,
            ),

        "Scaler variances independent of validation":
            np.array_equal(
                scaler_a.var_,
                scaler_b.var_,
            ),

        "Model naming correct":
            get_ridge_model_name(0.1)
            == "Ridge_0.1",
    }

    for invalid in [
        0,
        -1,
        np.nan,
        np.inf,
        -np.inf,
    ]:

        try:

            validate_ridge_alpha(
                invalid
            )

        except ValueError:

            checks[
                f"Invalid alpha rejected: {invalid}"
            ] = True

        else:

            checks[
                f"Invalid alpha rejected: {invalid}"
            ] = False

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "Synthetic Ridge verification failed."
        )

    return len(checks)


# ==========================================================
# FORECASTING EXPERIMENT
# ==========================================================


def run_ridge_forecasting(frequency):
    """Train and evaluate Ridge configurations."""

    print("\n" + "=" * 70)

    print(
        f"RIDGE FORECASTING: {frequency}"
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

    training_scales = (
        get_ml_training_scales(
            train,
            frequency,
        )
    )

    X_train, y_train, train_keys, features = (
        extract_ml_inputs(
            train,
            frequency,
        )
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
        f"Training feature matrix: "
        f"{X_train.shape}"
    )

    print(
        f"Validation feature matrix: "
        f"{X_validation.shape}"
    )

    print(
        f"Combined feature matrix memory: "
        f"{(X_train.nbytes + X_validation.nbytes) / 1024**2:.2f} MiB"
    )

    (
        scaler,
        X_train,
        X_validation,
    ) = scale_features(
        X_train,
        X_validation,
    )

    total_checks += validate_scaling(
        scaler,
        X_train,
        X_validation,
    )

    results = []

    coefficients = []

    for alpha in RIDGE_ALPHA_VALUES:

        model_name = get_ridge_model_name(
            alpha
        )

        print(
            f"\nTraining {model_name}"
        )

        model = build_ridge_model(
            alpha
        )

        started = perf_counter()

        model.fit(
            X_train,
            y_train,
        )

        training_seconds = (
            perf_counter() - started
        )

        total_checks += validate_ridge_model(
            model,
            alpha,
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
                X
            )

            prediction_seconds = (
                perf_counter() - started
            )

            negative_pct = float(
                np.mean(raw_predictions < 0)
                * 100
            )

            predictions = create_ml_predictions(
                keys,
                y,
                raw_predictions,
            )

            total_checks += (
                validate_ml_predictions(
                    keys,
                    y,
                    predictions,
                )
            )

            metrics = evaluate_ml_model(
                predictions=predictions,
                training_scales=training_scales,
                frequency=frequency,
                model_name=model_name,
                dataset_name=dataset_name,
            )

            metrics.update({
                "Alpha": alpha,

                "ModelFamily": "Ridge",

                "Source": "MachineLearning",

                "TrainingSeconds":
                    training_seconds,

                "PredictionSeconds":
                    prediction_seconds,

                "NegativeRawPredictionPct":
                    negative_pct,
            })

            results.append(
                metrics
            )

            print(
                f"{dataset_name} | "
                f"MAE: {metrics['MAE']:.6f} | "
                f"RMSE: {metrics['RMSE']:.6f} | "
                f"WAPE: {metrics['WAPE']:.4f}%"
            )

            del raw_predictions, predictions

        for feature, coefficient in zip(
            features,
            model.coef_,
        ):

            coefficients.append({
                "Frequency": frequency,

                "Model": model_name,

                "Alpha": alpha,

                "Feature": feature,

                "Coefficient":
                    float(coefficient),

                "AbsoluteCoefficient":
                    float(abs(coefficient)),
            })

        print(
            f"Training time: "
            f"{training_seconds:.4f} seconds"
        )

        del model

        gc.collect()

    del (
        X_train,
        X_validation,
        y_train,
        y_validation,
        train_keys,
        validation_keys,
        scaler,
        training_scales,
    )

    gc.collect()

    return (
        results,
        coefficients,
        total_checks,
    )


# ==========================================================
# REPORT STORAGE
# ==========================================================


def save_ridge_reports(
    metrics,
    ranking,
    leaders,
    coefficients,
):
    """Persist Ridge results for later model comparison."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = {
        "ridge_model_metrics.csv":
            metrics,

        "ridge_validation_ranking.csv":
            ranking,

        "ridge_forecast_leaders.csv":
            leaders,

        "ridge_coefficients.csv":
            coefficients,
    }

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

    print("RIDGE REGRESSION DEMAND FORECASTING")

    print("=" * 70)

    total_checks = validate_ridge_algorithm()

    all_results = []

    all_coefficients = []

    for frequency in SUPPORTED_FREQUENCIES:

        results, coefficients, checks = (
            run_ridge_forecasting(
                frequency
            )
        )

        all_results.extend(
            results
        )

        all_coefficients.extend(
            coefficients
        )

        total_checks += checks

    metrics = pd.DataFrame(
        all_results
    )

    coefficients = pd.DataFrame(
        all_coefficients
    )

    ranking = metrics.loc[
        metrics["Dataset"].eq("Validation")
    ].sort_values(
        [
            "Frequency",
            "MAE",
            "RMSE",
            "Alpha",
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

    if len(metrics) != 20:
        raise AssertionError(
            "Expected 20 evaluation records."
        )

    if len(ranking) != 10:
        raise AssertionError(
            "Expected 10 validation configurations."
        )

    if len(coefficients) != 290:
        raise AssertionError(
            "Expected 290 coefficient records."
        )

    if len(leaders) != 2:
        raise AssertionError(
            "Expected two frequency leaders."
        )

    reports = save_ridge_reports(
        metrics,
        ranking,
        leaders,
        coefficients,
    )

    display_columns = [
        "Frequency",
        "Model",
        "Alpha",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
        "TrainingSeconds",
    ]

    print("\nRIDGE VALIDATION RANKING")

    print(
        ranking[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nLEADING RIDGE CONFIGURATIONS")

    print(
        leaders[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Candidate configurations: "
        f"{len(ranking)}"
    )

    print(
        f"Evaluation results: {len(metrics)}"
    )

    print(
        f"Coefficient records: {len(coefficients)}"
    )

    print(
        f"Validation checks passed: {total_checks}"
    )

    print(
        f"Reports generated: {reports}"
    )

    print("Test dataset used: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("RIDGE REGRESSION FORECASTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
