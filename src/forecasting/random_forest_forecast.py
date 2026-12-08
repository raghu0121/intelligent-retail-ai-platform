
"""Global Random Forest Regression demand forecasting."""

import gc

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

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

MAX_SAMPLES = 0.3

MAX_FEATURES = 0.7

RF_CONFIGURATIONS = [
    {
        "Model": "RF_Small",
        "n_estimators": 30,
        "max_depth": 8,
        "min_samples_leaf": 30,
    },
    {
        "Model": "RF_Medium",
        "n_estimators": 50,
        "max_depth": 12,
        "min_samples_leaf": 20,
    },
    {
        "Model": "RF_Deep",
        "n_estimators": 50,
        "max_depth": 16,
        "min_samples_leaf": 10,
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


def build_random_forest(configuration):
    """Construct a resource-controlled regression forest."""

    return RandomForestRegressor(
        n_estimators=configuration["n_estimators"],
        max_depth=configuration["max_depth"],
        min_samples_leaf=configuration["min_samples_leaf"],
        max_features=MAX_FEATURES,
        max_samples=MAX_SAMPLES,
        bootstrap=True,
        criterion="squared_error",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


# ==========================================================
# FITTED MODEL VALIDATION
# ==========================================================


def validate_random_forest(
    model,
    configuration,
    feature_count=29,
):
    """Validate fitted forest structure and importance values."""

    importance = model.feature_importances_

    depths = [
        tree.tree_.max_depth
        for tree in model.estimators_
    ]

    checks = {
        "Correct number of trees":
            len(model.estimators_)
            == configuration["n_estimators"],

        "Correct feature count":
            model.n_features_in_
            == feature_count,

        "Correct importance count":
            len(importance)
            == feature_count,

        "Finite feature importance":
            np.isfinite(importance).all(),

        "Nonnegative feature importance":
            (importance >= 0).all(),

        "Importance sum valid":
            np.isclose(importance.sum(), 1)
            or np.isclose(importance.sum(), 0),

        "Tree depth within limit":
            max(depths)
            <= configuration["max_depth"],

        "Correct minimum leaf size":
            model.min_samples_leaf
            == configuration["min_samples_leaf"],

        "Correct random state":
            model.random_state == RANDOM_STATE,

        "Bootstrap enabled":
            model.bootstrap,

        "Correct sample fraction":
            model.max_samples == MAX_SAMPLES,

        "Controlled parallel workers":
            model.n_jobs == N_JOBS,
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Random Forest validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def validate_random_forest_algorithm():
    """Verify deterministic and nonlinear learning behaviour."""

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
        "Model": "RF_Synthetic",
        "n_estimators": 20,
        "max_depth": 10,
        "min_samples_leaf": 2,
    }

    first = build_random_forest(
        configuration
    )

    second = build_random_forest(
        configuration
    )

    first.fit(X, y)

    second.fit(X, y)

    predicted = first.predict(X)

    repeated = second.predict(X)

    constant_model = build_random_forest(
        configuration
    )

    constant_model.fit(
        X,
        np.full(len(X), 10.0),
    )

    constant_predictions = (
        constant_model.predict(X)
    )

    zero_model = build_random_forest(
        configuration
    )

    zero_model.fit(
        X,
        np.zeros(len(X)),
    )

    zero_predictions = zero_model.predict(
        X
    )

    baseline = np.full(
        len(y),
        y.mean(),
    )

    tree_predictions = np.column_stack([
        tree.predict(X[:20])
        for tree in first.estimators_
    ])

    checks = {
        "Synthetic prediction count correct":
            len(predicted) == len(y),

        "Synthetic predictions finite":
            np.isfinite(predicted).all(),

        "Synthetic predictions nonnegative":
            (predicted >= 0).all(),

        "Deterministic repeated training":
            np.allclose(
                predicted,
                repeated,
            ),

        "Nonlinear relationship learned":
            np.mean(np.abs(predicted - y))
            < np.mean(np.abs(baseline - y)),

        "Constant demand learned":
            np.allclose(
                constant_predictions,
                10,
            ),

        "Zero demand learned":
            np.allclose(
                zero_predictions,
                0,
            ),

        "Forest averages tree predictions":
            np.allclose(
                first.predict(X[:20]),
                tree_predictions.mean(axis=1),
            ),
    }

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "Synthetic Random Forest verification failed."
        )

    model_checks = validate_random_forest(
        first,
        configuration,
        feature_count=3,
    )

    return len(checks) + model_checks


# ==========================================================
# FORECASTING EXPERIMENT
# ==========================================================


def run_random_forest_forecasting(frequency):
    """Train and evaluate global Random Forest models."""

    print("\n" + "=" * 70)

    print(
        f"RANDOM FOREST FORECASTING: {frequency}"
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

    print(
        f"Bootstrap fraction: {MAX_SAMPLES}"
    )

    print(
        f"Parallel workers: {N_JOBS}"
    )

    results = []

    importance_records = []

    tree_records = []

    for configuration in RF_CONFIGURATIONS:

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

        model = build_random_forest(
            configuration
        )

        started = perf_counter()

        model.fit(
            X_train,
            y_train,
        )

        training_seconds = (
            perf_counter() - started
        )

        print(
            f"Training completed in "
            f"{training_seconds:.4f} seconds",
            flush=True,
        )

        total_checks += validate_random_forest(
            model,
            configuration,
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
                "ModelFamily": "RandomForest",

                "Source": "MachineLearning",

                "NEstimators":
                    configuration["n_estimators"],

                "MaxDepth":
                    configuration["max_depth"],

                "MinSamplesLeaf":
                    configuration["min_samples_leaf"],

                "MaxSamples": MAX_SAMPLES,

                "MaxFeatures": MAX_FEATURES,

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
                f"WAPE: {metrics['WAPE']:.4f}%",
                flush=True,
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

        for index, tree in enumerate(
            model.estimators_,
            start=1,
        ):

            tree_records.append({
                "Frequency": frequency,

                "Model": model_name,

                "Tree": index,

                "Depth":
                    tree.tree_.max_depth,

                "Nodes":
                    tree.tree_.node_count,

                "Leaves":
                    tree.tree_.n_leaves,
            })

        print(
            f"Mean tree depth: "
            f"{np.mean([t.tree_.max_depth for t in model.estimators_]):.2f}"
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
        training_scales,
    )

    gc.collect()

    return (
        results,
        importance_records,
        tree_records,
        total_checks,
    )


# ==========================================================
# REPORT STORAGE
# ==========================================================


def save_random_forest_reports(reports):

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

    print("RANDOM FOREST REGRESSION DEMAND FORECASTING")

    print("=" * 70)

    total_checks = (
        validate_random_forest_algorithm()
    )

    all_results = []

    all_importance = []

    all_trees = []

    for frequency in SUPPORTED_FREQUENCIES:

        (
            results,
            importance,
            trees,
            checks,
        ) = run_random_forest_forecasting(
            frequency
        )

        all_results.extend(results)

        all_importance.extend(importance)

        all_trees.extend(trees)

        total_checks += checks

    metrics = pd.DataFrame(
        all_results
    )

    importance = pd.DataFrame(
        all_importance
    )

    trees = pd.DataFrame(
        all_trees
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
            "Expected 174 feature importance records."
        )

    expected_trees = (
        sum(
            c["n_estimators"]
            for c in RF_CONFIGURATIONS
        )
        * len(SUPPORTED_FREQUENCIES)
    )

    if len(trees) != expected_trees:
        raise AssertionError(
            "Unexpected tree diagnostic count."
        )

    reports = {
        "random_forest_model_metrics.csv":
            metrics,

        "random_forest_validation_ranking.csv":
            ranking,

        "random_forest_forecast_leaders.csv":
            leaders,

        "random_forest_feature_importance.csv":
            importance,

        "random_forest_tree_diagnostics.csv":
            trees,
    }

    report_count = save_random_forest_reports(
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

    print("\nRANDOM FOREST VALIDATION RANKING")

    print(
        ranking[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nLEADING RANDOM FOREST CONFIGURATIONS")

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
        f"Tree diagnostic records: {len(trees)}"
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

    print("RANDOM FOREST FORECASTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
