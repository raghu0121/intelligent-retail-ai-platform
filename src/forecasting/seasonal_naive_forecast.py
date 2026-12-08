
"""Seasonal naive forecasting for daily retail demand."""

import gc
from time import perf_counter

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    TARGET_COLUMN,
)

from src.demand.dataset_builder import (
    get_dataset_path,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
)

from src.forecasting.forecast_metrics import (
    calculate_training_scales,
    evaluate_forecast,
)

from src.forecasting.naive_forecast import (
    PREDICTION_COLUMN,
    summarize_predictions,
)


MODEL_NAME = "SeasonalNaive"

FREQUENCY = "D"

SEASONAL_PERIOD = 7

SEASONAL_FEATURE = "Lag_7"

DATE_COLUMN = "DemandDate"

KEY_COLUMNS = [
    "StockCode",
    DATE_COLUMN,
]

REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    TARGET_COLUMN,
    SEASONAL_FEATURE,
]


def predict_seasonal_naive(data):
    """Predict demand from the previous seasonal cycle."""

    if SEASONAL_FEATURE not in data.columns:

        raise ValueError(
            f"{SEASONAL_FEATURE} feature is required"
        )

    if data.empty:

        raise ValueError(
            "Forecasting data cannot be empty"
        )

    predictions = data[
        SEASONAL_FEATURE
    ].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Predictions contain non-finite values"
        )

    if (predictions < 0).any():

        raise ValueError(
            "Predictions cannot be negative"
        )

    return predictions


def create_seasonal_predictions(data):
    """Create aligned seasonal naive prediction results."""

    missing = (
        set(REQUIRED_COLUMNS)
        - set(data.columns)
    )

    if missing:

        raise ValueError(
            f"Missing forecasting columns: {missing}"
        )

    if data[REQUIRED_COLUMNS].isna().any().any():

        raise ValueError(
            "Forecasting data contains missing values"
        )

    if data.duplicated(KEY_COLUMNS).any():

        raise ValueError(
            "Duplicate forecasting observation keys"
        )

    results = data[
        [
            *KEY_COLUMNS,
            TARGET_COLUMN,
        ]
    ].copy()

    results[PREDICTION_COLUMN] = (
        predict_seasonal_naive(data)
    )

    results["Error"] = (
        results[PREDICTION_COLUMN]
        - results[TARGET_COLUMN]
    )

    results["AbsoluteError"] = (
        results["Error"].abs()
    )

    results["SquaredError"] = (
        results["Error"] ** 2
    )

    return results


def validate_seasonal_predictions(
    data,
    predictions,
):
    """Validate seasonal prediction integrity."""

    expected_columns = [
        *KEY_COLUMNS,
        TARGET_COLUMN,
        PREDICTION_COLUMN,
        "Error",
        "AbsoluteError",
        "SquaredError",
    ]

    # Change current targets while keeping historical
    # features unchanged.
    modified = data[
        [TARGET_COLUMN, SEASONAL_FEATURE]
    ].copy()

    modified[TARGET_COLUMN] = (
        modified[TARGET_COLUMN] + 10000
    )

    modified_predictions = (
        predict_seasonal_naive(modified)
    )

    checks = {
        "Predictions not empty":
            not predictions.empty,

        "Expected prediction columns":
            list(predictions.columns)
            == expected_columns,

        "Observation counts match":
            len(data) == len(predictions),

        "Original indexes preserved":
            data.index.equals(
                predictions.index
            ),

        "Observation keys preserved":
            data[KEY_COLUMNS].equals(
                predictions[KEY_COLUMNS]
            ),

        "Actual demand preserved":
            data[TARGET_COLUMN].equals(
                predictions[TARGET_COLUMN]
            ),

        "Unique observation keys":
            not predictions.duplicated(
                KEY_COLUMNS
            ).any(),

        "No missing prediction values":
            not predictions.isna().any().any(),

        "Finite actual demand":
            np.isfinite(
                predictions[TARGET_COLUMN]
            ).all(),

        "Finite predictions":
            np.isfinite(
                predictions[PREDICTION_COLUMN]
            ).all(),

        "Nonnegative actual demand":
            predictions[TARGET_COLUMN]
            .ge(0).all(),

        "Nonnegative predictions":
            predictions[PREDICTION_COLUMN]
            .ge(0).all(),

        "Predictions equal seasonal lag":
            np.array_equal(
                predictions[PREDICTION_COLUMN],
                data[SEASONAL_FEATURE],
            ),

        "Signed errors correct":
            np.allclose(
                predictions["Error"],
                predictions[PREDICTION_COLUMN]
                - predictions[TARGET_COLUMN],
            ),

        "Absolute errors correct":
            np.allclose(
                predictions["AbsoluteError"],
                predictions["Error"].abs(),
            ),

        "Squared errors correct":
            np.allclose(
                predictions["SquaredError"],
                predictions["Error"] ** 2,
            ),

        "Absolute errors nonnegative":
            predictions["AbsoluteError"]
            .ge(0).all(),

        "Squared errors nonnegative":
            predictions["SquaredError"]
            .ge(0).all(),

        "Chronological ordering preserved":
            predictions[DATE_COLUMN]
            .is_monotonic_increasing,

        "Zero seasonal lag produces zero forecast":
            predictions.loc[
                data[SEASONAL_FEATURE].eq(0),
                PREDICTION_COLUMN,
            ].eq(0).all(),

        "Current target does not affect prediction":
            np.array_equal(
                modified_predictions,
                predictions[PREDICTION_COLUMN],
            ),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nSEASONAL NAIVE VALIDATION")
    print("-" * 70)

    print(validation.to_string(index=False))

    passed = validation["Status"].eq(
        "PASSED"
    ).sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):

        raise AssertionError(
            "Seasonal naive validation failed"
        )

    return len(validation)


def evaluate_seasonal_model(
    predictions,
    training_scales,
    dataset_name,
):
    """Evaluate seasonal naive forecasts."""

    metrics = evaluate_forecast(
        actual=predictions[TARGET_COLUMN],

        predicted=predictions[PREDICTION_COLUMN],

        stock_codes=predictions["StockCode"],

        training_scales=training_scales,
    )

    return {
        "Model": MODEL_NAME,

        "Frequency": FREQUENCY,

        "Dataset": dataset_name,

        "SeasonalPeriod": SEASONAL_PERIOD,

        "Products": predictions[
            "StockCode"
        ].nunique(),

        **metrics,
    }


def load_seasonal_partition(partition):
    """Read only the columns required for this model."""

    if partition not in ["train", "validation"]:

        raise ValueError(
            "Only training and validation are permitted"
        )

    path = get_dataset_path(
        FREQUENCY,
        partition,
    )

    return pd.read_parquet(
        path,
        columns=REQUIRED_COLUMNS,
        engine="pyarrow",
    )


def run_seasonal_forecasting():
    """Evaluate daily seasonal naive forecasting."""

    train = load_seasonal_partition(
        "train"
    )

    if not train[DATE_COLUMN].lt(
        VALIDATION_START
    ).all():

        raise ValueError(
            "Incorrect training date boundaries"
        )

    training_scales = calculate_training_scales(
        train,
        FREQUENCY,
    )

    training_codes = set(
        train["StockCode"]
    )

    metrics = []

    total_checks = 0

    print("\nTRAINING EVALUATION")
    print("=" * 70)

    train_predictions = (
        create_seasonal_predictions(train)
    )

    total_checks += (
        validate_seasonal_predictions(
            train,
            train_predictions,
        )
    )

    metrics.append(
        evaluate_seasonal_model(
            train_predictions,
            training_scales,
            "Train",
        )
    )

    del train, train_predictions

    gc.collect()

    print("\nVALIDATION EVALUATION")
    print("=" * 70)

    validation = load_seasonal_partition(
        "validation"
    )

    correct_dates = (
        validation[DATE_COLUMN].ge(
            VALIDATION_START
        )
        & validation[DATE_COLUMN].lt(
            TEST_START
        )
    )

    if not correct_dates.all():

        raise ValueError(
            "Incorrect validation date boundaries"
        )

    if not set(
        validation["StockCode"]
    ).issubset(training_codes):

        raise ValueError(
            "Validation contains unseen training products"
        )

    validation_predictions = (
        create_seasonal_predictions(
            validation
        )
    )

    total_checks += (
        validate_seasonal_predictions(
            validation,
            validation_predictions,
        )
    )

    metrics.append(
        evaluate_seasonal_model(
            validation_predictions,
            training_scales,
            "Validation",
        )
    )

    summarize_predictions(
        validation_predictions,
        FREQUENCY,
    )

    del validation, validation_predictions

    gc.collect()

    return metrics, total_checks


def main():
    """Run the daily seasonal naive experiment."""

    start_time = perf_counter()

    print("SEASONAL NAIVE RETAIL FORECASTING")
    print("=" * 70)

    print(f"Frequency: {FREQUENCY}")

    print(
        f"Seasonal period: "
        f"{SEASONAL_PERIOD} days"
    )

    print(
        f"Historical feature: "
        f"{SEASONAL_FEATURE}"
    )

    metrics, total_checks = (
        run_seasonal_forecasting()
    )

    comparison = pd.DataFrame(metrics)

    display_columns = [
        "Model",
        "Frequency",
        "Dataset",
        "Observations",
        "Products",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "MASECoveragePct",
        "Bias",
        "BiasPct",
    ]

    print("\nSEASONAL NAIVE PERFORMANCE")
    print("=" * 70)

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    elapsed = perf_counter() - start_time

    print(
        f"\nTotal validation checks: "
        f"{total_checks}"
    )

    print(
        f"Execution time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nTest dataset used: NO")

    print(
        "\nSEASONAL NAIVE FORECASTING COMPLETED"
    )


if __name__ == "__main__":
    main()
