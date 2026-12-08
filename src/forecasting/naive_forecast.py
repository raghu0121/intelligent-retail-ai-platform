
"""Naive baseline forecasting for retail product demand."""

import gc
from time import perf_counter

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
)

from src.demand.dataset_builder import (
    load_forecasting_partition,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
)

from src.forecasting.forecast_metrics import (
    calculate_training_scales,
    evaluate_forecast,
)


MODEL_NAME = "Naive"

PREDICTION_COLUMN = "PredictedDemand"

SUPPORTED_FREQUENCIES = [
    "D",
    "W-MON",
]


def predict_naive(data):
    """Predict demand using the previous observed period."""

    if "Lag_1" not in data.columns:

        raise ValueError(
            "Lag_1 feature is required"
        )

    if data.empty:

        raise ValueError(
            "Forecasting data cannot be empty"
        )

    predictions = data["Lag_1"].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Naive predictions contain non-finite values"
        )

    if (predictions < 0).any():

        raise ValueError(
            "Naive predictions cannot be negative"
        )

    return predictions


def create_naive_predictions(data, frequency):
    """Create product-level naive forecasting results."""

    if frequency not in SUPPORTED_FREQUENCIES:

        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    required_columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        "Lag_1",
    ]

    missing = set(required_columns) - set(data.columns)

    if missing:

        raise ValueError(
            f"Missing forecasting columns: {missing}"
        )

    if data[required_columns].isna().any().any():

        raise ValueError(
            "Forecasting data contains missing values"
        )

    if data.duplicated(
        ["StockCode", date_column]
    ).any():

        raise ValueError(
            "Duplicate forecasting observation keys"
        )

    results = data[
        [
            "StockCode",
            date_column,
            TARGET_COLUMN,
        ]
    ].copy()

    results[PREDICTION_COLUMN] = predict_naive(data)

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


def validate_naive_predictions(
    data,
    predictions,
    frequency,
):
    """Validate prediction alignment and correctness."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    expected_columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        PREDICTION_COLUMN,
        "Error",
        "AbsoluteError",
        "SquaredError",
    ]

    key_columns = [
        "StockCode",
        date_column,
    ]

    checks = {
        "Predictions not empty":
            not predictions.empty,

        "Expected prediction columns":
            list(predictions.columns)
            == expected_columns,

        "Observation counts match":
            len(data) == len(predictions),

        "Original indexes preserved":
            data.index.equals(predictions.index),

        "Observation keys preserved":
            data[key_columns].equals(
                predictions[key_columns]
            ),

        "Actual demand preserved":
            data[TARGET_COLUMN].equals(
                predictions[TARGET_COLUMN]
            ),

        "Unique observation keys":
            not predictions.duplicated(
                key_columns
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
            predictions[TARGET_COLUMN].ge(0).all(),

        "Nonnegative predictions":
            predictions[PREDICTION_COLUMN].ge(0).all(),

        "Predictions equal previous demand":
            np.array_equal(
                predictions[PREDICTION_COLUMN].to_numpy(),
                data["Lag_1"].to_numpy(),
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
            predictions["AbsoluteError"].ge(0).all(),

        "Squared errors nonnegative":
            predictions["SquaredError"].ge(0).all(),

        "Chronological ordering preserved":
            predictions[date_column]
            .is_monotonic_increasing,

        "Zero lag produces zero prediction":
            predictions.loc[
                data["Lag_1"].eq(0),
                PREDICTION_COLUMN,
            ].eq(0).all(),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nNAIVE FORECAST VALIDATION")
    print("-" * 70)

    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):

        raise AssertionError(
            "Naive prediction validation failed"
        )

    return len(validation)


def evaluate_naive_model(
    predictions,
    training_scales,
    frequency,
    dataset_name,
):
    """Evaluate naive forecasts using shared metrics."""

    metrics = evaluate_forecast(
        actual=predictions[TARGET_COLUMN],

        predicted=predictions[PREDICTION_COLUMN],

        stock_codes=predictions["StockCode"],

        training_scales=training_scales,
    )

    return {
        "Model": MODEL_NAME,

        "Frequency": frequency,

        "Dataset": dataset_name,

        "Products": predictions["StockCode"].nunique(),

        **metrics,
    }


def summarize_predictions(predictions, frequency):
    """Display forecasting results and example observations."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    print("\nPREDICTION SUMMARY")
    print("-" * 70)

    print(f"Observations: {len(predictions):,}")

    print(
        f"Products: "
        f"{predictions['StockCode'].nunique():,}"
    )

    print(
        f"Start date: "
        f"{predictions[date_column].min()}"
    )

    print(
        f"End date: "
        f"{predictions[date_column].max()}"
    )

    print(
        f"Actual quantity: "
        f"{predictions[TARGET_COLUMN].sum():,.2f}"
    )

    print(
        f"Predicted quantity: "
        f"{predictions[PREDICTION_COLUMN].sum():,.2f}"
    )

    print(
        f"Zero predictions: "
        f"{predictions[PREDICTION_COLUMN].eq(0).sum():,}"
    )

    print(
        f"Maximum absolute error: "
        f"{predictions['AbsoluteError'].max():,.2f}"
    )

    print("\nExample predictions:")

    print(
        predictions.head(10).to_string(
            index=False
        )
    )


def run_naive_forecasting(frequency):
    """Evaluate naive forecasting on training and validation."""

    print(f"\nFREQUENCY: {frequency}")
    print("=" * 70)

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    train = load_forecasting_partition(
        frequency,
        "train",
    )

    # Ensure metric scaling uses training history only.
    if not train[date_column].lt(
        VALIDATION_START
    ).all():

        raise ValueError(
            "Training data contains future observations"
        )

    training_scales = calculate_training_scales(
        train,
        frequency,
    )

    training_codes = set(train["StockCode"])

    print(
        f"\nTraining products: "
        f"{len(training_scales):,}"
    )

    print(
        f"Products with valid MASE scales: "
        f"{training_scales['ValidScale'].sum():,}"
    )

    metrics = []

    total_checks = 0

    # Training evaluation
    train_predictions = create_naive_predictions(
        train,
        frequency,
    )

    total_checks += validate_naive_predictions(
        train,
        train_predictions,
        frequency,
    )

    metrics.append(
        evaluate_naive_model(
            train_predictions,
            training_scales,
            frequency,
            "Train",
        )
    )

    del train, train_predictions

    gc.collect()

    # Validation evaluation
    validation = load_forecasting_partition(
        frequency,
        "validation",
    )

    correct_dates = (
        validation[date_column].ge(VALIDATION_START)
        & validation[date_column].lt(TEST_START)
    )

    if not correct_dates.all():

        raise ValueError(
            "Incorrect validation date boundaries"
        )

    if not set(validation["StockCode"]).issubset(
        training_codes
    ):

        raise ValueError(
            "Validation contains unseen training products"
        )

    validation_predictions = create_naive_predictions(
        validation,
        frequency,
    )

    total_checks += validate_naive_predictions(
        validation,
        validation_predictions,
        frequency,
    )

    metrics.append(
        evaluate_naive_model(
            validation_predictions,
            training_scales,
            frequency,
            "Validation",
        )
    )

    summarize_predictions(
        validation_predictions,
        frequency,
    )

    del validation, validation_predictions

    gc.collect()

    return metrics, total_checks


def main():
    """Run daily and weekly naive forecasting experiments."""

    start_time = perf_counter()

    print("NAIVE RETAIL DEMAND FORECASTING")
    print("=" * 70)

    all_metrics = []

    total_checks = 0

    for frequency in SUPPORTED_FREQUENCIES:

        metrics, checks = run_naive_forecasting(
            frequency
        )

        all_metrics.extend(metrics)

        total_checks += checks

    comparison = pd.DataFrame(all_metrics)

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

    print("\nNAIVE FORECAST PERFORMANCE")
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

    print("\nNAIVE FORECASTING COMPLETED")


if __name__ == "__main__":
    main()
