
"""Moving average forecasting for retail product demand."""

import gc
from time import perf_counter

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    FEATURE_CONFIG,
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


MOVING_AVERAGE_WINDOWS = {
    "D": [7, 14, 28],
    "W-MON": [4, 8, 13],
}


def get_moving_average_feature(frequency, window):
    """Return the historical feature for a supported window."""

    if frequency not in MOVING_AVERAGE_WINDOWS:

        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    if window not in MOVING_AVERAGE_WINDOWS[frequency]:

        raise ValueError(
            f"Unsupported window: {window}"
        )

    return f"RollingMean_{window}"


def predict_moving_average(data, frequency, window):
    """Predict demand using a historical rolling mean."""

    feature = get_moving_average_feature(
        frequency,
        window,
    )

    if feature not in data.columns:

        raise ValueError(
            f"Required feature missing: {feature}"
        )

    if data.empty:

        raise ValueError(
            "Forecasting data cannot be empty"
        )

    predictions = data[feature].to_numpy(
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


def create_moving_average_predictions(
    data,
    frequency,
    window,
):
    """Create aligned moving average prediction results."""

    feature = get_moving_average_feature(
        frequency,
        window,
    )

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    key_columns = [
        "StockCode",
        date_column,
    ]

    required_columns = [
        *key_columns,
        TARGET_COLUMN,
        feature,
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

    if data.duplicated(key_columns).any():

        raise ValueError(
            "Duplicate forecasting observation keys"
        )

    results = data[
        [
            *key_columns,
            TARGET_COLUMN,
        ]
    ].copy()

    results[PREDICTION_COLUMN] = (
        predict_moving_average(
            data,
            frequency,
            window,
        )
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


def validate_moving_average_predictions(
    data,
    predictions,
    frequency,
    window,
):
    """Validate moving average prediction integrity."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    feature = get_moving_average_feature(
        frequency,
        window,
    )

    key_columns = [
        "StockCode",
        date_column,
    ]

    expected_columns = [
        *key_columns,
        TARGET_COLUMN,
        PREDICTION_COLUMN,
        "Error",
        "AbsoluteError",
        "SquaredError",
    ]

    modified = data[
        [TARGET_COLUMN, feature]
    ].copy()

    modified[TARGET_COLUMN] = (
        modified[TARGET_COLUMN] + 10000
    )

    modified_predictions = predict_moving_average(
        modified,
        frequency,
        window,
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

        "Predictions equal historical rolling mean":
            np.array_equal(
                predictions[PREDICTION_COLUMN],
                data[feature],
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

        "Zero rolling mean produces zero forecast":
            predictions.loc[
                data[feature].eq(0),
                PREDICTION_COLUMN,
            ].eq(0).all(),

        "Current target does not affect prediction":
            np.array_equal(
                modified_predictions,
                predictions[PREDICTION_COLUMN],
            ),

        "Predictions above historical rolling minimum":
            (
                predictions[PREDICTION_COLUMN]
                >= data[f"RollingMin_{window}"] - 1e-8
            ).all(),

        "Predictions below historical rolling maximum":
            (
                predictions[PREDICTION_COLUMN]
                <= data[f"RollingMax_{window}"] + 1e-8
            ).all(),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print(
        f"\nMOVING AVERAGE VALIDATION — "
        f"{frequency}, WINDOW {window}"
    )

    print("-" * 70)

    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):

        raise AssertionError(
            "Moving average validation failed"
        )

    return len(validation)


def evaluate_moving_average_model(
    predictions,
    training_scales,
    frequency,
    window,
    dataset_name,
):
    """Evaluate moving average forecasts using shared metrics."""

    metrics = evaluate_forecast(
        actual=predictions[TARGET_COLUMN],

        predicted=predictions[PREDICTION_COLUMN],

        stock_codes=predictions["StockCode"],

        training_scales=training_scales,
    )

    return {
        "Model": f"MovingAverage_{window}",

        "Frequency": frequency,

        "Dataset": dataset_name,

        "Window": window,

        "Products": predictions["StockCode"].nunique(),

        **metrics,
    }


def load_moving_average_partition(
    frequency,
    partition,
):
    """Read only required historical features."""

    if frequency not in MOVING_AVERAGE_WINDOWS:

        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    if partition not in ["train", "validation"]:

        raise ValueError(
            "Only training and validation are permitted"
        )

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    required_columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
    ]

    for window in MOVING_AVERAGE_WINDOWS[frequency]:

        required_columns.extend([
            f"RollingMean_{window}",
            f"RollingMin_{window}",
            f"RollingMax_{window}",
        ])

    return pd.read_parquet(
        get_dataset_path(frequency, partition),
        columns=required_columns,
        engine="pyarrow",
    )


def evaluate_partition(
    data,
    training_scales,
    frequency,
    dataset_name,
):
    """Evaluate every supported moving average window."""

    metrics = []

    total_checks = 0

    for window in MOVING_AVERAGE_WINDOWS[frequency]:

        print(
            f"\n{dataset_name.upper()} — "
            f"MOVING AVERAGE {window}"
        )

        print("=" * 70)

        predictions = create_moving_average_predictions(
            data,
            frequency,
            window,
        )

        total_checks += (
            validate_moving_average_predictions(
                data,
                predictions,
                frequency,
                window,
            )
        )

        result = evaluate_moving_average_model(
            predictions,
            training_scales,
            frequency,
            window,
            dataset_name,
        )

        metrics.append(result)

        if (
            dataset_name == "Validation"
            and window == MOVING_AVERAGE_WINDOWS[frequency][0]
        ):

            summarize_predictions(
                predictions,
                frequency,
            )

        del predictions

        gc.collect()

    return metrics, total_checks


def run_moving_average_forecasting(frequency):
    """Evaluate all moving average configurations."""

    print(f"\nFREQUENCY: {frequency}")
    print("=" * 70)

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    train = load_moving_average_partition(
        frequency,
        "train",
    )

    if not train[date_column].lt(
        VALIDATION_START
    ).all():

        raise ValueError(
            "Incorrect training date boundaries"
        )

    training_scales = calculate_training_scales(
        train,
        frequency,
    )

    training_codes = set(train["StockCode"])

    train_metrics, train_checks = evaluate_partition(
        train,
        training_scales,
        frequency,
        "Train",
    )

    del train

    gc.collect()

    validation = load_moving_average_partition(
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

    validation_metrics, validation_checks = (
        evaluate_partition(
            validation,
            training_scales,
            frequency,
            "Validation",
        )
    )

    del validation

    gc.collect()

    return (
        train_metrics + validation_metrics,
        train_checks + validation_checks,
    )


def main():
    """Run daily and weekly moving average experiments."""

    start_time = perf_counter()

    print("MOVING AVERAGE RETAIL DEMAND FORECASTING")
    print("=" * 70)

    all_metrics = []

    total_checks = 0

    for frequency in MOVING_AVERAGE_WINDOWS:

        metrics, checks = (
            run_moving_average_forecasting(
                frequency
            )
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

    print("\nMOVING AVERAGE PERFORMANCE")
    print("=" * 70)

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    validation_results = comparison.loc[
        comparison["Dataset"].eq("Validation")
    ].copy()

    print("\nVALIDATION WINDOW COMPARISON")
    print("=" * 70)

    for frequency in MOVING_AVERAGE_WINDOWS:

        ranked = (
            validation_results.loc[
                validation_results["Frequency"].eq(
                    frequency
                )
            ]
            .sort_values(["MAE", "Window"])
        )

        print(f"\nFrequency: {frequency}")

        print(
            ranked[
                [
                    "Model",
                    "MAE",
                    "RMSE",
                    "WAPE",
                    "MASE",
                    "Bias",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

        print(
            f"\nLowest validation MAE window: "
            f"{ranked.iloc[0]['Model']}"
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

    print("\nMOVING AVERAGE FORECASTING COMPLETED")


if __name__ == "__main__":
    main()
