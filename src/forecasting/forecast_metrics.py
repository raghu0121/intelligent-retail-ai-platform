
"""Reusable evaluation metrics for retail demand forecasting."""

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
)


def validate_forecast_arrays(actual, predicted):
    """Validate actual and predicted demand arrays."""

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if actual.ndim != 1 or predicted.ndim != 1:

        raise ValueError(
            "Forecast arrays must be one-dimensional"
        )

    if actual.size == 0:

        raise ValueError(
            "Forecast arrays cannot be empty"
        )

    if actual.shape != predicted.shape:

        raise ValueError(
            "Actual and predicted shapes must match"
        )

    if not np.isfinite(actual).all():

        raise ValueError(
            "Actual demand contains non-finite values"
        )

    if not np.isfinite(predicted).all():

        raise ValueError(
            "Predictions contain non-finite values"
        )

    if (actual < 0).any():

        raise ValueError(
            "Actual demand cannot be negative"
        )

    if (predicted < 0).any():

        raise ValueError(
            "Predicted demand cannot be negative"
        )

    return actual, predicted


def calculate_mae(actual, predicted):
    """Calculate mean absolute error."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    return float(
        np.mean(np.abs(actual - predicted))
    )


def calculate_rmse(actual, predicted):
    """Calculate root mean squared error."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    return float(
        np.sqrt(
            np.mean((actual - predicted) ** 2)
        )
    )


def calculate_wape(actual, predicted):
    """Calculate weighted absolute percentage error."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    denominator = np.abs(actual).sum()

    if denominator == 0:

        return np.nan

    return float(
        np.abs(actual - predicted).sum()
        / denominator
        * 100
    )


def calculate_bias(actual, predicted):
    """Calculate signed mean forecasting error."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    return float(
        np.mean(predicted - actual)
    )


def calculate_bias_percentage(actual, predicted):
    """Calculate signed error relative to actual demand."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    denominator = actual.sum()

    if denominator == 0:

        return np.nan

    return float(
        (predicted - actual).sum()
        / denominator
        * 100
    )


def calculate_training_scales(train, frequency):
    """Calculate product-specific naive error scales.

    Only training observations must be supplied.
    """

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    required_columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
    ]

    missing = set(required_columns) - set(train.columns)

    if missing:

        raise ValueError(
            f"Missing training columns: {missing}"
        )

    if train.empty:

        raise ValueError(
            "Training data cannot be empty"
        )

    data = (
        train[required_columns]
        .sort_values(["StockCode", date_column])
        .reset_index(drop=True)
    )

    if data.isna().any().any():

        raise ValueError(
            "Training data contains missing values"
        )

    if data.duplicated(
        ["StockCode", date_column]
    ).any():

        raise ValueError(
            "Duplicate training observation keys"
        )

    quantities = data[TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(quantities).all():

        raise ValueError(
            "Training demand contains non-finite values"
        )

    if (quantities < 0).any():

        raise ValueError(
            "Training demand cannot be negative"
        )

    grouped = data.groupby("StockCode")

    date_difference = grouped[date_column].diff()

    expected_interval = pd.Timedelta(
        days=1 if frequency == "D" else 7
    )

    observed_intervals = date_difference.dropna()

    if not observed_intervals.eq(
        expected_interval
    ).all():

        raise ValueError(
            "Training histories contain missing periods"
        )

    # Difference between consecutive training targets.
    data["NaiveAbsoluteError"] = (
        grouped[TARGET_COLUMN].diff().abs()
    )

    scales = (
        data.groupby("StockCode")
        .agg(
            TrainingObservations=(
                TARGET_COLUMN,
                "size",
            ),
            Scale=(
                "NaiveAbsoluteError",
                "mean",
            ),
        )
        .reset_index()
    )

    scales["ValidScale"] = (
        scales["Scale"].notna()
        & np.isfinite(scales["Scale"])
        & scales["Scale"].gt(0)
    )

    return scales


def calculate_mase(
    actual,
    predicted,
    stock_codes,
    training_scales,
):
    """Calculate observation-weighted product-scaled MAE."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    stock_codes = np.asarray(stock_codes)

    if stock_codes.ndim != 1:

        raise ValueError(
            "Stock codes must be one-dimensional"
        )

    if len(stock_codes) != len(actual):

        raise ValueError(
            "Stock codes and demand lengths must match"
        )

    if pd.isna(stock_codes).any():

        raise ValueError(
            "Stock codes cannot be missing"
        )

    if training_scales["StockCode"].duplicated().any():

        raise ValueError(
            "Duplicate product scales"
        )

    scale_map = (
        training_scales
        .set_index("StockCode")["Scale"]
    )

    scales = (
        pd.Series(stock_codes)
        .map(scale_map)
        .to_numpy(dtype=np.float64)
    )

    valid = (
        np.isfinite(scales)
        & (scales > 0)
    )

    coverage = float(
        valid.mean() * 100
    )

    if not valid.any():

        return np.nan, coverage

    scaled_errors = (
        np.abs(
            actual[valid] - predicted[valid]
        )
        / scales[valid]
    )

    mase = float(
        np.mean(scaled_errors)
    )

    return mase, coverage


def evaluate_forecast(
    actual,
    predicted,
    stock_codes=None,
    training_scales=None,
):
    """Calculate a consistent forecasting metric summary."""

    actual, predicted = validate_forecast_arrays(
        actual,
        predicted,
    )

    if (
        (stock_codes is None)
        != (training_scales is None)
    ):

        raise ValueError(
            "Stock codes and training scales "
            "must be supplied together"
        )

    results = {
        "Observations": len(actual),

        "ActualQuantity": float(
            actual.sum()
        ),

        "PredictedQuantity": float(
            predicted.sum()
        ),

        "ZeroDemandPct": float(
            np.mean(actual == 0) * 100
        ),

        "MAE": calculate_mae(
            actual,
            predicted,
        ),

        "RMSE": calculate_rmse(
            actual,
            predicted,
        ),

        "WAPE": calculate_wape(
            actual,
            predicted,
        ),

        "Bias": calculate_bias(
            actual,
            predicted,
        ),

        "BiasPct": calculate_bias_percentage(
            actual,
            predicted,
        ),

        "MASE": np.nan,

        "MASECoveragePct": np.nan,
    }

    if stock_codes is not None:

        mase, coverage = calculate_mase(
            actual,
            predicted,
            stock_codes,
            training_scales,
        )

        results["MASE"] = mase

        results["MASECoveragePct"] = coverage

    return results


def validate_metrics():
    """Verify metrics using independently calculated examples."""

    actual = np.array(
        [10, 15, 0, 20, 5],
        dtype=np.float64,
    )

    predicted = np.array(
        [8, 12, 4, 18, 8],
        dtype=np.float64,
    )

    results = evaluate_forecast(
        actual,
        predicted,
    )

    perfect = evaluate_forecast(
        actual,
        actual,
    )

    zero_actual = evaluate_forecast(
        [0, 0, 0],
        [1, 2, 3],
    )

    overforecast = evaluate_forecast(
        [10, 20],
        [12, 22],
    )

    underforecast = evaluate_forecast(
        [10, 20],
        [8, 18],
    )

    train = pd.DataFrame({
        "StockCode": ["A"] * 4 + ["B"] * 4,

        "DemandDate": list(
            pd.date_range(
                "2011-01-01",
                periods=4,
                freq="D",
            )
        ) * 2,

        TARGET_COLUMN: [
            2, 4, 6, 8,
            5, 5, 5, 5,
        ],
    })

    scales = calculate_training_scales(
        train,
        "D",
    )

    scale_map = scales.set_index("StockCode")

    mase, coverage = calculate_mase(
        actual=[10, 20, 5],
        predicted=[8, 16, 3],
        stock_codes=["A", "A", "B"],
        training_scales=scales,
    )

    missing_mase, missing_coverage = calculate_mase(
        actual=[5],
        predicted=[3],
        stock_codes=["UNKNOWN"],
        training_scales=scales,
    )

    checks = {
        "MAE calculation":
            np.isclose(results["MAE"], 2.8),

        "RMSE calculation":
            np.isclose(
                results["RMSE"],
                np.sqrt(8.4),
            ),

        "WAPE calculation":
            np.isclose(results["WAPE"], 28),

        "Bias calculation":
            np.isclose(results["Bias"], 0),

        "Bias percentage":
            np.isclose(results["BiasPct"], 0),

        "Actual quantity":
            results["ActualQuantity"] == 50,

        "Predicted quantity":
            results["PredictedQuantity"] == 50,

        "Observation count":
            results["Observations"] == 5,

        "Zero demand percentage":
            np.isclose(
                results["ZeroDemandPct"],
                20,
            ),

        "Perfect forecast MAE":
            perfect["MAE"] == 0,

        "Perfect forecast RMSE":
            perfect["RMSE"] == 0,

        "Perfect forecast WAPE":
            perfect["WAPE"] == 0,

        "Perfect forecast bias":
            perfect["Bias"] == 0,

        "Zero actual WAPE undefined":
            np.isnan(zero_actual["WAPE"]),

        "Zero actual bias percentage undefined":
            np.isnan(zero_actual["BiasPct"]),

        "Overforecast bias positive":
            overforecast["Bias"] > 0,

        "Underforecast bias negative":
            underforecast["Bias"] < 0,

        "Product A training scale":
            np.isclose(
                scale_map.loc["A", "Scale"],
                2,
            ),

        "Constant product scale zero":
            scale_map.loc["B", "Scale"] == 0,

        "Constant product scale invalid":
            not scale_map.loc["B", "ValidScale"],

        "Product-scaled MASE":
            np.isclose(mase, 1.5),

        "MASE coverage":
            np.isclose(
                coverage,
                200 / 3,
            ),

        "Missing product scale undefined":
            np.isnan(missing_mase),

        "Missing product scale coverage":
            missing_coverage == 0,
    }

    invalid_examples = {
        "Empty arrays rejected":
            ([], []),

        "Mismatched arrays rejected":
            ([1, 2], [1]),

        "Negative actual rejected":
            ([-1], [1]),

        "Negative forecast rejected":
            ([1], [-1]),

        "NaN actual rejected":
            ([np.nan], [1]),

        "Infinite forecast rejected":
            ([1], [np.inf]),

        "Two-dimensional arrays rejected":
            ([[1, 2]], [[1, 2]]),
    }

    for name, arrays in invalid_examples.items():

        try:

            validate_forecast_arrays(*arrays)

        except ValueError:

            checks[name] = True

        else:

            checks[name] = False

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nMETRIC VALIDATION")
    print("=" * 70)

    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):

        raise AssertionError(
            "Forecast metric validation failed"
        )

    return results


def main():
    """Run synthetic metric verification."""

    print("FORECASTING EVALUATION METRICS")
    print("=" * 70)

    results = validate_metrics()

    print("\nSYNTHETIC FORECAST RESULTS")
    print("=" * 70)

    print(
        pd.DataFrame([results])
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nFORECAST METRICS IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":
    main()
