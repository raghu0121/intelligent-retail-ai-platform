
"""Leakage-aware simple exponential smoothing forecasts."""

import gc
from time import perf_counter

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
)

from src.forecasting.forecast_metrics import (
    calculate_training_scales,
    evaluate_forecast,
)

from src.forecasting.baseline_comparison import (
    load_comparison_partition,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

ALPHA_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9]

SUPPORTED_FREQUENCIES = ["D", "W-MON"]

PREDICTION_COLUMN = "PredictedDemand"


# ==========================================================
# PARAMETER VALIDATION
# ==========================================================


def validate_alpha(alpha):
    """Validate the smoothing parameter."""

    alpha = float(alpha)

    if not np.isfinite(alpha):
        raise ValueError(
            "Alpha must be finite."
        )

    if not 0 < alpha <= 1:
        raise ValueError(
            "Alpha must be greater than 0 "
            "and less than or equal to 1."
        )

    return alpha


def get_ses_model_name(alpha):
    """Return a consistent model configuration name."""

    alpha = validate_alpha(alpha)

    return f"SES_{alpha:.2f}"


# ==========================================================
# CORE SES ALGORITHM
# ==========================================================


def forecast_ses_sequence(
    actual,
    alpha,
    initial_level=None,
):
    """
    Generate chronological one-step-ahead SES forecasts.

    Predictions are generated before observing the
    corresponding actual demand.

    If no historical state exists, the first observation
    initializes the model and receives a NaN prediction.
    """

    alpha = validate_alpha(alpha)

    actual = np.asarray(
        actual,
        dtype=np.float64,
    )

    if actual.ndim != 1 or actual.size == 0:
        raise ValueError(
            "Demand must be a nonempty one-dimensional array."
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            "Demand contains nonfinite values."
        )

    if (actual < 0).any():
        raise ValueError(
            "Demand cannot be negative."
        )

    predictions = np.empty(
        actual.size,
        dtype=np.float64,
    )

    if initial_level is None:

        level = float(actual[0])

        predictions[0] = np.nan

        start = 1

    else:

        level = float(initial_level)

        if not np.isfinite(level) or level < 0:
            raise ValueError(
                "Initial level must be finite and nonnegative."
            )

        start = 0

    for i in range(start, actual.size):

        # Forecast before observing current demand.
        predictions[i] = level

        # Update only after observing actual demand.
        level = (
            alpha * actual[i]
            + (1 - alpha) * level
        )

    return predictions, float(level)


# ==========================================================
# PRODUCT SEQUENCE VALIDATION
# ==========================================================


def validate_sequence_data(data, frequency):
    """Validate product-level chronological sequences."""

    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    required = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
    ]

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if data.empty:
        raise ValueError(
            "Forecasting dataset is empty."
        )

    if data[required].isna().any().any():
        raise ValueError(
            "Forecasting dataset contains missing values."
        )

    if data.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError(
            "Duplicate product-period observations."
        )

    demand = data[TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(demand).all():
        raise ValueError(
            "Demand contains nonfinite values."
        )

    if (demand < 0).any():
        raise ValueError(
            "Demand contains negative values."
        )

    ordered = data[required].sort_values(
        ["StockCode", date_column]
    ).reset_index(drop=True)

    expected_days = (
        1 if frequency == "D" else 7
    )

    differences = ordered.groupby(
        "StockCode",
        sort=False,
    )[date_column].diff().dropna()

    if not differences.eq(
        pd.Timedelta(days=expected_days)
    ).all():
        raise ValueError(
            "Product sequences contain missing periods."
        )

    return ordered


# ==========================================================
# PRODUCT-LEVEL SES FORECASTING
# ==========================================================


def create_ses_predictions(
    data,
    frequency,
    alpha,
    initial_states=None,
):
    """
    Forecast independent product sequences.

    State values contain the final smoothed level and
    the last observed date for each product.
    """

    alpha = validate_alpha(alpha)

    ordered = validate_sequence_data(
        data,
        frequency,
    )

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    expected_days = (
        1 if frequency == "D" else 7
    )

    states = (
        {}
        if initial_states is None
        else dict(initial_states)
    )

    predictions = np.empty(
        len(ordered),
        dtype=np.float64,
    )

    for stock_code, group in ordered.groupby(
        "StockCode",
        sort=False,
    ):

        actual = group[
            TARGET_COLUMN
        ].to_numpy(dtype=np.float64)

        initial_level = None

        if initial_states is not None:

            if stock_code not in states:
                raise ValueError(
                    f"No training state for {stock_code}"
                )

            previous_level, previous_date = (
                states[stock_code]
            )

            first_date = group[
                date_column
            ].iloc[0]

            expected_date = (
                previous_date
                + pd.Timedelta(days=expected_days)
            )

            if first_date != expected_date:
                raise ValueError(
                    f"Nonconsecutive state transition "
                    f"for {stock_code}"
                )

            initial_level = previous_level

        product_predictions, final_level = (
            forecast_ses_sequence(
                actual,
                alpha,
                initial_level,
            )
        )

        predictions[
            group.index.to_numpy()
        ] = product_predictions

        states[stock_code] = (
            final_level,
            group[date_column].iloc[-1],
        )

    results = ordered.copy()

    results[PREDICTION_COLUMN] = predictions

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

    return results, states


# ==========================================================
# FORECAST VALIDATION
# ==========================================================


def validate_ses_predictions(
    data,
    predictions,
    frequency,
    alpha,
    initial_states=None,
):
    """Validate alignment, initialization and recurrence."""

    ordered = validate_sequence_data(
        data,
        frequency,
    )

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    key_columns = [
        "StockCode",
        date_column,
    ]

    valid = predictions[
        PREDICTION_COLUMN
    ].notna()

    forecast = predictions.loc[
        valid,
        PREDICTION_COLUMN,
    ].to_numpy()

    first_rows = predictions.groupby(
        "StockCode",
        sort=False,
    ).head(1)

    previous_prediction = predictions.groupby(
        "StockCode",
        sort=False,
    )[PREDICTION_COLUMN].shift(1)

    previous_actual = predictions.groupby(
        "StockCode",
        sort=False,
    )[TARGET_COLUMN].shift(1)

    expected = (
        alpha * previous_actual
        + (1 - alpha) * previous_prediction
    )

    recurrence_rows = expected.notna()

    checks = {
        "Observation count preserved":
            len(data) == len(predictions),

        "Product-period keys preserved":
            ordered[key_columns].equals(
                predictions[key_columns]
            ),

        "Actual demand preserved":
            ordered[TARGET_COLUMN].equals(
                predictions[TARGET_COLUMN]
            ),

        "Unique product-period keys":
            not predictions.duplicated(
                key_columns
            ).any(),

        "Forecast values are finite":
            np.isfinite(forecast).all(),

        "Forecast values are nonnegative":
            (forecast >= 0).all(),

        "Signed errors are correct":
            np.allclose(
                predictions.loc[valid, "Error"],
                forecast
                - predictions.loc[valid, TARGET_COLUMN],
            ),

        "Absolute errors are correct":
            np.allclose(
                predictions.loc[valid, "AbsoluteError"],
                np.abs(
                    predictions.loc[valid, "Error"]
                ),
            ),

        "Squared errors are correct":
            np.allclose(
                predictions.loc[valid, "SquaredError"],
                predictions.loc[valid, "Error"] ** 2,
            ),

        "SES recurrence is correct":
            np.allclose(
                predictions.loc[
                    recurrence_rows,
                    PREDICTION_COLUMN,
                ],
                expected.loc[recurrence_rows],
            ),
    }

    if initial_states is None:

        second_rows = (
            predictions.groupby(
                "StockCode",
                sort=False,
            ).cumcount().eq(1)
        )

        checks["Initialization forecasts excluded"] = (
            first_rows[PREDICTION_COLUMN].isna().all()
            and predictions[PREDICTION_COLUMN]
            .isna().sum() == len(first_rows)
        )

        checks["Second forecast equals first actual"] = (
            np.allclose(
                predictions.loc[
                    second_rows,
                    PREDICTION_COLUMN,
                ],
                previous_actual.loc[second_rows],
            )
        )

    else:

        expected_first = first_rows[
            "StockCode"
        ].map({
            code: state[0]
            for code, state in initial_states.items()
        })

        checks["Every validation row forecasted"] = (
            valid.all()
        )

        checks["Training state carried forward"] = (
            np.allclose(
                first_rows[PREDICTION_COLUMN],
                expected_first,
            )
        )

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"SES validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def validate_ses_algorithm():
    """Verify mathematical correctness and temporal safety."""

    actual = np.array(
        [10, 20, 15, 25, 30],
        dtype=np.float64,
    )

    predicted, final_level = (
        forecast_ses_sequence(
            actual,
            alpha=0.3,
        )
    )

    checks = {
        "First observation initializes state":
            np.isnan(predicted[0]),

        "Manual SES calculation matches":
            np.allclose(
                predicted[1:],
                [10, 13, 13.6, 17.02],
            ),

        "Final smoothed level is correct":
            np.isclose(final_level, 20.914),
    }

    naive, _ = forecast_ses_sequence(
        actual,
        alpha=1.0,
    )

    checks["Alpha one equals naive forecasting"] = (
        np.array_equal(
            naive[1:],
            actual[:-1],
        )
    )

    constant, final_constant = (
        forecast_ses_sequence(
            [10, 10, 10, 10],
            alpha=0.3,
        )
    )

    checks["Constant demand remains constant"] = (
        np.allclose(constant[1:], 10)
        and np.isclose(final_constant, 10)
    )

    zero, final_zero = forecast_ses_sequence(
        [0, 0, 0],
        alpha=0.5,
    )

    checks["Zero demand remains zero"] = (
        np.allclose(zero[1:], 0)
        and final_zero == 0
    )

    changed = actual.copy()

    changed[3:] += 10000

    modified, _ = forecast_ses_sequence(
        changed,
        alpha=0.3,
    )

    checks["Future targets cannot change earlier forecasts"] = (
        np.allclose(
            predicted[:4],
            modified[:4],
            equal_nan=True,
        )
    )

    first, state = forecast_ses_sequence(
        actual[:3],
        alpha=0.3,
    )

    second, continued_state = (
        forecast_ses_sequence(
            actual[3:],
            alpha=0.3,
            initial_level=state,
        )
    )

    checks["State continuation equals uninterrupted run"] = (
        np.allclose(
            np.concatenate([first, second]),
            predicted,
            equal_nan=True,
        )
        and np.isclose(
            continued_state,
            final_level,
        )
    )

    for invalid_alpha in [
        0,
        -0.1,
        1.1,
        np.nan,
        np.inf,
    ]:

        rejected = False

        try:
            validate_alpha(invalid_alpha)

        except ValueError:
            rejected = True

        checks[
            f"Invalid alpha rejected: {invalid_alpha}"
        ] = rejected

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "SES algorithm verification failed."
        )

    return len(checks)


# ==========================================================
# EVALUATION
# ==========================================================


def evaluate_ses_model(
    predictions,
    training_scales,
    frequency,
    alpha,
    dataset_name,
):
    """Evaluate forecasts using existing shared metrics."""

    valid = predictions.loc[
        predictions[PREDICTION_COLUMN].notna()
    ]

    metrics = evaluate_forecast(
        actual=valid[TARGET_COLUMN],
        predicted=valid[PREDICTION_COLUMN],
        stock_codes=valid["StockCode"],
        training_scales=training_scales,
    )

    return {
        "Model": get_ses_model_name(alpha),
        "Frequency": frequency,
        "Dataset": dataset_name,
        "Alpha": alpha,
        "Products": valid["StockCode"].nunique(),
        **metrics,
    }


# ==========================================================
# DAILY AND WEEKLY EXPERIMENTS
# ==========================================================


def run_ses_forecasting(frequency):
    """Evaluate SES configurations chronologically."""

    print("\n" + "=" * 70)

    print(
        f"SES FORECASTING | FREQUENCY: {frequency}"
    )

    print("=" * 70)

    train = load_comparison_partition(
        frequency,
        "train",
    )

    validation = load_comparison_partition(
        frequency,
        "validation",
    )

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    required = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
    ]

    train = train[required].copy()

    validation = validation[required].copy()

    training_scales = calculate_training_scales(
        train,
        frequency,
    )

    train_codes = set(train["StockCode"])

    validation_codes = set(
        validation["StockCode"]
    )

    if not validation_codes.issubset(train_codes):
        raise ValueError(
            "Validation contains unseen products."
        )

    if train[date_column].max() >= (
        validation[date_column].min()
    ):
        raise ValueError(
            "Training and validation periods overlap."
        )

    results = []

    total_checks = 0

    for alpha in ALPHA_VALUES:

        started = perf_counter()

        print(
            f"\nEvaluating {get_ses_model_name(alpha)}"
        )

        train_predictions, states = (
            create_ses_predictions(
                train,
                frequency,
                alpha,
            )
        )

        total_checks += validate_ses_predictions(
            train,
            train_predictions,
            frequency,
            alpha,
        )

        train_metrics = evaluate_ses_model(
            train_predictions,
            training_scales,
            frequency,
            alpha,
            "Train",
        )

        results.append(train_metrics)

        del train_predictions

        gc.collect()

        validation_predictions, _ = (
            create_ses_predictions(
                validation,
                frequency,
                alpha,
                initial_states=states,
            )
        )

        total_checks += validate_ses_predictions(
            validation,
            validation_predictions,
            frequency,
            alpha,
            initial_states=states,
        )

        validation_metrics = evaluate_ses_model(
            validation_predictions,
            training_scales,
            frequency,
            alpha,
            "Validation",
        )

        results.append(validation_metrics)

        print(
            f"Validation MAE: "
            f"{validation_metrics['MAE']:.6f}"
        )

        print(
            f"Validation WAPE: "
            f"{validation_metrics['WAPE']:.4f}%"
        )

        print(
            f"Elapsed: "
            f"{perf_counter() - started:.4f} seconds"
        )

        del validation_predictions, states

        gc.collect()

    del train, validation, training_scales

    gc.collect()

    return results, total_checks


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("SIMPLE EXPONENTIAL SMOOTHING")

    print("=" * 70)

    total_checks = validate_ses_algorithm()

    results = []

    for frequency in SUPPORTED_FREQUENCIES:

        metrics, checks = run_ses_forecasting(
            frequency
        )

        results.extend(metrics)

        total_checks += checks

    comparison = pd.DataFrame(results)

    columns = [
        "Frequency",
        "Dataset",
        "Model",
        "Alpha",
        "Observations",
        "MAE",
        "RMSE",
        "WAPE",
        "MASE",
        "BiasPct",
    ]

    print("\nCOMPLETE SES EVALUATION")

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    validation = comparison.loc[
        comparison["Dataset"].eq("Validation")
    ].sort_values(
        ["Frequency", "MAE", "RMSE", "Alpha"]
    )

    print("\nVALIDATION RANKING")

    print(
        validation[columns]
        .round(4)
        .to_string(index=False)
    )

    leaders = validation.groupby(
        "Frequency",
        sort=False,
    ).head(1)

    print("\nLEADING SES CONFIGURATIONS")

    print(
        leaders[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Candidate configurations: "
        f"{len(ALPHA_VALUES) * len(SUPPORTED_FREQUENCIES)}"
    )

    print(
        f"Evaluation results: {len(comparison)}"
    )

    print(
        f"Validation checks passed: {total_checks}"
    )

    print("Test dataset used: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("SIMPLE EXPONENTIAL SMOOTHING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
