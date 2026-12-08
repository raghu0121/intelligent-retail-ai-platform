
"""Croston forecasting for intermittent retail demand."""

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

from src.forecasting.exponential_smoothing import (
    validate_alpha,
    validate_sequence_data,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

CROSTON_ALPHA_VALUES = [0.1, 0.2, 0.3]

SUPPORTED_FREQUENCIES = ["D", "W-MON"]

PREDICTION_COLUMN = "PredictedDemand"


def get_croston_model_name(alpha, corrected=False):
    """Return a consistent model configuration name."""

    alpha = validate_alpha(alpha)

    prefix = "SBA" if corrected else "Croston"

    return f"{prefix}_{alpha:.2f}"


# ==========================================================
# CORE CROSTON ALGORITHM
# ==========================================================


def forecast_croston_sequence(
    actual,
    alpha,
    initial_state=None,
    corrected=False,
):
    """
    Generate chronological intermittent demand forecasts.

    State consists of:
        demand_size
        demand_interval
        elapsed_periods

    Forecasts are generated before observing current demand.

    Before the first positive observation, the forecast
    is zero because no positive demand history exists.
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

    if initial_state is None:

        demand_size = 0.0

        demand_interval = 0.0

        elapsed_periods = 0

    else:

        demand_size, demand_interval, elapsed_periods = (
            initial_state
        )

        values = np.asarray(
            initial_state,
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                "State contains nonfinite values."
            )

        if (values < 0).any():
            raise ValueError(
                "State cannot contain negative values."
            )

        if elapsed_periods != int(elapsed_periods):
            raise ValueError(
                "Elapsed periods must be an integer."
            )

        if (demand_size == 0) != (demand_interval == 0):
            raise ValueError(
                "Inconsistent initialization state."
            )

        if demand_size > 0 and demand_interval < 1:
            raise ValueError(
                "Demand interval must be at least one."
            )

        elapsed_periods = int(elapsed_periods)

    correction_factor = (
        1 - alpha / 2
        if corrected
        else 1.0
    )

    predictions = np.empty(
        actual.size,
        dtype=np.float64,
    )

    for i, demand in enumerate(actual):

        # Step 1: Forecast using historical state only.
        if demand_interval > 0:

            predictions[i] = (
                correction_factor
                * demand_size
                / demand_interval
            )

        else:

            predictions[i] = 0.0

        # Step 2: Observe the current period.
        elapsed_periods += 1

        # Step 3: Update state only for positive demand.
        if demand > 0:

            if demand_interval == 0:

                # First positive demand event.
                demand_size = float(demand)

                demand_interval = float(
                    elapsed_periods
                )

            else:

                demand_size = (
                    alpha * demand
                    + (1 - alpha) * demand_size
                )

                demand_interval = (
                    alpha * elapsed_periods
                    + (1 - alpha) * demand_interval
                )

            # Reset the interval counter.
            elapsed_periods = 0

    final_state = (
        float(demand_size),
        float(demand_interval),
        int(elapsed_periods),
    )

    return predictions, final_state


# ==========================================================
# PRODUCT-LEVEL FORECASTING
# ==========================================================


def create_croston_predictions(
    data,
    frequency,
    alpha,
    initial_states=None,
    corrected=False,
):
    """Generate independent forecasts for every product."""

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

        initial_state = None

        if initial_states is not None:

            if stock_code not in states:
                raise ValueError(
                    f"No training state for {stock_code}"
                )

            previous_state, previous_date = (
                states[stock_code]
            )

            expected_date = (
                previous_date
                + pd.Timedelta(days=expected_days)
            )

            if group[date_column].iloc[0] != expected_date:
                raise ValueError(
                    f"Nonconsecutive state transition "
                    f"for {stock_code}"
                )

            initial_state = previous_state

        product_predictions, final_state = (
            forecast_croston_sequence(
                actual,
                alpha,
                initial_state=initial_state,
                corrected=corrected,
            )
        )

        predictions[
            group.index.to_numpy()
        ] = product_predictions

        states[stock_code] = (
            final_state,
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
# PREDICTION VALIDATION
# ==========================================================


def validate_croston_predictions(
    data,
    predictions,
    frequency,
    alpha,
    initial_states=None,
    corrected=False,
):
    """Validate alignment, errors and state continuity."""

    alpha = validate_alpha(alpha)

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

    forecast = predictions[
        PREDICTION_COLUMN
    ].to_numpy(dtype=np.float64)

    actual = predictions[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float64)

    previous_actual = predictions.groupby(
        "StockCode",
        sort=False,
    )[TARGET_COLUMN].shift(1)

    previous_forecast = predictions.groupby(
        "StockCode",
        sort=False,
    )[PREDICTION_COLUMN].shift(1)

    zero_previous = previous_actual.eq(0)

    first_rows = predictions.groupby(
        "StockCode",
        sort=False,
    ).head(1)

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

        "Every observation forecasted":
            predictions[PREDICTION_COLUMN]
            .notna().all(),

        "Finite predictions":
            np.isfinite(forecast).all(),

        "Nonnegative predictions":
            (forecast >= 0).all(),

        "Signed errors correct":
            np.allclose(
                predictions["Error"],
                forecast - actual,
            ),

        "Absolute errors correct":
            np.allclose(
                predictions["AbsoluteError"],
                np.abs(forecast - actual),
            ),

        "Squared errors correct":
            np.allclose(
                predictions["SquaredError"],
                (forecast - actual) ** 2,
            ),

        "Zero demand does not change next forecast":
            np.allclose(
                predictions.loc[
                    zero_previous,
                    PREDICTION_COLUMN,
                ],
                previous_forecast.loc[
                    zero_previous
                ],
            ),
    }

    if initial_states is None:

        checks["Initial forecasts equal zero"] = (
            first_rows[PREDICTION_COLUMN]
            .eq(0).all()
        )

    else:

        correction_factor = (
            1 - alpha / 2
            if corrected
            else 1.0
        )

        expected = {}

        for code, state_record in initial_states.items():

            state, _ = state_record

            size, interval, _ = state

            expected[code] = (
                correction_factor * size / interval
                if interval > 0
                else 0.0
            )

        expected_first = first_rows[
            "StockCode"
        ].map(expected)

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
            f"Croston validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def validate_croston_algorithm():
    """Verify mathematical correctness and temporal safety."""

    actual = np.array(
        [0, 0, 12, 0, 0, 0, 8, 0],
        dtype=np.float64,
    )

    predicted, final_state = (
        forecast_croston_sequence(
            actual,
            alpha=0.2,
        )
    )

    expected_size = (
        0.2 * 8 + 0.8 * 12
    )

    expected_interval = (
        0.2 * 4 + 0.8 * 3
    )

    expected_forecast = (
        expected_size / expected_interval
    )

    checks = {
        "No future initialization leakage":
            np.allclose(
                predicted[:3],
                0,
            ),

        "First positive demand initializes correctly":
            np.isclose(
                predicted[3],
                12 / 3,
            ),

        "Forecast unchanged during zero periods":
            np.allclose(
                predicted[3:7],
                4,
            ),

        "Demand size smoothing correct":
            np.isclose(
                final_state[0],
                expected_size,
            ),

        "Demand interval smoothing correct":
            np.isclose(
                final_state[1],
                expected_interval,
            ),

        "Updated forecast correct":
            np.isclose(
                predicted[7],
                expected_forecast,
            ),

        "Elapsed counter correct":
            final_state[2] == 1,
    }

    zeros, zero_state = forecast_croston_sequence(
        [0, 0, 0, 0],
        alpha=0.2,
    )

    checks["All-zero demand remains zero"] = (
        np.allclose(zeros, 0)
        and zero_state == (0.0, 0.0, 4)
    )

    constant, _ = forecast_croston_sequence(
        [10, 10, 10, 10],
        alpha=0.2,
    )

    checks["Constant positive demand remains constant"] = (
        np.allclose(
            constant[1:],
            10,
        )
    )

    changed = actual.copy()

    changed[5:] += 10000

    modified, _ = forecast_croston_sequence(
        changed,
        alpha=0.2,
    )

    checks["Future demand cannot change earlier forecasts"] = (
        np.allclose(
            predicted[:6],
            modified[:6],
        )
    )

    first, state = forecast_croston_sequence(
        actual[:5],
        alpha=0.2,
    )

    second, continued_state = (
        forecast_croston_sequence(
            actual[5:],
            alpha=0.2,
            initial_state=state,
        )
    )

    checks["State continuation preserves predictions"] = (
        np.allclose(
            np.concatenate([first, second]),
            predicted,
        )
    )

    checks["State continuation preserves final state"] = (
        np.allclose(
            continued_state,
            final_state,
        )
    )

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

    if not all(checks.values()):
        raise AssertionError(
            "Croston algorithm verification failed."
        )

    return len(checks)


# ==========================================================
# MODEL EVALUATION
# ==========================================================


def evaluate_croston_model(
    predictions,
    training_scales,
    frequency,
    alpha,
    dataset_name,
    corrected=False,
):
    """Reuse the existing shared forecasting metrics."""

    metrics = evaluate_forecast(
        actual=predictions[TARGET_COLUMN],
        predicted=predictions[PREDICTION_COLUMN],
        stock_codes=predictions["StockCode"],
        training_scales=training_scales,
    )

    return {
        "Model": get_croston_model_name(
            alpha,
            corrected,
        ),
        "Frequency": frequency,
        "Dataset": dataset_name,
        "Alpha": alpha,
        "Products": predictions["StockCode"].nunique(),
        **metrics,
    }


# ==========================================================
# DAILY AND WEEKLY EXPERIMENTS
# ==========================================================


def run_croston_forecasting(
    frequency,
    corrected=False,
):
    """Evaluate intermittent demand configurations."""

    model_family = (
        "SBA" if corrected else "Croston"
    )

    print("\n" + "=" * 70)

    print(
        f"{model_family} FORECASTING | "
        f"FREQUENCY: {frequency}"
    )

    print("=" * 70)

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    required = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
    ]

    train = load_comparison_partition(
        frequency,
        "train",
    )[required].copy()

    validation = load_comparison_partition(
        frequency,
        "validation",
    )[required].copy()

    training_scales = calculate_training_scales(
        train,
        frequency,
    )

    if not set(validation["StockCode"]).issubset(
        set(train["StockCode"])
    ):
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

    for alpha in CROSTON_ALPHA_VALUES:

        started = perf_counter()

        print(
            f"\nEvaluating "
            f"{get_croston_model_name(alpha, corrected)}"
        )

        train_predictions, states = (
            create_croston_predictions(
                train,
                frequency,
                alpha,
                corrected=corrected,
            )
        )

        total_checks += validate_croston_predictions(
            train,
            train_predictions,
            frequency,
            alpha,
            corrected=corrected,
        )

        results.append(
            evaluate_croston_model(
                train_predictions,
                training_scales,
                frequency,
                alpha,
                "Train",
                corrected=corrected,
            )
        )

        del train_predictions

        gc.collect()

        validation_predictions, _ = (
            create_croston_predictions(
                validation,
                frequency,
                alpha,
                initial_states=states,
                corrected=corrected,
            )
        )

        total_checks += validate_croston_predictions(
            validation,
            validation_predictions,
            frequency,
            alpha,
            initial_states=states,
            corrected=corrected,
        )

        validation_metrics = evaluate_croston_model(
            validation_predictions,
            training_scales,
            frequency,
            alpha,
            "Validation",
            corrected=corrected,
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

    print("CROSTON INTERMITTENT DEMAND FORECASTING")

    print("=" * 70)

    total_checks = validate_croston_algorithm()

    results = []

    for frequency in SUPPORTED_FREQUENCIES:

        metrics, checks = run_croston_forecasting(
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

    print("\nCOMPLETE CROSTON EVALUATION")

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

    print("\nLEADING CROSTON CONFIGURATIONS")

    print(
        leaders[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Candidate configurations: "
        f"{len(CROSTON_ALPHA_VALUES) * len(SUPPORTED_FREQUENCIES)}"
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

    print("CROSTON FORECASTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
