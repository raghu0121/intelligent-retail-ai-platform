
"""Unit tests for final demand forecasting components."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting.product_diagnostics import (
    safe_divide,
    classify_products,
    create_priority_report,
)

from src.forecasting.forecast_uncertainty import (
    calculate_residual_quantile,
    create_prediction_interval,
    evaluate_prediction_interval,
)

from src.forecasting.forecast_inference import (
    DemandForecastEngine,
)


# ==========================================================
# SAFE DIVISION TESTS
# ==========================================================


def test_safe_divide_normal_values():

    result = safe_divide(
        [10, 20, 30],
        [2, 4, 5],
    )

    np.testing.assert_allclose(
        result,
        [5, 5, 6],
    )


def test_safe_divide_zero_denominator():

    result = safe_divide(
        [10, 0],
        [0, 0],
    )

    assert np.isnan(result).all()


def test_safe_divide_scalar():

    result = safe_divide(20, 4)

    assert result.item() == 5


def test_safe_divide_broadcasting():

    result = safe_divide(
        [10, 20, 30],
        10,
    )

    np.testing.assert_allclose(
        result,
        [1, 2, 3],
    )


# ==========================================================
# PRODUCT DIAGNOSTICS TESTS
# ==========================================================


@pytest.fixture
def product_metrics():

    return pd.DataFrame({

        "StockCode": [
            "A", "B", "C", "D", "E"
        ],

        "ActualQuantity": [
            100, 100, 100, 0, 0
        ],

        "PredictedQuantity": [
            50, 150, 100, 20, 0
        ],

        "BiasPct": [
            -50, 50, 0, np.nan, np.nan
        ],

        "MAE": [
            5, 5, 2, 2, 0
        ],

        "NaiveMAE": [
            8, 3, 2, 0, 0
        ],

        "WAPE": [
            50, 120, 20, np.nan, np.nan
        ],

        "ZeroDemandPct": [
            20, 50, 75, 100, 100
        ],

        "TotalAbsoluteError": [
            50, 120, 20, 20, 0
        ],

        "ErrorContributionPct": [
            50 / 210 * 100,
            120 / 210 * 100,
            20 / 210 * 100,
            20 / 210 * 100,
            0,
        ],
    })


def test_underforecasting_classification(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[0, "BiasCategory"]
        == "Underforecasting"
    )


def test_overforecasting_classification(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[1, "BiasCategory"]
        == "Overforecasting"
    )


def test_within_bias_threshold(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[2, "BiasCategory"]
        == "WithinBiasThreshold"
    )


def test_zero_demand_with_forecast(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[3, "BiasCategory"]
        == "ZeroDemandWithForecast"
    )


def test_zero_demand_without_forecast(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[4, "BiasCategory"]
        == "ZeroDemandNoForecast"
    )


def test_benchmark_comparison(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert result[
        "BenchmarkComparison"
    ].tolist() == [

        "BetterThanNaive",

        "WorseThanNaive",

        "Tie",

        "WorseThanNaive",

        "Tie",
    ]


def test_high_relative_error(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[1, "ErrorCategory"]
        == "HighRelativeError"
    )


def test_undefined_wape(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert (
        result.loc[3, "ErrorCategory"]
        == "UndefinedWAPE"
    )


def test_demand_sparsity(
    product_metrics,
):

    result = classify_products(
        product_metrics
    )

    assert result[
        "DemandSparsity"
    ].tolist() == [

        "LowSparsity",

        "Sparse",

        "VerySparse",

        "AllZero",

        "AllZero",
    ]


def test_priority_report(
    product_metrics,
):

    result = create_priority_report(
        product_metrics
    )

    assert result.iloc[0]["StockCode"] == "B"

    assert result[
        "TotalAbsoluteError"
    ].is_monotonic_decreasing

    assert result["ErrorRank"].tolist() == [
        1, 2, 3, 4, 5
    ]

    assert np.isclose(
        result[
            "CumulativeErrorContributionPct"
        ].iloc[-1],
        100,
    )


def test_classification_does_not_mutate_input(
    product_metrics,
):

    original = product_metrics.copy(
        deep=True
    )

    classify_products(product_metrics)

    pd.testing.assert_frame_equal(
        product_metrics,
        original,
    )


# ==========================================================
# CALIBRATION QUANTILE TESTS
# ==========================================================


@pytest.mark.parametrize(
    "coverage,expected",
    [
        (0.80, 81),
        (0.90, 91),
        (0.95, 96),
    ],
)
def test_residual_quantile(
    coverage,
    expected,
):

    residuals = np.arange(
        1, 101
    )

    assert calculate_residual_quantile(
        residuals,
        coverage,
    ) == expected


@pytest.mark.parametrize(
    "residuals",
    [
        [],
        [-1, 2, 3],
        [1, np.nan, 3],
        [1, np.inf, 3],
        [[1, 2], [3, 4]],
    ],
)
def test_invalid_residuals(residuals):

    with pytest.raises(ValueError):

        calculate_residual_quantile(
            residuals,
            0.80,
        )


@pytest.mark.parametrize(
    "coverage",
    [0, 1, -0.5, 1.5],
)
def test_invalid_coverage(coverage):

    with pytest.raises(ValueError):

        calculate_residual_quantile(
            np.arange(100),
            coverage,
        )


def test_insufficient_calibration_samples():

    with pytest.raises(ValueError):

        calculate_residual_quantile(
            [1, 2],
            0.95,
        )


def test_quantile_ordering():

    residuals = np.arange(100)

    quantiles = [

        calculate_residual_quantile(
            residuals,
            coverage,
        )

        for coverage in [
            0.80, 0.90, 0.95
        ]
    ]

    assert quantiles == sorted(
        quantiles
    )


# ==========================================================
# PREDICTION INTERVAL TESTS
# ==========================================================


def test_prediction_interval_bounds():

    lower, upper = (
        create_prediction_interval(
            [10, 20, 30],
            5,
        )
    )

    np.testing.assert_allclose(
        lower,
        [5, 15, 25],
    )

    np.testing.assert_allclose(
        upper,
        [15, 25, 35],
    )


def test_nonnegative_lower_bound():

    lower, upper = (
        create_prediction_interval(
            [0, 2, 5],
            10,
        )
    )

    np.testing.assert_allclose(
        lower,
        [0, 0, 0],
    )

    np.testing.assert_allclose(
        upper,
        [10, 12, 15],
    )


def test_zero_uncertainty():

    lower, upper = (
        create_prediction_interval(
            [1, 2, 3],
            0,
        )
    )

    np.testing.assert_array_equal(
        lower,
        upper,
    )


@pytest.mark.parametrize(
    "quantile",
    [-1, np.nan, np.inf],
)
def test_invalid_interval_quantile(
    quantile,
):

    with pytest.raises(ValueError):

        create_prediction_interval(
            [1, 2, 3],
            quantile,
        )


@pytest.mark.parametrize(
    "predictions",
    [
        [],
        [-1, 2],
        [1, np.nan],
        [1, np.inf],
        [[1, 2]],
    ],
)
def test_invalid_point_predictions(
    predictions,
):

    with pytest.raises(ValueError):

        create_prediction_interval(
            predictions,
            5,
        )


def test_nested_prediction_intervals():

    predictions = [0, 5, 20]

    lower80, upper80 = (
        create_prediction_interval(
            predictions,
            5,
        )
    )

    lower95, upper95 = (
        create_prediction_interval(
            predictions,
            10,
        )
    )

    assert (lower95 <= lower80).all()

    assert (upper95 >= upper80).all()


# ==========================================================
# INTERVAL EVALUATION TESTS
# ==========================================================


def test_empirical_coverage():

    metrics = evaluate_prediction_interval(
        [5, 15, 25, 35],
        [0, 10, 20, 40],
        [10, 20, 30, 50],
        0.80,
    )

    assert metrics[
        "EmpiricalCoveragePct"
    ] == 75

    assert metrics[
        "BelowLowerPct"
    ] == 25

    assert metrics[
        "AboveUpperPct"
    ] == 0

    assert metrics[
        "CoverageGapPctPoints"
    ] == -5


def test_interval_width():

    metrics = evaluate_prediction_interval(
        [5, 15],
        [0, 10],
        [10, 20],
        0.90,
    )

    assert metrics[
        "MeanIntervalWidth"
    ] == 10

    assert metrics[
        "MedianIntervalWidth"
    ] == 10


def test_interval_score_inside_bounds():

    metrics = evaluate_prediction_interval(
        [5, 15],
        [0, 10],
        [10, 20],
        0.90,
    )

    assert metrics[
        "MeanIntervalScore"
    ] == 10


def test_interval_score_outside_bounds():

    metrics = evaluate_prediction_interval(
        [20],
        [0],
        [10],
        0.80,
    )

    assert np.isclose(
        metrics["MeanIntervalScore"],
        110,
    )


def test_inclusive_interval_boundaries():

    metrics = evaluate_prediction_interval(
        [0, 10],
        [0, 0],
        [10, 10],
        0.95,
    )

    assert metrics[
        "EmpiricalCoveragePct"
    ] == 100


def test_reversed_interval_bounds():

    with pytest.raises(ValueError):

        evaluate_prediction_interval(
            [5],
            [10],
            [0],
            0.80,
        )


def test_mismatched_interval_shapes():

    with pytest.raises(ValueError):

        evaluate_prediction_interval(
            [1, 2],
            [0],
            [5],
            0.80,
        )


def test_negative_actual_demand():

    with pytest.raises(ValueError):

        evaluate_prediction_interval(
            [-1],
            [0],
            [5],
            0.80,
        )


# ==========================================================
# SYNTHETIC INFERENCE ENGINE
# ==========================================================


@pytest.fixture
def ses_engine():

    # Construct a synthetic engine without
    # loading real model artifacts.

    engine = DemandForecastEngine.__new__(
        DemandForecastEngine
    )

    engine.frequency = "W-MON"

    engine.date_column = "WeekStart"

    engine.step = pd.Timedelta(days=7)

    engine.model_name = "SES_0.30"

    engine.family = "SES"

    engine.model_hash = "synthetic-test"

    engine.last_dates = {

        "A": pd.Timestamp("2011-07-25"),

        "B": pd.Timestamp("2011-07-25"),
    }

    engine.known_products = {
        "A", "B"
    }

    engine.parameters = {

        80: 5.0,

        90: 10.0,

        95: 15.0,
    }

    engine.artifact = {

        "states": {

            "A": (
                12.0,
                pd.Timestamp("2011-07-25"),
            ),

            "B": (
                20.0,
                pd.Timestamp("2011-07-25"),
            ),
        },
    }

    return engine


@pytest.fixture
def inference_input():

    return pd.DataFrame({

        "StockCode": [
            "A", "B"
        ],

        "WeekStart": pd.to_datetime([
            "2011-08-01",
            "2011-08-01",
        ]),
    })


def test_ses_inference(
    ses_engine,
    inference_input,
):

    result = ses_engine.predict(
        inference_input
    )

    np.testing.assert_allclose(
        result["PredictedDemand"],
        [12, 20],
    )


def test_ses_inference_intervals(
    ses_engine,
    inference_input,
):

    result = ses_engine.predict(
        inference_input
    )

    np.testing.assert_allclose(
        result["Lower80"],
        [7, 15],
    )

    np.testing.assert_allclose(
        result["Upper95"],
        [27, 35],
    )


def test_inference_determinism(
    ses_engine,
    inference_input,
):

    first = ses_engine.predict(
        inference_input
    )

    second = ses_engine.predict(
        inference_input
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_inference_input_unchanged(
    ses_engine,
    inference_input,
):

    original = inference_input.copy(
        deep=True
    )

    ses_engine.predict(
        inference_input
    )

    pd.testing.assert_frame_equal(
        inference_input,
        original,
    )


def test_inference_ignores_actual_demand(
    ses_engine,
    inference_input,
):

    data = inference_input.assign(
        DemandQuantity=[100, 200]
    )

    result = ses_engine.predict(data)

    assert "DemandQuantity" not in result

    np.testing.assert_allclose(
        result["PredictedDemand"],
        [12, 20],
    )


def test_unknown_product_rejected(
    ses_engine,
    inference_input,
):

    data = inference_input.copy()

    data.loc[0, "StockCode"] = "UNKNOWN"

    with pytest.raises(ValueError):

        ses_engine.predict(data)


def test_wrong_forecast_date_rejected(
    ses_engine,
    inference_input,
):

    data = inference_input.copy()

    data["WeekStart"] = pd.Timestamp(
        "2011-08-08"
    )

    with pytest.raises(ValueError):

        ses_engine.predict(data)


def test_duplicate_product_rejected(
    ses_engine,
    inference_input,
):

    data = pd.concat(
        [
            inference_input,
            inference_input,
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        ses_engine.predict(data)


def test_missing_column_rejected(
    ses_engine,
    inference_input,
):

    data = inference_input.drop(
        columns=["WeekStart"]
    )

    with pytest.raises(ValueError):

        ses_engine.predict(data)


def test_empty_inference_rejected(
    ses_engine,
    inference_input,
):

    with pytest.raises(ValueError):

        ses_engine.predict(
            inference_input.iloc[:0]
        )


def test_missing_date_rejected(
    ses_engine,
    inference_input,
):

    data = inference_input.copy()

    data.loc[0, "WeekStart"] = pd.NaT

    with pytest.raises(ValueError):

        ses_engine.predict(data)


def test_inference_metadata(ses_engine):

    metadata = ses_engine.get_metadata()

    assert metadata["model"] == "SES_0.30"

    assert metadata[
        "forecast_horizon_periods"
    ] == 1

    assert metadata[
        "known_products"
    ] == 2

    assert metadata[
        "strict_conformal_guarantee"
    ] is False


def test_unsupported_frequency():

    with pytest.raises(ValueError):

        DemandForecastEngine("INVALID")
