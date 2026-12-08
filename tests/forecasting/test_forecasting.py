
"""Automated tests for retail demand forecasting baselines."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting.forecast_metrics import (
    validate_forecast_arrays,
    calculate_mae,
    calculate_rmse,
    calculate_wape,
    calculate_bias,
    calculate_bias_percentage,
    calculate_training_scales,
    calculate_mase,
    evaluate_forecast,
)

from src.forecasting.naive_forecast import (
    predict_naive,
    create_naive_predictions,
    validate_naive_predictions,
)

from src.forecasting.seasonal_naive_forecast import (
    predict_seasonal_naive,
    create_seasonal_predictions,
    validate_seasonal_predictions,
)

from src.forecasting.moving_average_forecast import (
    get_moving_average_feature,
    predict_moving_average,
    create_moving_average_predictions,
    validate_moving_average_predictions,
)

from src.forecasting.baseline_comparison import (
    get_model_names,
    generate_predictions,
    calculate_product_metrics,
    calculate_period_totals,
    rank_validation_models,
    summarize_product_comparison,
    evaluate_aggregate_demand,
    load_comparison_partition,
)


# ==========================================================
# TEST FIXTURES
# ==========================================================


@pytest.fixture
def forecast_data():
    """Create a small synthetic daily forecasting dataset."""

    return pd.DataFrame({
        "StockCode": ["A", "B", "A", "B"],

        "DemandDate": pd.to_datetime([
            "2011-04-11",
            "2011-04-11",
            "2011-04-12",
            "2011-04-12",
        ]),

        "DemandQuantity": [10, 20, 0, 30],

        "Lag_1": [8, 18, 10, 20],

        "Lag_7": [12, 22, 5, 25],

        "RollingMean_7": [9.0, 19.0, 8.0, 24.0],

        "RollingMean_14": [8.0, 17.0, 7.0, 22.0],

        "RollingMean_28": [7.0, 16.0, 6.0, 21.0],

        "RollingMin_7": [0, 10, 0, 10],

        "RollingMax_7": [20, 30, 20, 40],

        "RollingMin_14": [0, 10, 0, 10],

        "RollingMax_14": [20, 30, 20, 40],

        "RollingMin_28": [0, 10, 0, 10],

        "RollingMax_28": [20, 30, 20, 40],
    })


@pytest.fixture
def training_data():
    """Create independent historical training observations."""

    return pd.DataFrame({
        "StockCode": ["A"] * 4 + ["B"] * 4,

        "DemandDate": list(
            pd.date_range(
                "2011-01-01",
                periods=4,
                freq="D",
            )
        ) * 2,

        "DemandQuantity": [
            2, 4, 6, 8,
            10, 20, 30, 40,
        ],
    })


@pytest.fixture
def training_scales(training_data):
    """Calculate training-only MASE denominators."""

    return calculate_training_scales(
        training_data,
        "D",
    )


# ==========================================================
# FORECAST METRIC TESTS
# ==========================================================


def test_mae():

    assert calculate_mae(
        [10, 15, 0, 20, 5],
        [8, 12, 4, 18, 8],
    ) == pytest.approx(2.8)


def test_rmse():

    assert calculate_rmse(
        [10, 15, 0, 20, 5],
        [8, 12, 4, 18, 8],
    ) == pytest.approx(np.sqrt(8.4))


def test_wape():

    assert calculate_wape(
        [10, 15, 0, 20, 5],
        [8, 12, 4, 18, 8],
    ) == pytest.approx(28.0)


def test_zero_actual_wape():

    assert np.isnan(
        calculate_wape(
            [0, 0],
            [5, 10],
        )
    )


def test_positive_bias():

    assert calculate_bias(
        [10, 20],
        [12, 22],
    ) == pytest.approx(2)


def test_negative_bias():

    assert calculate_bias(
        [10, 20],
        [8, 18],
    ) == pytest.approx(-2)


def test_bias_percentage():

    assert calculate_bias_percentage(
        [10, 20],
        [12, 22],
    ) == pytest.approx(100 * 4 / 30)


def test_zero_actual_bias_percentage():

    assert np.isnan(
        calculate_bias_percentage(
            [0, 0],
            [1, 2],
        )
    )


def test_perfect_forecast():

    result = evaluate_forecast(
        [10, 0, 20],
        [10, 0, 20],
    )

    for metric in [
        "MAE",
        "RMSE",
        "WAPE",
        "Bias",
        "BiasPct",
    ]:

        assert result[metric] == 0


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([], []),
        ([1, 2], [1]),
        ([-1], [1]),
        ([1], [-1]),
        ([np.nan], [1]),
        ([1], [np.inf]),
        ([[1, 2]], [[1, 2]]),
    ],
)
def test_invalid_forecast_arrays(
    actual,
    predicted,
):

    with pytest.raises(ValueError):

        validate_forecast_arrays(
            actual,
            predicted,
        )


def test_training_scales(training_scales):

    scales = training_scales.set_index(
        "StockCode"
    )

    assert scales.loc["A", "Scale"] == pytest.approx(2)

    assert scales.loc["B", "Scale"] == pytest.approx(10)

    assert scales["ValidScale"].all()


def test_constant_training_scale(training_data):

    training_data["DemandQuantity"] = 5

    scales = calculate_training_scales(
        training_data,
        "D",
    )

    assert scales["Scale"].eq(0).all()

    assert not scales["ValidScale"].any()


def test_training_scale_missing_period(training_data):

    incomplete = training_data.drop(
        index=1
    )

    with pytest.raises(ValueError):

        calculate_training_scales(
            incomplete,
            "D",
        )


def test_training_scale_duplicate_key(training_data):

    duplicate = pd.concat(
        [
            training_data,
            training_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        calculate_training_scales(
            duplicate,
            "D",
        )


def test_mase(training_scales):

    mase, coverage = calculate_mase(
        actual=[10, 20],
        predicted=[8, 10],
        stock_codes=["A", "B"],
        training_scales=training_scales,
    )

    assert mase == pytest.approx(1)

    assert coverage == pytest.approx(100)


def test_mase_partial_coverage(training_scales):

    mase, coverage = calculate_mase(
        actual=[10, 20],
        predicted=[8, 10],
        stock_codes=["A", "UNKNOWN"],
        training_scales=training_scales,
    )

    assert mase == pytest.approx(1)

    assert coverage == pytest.approx(50)


def test_mase_missing_scale(training_scales):

    mase, coverage = calculate_mase(
        actual=[10],
        predicted=[8],
        stock_codes=["UNKNOWN"],
        training_scales=training_scales,
    )

    assert np.isnan(mase)

    assert coverage == 0


def test_mase_requires_matching_arguments():

    with pytest.raises(ValueError):

        evaluate_forecast(
            [10],
            [8],
            stock_codes=["A"],
        )


# ==========================================================
# NAIVE FORECASTING TESTS
# ==========================================================


def test_naive_predictions(forecast_data):

    predicted = predict_naive(
        forecast_data
    )

    np.testing.assert_array_equal(
        predicted,
        [8, 18, 10, 20],
    )


def test_naive_missing_feature(forecast_data):

    data = forecast_data.drop(
        columns="Lag_1"
    )

    with pytest.raises(ValueError):

        predict_naive(data)


def test_naive_negative_prediction(forecast_data):

    forecast_data.loc[0, "Lag_1"] = -1

    with pytest.raises(ValueError):

        predict_naive(forecast_data)


def test_naive_zero_prediction(forecast_data):

    forecast_data.loc[0, "Lag_1"] = 0

    assert predict_naive(
        forecast_data
    )[0] == 0


def test_naive_target_independence(forecast_data):

    original = predict_naive(
        forecast_data
    )

    forecast_data["DemandQuantity"] += 10000

    modified = predict_naive(
        forecast_data
    )

    np.testing.assert_array_equal(
        original,
        modified,
    )


def test_naive_prediction_validation(forecast_data):

    predictions = create_naive_predictions(
        forecast_data,
        "D",
    )

    checks = validate_naive_predictions(
        forecast_data,
        predictions,
        "D",
    )

    assert checks == 20


# ==========================================================
# SEASONAL NAIVE TESTS
# ==========================================================


def test_seasonal_naive_predictions(forecast_data):

    predicted = predict_seasonal_naive(
        forecast_data
    )

    np.testing.assert_array_equal(
        predicted,
        [12, 22, 5, 25],
    )


def test_seasonal_missing_feature(forecast_data):

    data = forecast_data.drop(
        columns="Lag_7"
    )

    with pytest.raises(ValueError):

        predict_seasonal_naive(data)


def test_seasonal_negative_prediction(forecast_data):

    forecast_data.loc[0, "Lag_7"] = -1

    with pytest.raises(ValueError):

        predict_seasonal_naive(
            forecast_data
        )


def test_seasonal_target_independence(forecast_data):

    original = predict_seasonal_naive(
        forecast_data
    )

    forecast_data["DemandQuantity"] += 10000

    modified = predict_seasonal_naive(
        forecast_data
    )

    np.testing.assert_array_equal(
        original,
        modified,
    )


def test_seasonal_prediction_validation(forecast_data):

    predictions = create_seasonal_predictions(
        forecast_data
    )

    checks = validate_seasonal_predictions(
        forecast_data,
        predictions,
    )

    assert checks == 21


# ==========================================================
# MOVING AVERAGE TESTS
# ==========================================================


@pytest.mark.parametrize(
    "frequency,window",
    [
        ("D", 7),
        ("D", 14),
        ("D", 28),
        ("W-MON", 4),
        ("W-MON", 8),
        ("W-MON", 13),
    ],
)
def test_moving_average_feature(
    frequency,
    window,
):

    assert get_moving_average_feature(
        frequency,
        window,
    ) == f"RollingMean_{window}"


@pytest.mark.parametrize(
    "window",
    [7, 14, 28],
)
def test_daily_moving_average(
    forecast_data,
    window,
):

    predicted = predict_moving_average(
        forecast_data,
        "D",
        window,
    )

    np.testing.assert_array_equal(
        predicted,
        forecast_data[f"RollingMean_{window}"],
    )


@pytest.mark.parametrize(
    "window",
    [4, 8, 13],
)
def test_weekly_moving_average(window):

    data = pd.DataFrame({
        f"RollingMean_{window}": [
            10.5,
            20.5,
            30.5,
        ]
    })

    predicted = predict_moving_average(
        data,
        "W-MON",
        window,
    )

    np.testing.assert_array_equal(
        predicted,
        [10.5, 20.5, 30.5],
    )


def test_unsupported_moving_average_window():

    with pytest.raises(ValueError):

        get_moving_average_feature(
            "D",
            100,
        )


def test_unsupported_frequency():

    with pytest.raises(ValueError):

        get_moving_average_feature(
            "Monthly",
            4,
        )


def test_moving_average_missing_feature(forecast_data):

    data = forecast_data.drop(
        columns="RollingMean_7"
    )

    with pytest.raises(ValueError):

        predict_moving_average(
            data,
            "D",
            7,
        )


def test_moving_average_target_independence(forecast_data):

    original = predict_moving_average(
        forecast_data,
        "D",
        7,
    )

    forecast_data["DemandQuantity"] += 10000

    modified = predict_moving_average(
        forecast_data,
        "D",
        7,
    )

    np.testing.assert_array_equal(
        original,
        modified,
    )


@pytest.mark.parametrize(
    "window",
    [7, 14, 28],
)
def test_moving_average_validation(
    forecast_data,
    window,
):

    predictions = create_moving_average_predictions(
        forecast_data,
        "D",
        window,
    )

    checks = validate_moving_average_predictions(
        forecast_data,
        predictions,
        "D",
        window,
    )

    assert checks == 23


# ==========================================================
# BASELINE COMPARISON TESTS
# ==========================================================


def test_daily_model_count():

    assert len(
        get_model_names("D")
    ) == 5


def test_weekly_model_count():

    assert len(
        get_model_names("W-MON")
    ) == 4

    assert "SeasonalNaive" not in get_model_names(
        "W-MON"
    )


@pytest.mark.parametrize(
    "model,feature",
    [
        ("Naive", "Lag_1"),
        ("SeasonalNaive", "Lag_7"),
        ("MovingAverage_7", "RollingMean_7"),
        ("MovingAverage_14", "RollingMean_14"),
        ("MovingAverage_28", "RollingMean_28"),
    ],
)
def test_model_dispatch(
    forecast_data,
    model,
    feature,
):

    predicted = generate_predictions(
        forecast_data,
        "D",
        model,
    )

    np.testing.assert_array_equal(
        predicted,
        forecast_data[feature],
    )


def test_unknown_model(forecast_data):

    with pytest.raises(ValueError):

        generate_predictions(
            forecast_data,
            "D",
            "UnknownModel",
        )


def test_product_metrics(
    forecast_data,
    training_scales,
):

    predicted = predict_naive(
        forecast_data
    )

    result = calculate_product_metrics(
        forecast_data,
        predicted,
        training_scales,
        "D",
        "Naive",
    )

    products = result.set_index(
        "StockCode"
    )

    assert len(products) == 2

    assert products.loc["A", "MAE"] == pytest.approx(6)

    assert products.loc["B", "MAE"] == pytest.approx(6)

    assert products["Observations"].sum() == 4

    assert products["ActualQuantity"].sum() == 60

    assert products["TotalAbsoluteError"].sum() == 24


def test_period_totals(forecast_data):

    predicted = predict_naive(
        forecast_data
    )

    result = calculate_period_totals(
        forecast_data,
        predicted,
        "D",
        "Naive",
    )

    assert len(result) == 2

    assert result["ActualQuantity"].sum() == 60

    assert result["PredictedQuantity"].sum() == 56


def test_validation_model_ranking():

    metrics = pd.DataFrame({
        "Frequency": ["D", "D", "D"],

        "Dataset": [
            "Validation",
            "Validation",
            "Validation",
        ],

        "Model": [
            "Naive",
            "SeasonalNaive",
            "MovingAverage_7",
        ],

        "MAE": [10.0, 8.0, 6.0],

        "RMSE": [15.0, 12.0, 9.0],

        "WAPE": [50.0, 40.0, 30.0],

        "MASE": [1.0, 0.8, 0.6],

        "Bias": [2.0, -1.0, 0.5],
    })

    ranked = rank_validation_models(
        metrics
    )

    assert ranked.iloc[0]["Model"] == "MovingAverage_7"

    assert ranked.iloc[0]["PrimaryRank"] == 1

    assert ranked.iloc[0]["MAEImprovementPct"] == (
        pytest.approx(40)
    )


def test_product_comparison():

    products = pd.DataFrame({
        "Frequency": ["D"] * 6,

        "Model": [
            "Naive",
            "Naive",
            "Naive",
            "MovingAverage_7",
            "MovingAverage_7",
            "MovingAverage_7",
        ],

        "StockCode": [
            "A", "B", "C",
            "A", "B", "C",
        ],

        "MAE": [
            10, 10, 10,
            5, 10, 15,
        ],
    })

    compared, summary = summarize_product_comparison(
        products
    )

    result = summary.loc[
        summary["Model"].eq("MovingAverage_7")
    ].iloc[0]

    assert len(compared) == 6

    assert result["BetterProducts"] == 1

    assert result["EqualProducts"] == 1

    assert result["WorseProducts"] == 1


def test_aggregate_error_cancellation():

    data = pd.DataFrame({
        "StockCode": ["A", "B"],

        "DemandDate": pd.to_datetime([
            "2011-04-11",
            "2011-04-11",
        ]),

        "DemandQuantity": [100, 100],
    })

    predicted = np.array(
        [120, 80]
    )

    periods = calculate_period_totals(
        data,
        predicted,
        "D",
        "Naive",
    )

    result = evaluate_aggregate_demand(
        periods
    )

    assert result.iloc[0]["MAE"] == 0

    assert calculate_mae(
        data["DemandQuantity"],
        predicted,
    ) == 20


def test_test_partition_is_reserved():

    with pytest.raises(ValueError):

        load_comparison_partition(
            "D",
            "test",
        )
