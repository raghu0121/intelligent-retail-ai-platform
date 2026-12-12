
"""Tests for multi-horizon demand decision support."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting.recursive_forecast import (
    build_next_features,
)

from src.forecasting.multi_horizon_evaluation import (
    create_baseline_predictions,
)

from src.forecasting.demand_intelligence import (
    classify_demand_trend,
)

from src.inventory.replenishment_engine import (
    calculate_forecast_reorder_point,
)


@pytest.fixture
def histories():

    return {
        "10001": list(
            np.arange(1, 61, dtype=float)
        ),

        "10002": [0.0] * 60,
    }


# ==========================================================
# RECURSIVE FEATURE ENGINEERING
# ==========================================================


def test_recursive_feature_count(histories):

    features = build_next_features(
        histories,
        pd.Timestamp("2011-12-09"),
    )

    assert len(features) == 2

    assert "Lag_1" in features.columns

    assert "Lag_28" in features.columns

    assert "RollingMean_7" in features.columns


def test_recursive_lag_values(histories):

    features = build_next_features(
        histories,
        pd.Timestamp("2011-12-09"),
    )

    row = features.loc[
        features["Lag_1"].eq(60)
    ].iloc[0]

    assert row["Lag_1"] == 60

    assert row["Lag_7"] == 54

    assert row["Lag_28"] == 33


def test_recursive_rolling_mean(histories):

    features = build_next_features(
        histories,
        pd.Timestamp("2011-12-09"),
    )

    row = features.loc[
        features["Lag_1"].eq(60)
    ].iloc[0]

    assert np.isclose(
        row["RollingMean_7"],
        np.mean(np.arange(54, 61)),
    )


def test_recursive_features_do_not_mutate_history(histories):

    original = {
        key: values.copy()
        for key, values in histories.items()
    }

    build_next_features(
        histories,
        pd.Timestamp("2011-12-09"),
    )

    assert histories == original


# ==========================================================
# MULTI-HORIZON BASELINES
# ==========================================================


@pytest.mark.parametrize(
    "strategy",
    [
        "SeasonalNaive",
        "MovingAverage28",
    ],
)
def test_baseline_forecast_dimensions(
    histories,
    strategy,
):

    result = create_baseline_predictions(
        histories,
        pd.Timestamp("2011-12-08"),
        strategy,
        horizon=30,
    )

    assert len(result) == 60

    assert result["StockCode"].nunique() == 2

    assert result["HorizonDay"].min() == 1

    assert result["HorizonDay"].max() == 30

    assert result["PredictedDemand"].ge(0).all()


@pytest.mark.parametrize(
    "strategy",
    [
        "SeasonalNaive",
        "MovingAverage28",
    ],
)
def test_seven_day_prefix(histories, strategy):

    origin = pd.Timestamp("2011-12-08")

    short = create_baseline_predictions(
        histories,
        origin,
        strategy,
        horizon=7,
    )

    long = create_baseline_predictions(
        histories,
        origin,
        strategy,
        horizon=30,
    )

    prefix = long.loc[
        long["HorizonDay"].le(7)
    ]

    columns = [
        "StockCode",
        "HorizonDay",
        "PredictedDemand",
    ]

    pd.testing.assert_frame_equal(
        short[columns].sort_values(
            columns[:2]
        ).reset_index(drop=True),

        prefix[columns].sort_values(
            columns[:2]
        ).reset_index(drop=True),
    )


def test_zero_history_baseline(histories):

    result = create_baseline_predictions(
        histories,
        pd.Timestamp("2011-12-08"),
        "MovingAverage28",
        horizon=30,
    )

    zero_product = result.loc[
        result["StockCode"].eq("10002")
    ]

    assert zero_product["PredictedDemand"].eq(0).all()


# ==========================================================
# BUSINESS DECISION RULES
# ==========================================================


@pytest.mark.parametrize(
    "historical,forecast,expected",
    [
        (100, 150, "Increasing"),
        (100, 50, "Decreasing"),
        (100, 105, "Stable"),
        (0, 50, "Emerging"),
        (0, 0, "No Demand"),
    ],
)
def test_demand_trend(
    historical,
    forecast,
    expected,
):

    assert classify_demand_trend(
        historical,
        forecast,
    ) == expected


@pytest.mark.parametrize(
    "forecast,safety_stock,expected",
    [
        (100, 20, 120),
        (100.2, 20, 121),
        (0, 10, 10),
        (0, 0, 0),
    ],
)
def test_forecast_reorder_point(
    forecast,
    safety_stock,
    expected,
):

    assert calculate_forecast_reorder_point(
        forecast,
        safety_stock,
    ) == expected
