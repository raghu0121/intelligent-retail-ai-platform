
"""Automated tests for machine learning demand forecasting."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting import ridge_forecast
from src.forecasting import random_forest_forecast
from src.forecasting import xgboost_forecast
from src.forecasting import lightgbm_forecast

from src.forecasting.ml_model_comparison import (
    identify_model_family,
    calculate_percentage_improvement,
    rank_validation_models,
    calculate_improvements,
    calculate_generalization_gap,
    select_model_leaders,
)

from src.forecasting.lightgbm_forecast import (
    build_lightgbm_model,
    create_named_features,
    extract_learning_curve,
    LGBM_CONFIGURATIONS,
)

from lightgbm import record_evaluation


# ==========================================================
# MODEL FAMILY IDENTIFICATION
# ==========================================================


@pytest.mark.parametrize(
    "model, expected",
    [
        ("Naive", "Naive"),
        ("SeasonalNaive", "SeasonalNaive"),
        ("MovingAverage_7", "MovingAverage"),
        ("SES_0.10", "SES"),
        ("Croston_0.20", "Croston"),
        ("SBA_0.20", "SBA"),
        ("Ridge_0.1", "Ridge"),
        ("RF_Small", "RandomForest"),
        ("XGB_Small", "XGBoost"),
        ("LGBM_Small", "LightGBM"),
    ],
)
def test_model_family_identification(model, expected):

    assert identify_model_family(model) == expected


def test_unknown_model_family():

    with pytest.raises(ValueError):
        identify_model_family("UnknownModel")


# ==========================================================
# IMPROVEMENT CALCULATIONS
# ==========================================================


@pytest.mark.parametrize(
    "reference, candidate, expected",
    [
        (10, 8, 20),
        (10, 10, 0),
        (10, 12, -20),
        (10, 0, 100),
        (100, 75, 25),
    ],
)
def test_percentage_improvement(
    reference,
    candidate,
    expected,
):

    result = calculate_percentage_improvement(
        reference,
        candidate,
    )

    assert result == pytest.approx(expected)


def test_zero_reference():

    result = calculate_percentage_improvement(0, 5)

    assert np.isnan(result)


def test_vectorized_improvement():

    result = calculate_percentage_improvement(
        [10, 20, 30],
        [5, 10, 15],
    )

    np.testing.assert_allclose(
        result,
        [50, 50, 50],
    )


# ==========================================================
# SYNTHETIC COMPARISON DATA
# ==========================================================


@pytest.fixture
def comparison_data():

    records = []

    for frequency, multiplier in [
        ("D", 1),
        ("W-MON", 5),
    ]:

        for model, family, source, mae, rmse in [
            (
                "Naive",
                "Naive",
                "Baseline",
                10,
                15,
            ),
            (
                "SES_0.10",
                "SES",
                "Statistical",
                8,
                12,
            ),
            (
                "Ridge_1.0",
                "Ridge",
                "MachineLearning",
                7,
                11,
            ),
        ]:

            for dataset, factor in [
                ("Train", 0.8),
                ("Validation", 1),
            ]:

                records.append({
                    "Frequency": frequency,
                    "Dataset": dataset,
                    "Model": model,
                    "ModelFamily": family,
                    "Source": source,
                    "Observations": 100,
                    "MAE": mae * multiplier * factor,
                    "RMSE": rmse * multiplier * factor,
                    "WAPE": mae * factor,
                    "MASE": mae / 10,
                    "AbsoluteBiasPct": 2.0,
                })

    return pd.DataFrame(records)


def test_validation_only_ranking(comparison_data):

    ranking = rank_validation_models(comparison_data)

    assert len(ranking) == 6

    assert ranking["Dataset"].eq("Validation").all()


def test_frequency_specific_ranking(comparison_data):

    ranking = rank_validation_models(comparison_data)

    for _, group in ranking.groupby("Frequency"):

        assert group["PrimaryRank"].tolist() == [1, 2, 3]


def test_best_model_ranked_first(comparison_data):

    ranking = rank_validation_models(comparison_data)

    leaders = ranking.groupby("Frequency").head(1)

    assert leaders["Model"].eq("Ridge_1.0").all()


def test_rmse_tie_breaker(comparison_data):

    data = comparison_data.copy()

    mask = (
        data["Model"].eq("Ridge_1.0")
        & data["Dataset"].eq("Validation")
        & data["Frequency"].eq("D")
    )

    data.loc[mask, "MAE"] = 8

    data.loc[mask, "RMSE"] = 13

    ranking = rank_validation_models(data)

    leader = ranking.loc[
        ranking["Frequency"].eq("D")
    ].iloc[0]

    assert leader["Model"] == "SES_0.10"


def test_naive_reference_improvement(comparison_data):

    ranking = rank_validation_models(comparison_data)

    result = calculate_improvements(ranking)

    naive = result.loc[result["Model"].eq("Naive")]

    assert naive["MAEImprovementVsNaivePct"].eq(0).all()


def test_ml_improvement_over_naive(comparison_data):

    ranking = rank_validation_models(comparison_data)

    result = calculate_improvements(ranking)

    ridge = result.loc[result["Model"].eq("Ridge_1.0")]

    np.testing.assert_allclose(
        ridge["MAEImprovementVsNaivePct"],
        [30, 30],
    )


def test_ml_improvement_over_traditional(comparison_data):

    ranking = rank_validation_models(comparison_data)

    result = calculate_improvements(ranking)

    ridge = result.loc[result["Model"].eq("Ridge_1.0")]

    np.testing.assert_allclose(
        ridge["MAEImprovementVsTraditionalPct"],
        [12.5, 12.5],
    )


def test_generalization_gap(comparison_data):

    gaps = calculate_generalization_gap(comparison_data)

    assert len(gaps) == 6

    assert gaps["MAEGap"].gt(0).all()

    np.testing.assert_allclose(
        gaps["MAEGapPct"],
        np.full(6, 25),
    )


def test_model_leader_selection(comparison_data):

    ranking = rank_validation_models(comparison_data)

    overall, family, source = select_model_leaders(
        ranking
    )

    assert len(overall) == 2

    assert len(family) == 6

    assert len(source) == 6


# ==========================================================
# LIGHTGBM FEATURE VALIDATION
# ==========================================================


def test_named_features():

    X = np.arange(12).reshape(4, 3)

    result = create_named_features(
        X,
        ["A", "B", "C"],
    )

    assert list(result.columns) == ["A", "B", "C"]

    np.testing.assert_array_equal(
        result.to_numpy(),
        X,
    )


def test_invalid_feature_dimensions():

    with pytest.raises(ValueError):

        create_named_features(
            np.arange(5),
            ["A"],
        )


def test_feature_count_mismatch():

    with pytest.raises(ValueError):

        create_named_features(
            np.ones((5, 3)),
            ["A", "B"],
        )


def test_duplicate_feature_names():

    with pytest.raises(ValueError):

        create_named_features(
            np.ones((5, 3)),
            ["A", "A", "B"],
        )


def test_invalid_lightgbm_leaf_capacity():

    configuration = LGBM_CONFIGURATIONS[0].copy()

    configuration["num_leaves"] = 100

    with pytest.raises(ValueError):

        build_lightgbm_model(configuration)


# ==========================================================
# LIGHTGBM API REGRESSION TEST
# ==========================================================


def test_lightgbm_tuple_evaluation_api():

    rng = np.random.default_rng(42)

    X = create_named_features(
        rng.random((1000, 3)),
        ["A", "B", "C"],
    )

    y = X["A"].to_numpy() * 10

    X_train = X.iloc[:800]

    X_validation = X.iloc[800:]

    y_train = y[:800]

    y_validation = y[800:]

    configuration = LGBM_CONFIGURATIONS[0].copy()

    configuration["n_estimators"] = 10

    model = build_lightgbm_model(configuration)

    history = {}

    model.fit(
        X_train,
        y_train,
        eval_X=(X_train, X_validation),
        eval_y=(y_train, y_validation),
        eval_names=["train", "validation"],
        eval_metric="l1",
        callbacks=[record_evaluation(history)],
    )

    assert len(history["train"]["l1"]) == 10

    assert len(history["validation"]["l1"]) == 10

    predicted = model.predict(
        X_validation,
        validate_features=True,
    )

    assert len(predicted) == 200

    assert np.isfinite(predicted).all()


def test_learning_curve_extraction():

    history = {
        "train": {
            "l1": [10, 8, 6],
        },
        "validation": {
            "l1": [12, 10, 9],
        },
    }

    records = extract_learning_curve(
        history,
        "D",
        "LGBM_Test",
    )

    assert len(records) == 3

    assert records[-1]["Iteration"] == 3

    assert records[-1]["TrainMAE"] == 6

    assert records[-1]["ValidationMAE"] == 9


def test_invalid_learning_curve_length():

    history = {
        "train": {
            "l1": [10, 8],
        },
        "validation": {
            "l1": [12],
        },
    }

    with pytest.raises(AssertionError):

        extract_learning_curve(
            history,
            "D",
            "LGBM_Test",
        )


# ==========================================================
# EXISTING SYNTHETIC ALGORITHM VERIFICATION
# ==========================================================


def test_ridge_algorithm():

    assert ridge_forecast.validate_ridge_algorithm() > 0


def test_random_forest_algorithm():

    assert (
        random_forest_forecast
        .validate_random_forest_algorithm()
        > 0
    )


def test_xgboost_algorithm():

    assert (
        xgboost_forecast
        .validate_xgboost_algorithm()
        > 0
    )


def test_lightgbm_algorithm():

    assert (
        lightgbm_forecast
        .validate_lightgbm_algorithm()
        == 30
    )
