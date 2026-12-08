
"""Automated tests for statistical demand forecasting."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting.exponential_smoothing import (
    validate_alpha,
    forecast_ses_sequence,
    create_ses_predictions,
    validate_sequence_data,
    validate_ses_predictions,
)

from src.forecasting.croston_forecast import (
    forecast_croston_sequence,
    create_croston_predictions,
    validate_croston_predictions,
)

from src.forecasting.sba_forecast import (
    forecast_sba_sequence,
    create_sba_predictions,
)

from src.forecasting.statistical_comparison import (
    identify_model_family,
    rank_models,
    calculate_improvements,
    select_leaders,
    select_family_leaders,
    compare_croston_sba,
)


# ==========================================================
# SYNTHETIC FIXTURES
# ==========================================================


@pytest.fixture
def demand_sequence():

    return np.array(
        [10, 20, 15, 25, 30],
        dtype=np.float64,
    )


@pytest.fixture
def intermittent_sequence():

    return np.array(
        [0, 0, 12, 0, 0, 0, 8, 0],
        dtype=np.float64,
    )


@pytest.fixture
def product_data():

    return pd.DataFrame({
        "StockCode": ["A"] * 5 + ["B"] * 5,

        "DemandDate": list(
            pd.date_range(
                "2011-01-01",
                periods=5,
                freq="D",
            )
        ) * 2,

        "DemandQuantity": [
            10, 20, 15, 25, 30,
            0, 0, 12, 0, 8,
        ],
    })


@pytest.fixture
def comparison_data():

    return pd.DataFrame({
        "Frequency": [
            "D", "D", "D",
            "W-MON", "W-MON", "W-MON",
        ],

        "Dataset": ["Validation"] * 6,

        "Model": [
            "Naive",
            "MovingAverage_7",
            "SES_0.30",
            "Naive",
            "MovingAverage_4",
            "SBA_0.20",
        ],

        "ModelFamily": [
            "Naive",
            "MovingAverage",
            "SES",
            "Naive",
            "MovingAverage",
            "SBA",
        ],

        "Source": [
            "Baseline",
            "Baseline",
            "Statistical",
            "Baseline",
            "Baseline",
            "Statistical",
        ],

        "MAE": [10, 8, 6, 20, 16, 18],

        "RMSE": [12, 10, 8, 25, 20, 22],

        "WAPE": [50, 40, 30, 60, 48, 54],

        "MASE": [1, 0.8, 0.6, 1, 0.8, 0.9],

        "AbsoluteBiasPct": [
            10, 8, 6, 15, 10, 12,
        ],
    })


# ==========================================================
# PARAMETER VALIDATION
# ==========================================================


@pytest.mark.parametrize(
    "alpha",
    [0.1, 0.2, 0.3, 0.5, 0.9, 1.0],
)
def test_valid_alpha(alpha):

    assert validate_alpha(alpha) == alpha


@pytest.mark.parametrize(
    "alpha",
    [0, -0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_alpha(alpha):

    with pytest.raises(ValueError):

        validate_alpha(alpha)


# ==========================================================
# SES MATHEMATICAL TESTS
# ==========================================================


def test_ses_manual_calculation(demand_sequence):

    predicted, state = forecast_ses_sequence(
        demand_sequence,
        alpha=0.3,
    )

    assert np.isnan(predicted[0])

    np.testing.assert_allclose(
        predicted[1:],
        [10, 13, 13.6, 17.02],
    )

    assert state == pytest.approx(20.914)


def test_ses_alpha_one_equals_naive(demand_sequence):

    predicted, _ = forecast_ses_sequence(
        demand_sequence,
        alpha=1,
    )

    np.testing.assert_array_equal(
        predicted[1:],
        demand_sequence[:-1],
    )


def test_ses_constant_demand():

    predicted, state = forecast_ses_sequence(
        [10, 10, 10, 10],
        alpha=0.3,
    )

    np.testing.assert_allclose(
        predicted[1:],
        10,
    )

    assert state == pytest.approx(10)


def test_ses_zero_demand():

    predicted, state = forecast_ses_sequence(
        [0, 0, 0, 0],
        alpha=0.5,
    )

    np.testing.assert_allclose(
        predicted[1:],
        0,
    )

    assert state == 0


def test_ses_existing_initial_state():

    predicted, state = forecast_ses_sequence(
        [20],
        alpha=0.3,
        initial_level=10,
    )

    assert predicted[0] == 10

    assert state == pytest.approx(13)


@pytest.mark.parametrize(
    "initial_level",
    [-1, np.nan, np.inf],
)
def test_ses_invalid_initial_state(initial_level):

    with pytest.raises(ValueError):

        forecast_ses_sequence(
            [10, 20],
            alpha=0.3,
            initial_level=initial_level,
        )


# ==========================================================
# CROSTON MATHEMATICAL TESTS
# ==========================================================


def test_croston_manual_calculation(
    intermittent_sequence,
):

    predicted, state = forecast_croston_sequence(
        intermittent_sequence,
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted,
        [0, 0, 0, 4, 4, 4, 4, 3.5],
    )

    np.testing.assert_allclose(
        state,
        [11.2, 3.2, 1],
    )


def test_croston_zero_demand():

    predicted, state = forecast_croston_sequence(
        [0, 0, 0, 0],
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted,
        0,
    )

    assert state == (0.0, 0.0, 4)


def test_croston_constant_demand():

    predicted, state = forecast_croston_sequence(
        [10, 10, 10, 10],
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted[1:],
        10,
    )

    np.testing.assert_allclose(
        state,
        [10, 1, 0],
    )


def test_croston_initial_zero_periods():

    predicted, state = forecast_croston_sequence(
        [0, 0, 0, 20],
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted,
        0,
    )

    assert state == (20.0, 4.0, 0)


def test_croston_zero_period_state():

    predicted, state = forecast_croston_sequence(
        [0, 0, 0],
        alpha=0.2,
        initial_state=(20.0, 4.0, 0),
    )

    np.testing.assert_allclose(
        predicted,
        5,
    )

    assert state == (20.0, 4.0, 3)


@pytest.mark.parametrize(
    "state",
    [
        (-1, 2, 0),
        (10, -2, 0),
        (10, 2, -1),
        (10, 2, 0.5),
        (10, 0, 0),
        (0, 2, 0),
        (10, 0.5, 0),
        (np.nan, 2, 0),
    ],
)
def test_croston_invalid_state(state):

    with pytest.raises(ValueError):

        forecast_croston_sequence(
            [10, 20],
            alpha=0.2,
            initial_state=state,
        )


# ==========================================================
# SBA MATHEMATICAL TESTS
# ==========================================================


@pytest.mark.parametrize(
    "alpha",
    [0.1, 0.2, 0.3],
)
def test_sba_correction_factor(
    intermittent_sequence,
    alpha,
):

    croston, croston_state = (
        forecast_croston_sequence(
            intermittent_sequence,
            alpha,
        )
    )

    sba, sba_state = forecast_sba_sequence(
        intermittent_sequence,
        alpha,
    )

    np.testing.assert_allclose(
        sba,
        croston * (1 - alpha / 2),
    )

    np.testing.assert_allclose(
        croston_state,
        sba_state,
    )


def test_sba_manual_calculation(
    intermittent_sequence,
):

    predicted, _ = forecast_sba_sequence(
        intermittent_sequence,
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted,
        [0, 0, 0, 3.6, 3.6, 3.6, 3.6, 3.15],
    )


def test_sba_constant_demand():

    predicted, _ = forecast_sba_sequence(
        [10, 10, 10, 10],
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted[1:],
        9,
    )


def test_sba_zero_demand():

    predicted, state = forecast_sba_sequence(
        [0, 0, 0],
        alpha=0.2,
    )

    np.testing.assert_allclose(
        predicted,
        0,
    )

    assert state == (0.0, 0.0, 3)


# ==========================================================
# SHARED INVALID INPUT TESTS
# ==========================================================


@pytest.mark.parametrize(
    "forecaster",
    [
        forecast_ses_sequence,
        forecast_croston_sequence,
        forecast_sba_sequence,
    ],
)
@pytest.mark.parametrize(
    "actual",
    [
        [],
        [[1, 2], [3, 4]],
        [1, -2, 3],
        [1, np.nan, 3],
        [1, np.inf, 3],
    ],
)
def test_invalid_demand_inputs(
    forecaster,
    actual,
):

    with pytest.raises(ValueError):

        forecaster(
            actual,
            alpha=0.2,
        )


# ==========================================================
# TEMPORAL LEAKAGE TESTS
# ==========================================================


@pytest.mark.parametrize(
    "forecaster",
    [
        forecast_ses_sequence,
        forecast_croston_sequence,
        forecast_sba_sequence,
    ],
)
@pytest.mark.parametrize(
    "cutoff",
    [1, 3, 5, 7],
)
def test_future_demand_independence(
    forecaster,
    cutoff,
    intermittent_sequence,
):

    original, _ = forecaster(
        intermittent_sequence,
        alpha=0.2,
    )

    changed = intermittent_sequence.copy()

    changed[cutoff:] += 100000

    modified, _ = forecaster(
        changed,
        alpha=0.2,
    )

    np.testing.assert_allclose(
        original[:cutoff + 1],
        modified[:cutoff + 1],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "forecaster",
    [
        forecast_ses_sequence,
        forecast_croston_sequence,
        forecast_sba_sequence,
    ],
)
def test_current_target_not_used(forecaster):

    first, _ = forecaster(
        [10, 20, 30],
        alpha=0.3,
    )

    second, _ = forecaster(
        [10, 20, 99999],
        alpha=0.3,
    )

    np.testing.assert_allclose(
        first,
        second,
        equal_nan=True,
    )


# ==========================================================
# STATE CONTINUATION TESTS
# ==========================================================


@pytest.mark.parametrize(
    "cutoff",
    [1, 3, 5, 7],
)
def test_ses_state_continuation(
    intermittent_sequence,
    cutoff,
):

    complete, complete_state = (
        forecast_ses_sequence(
            intermittent_sequence,
            alpha=0.3,
        )
    )

    first, state = forecast_ses_sequence(
        intermittent_sequence[:cutoff],
        alpha=0.3,
    )

    second, final_state = (
        forecast_ses_sequence(
            intermittent_sequence[cutoff:],
            alpha=0.3,
            initial_level=state,
        )
    )

    np.testing.assert_allclose(
        np.concatenate([first, second]),
        complete,
        equal_nan=True,
    )

    assert final_state == pytest.approx(
        complete_state
    )


@pytest.mark.parametrize(
    "forecaster",
    [
        forecast_croston_sequence,
        forecast_sba_sequence,
    ],
)
@pytest.mark.parametrize(
    "cutoff",
    [1, 3, 5, 7],
)
def test_intermittent_state_continuation(
    forecaster,
    cutoff,
    intermittent_sequence,
):

    complete, complete_state = forecaster(
        intermittent_sequence,
        alpha=0.2,
    )

    first, state = forecaster(
        intermittent_sequence[:cutoff],
        alpha=0.2,
    )

    second, final_state = forecaster(
        intermittent_sequence[cutoff:],
        alpha=0.2,
        initial_state=state,
    )

    np.testing.assert_allclose(
        np.concatenate([first, second]),
        complete,
    )

    np.testing.assert_allclose(
        final_state,
        complete_state,
    )


# ==========================================================
# PRODUCT-LEVEL INTEGRATION TESTS
# ==========================================================


@pytest.mark.parametrize(
    "creator",
    [
        create_ses_predictions,
        create_croston_predictions,
        create_sba_predictions,
    ],
)
def test_product_isolation(
    creator,
    product_data,
):

    original, _ = creator(
        product_data,
        "D",
        0.2,
    )

    changed = product_data.copy()

    changed.loc[
        changed["StockCode"].eq("B"),
        "DemandQuantity",
    ] += 100000

    modified, _ = creator(
        changed,
        "D",
        0.2,
    )

    np.testing.assert_allclose(
        original.loc[
            original["StockCode"].eq("A"),
            "PredictedDemand",
        ],
        modified.loc[
            modified["StockCode"].eq("A"),
            "PredictedDemand",
        ],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "creator",
    [
        create_ses_predictions,
        create_croston_predictions,
        create_sba_predictions,
    ],
)
def test_product_state_continuity(
    creator,
    product_data,
):

    cutoff = pd.Timestamp("2011-01-04")

    train = product_data.loc[
        product_data["DemandDate"] < cutoff
    ]

    validation = product_data.loc[
        product_data["DemandDate"] >= cutoff
    ]

    _, states = creator(
        train,
        "D",
        0.2,
    )

    original_states = dict(states)

    predicted, _ = creator(
        validation,
        "D",
        0.2,
        initial_states=states,
    )

    complete, _ = creator(
        product_data,
        "D",
        0.2,
    )

    expected = complete.loc[
        complete["DemandDate"] >= cutoff,
        "PredictedDemand",
    ]

    np.testing.assert_allclose(
        predicted["PredictedDemand"],
        expected,
    )

    assert states == original_states

    assert predicted[
        "PredictedDemand"
    ].notna().all()


@pytest.mark.parametrize(
    "creator",
    [
        create_ses_predictions,
        create_croston_predictions,
        create_sba_predictions,
    ],
)
def test_missing_training_state(
    creator,
    product_data,
):

    train = product_data.loc[
        product_data["StockCode"].eq("A")
    ]

    validation = product_data.loc[
        product_data["StockCode"].eq("B")
    ]

    _, states = creator(
        train,
        "D",
        0.2,
    )

    with pytest.raises(ValueError):

        creator(
            validation,
            "D",
            0.2,
            initial_states=states,
        )


@pytest.mark.parametrize(
    "creator",
    [
        create_ses_predictions,
        create_croston_predictions,
        create_sba_predictions,
    ],
)
@pytest.mark.parametrize(
    "offset",
    [0, 2],
)
def test_invalid_state_transition(
    creator,
    product_data,
    offset,
):

    _, states = creator(
        product_data,
        "D",
        0.2,
    )

    last_date = product_data[
        "DemandDate"
    ].max()

    validation = pd.DataFrame({
        "StockCode": ["A"],

        "DemandDate": [
            last_date + pd.Timedelta(days=offset)
        ],

        "DemandQuantity": [10],
    })

    with pytest.raises(ValueError):

        creator(
            validation,
            "D",
            0.2,
            initial_states=states,
        )


@pytest.mark.parametrize(
    "creator",
    [
        create_ses_predictions,
        create_croston_predictions,
        create_sba_predictions,
    ],
)
def test_weekly_forecasting(
    creator,
    product_data,
):

    weekly = product_data.copy()

    weekly["WeekStart"] = (
        pd.Timestamp("2011-01-03")
        + (
            weekly["DemandDate"]
            - pd.Timestamp("2011-01-01")
        ) * 7
    )

    predicted, states = creator(
        weekly,
        "W-MON",
        0.2,
    )

    assert len(predicted) == len(weekly)

    assert len(states) == 2

    assert "WeekStart" in predicted.columns


# ==========================================================
# CHRONOLOGICAL INTEGRITY
# ==========================================================


def test_duplicate_period_rejected(product_data):

    duplicated = pd.concat(
        [product_data, product_data.iloc[:1]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        validate_sequence_data(
            duplicated,
            "D",
        )


def test_missing_period_rejected(product_data):

    incomplete = product_data.drop(
        index=2
    )

    with pytest.raises(ValueError):

        validate_sequence_data(
            incomplete,
            "D",
        )


def test_missing_column_rejected(product_data):

    incomplete = product_data.drop(
        columns=["DemandQuantity"]
    )

    with pytest.raises(ValueError):

        validate_sequence_data(
            incomplete,
            "D",
        )


def test_unsorted_data_sorted(product_data):

    shuffled = product_data.sample(
        frac=1,
        random_state=42,
    )

    ordered = validate_sequence_data(
        shuffled,
        "D",
    )

    pd.testing.assert_frame_equal(
        ordered,
        product_data,
    )


def test_unsupported_frequency(product_data):

    with pytest.raises(ValueError):

        validate_sequence_data(
            product_data,
            "M",
        )


# ==========================================================
# PREDICTION VALIDATION
# ==========================================================


def test_ses_validation_checks(product_data):

    predicted, _ = create_ses_predictions(
        product_data,
        "D",
        0.3,
    )

    assert validate_ses_predictions(
        product_data,
        predicted,
        "D",
        0.3,
    ) == 12


@pytest.mark.parametrize(
    "corrected",
    [False, True],
)
def test_croston_validation_checks(
    product_data,
    corrected,
):

    predicted, _ = create_croston_predictions(
        product_data,
        "D",
        0.2,
        corrected=corrected,
    )

    assert validate_croston_predictions(
        product_data,
        predicted,
        "D",
        0.2,
        corrected=corrected,
    ) == 12


# ==========================================================
# MODEL COMPARISON TESTS
# ==========================================================


@pytest.mark.parametrize(
    "model, expected",
    [
        ("Naive", "Naive"),
        ("SeasonalNaive", "SeasonalNaive"),
        ("MovingAverage_7", "MovingAverage"),
        ("SES_0.30", "SES"),
        ("Croston_0.20", "Croston"),
        ("SBA_0.20", "SBA"),
    ],
)
def test_model_family_identification(
    model,
    expected,
):

    assert identify_model_family(
        model
    ) == expected


def test_unknown_model_rejected():

    with pytest.raises(ValueError):

        identify_model_family(
            "UnknownModel"
        )


def test_model_ranking(comparison_data):

    ranking = rank_models(
        comparison_data
    )

    daily = ranking.loc[
        ranking["Frequency"].eq("D")
    ]

    weekly = ranking.loc[
        ranking["Frequency"].eq("W-MON")
    ]

    assert daily.iloc[0]["Model"] == "SES_0.30"

    assert weekly.iloc[0]["Model"] == (
        "MovingAverage_4"
    )

    assert daily["PrimaryRank"].tolist() == [
        1, 2, 3
    ]

    assert weekly["PrimaryRank"].tolist() == [
        1, 2, 3
    ]


def test_ranking_excludes_training(
    comparison_data,
):

    training = comparison_data.copy()

    training["Dataset"] = "Train"

    training["MAE"] = 0

    combined = pd.concat(
        [comparison_data, training],
        ignore_index=True,
    )

    ranking = rank_models(combined)

    assert len(ranking) == 6

    assert ranking["Dataset"].eq(
        "Validation"
    ).all()


def test_improvement_calculation(
    comparison_data,
):

    ranking = calculate_improvements(
        rank_models(comparison_data)
    )

    ses = ranking.loc[
        ranking["Model"].eq("SES_0.30")
    ].iloc[0]

    assert ses[
        "MAEImprovementVsNaivePct"
    ] == pytest.approx(40)

    assert ses[
        "MAEImprovementVsBestBaselinePct"
    ] == pytest.approx(25)


def test_negative_improvement(
    comparison_data,
):

    ranking = calculate_improvements(
        rank_models(comparison_data)
    )

    sba = ranking.loc[
        ranking["Model"].eq("SBA_0.20")
    ].iloc[0]

    assert sba[
        "MAEImprovementVsBestBaselinePct"
    ] == pytest.approx(-12.5)


def test_select_leaders(comparison_data):

    leaders = select_leaders(
        rank_models(comparison_data)
    )

    assert len(leaders) == 2

    assert set(leaders["Model"]) == {
        "SES_0.30",
        "MovingAverage_4",
    }


def test_family_leaders(comparison_data):

    leaders = select_family_leaders(
        rank_models(comparison_data)
    )

    assert len(leaders) == 6


def test_croston_sba_comparison():

    ranking = pd.DataFrame({
        "Frequency": ["D", "D"],

        "Alpha": [0.2, 0.2],

        "ModelFamily": ["Croston", "SBA"],

        "MAE": [10, 9],

        "RMSE": [12, 11],

        "WAPE": [50, 45],

        "BiasPct": [20, 8],

        "PredictedQuantity": [1000, 900],
    })

    comparison = compare_croston_sba(
        ranking
    )

    assert len(comparison) == 1

    row = comparison.iloc[0]

    assert row[
        "CorrectionFactor"
    ] == pytest.approx(0.9)

    assert row[
        "ExpectedSBAQuantity"
    ] == pytest.approx(900)

    assert row[
        "MAEImprovementPct"
    ] == pytest.approx(10)

    assert row[
        "AbsoluteBiasReduction"
    ] == pytest.approx(12)
