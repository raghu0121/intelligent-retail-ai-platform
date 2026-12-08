
"""Automated tests for the retail demand forecasting pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.demand.merchandise_classifier import (
    classify_stock_code,
    classify_transactions,
    get_merchandise_transactions,
    MERCHANDISE,
    NON_MERCHANDISE,
    NEEDS_REVIEW,
)

from src.demand.demand_preparation import (
    prepare_demand_data,
)

from src.demand.demand_aggregation import (
    aggregate_daily_demand,
    aggregate_weekly_demand,
)

from src.demand.demand_patterns import (
    regularize_demand,
    mark_complete_periods,
    classify_demand_pattern,
)

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
    get_feature_columns,
    create_demand_features,
    get_model_ready_features,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
    split_by_date,
    determine_training_eligibility,
    filter_eligible_products,
    get_forecasting_inputs,
)

from src.demand import dataset_builder


# ============================================================
# SYNTHETIC TEST DATA
# ============================================================


@pytest.fixture
def retail_transactions():
    """Small controlled retail transaction dataset."""

    data = pd.DataFrame({
        "Invoice": [
            "10001",
            "10001",
            "10002",
            "10003",
            "10004",
            "10005",
            "10006",
            "10007",
        ],
        "StockCode": [
            "22423",
            "22423",
            "22423",
            "85123A",
            "22423",
            "POST",
            "M",
            "S",
        ],
        "Description": [
            "Product A",
            "Product A",
            "Product A",
            "Product B",
            "Product A",
            "Postage",
            "Manual",
            "Samples",
        ],
        "Quantity": [2, 3, 4, 5, 6, 1, 1, 1],
        "InvoiceDate": pd.to_datetime([
            "2011-01-03 09:00:00",
            "2011-01-03 09:00:00",
            "2011-01-05 10:00:00",
            "2011-01-05 11:00:00",
            "2011-01-10 12:00:00",
            "2011-01-10 13:00:00",
            "2011-01-10 14:00:00",
            "2011-01-10 15:00:00",
        ]),
        "Price": [
            2.0, 2.0, 2.0, 3.0,
            2.0, 5.0, 10.0, 1.0,
        ],
        "Customer ID": [
            1001, 1001, 1002, 1003,
            1001, 1001, 1002, 1003,
        ],
        "Country": ["United Kingdom"] * 8,
    })

    data["Revenue"] = (
        data["Quantity"] * data["Price"]
    )

    return data


@pytest.fixture
def regular_daily_data():
    """Two products with independent consecutive histories."""

    dates = pd.date_range(
        "2011-01-01",
        periods=60,
        freq="D",
    )

    product_a = pd.DataFrame({
        "StockCode": "22423",
        "DemandDate": dates,
        TARGET_COLUMN: np.arange(1, 61),
        "IsCompletePeriod": True,
    })

    product_b = pd.DataFrame({
        "StockCode": "85123A",
        "DemandDate": dates,
        TARGET_COLUMN: np.arange(101, 161),
        "IsCompletePeriod": True,
    })

    return pd.concat(
        [product_a, product_b],
        ignore_index=True,
    )


@pytest.fixture
def chronological_data():
    """Synthetic data covering all chronological partitions."""

    dates = pd.date_range(
        "2010-01-01",
        "2011-12-08",
        freq="D",
    )

    frames = []

    for code in ["22423", "85123A"]:

        frame = pd.DataFrame({
            "StockCode": code,
            "DemandDate": dates,
            TARGET_COLUMN: 10,
        })

        for feature in get_feature_columns("D"):

            frame[feature] = 1.0

        frames.append(frame)

    inactive = frames[0].copy()

    inactive["StockCode"] = "INACTIVE"
    inactive[TARGET_COLUMN] = 0

    frames.append(inactive)

    new_product = frames[0].loc[
        frames[0]["DemandDate"].ge(TEST_START)
    ].copy()

    new_product["StockCode"] = "NEW_PRODUCT"

    frames.append(new_product)

    return pd.concat(
        frames,
        ignore_index=True,
    )


# ============================================================
# MERCHANDISE CLASSIFICATION
# ============================================================


@pytest.mark.parametrize(
    "stock_code, expected",
    [
        ("22423", MERCHANDISE),
        ("85123A", MERCHANDISE),
        ("DCGSSGIRL", MERCHANDISE),
        ("POST", NON_MERCHANDISE),
        ("M", NON_MERCHANDISE),
        ("DOT", NON_MERCHANDISE),
        ("23444", NON_MERCHANDISE),
        ("GIFT_0001_20", NON_MERCHANDISE),
        ("S", NEEDS_REVIEW),
        ("PADS", NEEDS_REVIEW),
        ("UNKNOWN_CODE", NEEDS_REVIEW),
        (" post ", NON_MERCHANDISE),
    ],
)
def test_stock_code_classification(
    stock_code,
    expected,
):
    category, _ = classify_stock_code(stock_code)

    assert category == expected


def test_classification_preserves_original(
    retail_transactions,
):
    original = retail_transactions.copy(deep=True)

    classified = classify_transactions(
        retail_transactions
    )

    pd.testing.assert_frame_equal(
        retail_transactions,
        original,
    )

    assert len(classified) == len(original)


def test_merchandise_filter(retail_transactions):

    merchandise = get_merchandise_transactions(
        retail_transactions
    )

    assert len(merchandise) == 5

    assert set(merchandise["StockCode"]) == {
        "22423",
        "85123A",
    }

    assert merchandise["Quantity"].sum() == 20


# ============================================================
# DEMAND PREPARATION
# ============================================================


def test_prepare_demand_data(retail_transactions):

    demand = prepare_demand_data(
        retail_transactions
    )

    assert len(demand) == 5

    assert demand["Quantity"].sum() == 20

    assert demand["Revenue"].sum() == 45.0


def test_demand_dates_are_normalized(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    assert demand["DemandDate"].equals(
        demand["InvoiceDate"].dt.normalize()
    )


def test_preparation_rejects_missing_columns(
    retail_transactions,
):
    invalid = retail_transactions.drop(
        columns=["Quantity"]
    )

    with pytest.raises((ValueError, KeyError)):

        prepare_demand_data(invalid)


# ============================================================
# DAILY AND WEEKLY AGGREGATION
# ============================================================


def test_daily_quantity_aggregation(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    daily = aggregate_daily_demand(demand)

    row = daily.loc[
        daily["StockCode"].eq("22423")
        & daily["DemandDate"].eq(
            pd.Timestamp("2011-01-03")
        )
    ].iloc[0]

    assert row["DemandQuantity"] == 5

    assert row["TransactionCount"] == 2

    assert row["OrderCount"] == 1


def test_weekly_quantity_aggregation(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    weekly = aggregate_weekly_demand(demand)

    row = weekly.loc[
        weekly["StockCode"].eq("22423")
        & weekly["WeekStart"].eq(
            pd.Timestamp("2011-01-03")
        )
    ].iloc[0]

    assert row["DemandQuantity"] == 9

    assert row["TransactionCount"] == 3

    assert row["OrderCount"] == 2


def test_weekly_periods_begin_on_monday(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    weekly = aggregate_weekly_demand(demand)

    assert weekly["WeekStart"].dt.day_of_week.eq(
        0
    ).all()


def test_aggregation_reconciles_totals(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    daily = aggregate_daily_demand(demand)

    weekly = aggregate_weekly_demand(demand)

    assert daily["DemandQuantity"].sum() == 20

    assert weekly["DemandQuantity"].sum() == 20

    assert daily["Revenue"].sum() == pytest.approx(
        45.0
    )

    assert weekly["Revenue"].sum() == pytest.approx(
        45.0
    )


# ============================================================
# MISSING PERIODS AND DEMAND PATTERNS
# ============================================================


def test_regularization_inserts_zero_periods(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    daily = aggregate_daily_demand(demand)

    regular = regularize_demand(
        daily,
        "DemandDate",
        "D",
        pd.Timestamp("2011-01-10"),
    )

    missing_day = regular.loc[
        regular["StockCode"].eq("22423")
        & regular["DemandDate"].eq(
            pd.Timestamp("2011-01-04")
        )
    ].iloc[0]

    assert missing_day["DemandQuantity"] == 0

    assert not missing_day["HasRecordedSales"]

    assert regular["DemandQuantity"].sum() == 20


def test_regularization_does_not_backfill_before_first_sale(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    daily = aggregate_daily_demand(demand)

    regular = regularize_demand(
        daily,
        "DemandDate",
        "D",
        pd.Timestamp("2011-01-10"),
    )

    product_b = regular.loc[
        regular["StockCode"].eq("85123A")
    ]

    assert product_b["DemandDate"].min() == (
        pd.Timestamp("2011-01-05")
    )


def test_incomplete_week_is_excluded(
    retail_transactions,
):
    demand = prepare_demand_data(
        retail_transactions
    )

    weekly = aggregate_weekly_demand(demand)

    marked = mark_complete_periods(
        weekly,
        "WeekStart",
        "W-MON",
        pd.Timestamp("2011-01-03"),
        pd.Timestamp("2011-01-12"),
    )

    incomplete = marked.loc[
        marked["WeekStart"].eq(
            pd.Timestamp("2011-01-10")
        )
    ]

    assert not incomplete.empty

    assert not incomplete["IsCompletePeriod"].any()


@pytest.mark.parametrize(
    "adi, cv2, expected",
    [
        (1.0, 0.1, "Smooth"),
        (1.0, 0.8, "Erratic"),
        (2.0, 0.1, "Intermittent"),
        (2.0, 0.8, "Lumpy"),
    ],
)
def test_demand_pattern_classification(
    adi,
    cv2,
    expected,
):
    assert classify_demand_pattern(
        adi,
        cv2,
        10,
    ) == expected


# ============================================================
# TIME-SERIES FEATURE ENGINEERING
# ============================================================


@pytest.mark.parametrize(
    "frequency",
    ["D", "W-MON"],
)
def test_feature_count(frequency):

    columns = get_feature_columns(frequency)

    assert len(columns) == 29

    assert len(set(columns)) == 29

    assert TARGET_COLUMN not in columns


def test_lag_features(regular_daily_data):

    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    product_a = features.loc[
        features["StockCode"].eq("22423")
    ]

    row = product_a.iloc[28]

    assert row[TARGET_COLUMN] == 29

    assert row["Lag_1"] == 28

    assert row["Lag_7"] == 22

    assert row["Lag_28"] == 1


def test_rolling_mean_excludes_current_target(
    regular_daily_data,
):
    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    product_a = features.loc[
        features["StockCode"].eq("22423")
    ]

    row = product_a.iloc[7]

    assert row[TARGET_COLUMN] == 8

    assert row["RollingMean_7"] == pytest.approx(
        4.0
    )


def test_rolling_standard_deviation(
    regular_daily_data,
):
    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    row = features.loc[
        features["StockCode"].eq("22423")
    ].iloc[7]

    expected = np.std(
        np.arange(1, 8),
        ddof=0,
    )

    assert row["RollingStd_7"] == pytest.approx(
        expected
    )


def test_historical_mean_excludes_current_target(
    regular_daily_data,
):
    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    row = features.loc[
        features["StockCode"].eq("22423")
    ].iloc[10]

    assert row["HistoryPeriods"] == 10

    assert row["HistoricalMeanDemand"] == (
        pytest.approx(5.5)
    )


def test_no_cross_product_lag_contamination(
    regular_daily_data,
):
    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    first_rows = features.groupby(
        "StockCode"
    ).head(1)

    assert first_rows["Lag_1"].isna().all()

    assert first_rows["HistoryPeriods"].eq(0).all()


def test_warmup_observations_removed(
    regular_daily_data,
):
    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    ready = get_model_ready_features(
        features,
        "D",
    )

    assert len(ready) == 64

    assert ready["HistoryPeriods"].ge(28).all()

    assert not ready[
        get_feature_columns("D")
    ].isna().any().any()


def test_incomplete_periods_removed(
    regular_daily_data,
):
    data = regular_daily_data.copy()

    data.loc[
        data["DemandDate"].eq(
            data["DemandDate"].max()
        ),
        "IsCompletePeriod",
    ] = False

    features = create_demand_features(
        data,
        "D",
    )

    assert len(features) == 118


def test_future_target_changes_do_not_affect_past_features(
    regular_daily_data,
):
    cutoff = pd.Timestamp("2011-02-10")

    original = create_demand_features(
        regular_daily_data,
        "D",
    )

    modified = regular_daily_data.copy()

    modified.loc[
        modified["DemandDate"].ge(cutoff),
        TARGET_COLUMN,
    ] += 10000

    changed = create_demand_features(
        modified,
        "D",
    )

    columns = get_feature_columns("D")

    mask = original["DemandDate"].le(cutoff)

    pd.testing.assert_frame_equal(
        original.loc[mask, columns],
        changed.loc[mask, columns],
        check_exact=True,
    )


def test_weekly_lag_and_warmup():

    dates = pd.date_range(
        "2011-01-03",
        periods=20,
        freq="W-MON",
    )

    data = pd.DataFrame({
        "StockCode": "22423",
        "WeekStart": dates,
        TARGET_COLUMN: np.arange(1, 21),
        "IsCompletePeriod": True,
    })

    features = create_demand_features(
        data,
        "W-MON",
    )

    ready = get_model_ready_features(
        features,
        "W-MON",
    )

    assert len(ready) == 7

    assert ready.iloc[0]["Lag_13"] == 1

    assert ready.iloc[0]["Lag_1"] == 13

    assert ready.iloc[0][TARGET_COLUMN] == 14


# ============================================================
# CHRONOLOGICAL SPLITTING
# ============================================================


def test_chronological_boundaries(
    chronological_data,
):
    train, validation, test = split_by_date(
        chronological_data,
        "D",
    )

    assert train["DemandDate"].lt(
        VALIDATION_START
    ).all()

    assert validation["DemandDate"].ge(
        VALIDATION_START
    ).all()

    assert validation["DemandDate"].lt(
        TEST_START
    ).all()

    assert test["DemandDate"].ge(
        TEST_START
    ).all()


def test_partition_counts_reconcile(
    chronological_data,
):
    partitions = split_by_date(
        chronological_data,
        "D",
    )

    assert sum(map(len, partitions)) == len(
        chronological_data
    )


def test_no_overlapping_partition_keys(
    chronological_data,
):
    partitions = split_by_date(
        chronological_data,
        "D",
    )

    combined = pd.concat(
        partitions,
        ignore_index=True,
    )

    assert not combined.duplicated(
        ["StockCode", "DemandDate"]
    ).any()


def test_training_only_product_eligibility(
    chronological_data,
):
    train, validation, test = split_by_date(
        chronological_data,
        "D",
    )

    eligibility = determine_training_eligibility(
        train,
        "D",
    )

    eligible = set(
        eligibility.loc[
            eligibility["Eligible"],
            "StockCode",
        ]
    )

    assert eligible == {"22423", "85123A"}

    filtered = filter_eligible_products(
        train,
        validation,
        test,
        eligibility,
    )

    for partition in filtered:

        assert set(partition["StockCode"]) == eligible


def test_future_targets_do_not_change_eligibility(
    chronological_data,
):
    original_train, _, _ = split_by_date(
        chronological_data,
        "D",
    )

    modified = chronological_data.copy()

    modified.loc[
        modified["DemandDate"].ge(
            VALIDATION_START
        ),
        TARGET_COLUMN,
    ] += 100000

    modified_train, _, _ = split_by_date(
        modified,
        "D",
    )

    original = determine_training_eligibility(
        original_train,
        "D",
    )

    changed = determine_training_eligibility(
        modified_train,
        "D",
    )

    pd.testing.assert_frame_equal(
        original,
        changed,
        check_exact=True,
    )


def test_forecasting_input_target_separation(
    chronological_data,
):
    train, _, _ = split_by_date(
        chronological_data,
        "D",
    )

    X, y, keys = get_forecasting_inputs(
        train,
        "D",
    )

    assert X.shape[1] == 29

    assert TARGET_COLUMN not in X.columns

    assert "StockCode" not in X.columns

    assert "DemandDate" not in X.columns

    assert y.name == TARGET_COLUMN

    assert X.index.equals(y.index)

    assert X.index.equals(keys.index)


def test_split_rejects_duplicate_keys(
    chronological_data,
):
    invalid = pd.concat(
        [
            chronological_data,
            chronological_data.head(1),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        split_by_date(invalid, "D")


# ============================================================
# DATASET STORAGE
# ============================================================


def test_forecasting_parquet_roundtrip(
    regular_daily_data,
    tmp_path,
    monkeypatch,
):
    # Redirect storage to Pytest's temporary directory.
    monkeypatch.setattr(
        dataset_builder,
        "FORECAST_DATA_DIR",
        tmp_path,
    )

    features = create_demand_features(
        regular_daily_data,
        "D",
    )

    ready = get_model_ready_features(
        features,
        "D",
    )

    ready = ready.sort_values(
        ["DemandDate", "StockCode"]
    ).reset_index(drop=True)

    path = dataset_builder.save_forecasting_partition(
        ready,
        "D",
        "train",
    )

    restored = (
        dataset_builder.load_forecasting_partition(
            "D",
            "train",
        )
    )

    assert path.is_file()

    pd.testing.assert_frame_equal(
        ready,
        restored,
        check_exact=True,
    )


def test_invalid_dataset_frequency():

    with pytest.raises(ValueError):

        dataset_builder.get_dataset_path(
            "INVALID",
            "train",
        )


def test_invalid_dataset_partition():

    with pytest.raises(ValueError):

        dataset_builder.get_dataset_path(
            "D",
            "INVALID",
        )


def test_missing_forecasting_dataset(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        dataset_builder,
        "FORECAST_DATA_DIR",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError):

        dataset_builder.load_forecasting_partition(
            "D",
            "train",
        )
