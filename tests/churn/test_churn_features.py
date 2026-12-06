"""
Tests for RFM, behaviour features and leakage prevention.
"""

import numpy as np
import pandas as pd
import pytest

from src.churn.rfm_features import (
    create_rfm_features,
    RFM_FEATURE_COLUMNS
)

from src.churn.behavior_features import (
    create_behavior_features,
    BEHAVIOR_FEATURE_COLUMNS
)


def test_rfm_feature_count(
    retail_df,
    cutoff_date
):

    features = create_rfm_features(
        retail_df,
        cutoff_date
    )

    assert len(RFM_FEATURE_COLUMNS) == 7
    assert features.shape == (6, 9)


def test_recency_calculation(
    retail_df,
    cutoff_date
):

    features = create_rfm_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[1001, "Recency"] == 12


def test_frequency_calculation(
    retail_df,
    cutoff_date
):

    features = create_rfm_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[1001, "Frequency"] == 3


def test_monetary_calculation(
    retail_df,
    cutoff_date
):

    features = create_rfm_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[1001, "Monetary"] == (
        pytest.approx(90)
    )


def test_average_order_value(
    retail_df,
    cutoff_date
):

    features = create_rfm_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[
        1001, "AverageOrderValue"
    ] == pytest.approx(30)


def test_unique_products(
    retail_df,
    cutoff_date
):

    features = create_rfm_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[
        1001, "UniqueProducts"
    ] == 2


def test_behavior_feature_count(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    )

    assert len(BEHAVIOR_FEATURE_COLUMNS) == 13
    assert features.shape == (6, 15)


def test_purchase_days(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[
        1001, "PurchaseDays"
    ] == 3


def test_average_purchase_interval(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    # June 1 to August 1: 61 days
    # August 1 to August 20: 19 days

    assert features.loc[
        1001, "AveragePurchaseInterval"
    ] == pytest.approx(40)


def test_single_purchase_interval(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[
        1002, "AveragePurchaseInterval"
    ] == 0

    assert features.loc[
        1002, "HasRepeatPurchaseDays"
    ] == 0


def test_recent_30_day_revenue(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[
        1001, "Recent30DayRevenue"
    ] == pytest.approx(10)


def test_recent_60_day_revenue(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert features.loc[
        1001, "Recent60DayRevenue"
    ] == pytest.approx(70)


def test_momentum_bounds(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    )

    assert features["RevenueMomentum"].between(
        -1, 1
    ).all()

    assert features["OrderMomentum"].between(
        -1, 1
    ).all()


def test_all_features_finite(
    retail_df,
    cutoff_date
):

    features = create_behavior_features(
        retail_df,
        cutoff_date
    )

    assert np.isfinite(
        features[
            BEHAVIOR_FEATURE_COLUMNS
        ].to_numpy(dtype=float)
    ).all()


def test_rfm_future_data_independence(
    retail_df,
    cutoff_date
):

    historical = retail_df.loc[
        retail_df["InvoiceDate"] < cutoff_date
    ].copy()

    original = create_rfm_features(
        retail_df,
        cutoff_date
    )

    reconstructed = create_rfm_features(
        historical,
        cutoff_date
    )

    pd.testing.assert_frame_equal(
        original,
        reconstructed,
        check_exact=True
    )


def test_behavior_future_data_independence(
    retail_df,
    cutoff_date
):

    historical = retail_df.loc[
        retail_df["InvoiceDate"] < cutoff_date
    ].copy()

    original = create_behavior_features(
        retail_df,
        cutoff_date
    )

    reconstructed = create_behavior_features(
        historical,
        cutoff_date
    )

    pd.testing.assert_frame_equal(
        original,
        reconstructed,
        check_exact=True
    )