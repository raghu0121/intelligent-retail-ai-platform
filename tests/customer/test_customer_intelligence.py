
"""Unit tests for customer intelligence and integration."""

import numpy as np
import pandas as pd
import pytest

from src.customer.rfm_segmentation import (
    segment_customer,
    calculate_rfm_scores,
    add_business_recommendations,
    build_segment_profiles,
    build_score_distribution,
)

from src.customer.customer_clustering import (
    prepare_clustering_features,
    select_best_configuration,
)

from src.customer.customer_intelligence import (
    classify_customer_value,
    assign_retention_priority,
    add_retention_intelligence,
    summarize_customer_group,
    get_customer_keys,
)

from src.customer.customer_integration import (
    infer_postgresql_type,
)


# ==========================================================
# SYNTHETIC CUSTOMER FIXTURE
# ==========================================================


@pytest.fixture
def customers():

    return pd.DataFrame({
        "Customer ID": range(10001, 10009),

        "CutoffDate": pd.Timestamp("2011-12-09"),

        "Recency": [5, 10, 20, 30, 45, 60, 90, 120],

        "Frequency": [16, 12, 8, 6, 4, 3, 2, 1],

        "Monetary": [
            5000, 3500, 2500, 1800,
            1000, 600, 300, 100,
        ],

        "AverageOrderValue": [
            312.5, 3500 / 12, 312.5, 300,
            250, 200, 150, 100,
        ],
    })


# ==========================================================
# RFM SEGMENTATION
# ==========================================================


@pytest.mark.parametrize(
    "score,expected",
    [
        (3, "Hibernating Customers"),
        (4, "At Risk"),
        (5, "At Risk"),
        (6, "Potential Loyalists"),
        (7, "Potential Loyalists"),
        (8, "Loyal Customers"),
        (9, "Loyal Customers"),
        (10, "Champions"),
        (11, "Champions"),
        (12, "Champions"),
    ],
)
def test_original_segment_rules(score, expected):

    assert segment_customer(score) == expected


@pytest.mark.parametrize("score", [2, 13])
def test_invalid_segment_score(score):

    with pytest.raises(ValueError):
        segment_customer(score)


def test_rfm_customer_count(customers):

    result = calculate_rfm_scores(customers)

    assert len(result) == len(customers)


def test_rfm_score_ranges(customers):

    result = calculate_rfm_scores(customers)

    columns = ["R_Score", "F_Score", "M_Score"]

    assert result[columns].ge(1).all().all()

    assert result[columns].le(4).all().all()

    assert result["RFM_Score"].between(3, 12).all()


def test_rfm_combined_score(customers):

    result = calculate_rfm_scores(customers)

    expected = result[
        ["R_Score", "F_Score", "M_Score"]
    ].sum(axis=1)

    assert result["RFM_Score"].equals(expected)


def test_best_customer_is_champion(customers):

    result = calculate_rfm_scores(customers)

    best = result.loc[
        result["Customer ID"].eq(10001)
    ].iloc[0]

    assert best["RFM_Score"] == 12

    assert best["Customer_Segment"] == "Champions"


def test_rfm_deterministic_ties(customers):

    customers["Frequency"] = 3

    first = calculate_rfm_scores(customers)

    second = calculate_rfm_scores(
        customers.sample(
            frac=1,
            random_state=42,
        )
    )

    pd.testing.assert_frame_equal(first, second)


def test_rfm_rejects_duplicate_customers(customers):

    duplicate = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        calculate_rfm_scores(duplicate)


def test_rfm_rejects_nonfinite_values(customers):

    customers["Monetary"] = customers["Monetary"].astype(float)
    customers.loc[0, "Monetary"] = np.inf

    with pytest.raises(ValueError):
        calculate_rfm_scores(customers)


def test_rfm_rejects_small_population(customers):

    with pytest.raises(ValueError):
        calculate_rfm_scores(customers.head(3))


def test_rfm_rejects_multiple_snapshots(customers):

    customers.loc[0, "CutoffDate"] = pd.Timestamp(
        "2011-12-08"
    )

    with pytest.raises(ValueError):
        calculate_rfm_scores(customers)


def test_segment_profiles_reconcile(customers):

    segmented = calculate_rfm_scores(customers)

    profiles = build_segment_profiles(segmented)

    assert profiles["CustomerCount"].sum() == 8

    assert np.isclose(
        profiles["TotalRevenue"].sum(),
        customers["Monetary"].sum(),
    )

    assert np.isclose(
        profiles["CustomerSharePct"].sum(),
        100,
    )

    assert np.isclose(
        profiles["RevenueSharePct"].sum(),
        100,
    )


def test_score_distribution(customers):

    segmented = calculate_rfm_scores(customers)

    distribution = build_score_distribution(
        segmented
    )

    assert len(distribution) == 12

    assert distribution.groupby("Metric")[
        "Customers"
    ].sum().eq(8).all()


def test_segment_recommendations(customers):

    segmented = calculate_rfm_scores(customers)

    result = add_business_recommendations(segmented)

    assert result[
        "SegmentRecommendedAction"
    ].notna().all()


# ==========================================================
# K-MEANS PREPROCESSING AND SELECTION
# ==========================================================


def test_clustering_feature_dimensions(customers):

    X, scaler = prepare_clustering_features(
        customers
    )

    assert X.shape == (8, 3)

    assert np.isfinite(X).all()


def test_clustering_standardization(customers):

    X, scaler = prepare_clustering_features(
        customers
    )

    assert np.allclose(
        X.mean(axis=0),
        0,
        atol=1e-10,
    )

    assert np.allclose(
        X.std(axis=0),
        1,
    )


def test_clustering_rejects_negative_features(customers):

    customers.loc[0, "Monetary"] = -100

    with pytest.raises(ValueError):
        prepare_clustering_features(customers)


def test_clustering_selection():

    results = pd.DataFrame({
        "Clusters": [2, 3, 4],

        "SilhouetteScore": [0.45, 0.50, 0.60],

        "DaviesBouldinIndex": [0.9, 0.8, 0.7],

        "Eligible": [True, True, False],
    })

    best_k, ranking = select_best_configuration(
        results
    )

    assert best_k == 3

    assert len(ranking) == 2


def test_clustering_no_eligible_configuration():

    results = pd.DataFrame({
        "Clusters": [2, 3],

        "SilhouetteScore": [0.4, 0.5],

        "DaviesBouldinIndex": [0.9, 0.8],

        "Eligible": [False, False],
    })

    with pytest.raises(ValueError):
        select_best_configuration(results)


# ==========================================================
# RETENTION DECISION SUPPORT
# ==========================================================


@pytest.mark.parametrize(
    "score,expected",
    [
        (3, "Low"),
        (5, "Low"),
        (6, "Medium"),
        (7, "Medium"),
        (8, "High"),
        (12, "High"),
    ],
)
def test_customer_value_class(score, expected):

    assert classify_customer_value(score) == expected


@pytest.mark.parametrize(
    "value,churn,expected",
    [
        ("High", 1, "Critical Retention"),
        ("Medium", 1, "High Retention"),
        ("Low", 1, "Selective Retention"),
        ("High", 0, "Loyalty Protection"),
        ("Medium", 0, "Growth Opportunity"),
        ("Low", 0, "Routine Monitoring"),
    ],
)
def test_retention_priority(value, churn, expected):

    assert assign_retention_priority(
        value,
        churn,
    ) == expected


def test_invalid_retention_value():

    with pytest.raises(ValueError):
        assign_retention_priority("Unknown", 1)


def test_invalid_churn_classification():

    with pytest.raises(ValueError):
        assign_retention_priority("High", 2)


def test_retention_ranking(customers):

    segmented = calculate_rfm_scores(customers)

    segmented["PredictedChurn"] = 1

    segmented["ChurnProbability"] = np.linspace(
        0.9,
        0.4,
        len(segmented),
    )

    result = add_retention_intelligence(segmented)

    assert result["RetentionRank"].is_unique

    assert result["RetentionRank"].tolist() == list(
        range(1, len(result) + 1)
    )

    assert result.iloc[0]["RetentionPriority"] == (
        "Critical Retention"
    )


def test_customer_group_reconciliation(customers):

    segmented = calculate_rfm_scores(customers)

    segmented["PredictedChurn"] = [
        1, 0, 1, 0, 1, 0, 1, 0,
    ]

    segmented["ChurnProbability"] = 0.5

    summary = summarize_customer_group(
        segmented,
        "Customer_Segment",
    )

    assert summary["Customers"].sum() == 8

    assert summary["FlaggedCustomers"].sum() == 4

    assert np.isclose(
        summary["HistoricalRevenue"].sum(),
        customers["Monetary"].sum(),
    )


def test_unique_customer_keys(customers):

    assert len(get_customer_keys(customers)) == 8


def test_duplicate_customer_keys(customers):

    duplicate = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        get_customer_keys(duplicate)


# ==========================================================
# POSTGRESQL DATA TYPES
# ==========================================================


@pytest.mark.parametrize(
    "series,column,expected",
    [
        (
            pd.Series(["10001"], dtype="string"),
            "CustomerID",
            "TEXT",
        ),
        (
            pd.Series([True, False]),
            "DecisionSupportOnly",
            "BOOLEAN",
        ),
        (
            pd.Series(pd.to_datetime(["2011-12-09"])),
            "SnapshotDate",
            "DATE",
        ),
        (
            pd.Series([1, 2]),
            "Frequency",
            "BIGINT",
        ),
        (
            pd.Series([0.25, 0.75]),
            "ChurnProbability",
            "DOUBLE PRECISION",
        ),
    ],
)
def test_postgresql_type_inference(
    series,
    column,
    expected,
):

    assert infer_postgresql_type(
        series,
        column,
    ) == expected
