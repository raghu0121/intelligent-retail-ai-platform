"""
Tests for customer churn target construction.
"""

import pytest

from src.churn.churn_target import (
    construct_churn_target,
    split_transaction_windows
)


def test_eligible_customer_count(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    )

    assert len(target) == 6


def test_returning_customer_label(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert target.loc[1001, "Churn"] == 0
    assert target.loc[1003, "Churn"] == 0
    assert target.loc[1005, "Churn"] == 0


def test_churned_customer_label(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    assert target.loc[1002, "Churn"] == 1
    assert target.loc[1004, "Churn"] == 1
    assert target.loc[1006, "Churn"] == 1


def test_unknown_customers_excluded(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    )

    assert target["Customer ID"].notna().all()


def test_new_future_customers_excluded(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    )

    assert 2001 not in target[
        "Customer ID"
    ].values


def test_prediction_end_exclusive(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    ).set_index("Customer ID")

    # Customer 1002 returns exactly at the
    # exclusive prediction boundary.
    assert target.loc[1002, "Churn"] == 1


def test_cutoff_transaction_in_prediction(
    retail_df,
    cutoff_date
):

    observation, prediction = (
        split_transaction_windows(
            retail_df,
            cutoff_date
        )
    )

    assert "10012" not in observation[
        "Invoice"
    ].values

    assert "10012" in prediction[
        "Invoice"
    ].values


def test_unique_customer_labels(
    retail_df,
    cutoff_date
):

    target = construct_churn_target(
        retail_df,
        cutoff_date
    )

    assert target["Customer ID"].is_unique


def test_insufficient_prediction_coverage(
    retail_df,
    cutoff_date
):

    historical = retail_df.loc[
        retail_df["InvoiceDate"] < cutoff_date
    ]

    with pytest.raises(
        ValueError,
        match="Insufficient prediction window coverage"
    ):

        construct_churn_target(
            historical,
            cutoff_date
        )