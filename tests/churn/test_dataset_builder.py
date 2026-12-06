"""
Tests for machine learning dataset construction.
"""

import pandas as pd
import pytest

from src.churn.dataset_builder import (
    build_ml_dataset,
    get_ml_inputs,
    save_ml_dataset,
    validate_customer_alignment,
    ML_FEATURE_COLUMNS
)

from src.churn.rfm_features import (
    create_rfm_features
)

from src.churn.behavior_features import (
    create_behavior_features
)

from src.churn.churn_target import (
    construct_churn_target
)


def test_dataset_shape(
    retail_df,
    cutoff_date
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    assert dataset.shape == (6, 23)


def test_ml_input_shape(
    retail_df,
    cutoff_date
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    X, y = get_ml_inputs(dataset)

    assert X.shape == (6, 20)
    assert y.shape == (6,)


def test_feature_column_order(
    retail_df,
    cutoff_date
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    X, _ = get_ml_inputs(dataset)

    assert list(X.columns) == ML_FEATURE_COLUMNS


def test_target_excluded_from_features(
    retail_df,
    cutoff_date
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    X, _ = get_ml_inputs(dataset)

    excluded = {
        "Customer ID",
        "CutoffDate",
        "Churn"
    }

    assert excluded.isdisjoint(X.columns)


def test_no_missing_dataset_values(
    retail_df,
    cutoff_date
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    assert not dataset.isna().any().any()


def test_customer_alignment_failure(
    retail_df,
    cutoff_date
):

    rfm = create_rfm_features(
        retail_df,
        cutoff_date
    )

    behavior = create_behavior_features(
        retail_df,
        cutoff_date
    )

    target = construct_churn_target(
        retail_df,
        cutoff_date
    )

    # Deliberately remove one customer.
    behavior = behavior.iloc[:-1].copy()

    with pytest.raises(ValueError):

        validate_customer_alignment(
            rfm,
            behavior,
            target
        )


def test_parquet_roundtrip(
    retail_df,
    cutoff_date,
    tmp_path
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    file_path = tmp_path / "test_dataset.parquet"

    save_ml_dataset(
        dataset,
        file_path
    )

    reloaded = pd.read_parquet(file_path)

    pd.testing.assert_frame_equal(
        dataset,
        reloaded,
        check_exact=True
    )