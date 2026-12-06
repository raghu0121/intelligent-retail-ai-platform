"""
Tests for churn configuration and temporal windows.
"""

import pandas as pd

from src.churn.churn_config import (
    OBSERVATION_WINDOW_DAYS,
    PREDICTION_WINDOW_DAYS,
    TRAIN_CUTOFF_DATE,
    VALIDATION_CUTOFF_DATE,
    TEST_CUTOFF_DATE,
    get_temporal_windows
)


def test_observation_window_length(cutoff_date):

    windows = get_temporal_windows(cutoff_date)

    days = (
        windows["observation_end"]
        - windows["observation_start"]
    ).days

    assert days == OBSERVATION_WINDOW_DAYS


def test_prediction_window_length(cutoff_date):

    windows = get_temporal_windows(cutoff_date)

    days = (
        windows["prediction_end"]
        - windows["prediction_start"]
    ).days

    assert days == PREDICTION_WINDOW_DAYS


def test_observation_prediction_boundary(cutoff_date):

    windows = get_temporal_windows(cutoff_date)

    assert (
        windows["observation_end"]
        == windows["prediction_start"]
    )


def test_cutoff_chronology():

    assert (
        TRAIN_CUTOFF_DATE
        < VALIDATION_CUTOFF_DATE
        < TEST_CUTOFF_DATE
    )


def test_training_labels_available_before_validation():

    windows = get_temporal_windows(
        TRAIN_CUTOFF_DATE
    )

    assert (
        windows["prediction_end"]
        <= VALIDATION_CUTOFF_DATE
    )


def test_validation_labels_available_before_test():

    windows = get_temporal_windows(
        VALIDATION_CUTOFF_DATE
    )

    assert (
        windows["prediction_end"]
        <= TEST_CUTOFF_DATE
    )


def test_expected_training_dates():

    windows = get_temporal_windows(
        TRAIN_CUTOFF_DATE
    )

    assert windows["observation_start"] == (
        pd.Timestamp("2010-03-05")
    )

    assert windows["prediction_end"] == (
        pd.Timestamp("2010-11-30")
    )
    