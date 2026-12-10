
"""Unit tests for advanced churn modelling and final evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.churn.hyperparameter_tuning import (
    evaluate_probabilities,
    get_search_space,
)

from src.churn.threshold_optimization import (
    evaluate_threshold,
    sweep_thresholds,
    select_operating_thresholds,
)

from src.churn.class_imbalance import (
    create_sample_weights,
)

from src.churn.feature_ablation import (
    build_feature_groups,
)

from src.churn.probability_calibration import (
    probability_to_logit,
    fit_calibrator,
    apply_calibrator,
    cross_fit_calibration,
    calculate_calibration_metrics,
)

from src.churn.final_test_evaluation import (
    evaluate_configuration,
    create_risk_segments,
)


@pytest.fixture
def actual():

    return np.array([0, 0, 0, 1, 1, 1])


@pytest.fixture
def probabilities():

    return np.array([
        0.10, 0.20, 0.30,
        0.70, 0.80, 0.90,
    ])


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

def test_perfect_classifier(actual, probabilities):

    result = evaluate_probabilities(
        actual,
        probabilities,
    )

    assert result["ROC_AUC"] == pytest.approx(1.0)

    assert result["Accuracy"] == pytest.approx(1.0)

    assert result["F1"] == pytest.approx(1.0)


def test_constant_probability_auc(actual):

    result = evaluate_probabilities(
        actual,
        np.full(len(actual), 0.5),
    )

    assert result["ROC_AUC"] == pytest.approx(0.5)


def test_constant_probability_average_precision(actual):

    result = evaluate_probabilities(
        actual,
        np.full(len(actual), 0.5),
    )

    assert result["AveragePrecision"] == pytest.approx(
        actual.mean()
    )


def test_brier_score(actual, probabilities):

    result = evaluate_probabilities(
        actual,
        probabilities,
    )

    expected = np.mean(
        (actual - probabilities) ** 2
    )

    assert result["BrierScore"] == pytest.approx(expected)


def test_search_space_exists():

    assert len(get_search_space()) > 0


# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================

def test_perfect_threshold(actual, probabilities):

    result = evaluate_threshold(
        actual,
        probabilities,
        0.5,
    )

    assert result["TruePositive"] == 3
    assert result["TrueNegative"] == 3
    assert result["FalsePositive"] == 0
    assert result["FalseNegative"] == 0


def test_threshold_boundary():

    result = evaluate_threshold(
        np.array([0, 1]),
        np.array([0.49, 0.50]),
        0.50,
    )

    assert result["TruePositive"] == 1
    assert result["TrueNegative"] == 1


def test_threshold_sweep_count(actual, probabilities):

    results = sweep_thresholds(
        actual,
        probabilities,
    )

    assert len(results) == 91


def test_threshold_sweep_boundaries(actual, probabilities):

    results = sweep_thresholds(
        actual,
        probabilities,
    )

    assert results["Threshold"].min() == pytest.approx(0.05)

    assert results["Threshold"].max() == pytest.approx(0.95)


def test_threshold_sweep_unique(actual, probabilities):

    results = sweep_thresholds(
        actual,
        probabilities,
    )

    assert results["Threshold"].is_unique


def test_operating_policies(actual, probabilities):

    results = sweep_thresholds(
        actual,
        probabilities,
    )

    policies = select_operating_thresholds(results)

    assert len(policies) == 5

    assert policies["Policy"].is_unique


def test_maximum_f1_policy(actual, probabilities):

    results = sweep_thresholds(
        actual,
        probabilities,
    )

    policies = select_operating_thresholds(results)

    selected = policies.loc[
        policies["Policy"].eq("MaximumF1")
    ].iloc[0]

    assert selected["F1"] == pytest.approx(1.0)


# ============================================================
# CLASS IMBALANCE
# ============================================================

@pytest.mark.parametrize(
    "strategy",
    [
        "Unweighted",
        "Balanced",
        "ChurnWeighted_1.5",
        "ChurnWeighted_2.0",
    ],
)
def test_sample_weights_valid(strategy):

    labels = np.array([0, 0, 0, 0, 1, 1])

    weights = create_sample_weights(
        labels,
        strategy,
    )

    assert len(weights) == len(labels)

    assert np.isfinite(weights).all()

    assert (weights > 0).all()


def test_unweighted_strategy(actual):

    weights = create_sample_weights(
        actual,
        "Unweighted",
    )

    np.testing.assert_allclose(
        weights,
        np.ones(len(actual)),
    )


def test_balanced_class_weights():

    labels = np.array([0, 0, 0, 0, 1, 1])

    weights = create_sample_weights(
        labels,
        "Balanced",
    )

    assert weights[labels == 0].sum() == pytest.approx(
        weights[labels == 1].sum()
    )


def test_double_churn_weight(actual):

    weights = create_sample_weights(
        actual,
        "ChurnWeighted_2.0",
    )

    assert np.all(weights[actual == 0] == 1)

    assert np.all(weights[actual == 1] == 2)


# ============================================================
# FEATURE ABLATION
# ============================================================

def test_feature_group_sizes():

    features = [
        f"Feature_{i}"
        for i in range(20)
    ]

    groups = build_feature_groups(
        features,
        features[:7],
    )

    assert len(groups["AllFeatures"]) == 20

    assert len(groups["RFMOnly"]) == 7

    assert len(groups["BehavioralOnly"]) == 13


def test_feature_groups_disjoint():

    features = [
        f"Feature_{i}"
        for i in range(20)
    ]

    groups = build_feature_groups(
        features,
        features[:7],
    )

    rfm = set(groups["RFMOnly"])

    behavioral = set(groups["BehavioralOnly"])

    assert rfm.isdisjoint(behavioral)

    assert rfm | behavioral == set(features)


def test_feature_order_preserved():

    features = [
        f"Feature_{i}"
        for i in range(20)
    ]

    groups = build_feature_groups(
        features,
        features[:7],
    )

    assert list(groups["AllFeatures"]) == features


# ============================================================
# PROBABILITY CALIBRATION
# ============================================================

def test_logit_boundaries():

    result = probability_to_logit(
        np.array([0.0, 0.5, 1.0])
    )

    assert np.isfinite(result).all()

    assert np.asarray(result).ravel()[1] == pytest.approx(0)


@pytest.mark.parametrize(
    "method",
    ["Uncalibrated", "Sigmoid", "Isotonic"],
)
def test_calibration_probability_bounds(
    method,
    actual,
    probabilities,
):

    calibrator = fit_calibrator(
        method,
        probabilities,
        actual,
    )

    result = apply_calibrator(
        method,
        calibrator,
        probabilities,
    )

    assert len(result) == len(actual)

    assert np.isfinite(result).all()

    assert np.all(result >= 0)

    assert np.all(result <= 1)


def test_uncalibrated_probabilities_unchanged(
    actual,
    probabilities,
):

    calibrator = fit_calibrator(
        "Uncalibrated",
        probabilities,
        actual,
    )

    result = apply_calibrator(
        "Uncalibrated",
        calibrator,
        probabilities,
    )

    np.testing.assert_allclose(
        result,
        probabilities,
    )


@pytest.mark.parametrize(
    "method",
    ["Uncalibrated", "Sigmoid", "Isotonic"],
)
def test_cross_fitted_calibration(method):

    labels = np.array([0, 1] * 20)

    raw = np.where(
        labels == 1,
        0.75,
        0.25,
    )

    result, folds = cross_fit_calibration(
        method,
        raw,
        labels,
    )

    assert len(result) == len(labels)

    assert len(folds) == 5

    assert np.isfinite(result).all()

    assert np.all(result >= 0)

    assert np.all(result <= 1)


def test_calibration_metrics(actual, probabilities):

    metrics, bins = calculate_calibration_metrics(
        actual,
        probabilities,
    )

    assert metrics["BrierScore"] >= 0

    assert metrics["LogLoss"] >= 0

    assert metrics["ExpectedCalibrationError"] >= 0

    assert len(bins) > 0


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

def test_final_evaluation_confusion_matrix(
    actual,
    probabilities,
):

    result = evaluate_configuration(
        "Synthetic",
        actual,
        probabilities,
        0.5,
    )

    assert result["TP"] == 3

    assert result["TN"] == 3

    assert result["FP"] == 0

    assert result["FN"] == 0


def test_final_evaluation_specificity(
    actual,
    probabilities,
):

    result = evaluate_configuration(
        "Synthetic",
        actual,
        probabilities,
        0.5,
    )

    assert result["Specificity"] == pytest.approx(1.0)


def test_final_evaluation_population(
    actual,
    probabilities,
):

    result = evaluate_configuration(
        "Synthetic",
        actual,
        probabilities,
        0.5,
    )

    assert result["Customers"] == len(actual)

    assert result["PredictedChurners"] == 3


def test_final_evaluation_calibration_bias(
    actual,
    probabilities,
):

    result = evaluate_configuration(
        "Synthetic",
        actual,
        probabilities,
        0.5,
    )

    assert result["CalibrationBias"] == pytest.approx(
        probabilities.mean() - actual.mean()
    )


def test_risk_segment_population():

    data = pd.DataFrame({
        "ChurnProbability": [
            0.10, 0.30, 0.60, 0.90,
        ],
        "ActualChurn": [0, 0, 1, 1],
        "PredictedChurn": [0, 0, 1, 1],
    })

    result = create_risk_segments(data)

    assert len(result) == 4

    assert result["Customers"].sum() == 4

    assert result["ActualChurners"].sum() == 2

    assert result["PopulationSharePct"].sum() == pytest.approx(
        100.0
    )


def test_risk_segment_probability_boundaries():

    data = pd.DataFrame({
        "ChurnProbability": [
            0.0, 0.25, 0.50, 0.75, 1.0,
        ],
        "ActualChurn": [0, 0, 0, 1, 1],
        "PredictedChurn": [0, 0, 1, 1, 1],
    })

    result = create_risk_segments(data)

    assert result["Customers"].sum() == 5
