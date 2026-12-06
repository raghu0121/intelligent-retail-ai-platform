"""
Tests for preprocessing, model training and persistence.
"""

import joblib
import numpy as np
import pytest

from src.churn.baseline_models import (
    create_models,
    create_preprocessor,
    evaluate_model,
    LOG_FEATURE_COLUMNS,
    OTHER_FEATURE_COLUMNS
)

from src.churn.dataset_builder import (
    build_ml_dataset,
    get_ml_inputs
)


@pytest.fixture
def ml_inputs(
    retail_df,
    cutoff_date
):

    dataset = build_ml_dataset(
        retail_df,
        cutoff_date
    )

    return get_ml_inputs(dataset)


@pytest.fixture
def trained_models(ml_inputs):

    X, y = ml_inputs

    models = create_models()

    for model in models.values():

        model.fit(X, y)

    return models


def test_model_creation():

    models = create_models()

    assert set(models) == {
        "DummyClassifier",
        "LogisticRegression"
    }


def test_preprocessing_feature_count():

    assert len(LOG_FEATURE_COLUMNS) == 15
    assert len(OTHER_FEATURE_COLUMNS) == 5

    assert set(LOG_FEATURE_COLUMNS).isdisjoint(
        OTHER_FEATURE_COLUMNS
    )


def test_preprocessing_output_shape(ml_inputs):

    X, _ = ml_inputs

    preprocessor = create_preprocessor()

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape == X.shape


def test_preprocessing_finite_values(ml_inputs):

    X, _ = ml_inputs

    preprocessor = create_preprocessor()

    transformed = preprocessor.fit_transform(X)

    assert np.isfinite(transformed).all()


def test_preprocessor_does_not_refit_on_inference(
    ml_inputs
):

    X, _ = ml_inputs

    preprocessor = create_preprocessor()

    preprocessor.fit(X)

    scaler = (
        preprocessor
        .named_transformers_["log_scaled"]
        .named_steps["scaler"]
    )

    original_mean = scaler.mean_.copy()

    modified = X.copy()

    modified["Monetary"] = (
        modified["Monetary"] * 100
    )

    preprocessor.transform(modified)

    np.testing.assert_array_equal(
        original_mean,
        scaler.mean_
    )


def test_logistic_coefficient_count(
    trained_models
):

    model = trained_models[
        "LogisticRegression"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    assert classifier.coef_.shape == (1, 20)


@pytest.mark.parametrize(
    "model_name",
    ["DummyClassifier", "LogisticRegression"]
)
def test_prediction_probabilities(
    trained_models,
    ml_inputs,
    model_name
):

    X, _ = ml_inputs

    model = trained_models[model_name]

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (6, 2)

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X))
    )


@pytest.mark.parametrize(
    "model_name",
    ["DummyClassifier", "LogisticRegression"]
)
def test_binary_predictions(
    trained_models,
    ml_inputs,
    model_name
):

    X, _ = ml_inputs

    predictions = trained_models[
        model_name
    ].predict(X)

    assert np.isin(
        predictions,
        [0, 1]
    ).all()


def test_dummy_probability(
    trained_models,
    ml_inputs
):

    X, y = ml_inputs

    probabilities = trained_models[
        "DummyClassifier"
    ].predict_proba(X)[:, 1]

    np.testing.assert_allclose(
        probabilities,
        y.mean()
    )


def test_evaluation_confusion_matrix(
    trained_models,
    ml_inputs
):

    X, y = ml_inputs

    metrics = evaluate_model(
        trained_models["LogisticRegression"],
        "LogisticRegression",
        X,
        y,
        "Synthetic"
    )

    total = (
        metrics["TrueNegatives"]
        + metrics["FalsePositives"]
        + metrics["FalseNegatives"]
        + metrics["TruePositives"]
    )

    assert total == len(y)

    assert 0 <= metrics["ROC_AUC"] <= 1


@pytest.mark.parametrize(
    "model_name",
    ["DummyClassifier", "LogisticRegression"]
)
def test_model_persistence(
    trained_models,
    ml_inputs,
    model_name,
    tmp_path
):

    X, _ = ml_inputs

    model = trained_models[model_name]

    model_path = (
        tmp_path / f"{model_name}.joblib"
    )

    joblib.dump(model, model_path)

    reloaded = joblib.load(model_path)

    np.testing.assert_allclose(
        model.predict_proba(X),
        reloaded.predict_proba(X),
        rtol=0,
        atol=1e-12
    )

    np.testing.assert_array_equal(
        model.predict(X),
        reloaded.predict(X)
    )
    