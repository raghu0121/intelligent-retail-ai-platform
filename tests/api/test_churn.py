"""Integration tests for the customer churn API."""

import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app

from src.api.services import churn_service as service

from src.churn.final_model_selection import (
    predict_churn,
)


client = TestClient(create_app())

PREFIX = "/api/v1/churn"


@pytest.fixture
def customer():

    return {
        "Recency": 30,
        "Frequency": 5,
        "Monetary": 750.0,
        "AverageOrderValue": 150.0,
        "CustomerTenure": 120,
        "TotalQuantity": 150,
        "UniqueProducts": 35,
        "PurchaseDays": 5,
        "AveragePurchaseInterval": 22.5,
        "PurchaseIntervalStd": 5.0,
        "MaxPurchaseInterval": 30.0,
        "HasRepeatPurchaseDays": 1,
        "AverageBasketSize": 30.0,
        "OrderValueStd": 25.0,
        "Recent30DayOrders": 1,
        "Recent60DayOrders": 2,
        "Recent30DayRevenue": 150.0,
        "Recent60DayRevenue": 300.0,
        "RevenueMomentum": -0.2,
        "OrderMomentum": -0.1,
    }


def test_model_metadata():

    response = client.get(f"{PREFIX}/metadata")

    assert response.status_code == 200

    data = response.json()

    assert data["ModelFamily"] == "RandomForest"
    assert data["CandidateID"] == "Candidate_010"
    assert data["CalibrationMethod"] == "Sigmoid"
    assert data["Threshold"] == pytest.approx(0.34)
    assert data["FeatureCount"] == 20
    assert data["PredictionHorizonDays"] == 90
    assert data["ObservationWindowDays"] == 180
    assert data["HistoricalModel"] is True


def test_feature_contract():

    response = client.get(f"{PREFIX}/features")

    assert response.status_code == 200

    data = response.json()

    assert data["feature_count"] == 20

    assert data["feature_columns"] == (
        service.get_model()["FeatureColumns"]
    )

    assert "Customer ID" not in data["feature_columns"]
    assert "Churn" not in data["feature_columns"]


def test_single_prediction(customer):

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 200

    prediction = response.json()["prediction"]

    assert 0 <= prediction["RawChurnProbability"] <= 1
    assert 0 <= prediction["ChurnProbability"] <= 1

    assert prediction["PredictedChurn"] in [0, 1]

    assert prediction[
        "ClassificationThreshold"
    ] == pytest.approx(0.34)


def test_direct_model_reconciliation(customer):

    artifact = service.get_model()

    direct = predict_churn(
        artifact,
        pd.DataFrame([customer]),
    ).iloc[0]

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 200

    result = response.json()["prediction"]

    for key in [
        "RawChurnProbability",
        "ChurnProbability",
        "ClassificationThreshold",
    ]:

        assert result[key] == pytest.approx(
            direct[key],
            abs=1e-10,
        )

    assert result["PredictedChurn"] == int(
        direct["PredictedChurn"]
    )


def test_classification_threshold(customer):

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 200

    result = response.json()["prediction"]

    expected = int(
        result["ChurnProbability"]
        >= result["ClassificationThreshold"]
    )

    assert result["PredictedChurn"] == expected


def test_batch_prediction(customer):

    second = {
        **customer,
        "Recency": 90,
        "Recent30DayOrders": 0,
        "Recent60DayOrders": 0,
        "Recent30DayRevenue": 0.0,
        "Recent60DayRevenue": 0.0,
    }

    response = client.post(
        f"{PREFIX}/predict-batch",
        json={"customers": [customer, second]},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 2
    assert len(data["predictions"]) == 2


def test_batch_single_consistency(customer):

    single = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    batch = client.post(
        f"{PREFIX}/predict-batch",
        json={"customers": [customer]},
    )

    assert single.status_code == 200
    assert batch.status_code == 200

    assert single.json()["prediction"] == pytest.approx(
        batch.json()["predictions"][0]
    )


def test_missing_feature(customer):

    customer.pop("Recency")

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 422


def test_unexpected_feature(customer):

    customer["UnexpectedFeature"] = 100

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 422


def test_customer_identifier_rejected(customer):

    customer["Customer ID"] = 12345

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "feature,value",
    [
        ("Recency", -1),
        ("Frequency", 0),
        ("Monetary", -100.0),
        ("HasRepeatPurchaseDays", 2),
        ("TotalQuantity", 0),
        ("PurchaseIntervalStd", -1.0),
        ("Recency", "30"),
        ("Monetary", None),
    ],
)
def test_invalid_features(
    customer,
    feature,
    value,
):

    customer[feature] = value

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 422


def test_signed_momentum_allowed(customer):

    customer["RevenueMomentum"] = -0.5
    customer["OrderMomentum"] = -0.5

    response = client.post(
        f"{PREFIX}/predict",
        json=customer,
    )

    assert response.status_code == 200


def test_empty_batch():

    response = client.post(
        f"{PREFIX}/predict-batch",
        json={"customers": []},
    )

    assert response.status_code == 422


def test_batch_limit(customer):

    response = client.post(
        f"{PREFIX}/predict-batch",
        json={"customers": [customer] * 101},
    )

    assert response.status_code == 422


def test_maximum_batch(customer):

    response = client.post(
        f"{PREFIX}/predict-batch",
        json={"customers": [customer] * 100},
    )

    assert response.status_code == 200

    assert response.json()["count"] == 100


def test_missing_model(monkeypatch, tmp_path):

    service.get_model.cache_clear()

    try:

        monkeypatch.setattr(
            service,
            "MODEL_PATH",
            tmp_path / "missing.joblib",
        )

        response = client.get(
            f"{PREFIX}/metadata"
        )

        assert response.status_code == 503

    finally:

        service.get_model.cache_clear()


def test_corrupted_model(monkeypatch, tmp_path):

    corrupted = tmp_path / "corrupted.joblib"

    corrupted.write_bytes(
        b"Invalid model artifact"
    )

    service.get_model.cache_clear()

    try:

        monkeypatch.setattr(
            service,
            "MODEL_PATH",
            corrupted,
        )

        response = client.get(
            f"{PREFIX}/metadata"
        )

        assert response.status_code == 503

    finally:

        service.get_model.cache_clear()


def test_model_cache():

    service.get_model.cache_clear()

    first = service.get_model()

    second = service.get_model()

    assert first is second


def test_churn_openapi_registration():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    for endpoint in [
        "metadata",
        "features",
        "predict",
        "predict-batch",
    ]:

        assert f"{PREFIX}/{endpoint}" in paths