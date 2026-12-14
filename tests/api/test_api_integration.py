"""Cross-module API integration and regression tests."""

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app


client = TestClient(create_app())


EXPECTED_PATHS = {
    "/",
    "/health",
    "/api/v1/analytics/summary",
    "/api/v1/analytics/sales-trends",
    "/api/v1/analytics/top-products",
    "/api/v1/analytics/top-countries",
    "/api/v1/forecasting/summary",
    "/api/v1/forecasting/products",
    "/api/v1/forecasting/demand/{stock_code}",
    "/api/v1/forecasting/inventory",
    "/api/v1/forecasting/inventory/{stock_code}",
    "/api/v1/churn/metadata",
    "/api/v1/churn/features",
    "/api/v1/churn/predict",
    "/api/v1/churn/predict-batch",
    "/api/v1/customers/summary",
    "/api/v1/customers/segments",
    "/api/v1/customers/clusters",
    "/api/v1/customers/retention",
    "/api/v1/customers/value",
    "/api/v1/customers/intelligence",
}


def test_complete_endpoint_registry():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert set(paths) == EXPECTED_PATHS


def test_http_method_distribution():

    paths = client.get(
        "/openapi.json"
    ).json()["paths"]

    methods = [
        method
        for operations in paths.values()
        for method in operations
    ]

    assert methods.count("get") == 19

    assert methods.count("post") == 2


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/health",
        "/api/v1/analytics/summary",
        "/api/v1/analytics/sales-trends",
        "/api/v1/analytics/top-products",
        "/api/v1/analytics/top-countries",
        "/api/v1/forecasting/summary",
        "/api/v1/forecasting/products",
        "/api/v1/forecasting/inventory",
        "/api/v1/churn/metadata",
        "/api/v1/churn/features",
        "/api/v1/customers/summary",
        "/api/v1/customers/segments",
        "/api/v1/customers/clusters",
        "/api/v1/customers/retention",
        "/api/v1/customers/value",
        "/api/v1/customers/intelligence",
    ],
)
def test_default_read_endpoints(path):

    response = client.get(path)

    assert response.status_code == 200

    assert "application/json" in (
        response.headers["content-type"]
    )

    assert isinstance(response.json(), dict)


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/forecasting/products?horizon=7",
        "/api/v1/forecasting/products?horizon=30",
    ],
)
def test_explicit_forecast_horizons(path):

    response = client.get(path)

    assert response.status_code == 200


def test_invalid_forecast_horizon():

    response = client.get(
        "/api/v1/forecasting/products?horizon=14"
    )

    assert response.status_code == 422


def test_customer_summary_consistency():

    summary = client.get(
        "/api/v1/customers/summary"
    ).json()

    intelligence = client.get(
        "/api/v1/customers/intelligence"
    ).json()

    assert summary["summary"] == (
        intelligence["summary"]
    )

    assert summary["metadata"] == (
        intelligence["metadata"]
    )


@pytest.mark.parametrize(
    "group",
    [
        "segments",
        "clusters",
        "retention",
        "value",
    ],
)
def test_customer_group_consistency(group):

    individual = client.get(
        f"/api/v1/customers/{group}"
    ).json()

    intelligence = client.get(
        "/api/v1/customers/intelligence"
    ).json()

    assert individual["records"] == (
        intelligence[group]
    )

    assert individual["metadata"] == (
        intelligence["metadata"]
    )


def test_invalid_churn_payload():

    response = client.post(
        "/api/v1/churn/predict",
        json={},
    )

    assert response.status_code == 422


def test_unknown_endpoint():

    response = client.get(
        "/api/v1/unknown"
    )

    assert response.status_code == 404


def test_customer_read_only():

    response = client.post(
        "/api/v1/customers/summary",
        json={},
    )

    assert response.status_code == 405


def test_swagger_documentation():

    response = client.get("/docs")

    assert response.status_code == 200


def test_redoc_documentation():

    response = client.get("/redoc")

    assert response.status_code == 200