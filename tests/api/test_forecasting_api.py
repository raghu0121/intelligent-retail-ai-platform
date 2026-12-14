"""Integration tests for forecasting and inventory endpoints."""

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app

from src.api.services import forecasting_service as service


client = TestClient(create_app())

PREFIX = "/api/v1/forecasting"


@pytest.fixture(scope="module")
def stock_code():

    response = client.get(
        f"{PREFIX}/products",
        params={"limit": 1},
    )

    assert response.status_code == 200

    return response.json()["records"][0]["StockCode"]


def test_forecast_summary():

    response = client.get(f"{PREFIX}/summary")

    assert response.status_code == 200

    data = response.json()

    assert data["historical_snapshot"] is True

    metadata = data["metadata"]

    assert metadata["forecast_products"] == 3897
    assert metadata["daily_forecast_rows"] == 116910
    assert metadata["product_summary_rows"] == 7794
    assert metadata["strategy"] == "MovingAverage28"
    assert metadata["forecast_origin"] == "2011-12-08"

    assert data["total_forecast_7_days"] >= 0

    assert (
        data["total_forecast_30_days"]
        >= data["total_forecast_7_days"]
    )


@pytest.mark.parametrize("horizon", [7, 30])
def test_product_forecast_horizons(horizon):

    response = client.get(
        f"{PREFIX}/products",
        params={
            "horizon": horizon,
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 5
    assert data["total_products"] == 3897

    assert all(
        row["HorizonDays"] == horizon
        for row in data["records"]
    )


def test_product_forecast_ranking():

    response = client.get(
        f"{PREFIX}/products",
        params={"limit": 20},
    )

    assert response.status_code == 200

    quantities = [
        row["ForecastQuantity"]
        for row in response.json()["records"]
    ]

    assert quantities == sorted(
        quantities,
        reverse=True,
    )


def test_product_pagination():

    first = client.get(
        f"{PREFIX}/products",
        params={"limit": 5, "offset": 0},
    )

    second = client.get(
        f"{PREFIX}/products",
        params={"limit": 5, "offset": 5},
    )

    assert first.status_code == 200
    assert second.status_code == 200

    first_codes = {
        row["StockCode"]
        for row in first.json()["records"]
    }

    second_codes = {
        row["StockCode"]
        for row in second.json()["records"]
    }

    assert first_codes.isdisjoint(second_codes)


def test_empty_page():

    response = client.get(
        f"{PREFIX}/products",
        params={"offset": 100000},
    )

    assert response.status_code == 200
    assert response.json()["count"] == 0


@pytest.mark.parametrize("horizon", [7, 30])
def test_product_daily_forecast(stock_code, horizon):

    response = client.get(
        f"{PREFIX}/demand/{stock_code}",
        params={"horizon": horizon},
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["daily_forecasts"]) == horizon

    assert data["summary"]["StockCode"] == stock_code

    assert [
        row["HorizonDay"]
        for row in data["daily_forecasts"]
    ] == list(range(1, horizon + 1))

    total = sum(
        row["PredictedDemand"]
        for row in data["daily_forecasts"]
    )

    assert total == pytest.approx(
        data["summary"]["ForecastQuantity"],
        rel=1e-6,
        abs=1e-6,
    )


def test_unknown_product():

    response = client.get(
        f"{PREFIX}/demand/UNKNOWN_PRODUCT_999"
    )

    assert response.status_code == 404


def test_invalid_horizon():

    response = client.get(
        f"{PREFIX}/products",
        params={"horizon": 14},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_invalid_limit(limit):

    response = client.get(
        f"{PREFIX}/products",
        params={"limit": limit},
    )

    assert response.status_code == 422


def test_invalid_offset():

    response = client.get(
        f"{PREFIX}/products",
        params={"offset": -1},
    )

    assert response.status_code == 422


def test_inventory_recommendations():

    response = client.get(
        f"{PREFIX}/inventory",
        params={"limit": 5},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 5
    assert data["total_products"] == 3897

    assert data["actual_inventory_available"] is False

    assert data["automatic_purchase_orders"] is False

    assert data["safety_stock_recalibrated"] is False

    assert data["eoq_recalculated"] is False


def test_product_inventory(stock_code):

    response = client.get(
        f"{PREFIX}/inventory/{stock_code}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 1

    record = data["records"][0]

    assert record["StockCode"] == stock_code

    assert record["InventoryPolicyAvailable"] is True

    assert record["ForecastPolicyAvailable"] is True

    assert record["InventoryPositionAvailable"] is False

    assert record["PurchaseQuantityAvailable"] is False


def test_unknown_inventory_product():

    response = client.get(
        f"{PREFIX}/inventory/UNKNOWN_PRODUCT_999"
    )

    assert response.status_code == 404


def test_missing_forecast_manifest(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        service,
        "FORECAST_MANIFEST",
        tmp_path / "missing.json",
    )

    response = client.get(f"{PREFIX}/summary")

    assert response.status_code == 503


def test_corrupted_forecast_artifact(
    monkeypatch,
    tmp_path,
):

    corrupted = tmp_path / "corrupted.csv"

    corrupted.write_text(
        "StockCode,ForecastQuantity\n123,999\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "PRODUCT_FILE",
        corrupted,
    )

    response = client.get(f"{PREFIX}/summary")

    assert response.status_code == 503


def test_forecasting_openapi():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    for endpoint in [
        "summary",
        "products",
        "demand/{stock_code}",
        "inventory",
        "inventory/{stock_code}",
    ]:
        assert f"{PREFIX}/{endpoint}" in paths