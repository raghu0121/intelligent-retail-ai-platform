"""Automated tests for retail analytics endpoints."""

import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.services import analytics_service


client = TestClient(create_app())

PREFIX = "/api/v1/analytics"


def test_business_summary():

    response = client.get(f"{PREFIX}/summary")

    assert response.status_code == 200
    assert response.json()["currency"] == "GBP"
    assert len(response.json()["metrics"]) > 0


@pytest.mark.parametrize(
    "frequency",
    ["daily", "weekly", "monthly"],
)
def test_sales_trend_frequencies(frequency):

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={"frequency": frequency},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["frequency"] == frequency
    assert data["count"] == len(data["records"])
    assert data["count"] > 0


def test_sales_revenue_reconciliation():

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={"frequency": "monthly"},
    )

    assert response.status_code == 200

    total = sum(
        row["Revenue"]
        for row in response.json()["records"]
    )

    assert total == pytest.approx(
        20476260.448,
        abs=1.0,
    )


def test_sales_date_filter():

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={
            "frequency": "daily",
            "start_date": "2011-11-01",
            "end_date": "2011-11-30",
        },
    )

    assert response.status_code == 200

    records = response.json()["records"]

    assert len(records) == 30

    assert all(
        "2011-11-01" <= row["Period"] <= "2011-11-30"
        for row in records
    )


def test_exclude_partial_periods():

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={
            "frequency": "monthly",
            "include_partial": False,
        },
    )

    assert response.status_code == 200

    assert all(
        not row["IsPartialPeriod"]
        for row in response.json()["records"]
    )


def test_invalid_frequency():

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={"frequency": "hourly"},
    )

    assert response.status_code == 422


def test_invalid_date_range():

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={
            "start_date": "2011-12-01",
            "end_date": "2011-01-01",
        },
    )

    assert response.status_code == 422


def test_empty_date_range():

    response = client.get(
        f"{PREFIX}/sales-trends",
        params={
            "start_date": "2025-01-01",
            "end_date": "2025-01-31",
        },
    )

    assert response.status_code == 200
    assert response.json()["count"] == 0


def test_top_products():

    response = client.get(
        f"{PREFIX}/top-products",
        params={"limit": 5},
    )

    assert response.status_code == 200

    records = response.json()["records"]

    assert len(records) == 5

    assert all(
        isinstance(row["StockCode"], str)
        for row in records
    )

    revenues = [row["Revenue"] for row in records]

    assert revenues == sorted(
        revenues,
        reverse=True,
    )


def test_top_countries():

    response = client.get(
        f"{PREFIX}/top-countries",
        params={"limit": 5},
    )

    assert response.status_code == 200

    records = response.json()["records"]

    assert len(records) == 5
    assert records[0]["Country"] == "United Kingdom"


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_invalid_product_limit(limit):

    response = client.get(
        f"{PREFIX}/top-products",
        params={"limit": limit},
    )

    assert response.status_code == 422


def test_product_source_reconciliation():

    source = pd.read_csv(
        analytics_service.ANALYTICS_DIR
        / "product_sales.csv",
        dtype={"StockCode": str},
    )

    source = source.sort_values(
        ["RevenueRank", "StockCode"]
    ).head(10)

    response = client.get(
        f"{PREFIX}/top-products",
        params={"limit": 10},
    )

    assert response.status_code == 200

    records = response.json()["records"]

    assert [
        row["StockCode"] for row in records
    ] == source["StockCode"].tolist()

    assert sum(
        row["Revenue"] for row in records
    ) == pytest.approx(source["Revenue"].sum())


def test_missing_report(monkeypatch, tmp_path):

    monkeypatch.setattr(
        analytics_service,
        "ANALYTICS_DIR",
        tmp_path,
    )

    response = client.get(f"{PREFIX}/summary")

    assert response.status_code == 503


def test_invalid_report_schema(monkeypatch, tmp_path):

    path = tmp_path / "business_summary.csv"

    path.write_text(
        "InvalidColumn\n123\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        analytics_service,
        "ANALYTICS_DIR",
        tmp_path,
    )

    response = client.get(f"{PREFIX}/summary")

    assert response.status_code == 503


def test_analytics_openapi_registration():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    for endpoint in [
        "summary",
        "sales-trends",
        "top-products",
        "top-countries",
    ]:
        assert f"{PREFIX}/{endpoint}" in paths
