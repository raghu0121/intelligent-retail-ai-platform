"""End-to-end tests for the Intelligent Retail AI Platform."""

import json
from pathlib import Path

import pytest
import pandas as pd

from fastapi.testclient import TestClient
from sqlalchemy import text, inspect

from src.api.main import app
from src.database.connection import get_engine


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "database"


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture(scope="module")
def database():

    engine = get_engine()

    try:

        with engine.connect() as connection:

            yield connection

    finally:

        engine.dispose()


@pytest.fixture(scope="module")
def forecast_manifest():

    path = (
        PROJECT_ROOT
        / "reports"
        / "forecasting"
        / "future_forecast_manifest.json"
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def customer_manifest():

    path = (
        PROJECT_ROOT
        / "reports"
        / "customer"
        / "customer_intelligence_manifest.json"
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# 1. API AVAILABILITY


@pytest.mark.parametrize(
    "endpoint",
    [
        "/",
        "/health",
        "/docs",
        "/openapi.json",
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
def test_api_availability(client, endpoint):

    response = client.get(endpoint)

    assert response.status_code == 200


# 2. DATABASE STRUCTURE


def test_database_tables(database):

    expected = {
        "fact_demand_forecast_daily",
        "fact_demand_forecast_horizon",
        "fact_product_demand_intelligence",
        "fact_forecast_inventory_policy",
        "fact_customer_intelligence",
        "agg_customer_rfm",
        "agg_customer_cluster",
        "agg_customer_retention",
        "agg_customer_value",
        "agg_customer_portfolio",
    }

    actual = set(
        inspect(database).get_table_names(
            schema="retail_ml"
        )
    )

    assert expected.issubset(actual)


def test_reporting_views(database):

    expected = {
        "vw_daily_demand_forecast",
        "vw_demand_horizon_kpis",
        "vw_product_demand",
        "vw_inventory_recommendations",
        "vw_inventory_policy_summary",
        "vw_customer_portfolio",
        "vw_customer_segments",
        "vw_customer_clusters",
        "vw_customer_retention",
        "vw_customer_value",
    }

    actual = set(
        inspect(database).get_view_names(
            schema="retail_reporting"
        )
    )

    assert expected.issubset(actual)


# 3. FORECAST INTEGRATION


@pytest.mark.parametrize("days", [7, 30])
def test_forecast_api_database_consistency(
    client,
    database,
    forecast_manifest,
    days,
):

    response = client.get(
        "/api/v1/forecasting/summary"
    )

    assert response.status_code == 200

    api_total = response.json()[
        f"total_forecast_{days}_days"
    ]

    sql_total = database.execute(
        text(
            '''
            SELECT SUM("ForecastQuantity")
            FROM retail_reporting.vw_demand_horizon_kpis
            WHERE "ForecastOrigin" = :origin
            AND "HorizonDays" = :days
            '''
        ),
        {
            "origin": pd.Timestamp(
                forecast_manifest["forecast_origin"]
            ).date(),
            "days": days,
        },
    ).scalar_one()

    assert api_total == pytest.approx(
        float(sql_total),
        rel=1e-9,
        abs=1e-6,
    )


def test_forecast_product_coverage(
    database,
    forecast_manifest,
):

    products = database.execute(
        text(
            '''
            SELECT COUNT(DISTINCT "StockCode")
            FROM retail_ml.fact_demand_forecast_daily
            WHERE "ForecastOrigin" = :origin
            '''
        ),
        {
            "origin": pd.Timestamp(
                forecast_manifest["forecast_origin"]
            ).date()
        },
    ).scalar_one()

    assert products == forecast_manifest[
        "forecast_products"
    ]


def test_forecast_daily_record_count(
    database,
    forecast_manifest,
):

    rows = database.execute(
        text(
            '''
            SELECT COUNT(*)
            FROM retail_ml.fact_demand_forecast_daily
            WHERE "ForecastOrigin" = :origin
            '''
        ),
        {
            "origin": pd.Timestamp(
                forecast_manifest["forecast_origin"]
            ).date()
        },
    ).scalar_one()

    assert rows == forecast_manifest[
        "daily_forecast_rows"
    ]


def test_forecast_nonnegative(
    database,
    forecast_manifest,
):

    invalid = database.execute(
        text(
            '''
            SELECT COUNT(*)
            FROM retail_ml.fact_demand_forecast_daily
            WHERE "ForecastOrigin" = :origin
            AND "PredictedDemand" < 0
            '''
        ),
        {
            "origin": pd.Timestamp(
                forecast_manifest["forecast_origin"]
            ).date()
        },
    ).scalar_one()

    assert invalid == 0


# 4. INVENTORY INTEGRATION


def test_inventory_policy_coverage(
    database,
    forecast_manifest,
):

    products = database.execute(
        text(
            '''
            SELECT COUNT(DISTINCT "StockCode")
            FROM retail_ml.fact_forecast_inventory_policy
            WHERE "ForecastOrigin" = :origin
            AND "ForecastPolicyAvailable" IS TRUE
            '''
        ),
        {
            "origin": pd.Timestamp(
                forecast_manifest["forecast_origin"]
            ).date()
        },
    ).scalar_one()

    assert products == forecast_manifest[
        "forecast_products"
    ]


def test_inventory_limitations(
    database,
    forecast_manifest,
):

    invalid = database.execute(
        text(
            '''
            SELECT COUNT(*)
            FROM retail_ml.fact_forecast_inventory_policy
            WHERE "ForecastOrigin" = :origin
            AND (
                "InventoryPositionAvailable" IS TRUE
                OR
                "PurchaseQuantityAvailable" IS TRUE
            )
            '''
        ),
        {
            "origin": pd.Timestamp(
                forecast_manifest["forecast_origin"]
            ).date()
        },
    ).scalar_one()

    assert invalid == 0


# 5. CUSTOMER INTEGRATION


@pytest.mark.parametrize(
    "metric",
    [
        "Customers",
        "FlaggedCustomers",
        "FlaggedCustomerPct",
        "MeanChurnProbability",
        "HistoricalRevenue",
        "FlaggedHistoricalRevenue",
        "CriticalRetentionCustomers",
    ],
)
def test_customer_api_database_consistency(
    client,
    database,
    customer_manifest,
    metric,
):

    response = client.get(
        "/api/v1/customers/summary"
    )

    assert response.status_code == 200

    api_value = response.json()["summary"][metric]

    sql_value = database.execute(
        text(
            f'''
            SELECT "{metric}"
            FROM retail_reporting.vw_customer_portfolio
            WHERE "SnapshotDate" = :snapshot
            '''
        ),
        {
            "snapshot": pd.Timestamp(
                customer_manifest["cutoff_date"]
            ).date()
        },
    ).scalar_one()

    assert api_value == pytest.approx(
        float(sql_value),
        rel=1e-9,
        abs=1e-6,
    )


def test_customer_fact_count(
    database,
    customer_manifest,
):

    customers = database.execute(
        text(
            '''
            SELECT COUNT(*)
            FROM retail_ml.fact_customer_intelligence
            WHERE "SnapshotDate" = :snapshot
            '''
        ),
        {
            "snapshot": pd.Timestamp(
                customer_manifest["cutoff_date"]
            ).date()
        },
    ).scalar_one()

    assert customers == customer_manifest[
        "customers"
    ]


def test_customer_future_outcomes_unavailable(
    client,
):

    response = client.get(
        "/api/v1/customers/summary"
    )

    assert response.status_code == 200

    payload = response.json()

    assert (
        payload["metadata"]["FutureOutcomesAvailable"]
        is False
    )

    assert (
        payload["summary"]["ObservedFutureOutcomesAvailable"]
        is False
    )


# 6. REPORTING PRIVACY


def test_reporting_views_exclude_customer_ids(
    database,
):

    inspector = inspect(database)

    views = inspector.get_view_names(
        schema="retail_reporting"
    )

    assert views

    for view in views:

        columns = inspector.get_columns(
            view,
            schema="retail_reporting",
        )

        names = {
            column["name"]
            for column in columns
        }

        assert "CustomerID" not in names


def test_reporting_role_cannot_access_private_fact(
    database,
):

    allowed = database.execute(
        text(
            '''
            SELECT has_table_privilege(
                'retail_bi_reader',
                'retail_ml.fact_customer_intelligence',
                'SELECT'
            )
            '''
        )
    ).scalar_one()

    assert allowed is False


def test_reporting_role_cannot_write(
    database,
):

    allowed = database.execute(
        text(
            '''
            SELECT has_table_privilege(
                'retail_bi_reader',
                'retail_reporting.vw_customer_portfolio',
                'UPDATE'
            )
            '''
        )
    ).scalar_one()

    assert allowed is False


# 7. RECONCILIATION EVIDENCE


def test_cross_layer_reconciliation_report():

    path = (
        REPORT_DIR
        / "cross_layer_reconciliation_summary.json"
    )

    assert path.exists()

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert report["all_checks_passed"] is True

    assert report["failed_checks"] == 0

    assert report["total_checks"] > 0

    assert (
        report["passed_checks"]
        == report["total_checks"]
    )

    assert (
        report["api_reconciliation_completed"]
        is True
    )