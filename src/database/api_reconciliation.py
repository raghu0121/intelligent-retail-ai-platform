"""Reconcile FastAPI responses with source artifacts and PostgreSQL."""

import json

import pandas as pd

from fastapi.testclient import TestClient
from sqlalchemy import text

from src.api.main import app

from src.database.connection import get_engine

from src.database.database_validation import (
    ValidationRecorder,
    PROJECT_ROOT,
    REPORT_DIR,
    run_database_validation,
)

from src.database.demand_loader import (
    load_source_tables as load_demand_tables,
)

from src.database.customer_loader import (
    load_source_tables as load_customer_tables,
)


def get_response(client, endpoint, recorder):

    response = client.get(endpoint)

    recorder.check(
        "API Availability",
        endpoint,
        200,
        response.status_code,
    )

    response.raise_for_status()

    return response.json()


def reconcile_forecasting(
    client,
    connection,
    recorder,
):

    tables, manifest = load_demand_tables()

    payload = get_response(
        client,
        "/api/v1/forecasting/summary",
        recorder,
    )

    metadata = payload["metadata"]

    for field in [
        "forecast_origin",
        "forecast_start",
        "forecast_end",
        "strategy",
        "model",
        "forecast_products",
        "daily_forecast_rows",
        "product_summary_rows",
        "horizons_days",
        "selection_metric",
        "selection_evidence",
        "independent_test_after_selection",
        "prediction_intervals_generated",
    ]:

        recorder.check(
            "Forecast API Metadata",
            field,
            manifest[field],
            metadata[field],
        )

    recorder.check(
        "Forecast API Metadata",
        "Historical snapshot",
        True,
        payload["historical_snapshot"],
    )

    horizon = tables[
        "fact_demand_forecast_horizon"
    ]

    for days in [7, 30]:

        source_total = horizon.loc[
            horizon["HorizonDays"].eq(days),
            "ForecastQuantity",
        ].sum()

        database_total = connection.execute(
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
                    manifest["forecast_origin"]
                ).date(),
                "days": days,
            },
        ).scalar_one()

        api_total = payload[
            f"total_forecast_{days}_days"
        ]

        recorder.check(
            "Forecast Source vs API",
            f"{days}-day forecast",
            source_total,
            api_total,
            numeric=True,
        )

        recorder.check(
            "Forecast PostgreSQL vs API",
            f"{days}-day forecast",
            database_total,
            api_total,
            numeric=True,
        )


def reconcile_customers(
    client,
    connection,
    recorder,
):

    tables, manifest, snapshot = (
        load_customer_tables()
    )

    payload = get_response(
        client,
        "/api/v1/customers/summary",
        recorder,
    )

    metadata = payload["metadata"]

    metadata_mapping = {
        "SnapshotDate": "cutoff_date",
        "Customers": "customers",
        "ObservationWindowDays": "observation_window_days",
        "PredictionWindowDays": "prediction_window_days",
        "PredictionEndExclusive": "prediction_end_exclusive",
        "ModelFamily": "model_family",
        "CalibrationMethod": "calibration_method",
        "ClassificationThreshold": "classification_threshold",
        "FutureOutcomesAvailable": "future_outcomes_available",
        "CustomerLevelDataPublic": "customer_level_data_public",
        "RetentionEffectivenessValidated": "retention_effectiveness_validated",
    }

    for api_field, manifest_field in (
        metadata_mapping.items()
    ):

        recorder.check(
            "Customer API Metadata",
            api_field,
            manifest[manifest_field],
            metadata[api_field],
        )

    recorder.check(
        "Customer API Metadata",
        "Currency",
        "GBP",
        metadata["Currency"],
    )

    recorder.check(
        "Customer API Metadata",
        "SnapshotType",
        "Historical",
        metadata["SnapshotType"],
    )

    source = tables[
        "agg_customer_portfolio"
    ].iloc[0]

    database = connection.execute(
        text(
            '''
            SELECT *
            FROM retail_reporting.vw_customer_portfolio
            WHERE "SnapshotDate" = :snapshot
            '''
        ),
        {"snapshot": snapshot},
    ).mappings().one()

    summary = payload["summary"]

    numeric_fields = [
        "Customers",
        "FlaggedCustomers",
        "FlaggedCustomerPct",
        "MeanChurnProbability",
        "HistoricalRevenue",
        "FlaggedHistoricalRevenue",
        "CriticalRetentionCustomers",
    ]

    for field in numeric_fields:

        recorder.check(
            "Customer Source vs API",
            field,
            source[field],
            summary[field],
            numeric=True,
        )

        recorder.check(
            "Customer PostgreSQL vs API",
            field,
            database[field],
            summary[field],
            numeric=True,
        )

    for field in [
        "Currency",
        "SnapshotType",
        "ObservedFutureOutcomesAvailable",
    ]:

        recorder.check(
            "Customer Source vs API",
            field,
            source[field],
            summary[field],
        )

        recorder.check(
            "Customer PostgreSQL vs API",
            field,
            database[field],
            summary[field],
        )

    recorder.check(
        "Customer Source vs API",
        "SnapshotDate",
        snapshot.isoformat(),
        summary["SnapshotDate"],
    )

    recorder.check(
        "Customer PostgreSQL vs API",
        "SnapshotDate",
        database["SnapshotDate"].isoformat(),
        summary["SnapshotDate"],
    )


def reconcile_analytics(client, recorder):

    payload = get_response(
        client,
        "/api/v1/analytics/summary",
        recorder,
    )

    source_path = (
        PROJECT_ROOT
        / "reports"
        / "sales_analytics"
        / "business_summary.csv"
    )

    source = pd.read_csv(
        source_path,
        dtype=str,
    )

    source_metrics = dict(
        zip(
            source["Metric"],
            source["Value"],
        )
    )

    api_metrics = {
        item["Metric"]: item["Value"]
        for item in payload["metrics"]
    }

    recorder.check(
        "Analytics API",
        "Metric coverage",
        set(source_metrics),
        set(api_metrics),
    )

    recorder.check(
        "Analytics API",
        "Metric count",
        len(source),
        len(payload["metrics"]),
    )

    recorder.check(
        "Analytics API",
        "Currency",
        "GBP",
        payload["currency"],
    )

    recorder.check(
        "Analytics API",
        "Source filename",
        "business_summary.csv",
        payload["source"],
    )

    for metric, expected in source_metrics.items():

        actual = api_metrics[metric]

        if metric in ["StartDate", "EndDate"]:

            recorder.check(
                "Analytics Source vs API",
                metric,
                pd.Timestamp(expected),
                pd.Timestamp(actual),
            )

        else:

            recorder.check(
                "Analytics Source vs API",
                metric,
                expected,
                actual,
                numeric=True,
            )


def run_api_reconciliation():

    # Refresh database checks before comparing API results.
    database_report = run_database_validation()

    recorder = ValidationRecorder()

    engine = get_engine()

    try:

        with TestClient(app) as client:

            with engine.begin() as connection:

                connection.exec_driver_sql(
                    "SET TRANSACTION "
                    "ISOLATION LEVEL REPEATABLE READ, "
                    "READ ONLY"
                )

                reconcile_forecasting(
                    client,
                    connection,
                    recorder,
                )

                reconcile_customers(
                    client,
                    connection,
                    recorder,
                )

                reconcile_analytics(
                    client,
                    recorder,
                )

    finally:

        engine.dispose()

    api_report = pd.DataFrame(
        recorder.results
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    api_report.to_csv(
        REPORT_DIR / "api_kpi_reconciliation.csv",
        index=False,
    )

    combined = pd.concat(
        [database_report, api_report],
        ignore_index=True,
    )

    combined.to_csv(
        REPORT_DIR / "cross_layer_reconciliation.csv",
        index=False,
    )

    api_passed = int(
        api_report["Status"].eq("PASS").sum()
    )

    total_passed = int(
        combined["Status"].eq("PASS").sum()
    )

    total_failed = int(
        combined["Status"].eq("FAIL").sum()
    )

    summary = {
        "database_checks": len(database_report),
        "api_checks": len(api_report),
        "api_checks_passed": api_passed,
        "total_checks": len(combined),
        "passed_checks": total_passed,
        "failed_checks": total_failed,
        "all_checks_passed": total_failed == 0,
        "api_reconciliation_completed": True,
        "historical_snapshot": True,
        "api_reads_postgresql": False,
        "sales_postgresql_reconciled": False,
        "power_bi_connection_verified": False,
        "actual_inventory_available": False,
        "future_customer_outcomes_available": False,
    }

    (
        REPORT_DIR
        / "cross_layer_reconciliation_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("CROSS-LAYER RECONCILIATION")
    print("=" * 65)

    print("Database checks:", len(database_report))
    print("API checks:", len(api_report))
    print("Total checks:", len(combined))
    print("Passed:", total_passed)
    print("Failed:", total_failed)

    if total_failed:

        print(
            combined.loc[
                combined["Status"].eq("FAIL")
            ].to_string(index=False)
        )

        raise RuntimeError(
            "Cross-layer reconciliation failed"
        )

    print("ALL CROSS-LAYER CHECKS PASSED")
    print("=" * 65)

    return combined


if __name__ == "__main__":

    run_api_reconciliation()