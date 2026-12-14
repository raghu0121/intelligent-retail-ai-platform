"""Cross-layer database and reporting KPI reconciliation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sqlalchemy import text, inspect

from src.database.connection import get_engine

from src.database.demand_loader import (
    load_source_tables as load_demand_tables,
)

from src.database.customer_loader import (
    load_source_tables as load_customer_tables,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "database"
)

SCHEMA = "retail_ml"

REPORTING_SCHEMA = "retail_reporting"


class ValidationRecorder:

    def __init__(self):

        self.results = []

    def check(
        self,
        category,
        metric,
        expected,
        actual,
        numeric=False,
    ):

        if numeric:

            passed = bool(
                np.isclose(
                    float(expected),
                    float(actual),
                    rtol=1e-9,
                    atol=1e-6,
                )
            )

        else:

            passed = bool(expected == actual)

        self.results.append({
            "Category": category,
            "Metric": metric,
            "Expected": str(expected),
            "Actual": str(actual),
            "Status": "PASS" if passed else "FAIL",
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{category}: {metric}"
        )

    def save(self):

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = pd.DataFrame(self.results)

        report.to_csv(
            REPORT_DIR / "kpi_reconciliation.csv",
            index=False,
        )

        passed = int(
            report["Status"].eq("PASS").sum()
        )

        failed = int(
            report["Status"].eq("FAIL").sum()
        )

        summary = {
            "total_checks": len(report),
            "passed_checks": passed,
            "failed_checks": failed,
            "all_checks_passed": failed == 0,
            "historical_snapshot": True,
            "actual_inventory_available": False,
            "future_customer_outcomes_available": False,
            "api_reconciliation_completed": False,
        }

        (
            REPORT_DIR / "kpi_reconciliation_summary.json"
        ).write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n" + "=" * 65)
        print("KPI RECONCILIATION SUMMARY")
        print("=" * 65)
        print("Total checks:", len(report))
        print("Passed:", passed)
        print("Failed:", failed)

        if failed:

            print(
                report.loc[
                    report["Status"].eq("FAIL")
                ].to_string(index=False)
            )

            raise RuntimeError(
                "KPI reconciliation failed"
            )

        print("ALL DATABASE KPI CHECKS PASSED")

        return report


def scalar(connection, query, params=None):

    return connection.execute(
        text(query),
        params or {},
    ).scalar_one()


def validate_table_counts(
    connection,
    recorder,
    demand_tables,
    customer_tables,
    origin,
    snapshot,
):

    inspector = inspect(connection)

    expected_tables = (
        set(demand_tables)
        | set(customer_tables)
    )

    actual_tables = set(
        inspector.get_table_names(
            schema=SCHEMA
        )
    )

    recorder.check(
        "Database",
        "Required integration tables present",
        True,
        expected_tables.issubset(actual_tables),
    )

    total_expected = 0
    total_actual = 0

    for tables, date_column, date_value in [
        (
            demand_tables,
            "ForecastOrigin",
            origin,
        ),
        (
            customer_tables,
            "SnapshotDate",
            snapshot,
        ),
    ]:

        for table, frame in tables.items():

            actual = scalar(
                connection,
                f'''
                SELECT COUNT(*)
                FROM {SCHEMA}.{table}
                WHERE "{date_column}" = :date_value
                ''',
                {"date_value": date_value},
            )

            recorder.check(
                "Row Counts",
                table,
                len(frame),
                actual,
            )

            total_expected += len(frame)
            total_actual += actual

    recorder.check(
        "Row Counts",
        "Total integration records",
        total_expected,
        total_actual,
    )


def validate_demand(
    connection,
    recorder,
    tables,
    origin,
):

    daily = tables[
        "fact_demand_forecast_daily"
    ]

    horizon = tables[
        "fact_demand_forecast_horizon"
    ]

    inventory = tables[
        "fact_forecast_inventory_policy"
    ]

    params = {"origin": origin}

    products = scalar(
        connection,
        '''
        SELECT COUNT(DISTINCT "StockCode")
        FROM retail_ml.fact_demand_forecast_daily
        WHERE "ForecastOrigin" = :origin
        ''',
        params,
    )

    recorder.check(
        "Demand",
        "Forecast products",
        daily["StockCode"].nunique(),
        products,
    )

    for days in [7, 30]:

        expected = horizon.loc[
            horizon["HorizonDays"].eq(days),
            "ForecastQuantity",
        ].sum()

        daily_total = scalar(
            connection,
            '''
            SELECT SUM("PredictedDemand")
            FROM retail_ml.fact_demand_forecast_daily
            WHERE "ForecastOrigin" = :origin
            AND "HorizonDay" <= :days
            ''',
            {
                "origin": origin,
                "days": days,
            },
        )

        recorder.check(
            "Demand",
            f"{days}-day daily forecast total",
            expected,
            daily_total,
            numeric=True,
        )

        horizon_total = scalar(
            connection,
            '''
            SELECT SUM("ForecastQuantity")
            FROM retail_ml.fact_demand_forecast_horizon
            WHERE "ForecastOrigin" = :origin
            AND "HorizonDays" = :days
            ''',
            {
                "origin": origin,
                "days": days,
            },
        )

        recorder.check(
            "Demand",
            f"{days}-day horizon total",
            expected,
            horizon_total,
            numeric=True,
        )

        reporting_total = scalar(
            connection,
            '''
            SELECT SUM("ForecastQuantity")
            FROM retail_reporting.vw_demand_horizon_kpis
            WHERE "ForecastOrigin" = :origin
            AND "HorizonDays" = :days
            ''',
            {
                "origin": origin,
                "days": days,
            },
        )

        recorder.check(
            "Reporting",
            f"{days}-day forecast KPI",
            expected,
            reporting_total,
            numeric=True,
        )

    for column in [
        "SafetyStockUnits",
        "EOQUnits",
        "ReorderPointUnits",
        "ForecastReorderPointUnits",
    ]:

        actual = scalar(
            connection,
            f'''
            SELECT SUM("{column}")
            FROM retail_ml.fact_forecast_inventory_policy
            WHERE "ForecastOrigin" = :origin
            ''',
            params,
        )

        recorder.check(
            "Inventory",
            column,
            inventory[column].sum(),
            actual,
            numeric=True,
        )

    for column in [
        "InventoryPositionAvailable",
        "PurchaseQuantityAvailable",
    ]:

        actual = scalar(
            connection,
            f'''
            SELECT COUNT(*)
            FROM retail_ml.fact_forecast_inventory_policy
            WHERE "ForecastOrigin" = :origin
            AND "{column}" IS TRUE
            ''',
            params,
        )

        recorder.check(
            "Inventory Limitations",
            column,
            0,
            actual,
        )

    expected_actions = (
        inventory["InventoryPolicyAction"]
        .value_counts()
        .to_dict()
    )

    actual_actions = dict(
        connection.execute(
            text(
                '''
                SELECT
                    "InventoryPolicyAction",
                    COUNT(*)
                FROM retail_reporting.vw_inventory_recommendations
                WHERE "ForecastOrigin" = :origin
                GROUP BY "InventoryPolicyAction"
                '''
            ),
            params,
        ).all()
    )

    recorder.check(
        "Reporting",
        "Inventory action distribution",
        expected_actions,
        actual_actions,
    )


def validate_customers(
    connection,
    recorder,
    tables,
    snapshot,
):

    portfolio = tables[
        "agg_customer_portfolio"
    ].iloc[0]

    params = {"snapshot": snapshot}

    metrics = [
        "Customers",
        "FlaggedCustomers",
        "FlaggedCustomerPct",
        "MeanChurnProbability",
        "HistoricalRevenue",
        "FlaggedHistoricalRevenue",
        "CriticalRetentionCustomers",
    ]

    for column in metrics:

        actual = scalar(
            connection,
            f'''
            SELECT "{column}"
            FROM retail_reporting.vw_customer_portfolio
            WHERE "SnapshotDate" = :snapshot
            ''',
            params,
        )

        recorder.check(
            "Customer Portfolio",
            column,
            portfolio[column],
            actual,
            numeric=True,
        )

    group_views = {
        "agg_customer_rfm": (
            "vw_customer_segments",
            "CustomerSegment",
        ),

        "agg_customer_cluster": (
            "vw_customer_clusters",
            "ClusterID",
        ),

        "agg_customer_retention": (
            "vw_customer_retention",
            "RetentionPriority",
        ),

        "agg_customer_value": (
            "vw_customer_value",
            "CustomerValueClass",
        ),
    }

    for table, config in group_views.items():

        view, group_column = config

        frame = tables[table]

        actual = pd.read_sql_query(
            text(
                f'''
                SELECT *
                FROM {REPORTING_SCHEMA}.{view}
                WHERE "SnapshotDate" = :snapshot
                '''
            ),
            connection,
            params=params,
        )

        recorder.check(
            "Customer Reporting",
            f"{view} row count",
            len(frame),
            len(actual),
        )

        recorder.check(
            "Customer Reporting",
            f"{view} group coverage",
            set(frame[group_column]),
            set(actual[group_column]),
        )

        for column in [
            "Customers",
            "FlaggedCustomers",
            "HistoricalRevenue",
            "FlaggedHistoricalRevenue",
        ]:

            recorder.check(
                "Customer Reporting",
                f"{view}.{column}",
                frame[column].sum(),
                actual[column].sum(),
                numeric=True,
            )

    observed = scalar(
        connection,
        '''
        SELECT COUNT(*)
        FROM retail_ml.fact_customer_intelligence
        WHERE "SnapshotDate" = :snapshot
        AND "OutcomeObserved" IS TRUE
        ''',
        params,
    )

    recorder.check(
        "Customer Limitations",
        "Observed future outcomes",
        0,
        observed,
    )


def validate_reporting_views(
    connection,
    recorder,
):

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

    inspector = inspect(connection)

    actual = set(
        inspector.get_view_names(
            schema=REPORTING_SCHEMA
        )
    )

    recorder.check(
        "Reporting",
        "Required reporting views",
        True,
        expected.issubset(actual),
    )

    for view in sorted(expected & actual):

        columns = {
            column["name"]
            for column in inspector.get_columns(
                view,
                schema=REPORTING_SCHEMA,
            )
        }

        recorder.check(
            "Privacy",
            f"{view} excludes CustomerID",
            False,
            "CustomerID" in columns,
        )


def validate_reporting_permissions(
    connection,
    recorder,
):

    role = "retail_bi_reader"

    checks = [
        (
            "Internal schema access",
            '''
            SELECT has_schema_privilege(
                :role,
                'retail_ml',
                'USAGE'
            )
            ''',
            False,
        ),

        (
            "Private customer SELECT",
            '''
            SELECT has_table_privilege(
                :role,
                'retail_ml.fact_customer_intelligence',
                'SELECT'
            )
            ''',
            False,
        ),

        (
            "Reporting schema access",
            '''
            SELECT has_schema_privilege(
                :role,
                'retail_reporting',
                'USAGE'
            )
            ''',
            True,
        ),

        (
            "Reporting schema CREATE",
            '''
            SELECT has_schema_privilege(
                :role,
                'retail_reporting',
                'CREATE'
            )
            ''',
            False,
        ),
    ]

    for name, query, expected in checks:

        actual = scalar(
            connection,
            query,
            {"role": role},
        )

        recorder.check(
            "Permissions",
            name,
            expected,
            actual,
        )

    views = inspect(
        connection
    ).get_view_names(
        schema=REPORTING_SCHEMA
    )

    for view in sorted(views):

        for privilege in [
            "SELECT",
            "INSERT",
            "UPDATE",
            "DELETE",
            "TRUNCATE",
        ]:

            actual = scalar(
                connection,
                '''
                SELECT has_table_privilege(
                    :role,
                    :relation,
                    :privilege
                )
                ''',
                {
                    "role": role,
                    "relation": (
                        f"{REPORTING_SCHEMA}.{view}"
                    ),
                    "privilege": privilege,
                },
            )

            recorder.check(
                "Permissions",
                f"{view}: {privilege}",
                privilege == "SELECT",
                actual,
            )


def run_database_validation():

    recorder = ValidationRecorder()

    demand_tables, forecast = (
        load_demand_tables()
    )

    customer_tables, _, snapshot = (
        load_customer_tables()
    )

    origin = pd.Timestamp(
        forecast["forecast_origin"]
    ).date()

    engine = get_engine()

    try:

        with engine.begin() as connection:

            connection.exec_driver_sql(
                "SET TRANSACTION "
                "ISOLATION LEVEL REPEATABLE READ, "
                "READ ONLY"
            )

            validate_table_counts(
                connection,
                recorder,
                demand_tables,
                customer_tables,
                origin,
                snapshot,
            )

            validate_demand(
                connection,
                recorder,
                demand_tables,
                origin,
            )

            validate_customers(
                connection,
                recorder,
                customer_tables,
                snapshot,
            )

            validate_reporting_views(
                connection,
                recorder,
            )

            validate_reporting_permissions(
                connection,
                recorder,
            )

        return recorder.save()

    finally:

        engine.dispose()


if __name__ == "__main__":

    run_database_validation()