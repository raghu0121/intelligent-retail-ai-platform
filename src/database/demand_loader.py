"""Transactional demand and inventory PostgreSQL ingestion."""

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sqlalchemy import inspect, text

from src.database.connection import (
    get_engine,
    get_schema,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "future_forecasts"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "forecasting"
)

SQL_PATH = (
    PROJECT_ROOT
    / "sql"
    / "ml"
    / "01_demand_schema.sql"
)

DATABASE_REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "database"
)

SCHEMA = "retail_ml"


TABLE_CONFIG = {
    "fact_demand_forecast_daily": {
        "filename": "future_daily_forecasts.parquet",
        "keys": [
            "StockCode",
            "ForecastOrigin",
            "ForecastDate",
        ],
        "columns": 10,
        "quantity": "PredictedDemand",
    },

    "fact_demand_forecast_horizon": {
        "filename": "future_product_forecasts.csv",
        "keys": [
            "StockCode",
            "ForecastOrigin",
            "HorizonDays",
        ],
        "columns": 12,
        "quantity": "ForecastQuantity",
    },

    "fact_product_demand_intelligence": {
        "filename": "product_demand_intelligence.csv",
        "keys": [
            "StockCode",
            "ForecastOrigin",
        ],
        "columns": 32,
        "quantity": "ForecastDemand30",
    },

    "fact_forecast_inventory_policy": {
        "filename": "forecast_inventory_recommendations.csv",
        "keys": [
            "StockCode",
            "ForecastOrigin",
        ],
        "columns": 57,
        "quantity": "ForecastDemand30",
    },
}


DATE_COLUMNS = [
    "ForecastDate",
    "ForecastOrigin",
    "ForecastStart",
    "ForecastEnd",
    "LastRecordedSale",
    "AnalysisCutoff",
]


NULLABLE_COLUMNS = {
    "DemandChangePct7",
    "DemandChangePct30",
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def calculate_sha256(content):

    return hashlib.sha256(content).hexdigest()


def load_manifest(filename):

    path = REPORT_DIR / filename

    content = path.read_bytes()

    manifest = json.loads(content)

    require(
        manifest["schema_version"] == 1,
        f"Unsupported manifest: {filename}",
    )

    return manifest, calculate_sha256(content)


def load_verified_manifests():

    forecast, forecast_hash = load_manifest(
        "future_forecast_manifest.json"
    )

    intelligence, intelligence_hash = load_manifest(
        "demand_intelligence_manifest.json"
    )

    inventory, _ = load_manifest(
        "forecast_inventory_manifest.json"
    )

    require(
        intelligence["forecast_manifest_sha256"]
        == forecast_hash,
        "Demand intelligence manifest mismatch",
    )

    require(
        inventory["forecast_manifest_sha256"]
        == forecast_hash,
        "Inventory forecast manifest mismatch",
    )

    require(
        inventory["intelligence_manifest_sha256"]
        == intelligence_hash,
        "Inventory intelligence manifest mismatch",
    )

    require(
        forecast["forecast_origin"]
        == intelligence["forecast_origin"]
        == inventory["forecast_origin"],
        "Forecast origin mismatch",
    )

    require(
        forecast["strategy"]
        == intelligence["strategy"]
        == inventory["strategy"],
        "Forecast strategy mismatch",
    )

    require(
        forecast["forecast_products"]
        == intelligence["products"]
        == inventory["forecast_products"],
        "Product count mismatch",
    )

    require(
        forecast["future_actuals_used"] is False,
        "Unexpected future actuals",
    )

    require(
        inventory["actual_inventory_available"]
        is False,
        "Unexpected actual inventory availability",
    )

    require(
        inventory["automatic_purchase_orders"]
        is False,
        "Unexpected automatic purchase orders",
    )

    return forecast, intelligence, inventory


def load_verified_source(
    filename,
    expected_hash,
):

    path = SOURCE_DIR / filename

    content = path.read_bytes()

    require(
        calculate_sha256(content) == expected_hash,
        f"Source fingerprint mismatch: {filename}",
    )

    buffer = io.BytesIO(content)

    if filename.endswith(".parquet"):

        frame = pd.read_parquet(buffer)

    else:

        frame = pd.read_csv(
            buffer,
            dtype={"StockCode": str},
        )

    return frame


def prepare_frame(
    frame,
    table,
    expected_rows,
    forecast,
):

    config = TABLE_CONFIG[table]

    frame = frame.copy()

    require(
        frame.shape == (
            expected_rows,
            config["columns"],
        ),
        f"Unexpected shape: {table}",
    )

    require(
        frame.columns.is_unique,
        f"Duplicate columns: {table}",
    )

    require(
        frame["StockCode"].notna().all(),
        f"Missing StockCode: {table}",
    )

    frame["StockCode"] = frame[
        "StockCode"
    ].astype(str)

    require(
        frame["StockCode"].str.strip().ne("").all(),
        f"Empty StockCode: {table}",
    )

    for column in DATE_COLUMNS:

        if column in frame.columns:

            frame[column] = pd.to_datetime(
                frame[column],
                errors="raise",
            ).dt.date

    require(
        not frame.duplicated(
            subset=config["keys"]
        ).any(),
        f"Duplicate primary keys: {table}",
    )

    for column in frame.columns:

        if column not in NULLABLE_COLUMNS:

            require(
                frame[column].notna().all(),
                f"Unexpected NULL: {table}.{column}",
            )

    numeric = frame.select_dtypes(
        include="number"
    )

    require(
        not np.isinf(
            numeric.to_numpy(dtype=float)
        ).any(),
        f"Infinite numeric values: {table}",
    )

    expected_origin = pd.Timestamp(
        forecast["forecast_origin"]
    ).date()

    require(
        frame["ForecastOrigin"].eq(
            expected_origin
        ).all(),
        f"Incorrect forecast origin: {table}",
    )

    require(
        frame["Strategy"].eq(
            forecast["strategy"]
        ).all(),
        f"Incorrect forecast strategy: {table}",
    )

    require(
        frame["Model"].eq(
            forecast["model"]
        ).all(),
        f"Incorrect forecast model: {table}",
    )

    require(
        frame["StockCode"].nunique()
        == forecast["forecast_products"],
        f"Incorrect product coverage: {table}",
    )

    require(
        frame[config["quantity"]].ge(0).all(),
        f"Negative forecast quantity: {table}",
    )

    return frame


def load_source_tables():

    forecast, intelligence, inventory = (
        load_verified_manifests()
    )

    source_metadata = {
        "fact_demand_forecast_daily": (
            forecast["daily_forecast_sha256"],
            forecast["daily_forecast_rows"],
        ),

        "fact_demand_forecast_horizon": (
            forecast["product_summary_sha256"],
            forecast["product_summary_rows"],
        ),

        "fact_product_demand_intelligence": (
            intelligence["intelligence_sha256"],
            intelligence["products"],
        ),

        "fact_forecast_inventory_policy": (
            inventory["recommendations_sha256"],
            inventory["forecast_products"],
        ),
    }

    tables = {}

    for table, config in TABLE_CONFIG.items():

        expected_hash, expected_rows = (
            source_metadata[table]
        )

        frame = load_verified_source(
            config["filename"],
            expected_hash,
        )

        tables[table] = prepare_frame(
            frame,
            table,
            expected_rows,
            forecast,
        )

        print(
            "Verified source:",
            table,
            tables[table].shape,
        )

    return tables, forecast


def validate_source_relationships(tables):

    daily = tables[
        "fact_demand_forecast_daily"
    ]

    horizon = tables[
        "fact_demand_forecast_horizon"
    ]

    intelligence = tables[
        "fact_product_demand_intelligence"
    ]

    inventory = tables[
        "fact_forecast_inventory_policy"
    ]

    products = set(daily["StockCode"])

    for frame in tables.values():

        require(
            set(frame["StockCode"]) == products,
            "Product coverage mismatch",
        )

    daily_counts = daily.groupby(
        "StockCode"
    )["HorizonDay"].nunique()

    require(
        daily_counts.eq(30).all(),
        "Incomplete daily forecast coverage",
    )

    require(
        daily["HorizonDay"].between(1, 30).all(),
        "Invalid daily forecast horizon",
    )

    require(
        set(horizon["HorizonDays"]) == {7, 30},
        "Unexpected forecast horizons",
    )

    for days in [7, 30]:

        daily_total = (
            daily.loc[
                daily["HorizonDay"] <= days
            ]
            .groupby("StockCode")[
                "PredictedDemand"
            ]
            .sum()
            .sort_index()
        )

        horizon_total = (
            horizon.loc[
                horizon["HorizonDays"] == days
            ]
            .set_index("StockCode")[
                "ForecastQuantity"
            ]
            .sort_index()
        )

        intelligence_total = (
            intelligence.set_index(
                "StockCode"
            )[f"ForecastDemand{days}"]
            .sort_index()
        )

        inventory_total = (
            inventory.set_index(
                "StockCode"
            )[f"ForecastDemand{days}"]
            .sort_index()
        )

        for other in [
            horizon_total,
            intelligence_total,
            inventory_total,
        ]:

            require(
                daily_total.index.equals(
                    other.index
                ),
                "Forecast product key mismatch",
            )

            require(
                np.allclose(
                    daily_total.to_numpy(),
                    other.to_numpy(),
                    rtol=1e-9,
                    atol=1e-6,
                ),
                f"{days}-day demand reconciliation failed",
            )

    require(
        not inventory[
            "InventoryPositionAvailable"
        ].any(),
        "Unexpected inventory position availability",
    )

    require(
        not inventory[
            "PurchaseQuantityAvailable"
        ].any(),
        "Unexpected purchase quantity availability",
    )

    print("Source relationships verified")


def create_database_tables(connection):

    sql = SQL_PATH.read_text(
        encoding="utf-8"
    )

    # This SQL file contains ordinary DDL statements.
    for statement in sql.split(";"):

        if statement.strip():

            connection.exec_driver_sql(
                statement
            )

    inspector = inspect(connection)

    for table, config in TABLE_CONFIG.items():

        columns = inspector.get_columns(
            table,
            schema=SCHEMA,
        )

        require(
            len(columns) == config["columns"],
            f"Database column count mismatch: {table}",
        )

        primary_key = inspector.get_pk_constraint(
            table,
            schema=SCHEMA,
        )["constrained_columns"]

        require(
            primary_key == config["keys"],
            f"Database primary key mismatch: {table}",
        )

    print("Database tables and primary keys verified")


def ingest_table(
    connection,
    table,
    frame,
    origin,
):

    existing_columns = {
        column["name"]
        for column in inspect(
            connection
        ).get_columns(
            table,
            schema=SCHEMA,
        )
    }

    require(
        existing_columns == set(frame.columns),
        f"Database schema mismatch: {table}",
    )

    # Replace only this forecast snapshot.
    # Other historical origins remain untouched.

    connection.execute(
        text(
            f'''
            DELETE FROM {SCHEMA}.{table}
            WHERE "ForecastOrigin" = :origin
            '''
        ),
        {"origin": origin},
    )

    frame.to_sql(
        name=table,
        con=connection,
        schema=SCHEMA,
        if_exists="append",
        index=False,
        chunksize=1000,
    )

    print(
        "Loaded:",
        table,
        "| Rows:",
        len(frame),
    )


def reconcile_database_table(
    connection,
    table,
    frame,
    origin,
):

    quantity = TABLE_CONFIG[table]["quantity"]

    result = connection.execute(
        text(
            f'''
            SELECT
                COUNT(*) AS row_count,
                COUNT(DISTINCT "StockCode")
                    AS product_count,
                SUM("{quantity}")
                    AS quantity_total
            FROM {SCHEMA}.{table}
            WHERE "ForecastOrigin" = :origin
            '''
        ),
        {"origin": origin},
    ).mappings().one()

    python_quantity = float(
        frame[quantity].sum()
    )

    sql_quantity = float(
        result["quantity_total"]
    )

    require(
        result["row_count"] == len(frame),
        f"Database row count mismatch: {table}",
    )

    require(
        result["product_count"]
        == frame["StockCode"].nunique(),
        f"Database product count mismatch: {table}",
    )

    require(
        np.isclose(
            python_quantity,
            sql_quantity,
            rtol=1e-9,
            atol=1e-6,
        ),
        f"Database quantity mismatch: {table}",
    )

    for column in NULLABLE_COLUMNS:

        if column not in frame.columns:
            continue

        sql_nulls = connection.execute(
            text(
                f'''
                SELECT COUNT(*)
                FROM {SCHEMA}.{table}
                WHERE "ForecastOrigin" = :origin
                AND "{column}" IS NULL
                '''
            ),
            {"origin": origin},
        ).scalar_one()

        require(
            sql_nulls == int(
                frame[column].isna().sum()
            ),
            f"NULL reconciliation failed: {table}.{column}",
        )

    return {
        "Table": table,
        "ForecastOrigin": origin.isoformat(),
        "PythonRows": len(frame),
        "PostgreSQLRows": result["row_count"],
        "PythonProducts": frame[
            "StockCode"
        ].nunique(),
        "PostgreSQLProducts": result[
            "product_count"
        ],
        "QuantityColumn": quantity,
        "PythonQuantity": python_quantity,
        "PostgreSQLQuantity": sql_quantity,
        "QuantityDifference": (
            sql_quantity - python_quantity
        ),
        "ValidationPassed": True,
    }


def run_demand_ingestion():

    started = time.perf_counter()

    require(
        get_schema() == SCHEMA,
        "Unexpected database schema configuration",
    )

    tables, forecast = load_source_tables()

    validate_source_relationships(tables)

    origin = pd.Timestamp(
        forecast["forecast_origin"]
    ).date()

    engine = get_engine()

    reconciliation = []

    try:

        # All database writes occur in one transaction.
        # An exception rolls back the entire ingestion.

        with engine.begin() as connection:

            create_database_tables(connection)

            for table, frame in tables.items():

                ingest_table(
                    connection,
                    table,
                    frame,
                    origin,
                )

                reconciliation.append(
                    reconcile_database_table(
                        connection,
                        table,
                        frame,
                        origin,
                    )
                )

        report = pd.DataFrame(
            reconciliation
        )

        DATABASE_REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = (
            DATABASE_REPORT_DIR
            / "demand_ingestion_validation.csv"
        )

        report.to_csv(
            report_path,
            index=False,
        )

        elapsed = (
            time.perf_counter() - started
        )

        print("\n" + "=" * 70)
        print("DEMAND DATABASE INGESTION SUCCESSFUL")
        print("=" * 70)

        print(
            report[
                [
                    "Table",
                    "PythonRows",
                    "PostgreSQLRows",
                    "ValidationPassed",
                ]
            ].to_string(index=False)
        )

        print(
            "\nTotal PostgreSQL rows:",
            report["PostgreSQLRows"].sum(),
        )

        print("Forecast origin:", origin)

        print("Strategy:", forecast["strategy"])

        print("Execution seconds:", round(elapsed, 4))

        print("Validation report:", report_path)

        print("=" * 70)

        return report

    finally:

        engine.dispose()


if __name__ == "__main__":

    run_demand_ingestion()
    