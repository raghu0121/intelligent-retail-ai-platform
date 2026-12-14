"""Transactional customer intelligence PostgreSQL ingestion."""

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
    / "customer"
    / "integration"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "customer"

DATABASE_REPORT_DIR = (
    PROJECT_ROOT / "reports" / "database"
)

SQL_PATH = (
    PROJECT_ROOT
    / "sql"
    / "ml"
    / "02_customer_schema.sql"
)

SCHEMA = "retail_ml"

FACT_TABLE = "fact_customer_intelligence"

TABLE_KEYS = {
    FACT_TABLE: [
        "CustomerID",
        "SnapshotDate",
    ],

    "agg_customer_rfm": [
        "CustomerSegment",
        "SnapshotDate",
    ],

    "agg_customer_cluster": [
        "ClusterID",
        "SnapshotDate",
    ],

    "agg_customer_retention": [
        "RetentionPriority",
        "SnapshotDate",
    ],

    "agg_customer_value": [
        "CustomerValueClass",
        "SnapshotDate",
    ],

    "agg_customer_portfolio": [
        "SnapshotDate",
    ],
}

DATE_COLUMNS = [
    "SnapshotDate",
    "PredictionStart",
    "PredictionEndExclusive",
]

GROUP_COLUMNS = {
    "agg_customer_rfm": "CustomerSegment",
    "agg_customer_cluster": "ClusterID",
    "agg_customer_retention": "RetentionPriority",
    "agg_customer_value": "CustomerValueClass",
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def calculate_sha256(content):

    return hashlib.sha256(content).hexdigest()


def require_close(actual, expected, message):

    require(
        np.allclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-6,
        ),
        message,
    )


def load_manifests():

    intelligence = json.loads(
        (
            REPORT_DIR
            / "customer_intelligence_manifest.json"
        ).read_text(encoding="utf-8")
    )

    integration = json.loads(
        (
            REPORT_DIR
            / "customer_integration_manifest.json"
        ).read_text(encoding="utf-8")
    )

    require(
        intelligence["schema_version"]
        == integration["schema_version"]
        == 1,
        "Unsupported manifest version",
    )

    require(
        integration["source_sha256"]
        == intelligence["intelligence_sha256"],
        "Customer manifest lineage mismatch",
    )

    require(
        integration["snapshot_date"]
        == intelligence["cutoff_date"],
        "Snapshot date mismatch",
    )

    require(
        integration["customers"]
        == intelligence["customers"],
        "Customer count mismatch",
    )

    require(
        integration["integration_tables"] == 6,
        "Unexpected integration table count",
    )

    require(
        integration["aggregate_tables"] == 5,
        "Unexpected aggregate table count",
    )

    require(
        integration["customer_level_data_public"]
        is False,
        "Unexpected public customer data",
    )

    require(
        integration["historical_snapshot"] is True,
        "Expected historical customer snapshot",
    )

    require(
        integration["future_outcomes_available"]
        is False,
        "Unexpected future outcomes",
    )

    require(
        integration["automatic_retention_campaigns"]
        is False,
        "Unexpected automatic retention campaigns",
    )

    require(
        intelligence["model_retrained"] is False,
        "Unexpected model retraining",
    )

    require(
        intelligence["threshold_changed"] is False,
        "Unexpected classification threshold change",
    )

    return intelligence, integration


def prepare_frame(frame, table, export, snapshot):

    require(
        frame.shape == (
            export["Rows"],
            export["Columns"],
        ),
        f"Unexpected source shape: {table}",
    )

    require(
        frame.columns.is_unique,
        f"Duplicate columns: {table}",
    )

    require(
        not frame.isna().any().any(),
        f"Unexpected missing values: {table}",
    )

    for column in DATE_COLUMNS:

        if column in frame.columns:

            frame[column] = pd.to_datetime(
                frame[column],
                errors="raise",
            ).dt.date

    require(
        frame["SnapshotDate"].eq(snapshot).all(),
        f"Incorrect snapshot date: {table}",
    )

    require(
        not frame.duplicated(
            subset=TABLE_KEYS[table]
        ).any(),
        f"Duplicate primary keys: {table}",
    )

    numeric = frame.select_dtypes(
        include="number"
    )

    require(
        np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all(),
        f"Non-finite numeric values: {table}",
    )

    require(
        frame["Currency"].eq("GBP").all(),
        f"Unexpected currency: {table}",
    )

    require(
        frame["SnapshotType"].eq(
            "Historical"
        ).all(),
        f"Unexpected snapshot type: {table}",
    )

    if table == FACT_TABLE:

        require(
            frame["CustomerID"].str.strip().ne("").all(),
            "Empty customer identifier",
        )

    else:

        require(
            "CustomerID" not in frame.columns,
            f"Customer identifier in aggregate: {table}",
        )

    return frame


def load_source_tables():

    intelligence, integration = load_manifests()

    snapshot = pd.Timestamp(
        integration["snapshot_date"]
    ).date()

    exports = integration["exports"]

    require(
        len(exports) == len(TABLE_KEYS),
        "Unexpected export count",
    )

    require(
        {item["Table"] for item in exports}
        == set(TABLE_KEYS),
        "Unexpected export tables",
    )

    tables = {}

    for export in exports:

        table = export["Table"]

        filename = export["Filename"]

        require(
            filename == f"{table}.csv",
            f"Unexpected export filename: {table}",
        )

        require(
            export["CustomerLevel"]
            == (table == FACT_TABLE),
            f"Incorrect privacy classification: {table}",
        )

        content = (
            SOURCE_DIR / filename
        ).read_bytes()

        require(
            calculate_sha256(content)
            == export["SHA256"],
            f"Source fingerprint mismatch: {table}",
        )

        dtype = (
            {"CustomerID": str}
            if table == FACT_TABLE
            else None
        )

        frame = pd.read_csv(
            io.BytesIO(content),
            dtype=dtype,
        )

        tables[table] = prepare_frame(
            frame,
            table,
            export,
            snapshot,
        )

        print(
            "Verified source:",
            table,
            tables[table].shape,
        )

    return tables, intelligence, snapshot


def validate_fact(fact, manifest):

    require(
        len(fact) == manifest["customers"],
        "Incorrect customer fact count",
    )

    require(
        fact["CustomerID"].is_unique,
        "Duplicate customer identifiers",
    )

    require(
        fact["ChurnProbability"].between(
            0, 1
        ).all(),
        "Invalid churn probabilities",
    )

    require(
        fact["RawChurnProbability"].between(
            0, 1
        ).all(),
        "Invalid raw churn probabilities",
    )

    require_close(
        fact["ClassificationThreshold"],
        manifest["classification_threshold"],
        "Classification threshold mismatch",
    )

    expected_classes = (
        fact["ChurnProbability"]
        >= fact["ClassificationThreshold"]
    ).astype(int)

    require(
        fact["PredictedChurn"].eq(
            expected_classes
        ).all(),
        "Churn classification mismatch",
    )

    require(
        fact["PredictedChurn"].sum()
        == manifest["flagged_customers"],
        "Flagged customer count mismatch",
    )

    critical = fact[
        "RetentionPriority"
    ].eq("Critical Retention")

    require(
        critical.sum()
        == manifest["critical_retention_customers"],
        "Critical retention count mismatch",
    )

    require(
        fact["CustomerSegment"].nunique()
        == manifest["rfm_segments"],
        "RFM segment count mismatch",
    )

    require(
        fact["ClusterID"].nunique()
        == manifest["kmeans_clusters"],
        "Cluster count mismatch",
    )

    require(
        fact["ChurnModel"].eq(
            manifest["model_family"]
        ).all(),
        "Churn model mismatch",
    )

    require(
        fact["ChurnCandidateID"].eq(
            manifest["candidate_id"]
        ).all(),
        "Churn candidate mismatch",
    )

    require(
        fact["CalibrationMethod"].eq(
            manifest["calibration_method"]
        ).all(),
        "Calibration method mismatch",
    )

    require(
        fact["ObservationWindowDays"].eq(
            manifest["observation_window_days"]
        ).all(),
        "Observation window mismatch",
    )

    require(
        fact["PredictionWindowDays"].eq(
            manifest["prediction_window_days"]
        ).all(),
        "Prediction window mismatch",
    )

    require(
        fact["PredictionStart"].eq(
            fact["SnapshotDate"]
        ).all(),
        "Prediction start mismatch",
    )

    require(
        fact["PredictionEndExclusive"].eq(
            pd.Timestamp(
                manifest["prediction_end_exclusive"]
            ).date()
        ).all(),
        "Prediction end mismatch",
    )

    require(
        not fact["OutcomeObserved"].any(),
        "Unexpected observed future outcomes",
    )

    require(
        fact["DecisionSupportOnly"].all(),
        "Expected decision support records",
    )


def calculate_group_metrics(group):

    flagged = group[
        "PredictedChurn"
    ].eq(1)

    return {
        "Customers": len(group),

        "FlaggedCustomers": int(
            flagged.sum()
        ),

        "MeanChurnProbability": group[
            "ChurnProbability"
        ].mean(),

        "HistoricalRevenue": group[
            "HistoricalRevenueGBP"
        ].sum(),

        "MeanRecency": group[
            "Recency"
        ].mean(),

        "MeanFrequency": group[
            "Frequency"
        ].mean(),

        "MeanRFMScore": group[
            "RFM_Score"
        ].mean(),

        "FlaggedHistoricalRevenue": group.loc[
            flagged,
            "HistoricalRevenueGBP",
        ].sum(),

        "FlaggedCustomerPct": (
            100 * flagged.mean()
        ),
    }


def validate_aggregates(tables):

    fact = tables[FACT_TABLE]

    total_revenue = fact[
        "HistoricalRevenueGBP"
    ].sum()

    require(
        total_revenue > 0,
        "Expected positive historical revenue",
    )

    for table, group_column in GROUP_COLUMNS.items():

        aggregate = tables[table]

        require(
            set(aggregate[group_column])
            == set(fact[group_column]),
            f"Group coverage mismatch: {table}",
        )

        for record in aggregate.to_dict("records"):

            group = fact.loc[
                fact[group_column].eq(
                    record[group_column]
                )
            ]

            expected = calculate_group_metrics(
                group
            )

            expected["CustomerSharePct"] = (
                100 * len(group) / len(fact)
            )

            expected["RevenueSharePct"] = (
                100
                * group["HistoricalRevenueGBP"].sum()
                / total_revenue
            )

            for column, value in expected.items():

                require_close(
                    record[column],
                    value,
                    f"Aggregate mismatch: {table}.{column}",
                )

        print("Aggregate reconciled:", table)

    portfolio = tables[
        "agg_customer_portfolio"
    ]

    require(
        len(portfolio) == 1,
        "Expected one portfolio record",
    )

    record = portfolio.iloc[0]

    expected = calculate_group_metrics(fact)

    for column in [
        "Customers",
        "FlaggedCustomers",
        "FlaggedCustomerPct",
        "MeanChurnProbability",
        "HistoricalRevenue",
        "FlaggedHistoricalRevenue",
    ]:

        require_close(
            record[column],
            expected[column],
            f"Portfolio mismatch: {column}",
        )

    require(
        record["CriticalRetentionCustomers"]
        == fact["RetentionPriority"].eq(
            "Critical Retention"
        ).sum(),
        "Portfolio critical retention mismatch",
    )

    require(
        not bool(
            record["ObservedFutureOutcomesAvailable"]
        ),
        "Unexpected portfolio future outcomes",
    )

    print("Portfolio reconciled")


def create_database_tables(connection, tables):

    sql = SQL_PATH.read_text(
        encoding="utf-8"
    )

    for statement in sql.split(";"):

        if statement.strip():

            connection.exec_driver_sql(
                statement
            )

    inspector = inspect(connection)

    for table, frame in tables.items():

        database_columns = {
            column["name"]
            for column in inspector.get_columns(
                table,
                schema=SCHEMA,
            )
        }

        require(
            database_columns == set(frame.columns),
            f"Database schema mismatch: {table}",
        )

        primary_key = inspector.get_pk_constraint(
            table,
            schema=SCHEMA,
        )["constrained_columns"]

        require(
            primary_key == TABLE_KEYS[table],
            f"Primary key mismatch: {table}",
        )

    print("All six database schemas verified")


def ingest_table(
    connection,
    table,
    frame,
    snapshot,
):

    connection.execute(
        text(
            f'''
            DELETE FROM {SCHEMA}.{table}
            WHERE "SnapshotDate" = :snapshot
            '''
        ),
        {"snapshot": snapshot},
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
    snapshot,
):

    database_frame = pd.read_sql_query(
        text(
            f'''
            SELECT *
            FROM {SCHEMA}.{table}
            WHERE "SnapshotDate" = :snapshot
            '''
        ),
        connection,
        params={"snapshot": snapshot},
    )

    require(
        database_frame.shape == frame.shape,
        f"Database shape mismatch: {table}",
    )

    require(
        set(database_frame.columns)
        == set(frame.columns),
        f"Database column mismatch: {table}",
    )

    require(
        not database_frame.isna().any().any(),
        f"Unexpected database NULL: {table}",
    )

    keys = TABLE_KEYS[table]

    expected = frame.sort_values(
        keys
    ).reset_index(drop=True)

    actual = database_frame[
        expected.columns
    ].sort_values(
        keys
    ).reset_index(drop=True)

    for column in expected.columns:

        if column in DATE_COLUMNS:

            expected_values = pd.to_datetime(
                expected[column]
            ).dt.date

            actual_values = pd.to_datetime(
                actual[column]
            ).dt.date

            require(
                expected_values.eq(
                    actual_values
                ).all(),
                f"Date mismatch: {table}.{column}",
            )

        elif pd.api.types.is_float_dtype(
            expected[column]
        ):

            require_close(
                actual[column].to_numpy(),
                expected[column].to_numpy(),
                f"Numeric mismatch: {table}.{column}",
            )

        else:

            require(
                expected[column].eq(
                    actual[column]
                ).all(),
                f"Value mismatch: {table}.{column}",
            )

    if table == FACT_TABLE:

        python_customers = len(frame)

        sql_customers = len(database_frame)

        python_flagged = int(
            frame["PredictedChurn"].sum()
        )

        sql_flagged = int(
            database_frame["PredictedChurn"].sum()
        )

        revenue_column = "HistoricalRevenueGBP"

    else:

        python_customers = int(
            frame["Customers"].sum()
        )

        sql_customers = int(
            database_frame["Customers"].sum()
        )

        python_flagged = int(
            frame["FlaggedCustomers"].sum()
        )

        sql_flagged = int(
            database_frame["FlaggedCustomers"].sum()
        )

        revenue_column = "HistoricalRevenue"

    return {
        "Table": table,

        "SnapshotDate": snapshot.isoformat(),

        "PythonRows": len(frame),

        "PostgreSQLRows": len(database_frame),

        "PythonCustomers": python_customers,

        "PostgreSQLCustomers": sql_customers,

        "PythonFlaggedCustomers": python_flagged,

        "PostgreSQLFlaggedCustomers": sql_flagged,

        "PythonHistoricalRevenue": float(
            frame[revenue_column].sum()
        ),

        "PostgreSQLHistoricalRevenue": float(
            database_frame[revenue_column].sum()
        ),

        "ColumnsVerified": len(frame.columns),

        "CellsVerified": (
            len(frame) * len(frame.columns)
        ),

        "ValidationPassed": True,
    }


def run_customer_ingestion():

    started = time.perf_counter()

    require(
        get_schema() == SCHEMA,
        "Unexpected database schema",
    )

    tables, manifest, snapshot = (
        load_source_tables()
    )

    validate_fact(
        tables[FACT_TABLE],
        manifest,
    )

    validate_aggregates(tables)

    engine = get_engine()

    reconciliation = []

    try:

        with engine.begin() as connection:

            create_database_tables(
                connection,
                tables,
            )

            for table, frame in tables.items():

                ingest_table(
                    connection,
                    table,
                    frame,
                    snapshot,
                )

                reconciliation.append(
                    reconcile_database_table(
                        connection,
                        table,
                        frame,
                        snapshot,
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
            / "customer_ingestion_validation.csv"
        )

        report.to_csv(
            report_path,
            index=False,
        )

        elapsed = (
            time.perf_counter() - started
        )

        print("\n" + "=" * 70)

        print(
            "CUSTOMER DATABASE INGESTION SUCCESSFUL"
        )

        print("=" * 70)

        print(
            report[
                [
                    "Table",
                    "PythonRows",
                    "PostgreSQLRows",
                    "CellsVerified",
                    "ValidationPassed",
                ]
            ].to_string(index=False)
        )

        print(
            "\nTotal PostgreSQL rows:",
            report["PostgreSQLRows"].sum(),
        )

        print(
            "Total cells verified:",
            report["CellsVerified"].sum(),
        )

        print("Snapshot:", snapshot)

        print("Customers:", manifest["customers"])

        print(
            "Flagged customers:",
            manifest["flagged_customers"],
        )

        print(
            "Critical retention:",
            manifest["critical_retention_customers"],
        )

        print(
            "Execution seconds:",
            round(elapsed, 4),
        )

        print("Validation report:", report_path)

        print("=" * 70)

        return report

    finally:

        engine.dispose()


if __name__ == "__main__":

    run_customer_ingestion()