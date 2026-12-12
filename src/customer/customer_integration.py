
"""Export customer intelligence for PostgreSQL and Power BI."""

import hashlib
import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.customer.rfm_segmentation import (
    CUSTOMER_ID_COLUMN,
    OUTPUT_DIR,
    REPORT_DIR,
)

from src.customer.customer_intelligence import (
    build_business_reports,
)


EXPORT_DIR = OUTPUT_DIR / "integration"

FIGURE_DIR = REPORT_DIR / "figures"

INPUT_PATH = (
    OUTPUT_DIR / "unified_customer_intelligence.parquet"
)

MANIFEST_PATH = (
    REPORT_DIR / "customer_intelligence_manifest.json"
)

KEY_COLUMNS = [
    "CustomerID",
    "SnapshotDate",
]

FACT_COLUMNS = [
    CUSTOMER_ID_COLUMN,
    "CutoffDate",
    "Recency",
    "Frequency",
    "Monetary",
    "AverageOrderValue",
    "CustomerTenure",
    "TotalQuantity",
    "UniqueProducts",
    "R_Score",
    "F_Score",
    "M_Score",
    "RFM_Score",
    "Customer_Segment",
    "ClusterID",
    "ClusterProfile",
    "CustomerValueClass",
    "RawChurnProbability",
    "ChurnProbability",
    "PredictedChurn",
    "ClassificationThreshold",
    "ChurnRiskClass",
    "RetentionPriority",
    "RetentionPriorityOrder",
    "RetentionRank",
    "RetentionRecommendedAction",
    "ChurnModel",
    "ChurnCandidateID",
    "CalibrationMethod",
    "ObservationWindowDays",
    "PredictionWindowDays",
    "PredictionStart",
    "PredictionEndExclusive",
    "PredictionTarget",
    "OutcomeObserved",
    "ProbabilityInterpretation",
]

AGGREGATE_TABLES = {
    "customer_churn_by_rfm_segment.csv":
        "agg_customer_rfm",

    "customer_churn_by_cluster.csv":
        "agg_customer_cluster",

    "customer_retention_priority_summary.csv":
        "agg_customer_retention",

    "customer_churn_by_value.csv":
        "agg_customer_value",

    "customer_intelligence_summary.csv":
        "agg_customer_portfolio",
}


# ==========================================================
# FILE FINGERPRINTS
# ==========================================================


def calculate_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


# ==========================================================
# VERIFIED INPUT
# ==========================================================


def load_verified_intelligence():

    manifest = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported input schema.")

    if (
        calculate_sha256(INPUT_PATH)
        != manifest["intelligence_sha256"]
    ):
        raise ValueError(
            "Customer intelligence fingerprint mismatch."
        )

    data = pd.read_parquet(INPUT_PATH)

    if len(data) != manifest["customers"]:
        raise ValueError("Customer count mismatch.")

    if not set(FACT_COLUMNS).issubset(data.columns):
        raise ValueError("Missing integration columns.")

    if not data["CutoffDate"].eq(
        pd.Timestamp(manifest["cutoff_date"])
    ).all():
        raise ValueError("Snapshot date mismatch.")

    if data["OutcomeObserved"].any():
        raise ValueError("Unexpected observed outcomes.")

    return data, manifest


# ==========================================================
# CUSTOMER FACT TABLE
# ==========================================================


def build_customer_fact(data):

    fact = data[FACT_COLUMNS].copy()

    fact = fact.rename(columns={
        CUSTOMER_ID_COLUMN: "CustomerID",
        "CutoffDate": "SnapshotDate",
        "Customer_Segment": "CustomerSegment",
        "Monetary": "HistoricalRevenueGBP",
        "AverageOrderValue": "AverageOrderValueGBP",
    })

    fact["CustomerID"] = (
        fact["CustomerID"].astype("string")
    )

    fact["SnapshotDate"] = pd.to_datetime(
        fact["SnapshotDate"]
    ).dt.normalize()

    fact["Currency"] = "GBP"

    fact["SnapshotType"] = "Historical"

    fact["DecisionSupportOnly"] = True

    return fact.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)


# ==========================================================
# AGGREGATE TABLES
# ==========================================================


def build_integration_tables(data):

    tables = {
        "fact_customer_intelligence":
            build_customer_fact(data)
    }

    # Reuse existing business aggregation functions.

    reports = build_business_reports(data)

    for report_name, table_name in (
        AGGREGATE_TABLES.items()
    ):

        frame = reports[report_name].copy()

        frame = frame.rename(columns={
            "CutoffDate": "SnapshotDate",
            "Customer_Segment": "CustomerSegment",
        })

        frame["Currency"] = "GBP"

        frame["SnapshotType"] = "Historical"

        tables[table_name] = frame

    return tables


# ==========================================================
# INTEGRATION VALIDATION
# ==========================================================


def validate_integration(tables, data):

    fact = tables["fact_customer_intelligence"]

    aggregate_tables = {
        name: frame
        for name, frame in tables.items()
        if name.startswith("agg_")
    }

    expected_keys = {
        "agg_customer_rfm":
            ["SnapshotDate", "CustomerSegment"],

        "agg_customer_cluster":
            ["SnapshotDate", "ClusterID"],

        "agg_customer_retention":
            ["SnapshotDate", "RetentionPriority"],

        "agg_customer_value":
            ["SnapshotDate", "CustomerValueClass"],

        "agg_customer_portfolio":
            ["SnapshotDate"],
    }

    checks = {
        "Six integration tables":
            len(tables) == 6,

        "Customer population preserved":
            len(fact) == len(data),

        "Unique customer snapshot keys":
            not fact.duplicated(KEY_COLUMNS).any(),

        "No missing customer keys":
            not fact[KEY_COLUMNS].isna().any().any(),

        "Customer identifiers preserved":
            set(fact["CustomerID"])
            == set(
                data[CUSTOMER_ID_COLUMN].astype("string")
            ),

        "No missing fact values":
            not fact.isna().any().any(),

        "Valid churn probabilities":
            fact["ChurnProbability"].between(0, 1).all(),

        "Valid raw probabilities":
            fact["RawChurnProbability"].between(0, 1).all(),

        "Correct churn classifications":
            fact["PredictedChurn"].eq(
                fact["ChurnProbability"]
                .ge(fact["ClassificationThreshold"])
                .astype(int)
            ).all(),

        "Historical revenue preserved":
            np.isclose(
                fact["HistoricalRevenueGBP"].sum(),
                data["Monetary"].sum(),
            ),

        "Flagged customer count preserved":
            fact["PredictedChurn"].sum()
            == data["PredictedChurn"].sum(),

        "Aggregate customer counts reconciled":
            all(
                frame["Customers"].sum() == len(fact)
                for frame in aggregate_tables.values()
            ),

        "Aggregate flagged counts reconciled":
            all(
                frame["FlaggedCustomers"].sum()
                == fact["PredictedChurn"].sum()
                for frame in aggregate_tables.values()
            ),

        "Aggregate revenue reconciled":
            all(
                np.isclose(
                    frame["HistoricalRevenue"].sum(),
                    fact["HistoricalRevenueGBP"].sum(),
                )
                for frame in aggregate_tables.values()
            ),

        "Unique aggregate table keys":
            all(
                not aggregate_tables[name]
                .duplicated(keys).any()
                for name, keys in expected_keys.items()
            ),

        "Aggregate identifiers excluded":
            all(
                "CustomerID" not in frame.columns
                and CUSTOMER_ID_COLUMN not in frame.columns
                for frame in aggregate_tables.values()
            ),

        "Consistent snapshot dates":
            all(
                frame["SnapshotDate"].eq(
                    fact["SnapshotDate"].iloc[0]
                ).all()
                for frame in tables.values()
            ),

        "Consistent currency":
            all(
                frame["Currency"].eq("GBP").all()
                for frame in tables.values()
            ),

        "No fabricated future outcomes":
            not fact["OutcomeObserved"].any(),

        "Historical snapshot identified":
            fact["SnapshotType"].eq("Historical").all(),

        "Decision support limitation retained":
            fact["DecisionSupportOnly"].all(),

        "Calibration limitation retained":
            fact["ProbabilityInterpretation"].eq(
                "ScreeningScoreCalibrationDriftObserved"
            ).all(),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nINTEGRATION VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():
        raise AssertionError(
            "Customer integration validation failed."
        )

    return validation


# ==========================================================
# AGGREGATE VISUALIZATIONS
# ==========================================================


def save_figure(fig, filename):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    with Image.open(path) as image:
        image.verify()

    with Image.open(path) as image:
        image.load()

    return path


def create_visualizations(tables):

    paths = []

    rfm = tables["agg_customer_rfm"]

    retention = tables["agg_customer_retention"]

    clusters = tables["agg_customer_cluster"]

    value = tables["agg_customer_value"]

    # 1. RFM customer distribution

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        rfm["CustomerSegment"],
        rfm["Customers"],
    )

    ax.set_title("RFM Customer Segment Distribution")

    ax.set_xlabel("Customers")

    paths.append(
        save_figure(
            fig,
            "customer_rfm_distribution.png",
        )
    )

    # 2. Churn screening by RFM segment

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        rfm["CustomerSegment"],
        rfm["FlaggedCustomerPct"],
    )

    ax.set_xlim(0, 100)

    ax.set_title("Predicted Churn Flags by RFM Segment")

    ax.set_xlabel("Flagged customers (%)")

    paths.append(
        save_figure(
            fig,
            "customer_rfm_churn_flags.png",
        )
    )

    # 3. Retention priorities

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        retention["RetentionPriority"],
        retention["Customers"],
    )

    ax.set_title("Customer Retention Priorities")

    ax.set_xlabel("Customers")

    paths.append(
        save_figure(
            fig,
            "customer_retention_priorities.png",
        )
    )

    # 4. Historical revenue associated with flags

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        retention["RetentionPriority"],
        retention["FlaggedHistoricalRevenue"],
    )

    ax.set_title(
        "Historical Revenue Associated with Flagged Customers"
    )

    ax.set_xlabel("Historical revenue (GBP)")

    paths.append(
        save_figure(
            fig,
            "customer_flagged_historical_revenue.png",
        )
    )

    # 5. Cluster-level screening

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        clusters["ClusterID"].astype(str),
        clusters["FlaggedCustomerPct"],
    )

    ax.set_ylim(0, 100)

    ax.set_title("Predicted Churn Flags by Cluster")

    ax.set_xlabel("Cluster ID")

    ax.set_ylabel("Flagged customers (%)")

    paths.append(
        save_figure(
            fig,
            "customer_cluster_churn_flags.png",
        )
    )

    # 6. Customer value and screening distribution

    fig, ax = plt.subplots(figsize=(9, 5))

    flagged = value["FlaggedCustomers"]

    not_flagged = value["Customers"] - flagged

    ax.bar(
        value["CustomerValueClass"],
        flagged,
        label="Flagged",
    )

    ax.bar(
        value["CustomerValueClass"],
        not_flagged,
        bottom=flagged,
        label="Not flagged",
    )

    ax.set_title("Customer Value and Churn Screening")

    ax.set_ylabel("Customers")

    ax.legend()

    paths.append(
        save_figure(
            fig,
            "customer_value_churn_matrix.png",
        )
    )

    return paths


# ==========================================================
# DATA DICTIONARY
# ==========================================================


def infer_postgresql_type(series, column):

    if column == "CustomerID":
        return "TEXT"

    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "DATE"

    if pd.api.types.is_integer_dtype(series):
        return "BIGINT"

    if pd.api.types.is_float_dtype(series):
        return "DOUBLE PRECISION"

    return "TEXT"


def build_data_dictionary(tables):

    records = []

    for table_name, frame in tables.items():

        for column in frame.columns:

            records.append({
                "Table": table_name,

                "Column": column,

                "PandasType": str(frame[column].dtype),

                "SuggestedPostgreSQLType":
                    infer_postgresql_type(
                        frame[column],
                        column,
                    ),

                "ContainsNulls":
                    bool(frame[column].isna().any()),

                "CustomerLevel":
                    table_name.startswith("fact_"),

                "Currency":
                    "GBP"
                    if "Revenue" in column
                    or "Monetary" in column
                    or "OrderValue" in column
                    else "",
            })

    return pd.DataFrame(records)


# ==========================================================
# EXPORT
# ==========================================================


def export_tables(tables):

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    for name, frame in tables.items():

        path = EXPORT_DIR / f"{name}.csv"

        frame.to_csv(
            path,
            index=False,
            encoding="utf-8",
            date_format="%Y-%m-%d",
        )

        dtype = (
            {"CustomerID": "string"}
            if "CustomerID" in frame.columns
            else None
        )

        restored = pd.read_csv(
            path,
            dtype=dtype,
        )

        if restored.shape != frame.shape:
            raise ValueError(
                f"CSV shape mismatch: {name}"
            )

        if list(restored.columns) != list(frame.columns):
            raise ValueError(
                f"CSV schema mismatch: {name}"
            )

        if "CustomerID" in frame.columns:

            if not restored["CustomerID"].equals(
                frame["CustomerID"]
            ):
                raise ValueError(
                    "Customer identifier export mismatch."
                )

        records.append({
            "Table": name,

            "Filename": path.name,

            "Rows": len(frame),

            "Columns": len(frame.columns),

            "SHA256": calculate_sha256(path),

            "CustomerLevel": name.startswith("fact_"),
        })

    return pd.DataFrame(records)


# ==========================================================
# MAIN
# ==========================================================


def main():

    started = perf_counter()

    data, source_manifest = (
        load_verified_intelligence()
    )

    tables = build_integration_tables(data)

    validation = validate_integration(
        tables,
        data,
    )

    exports = export_tables(tables)

    dictionary = build_data_dictionary(tables)

    figures = create_visualizations(tables)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation.to_csv(
        REPORT_DIR / "customer_integration_validation.csv",
        index=False,
    )

    exports.to_csv(
        REPORT_DIR / "customer_integration_exports.csv",
        index=False,
    )

    dictionary.to_csv(
        REPORT_DIR / "customer_data_dictionary.csv",
        index=False,
    )

    manifest = {
        "schema_version": 1,

        "snapshot_date": source_manifest["cutoff_date"],

        "customers": len(data),

        "integration_tables": len(tables),

        "aggregate_tables": len(tables) - 1,

        "validation_checks": len(validation),

        "dictionary_fields": len(dictionary),

        "figures": len(figures),

        "source_sha256":
            source_manifest["intelligence_sha256"],

        "postgresql_loaded": False,

        "power_bi_connected": False,

        "customer_level_data_public": False,

        "historical_snapshot": True,

        "future_outcomes_available": False,

        "automatic_retention_campaigns": False,

        "exports": exports.to_dict(orient="records"),
    }

    (
        REPORT_DIR / "customer_integration_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nINTEGRATION EXPORT SUMMARY")

    print(
        exports[[
            "Table",
            "Rows",
            "Columns",
        ]].to_string(index=False)
    )

    print("\nCustomers exported:", len(data))

    print("Integration tables:", len(tables))

    print("Validation checks passed:", len(validation))

    print("Data dictionary fields:", len(dictionary))

    print("Integration CSV exports:", len(exports))

    print("Aggregate figures:", len(figures))

    print("CSV schema verification: PASSED")

    print("Figure integrity verification: PASSED")

    print("PostgreSQL loaded: NO")

    print("Power BI connected: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("CUSTOMER INTEGRATION COMPLETED")


if __name__ == "__main__":
    main()
