"""Verified aggregate customer intelligence service."""

import hashlib
import io
import json
import math

import pandas as pd

from src.api.config import (
    REPORT_DIR,
    CUSTOMER_INTEGRATION_DIR,
)

from src.api.schemas.customer import (
    CustomerMetadata,
    PortfolioRecord,
    RFMSegmentRecord,
    ClusterRecord,
    RetentionRecord,
    CustomerValueRecord,
)


MANIFEST_DIR = REPORT_DIR / "customer"

INTELLIGENCE_MANIFEST = (
    MANIFEST_DIR
    / "customer_intelligence_manifest.json"
)

INTEGRATION_MANIFEST = (
    MANIFEST_DIR
    / "customer_integration_manifest.json"
)


TABLE_CONFIG = {
    "summary": (
        "agg_customer_portfolio",
        PortfolioRecord,
        "SnapshotDate",
    ),
    "segments": (
        "agg_customer_rfm",
        RFMSegmentRecord,
        "CustomerSegment",
    ),
    "clusters": (
        "agg_customer_cluster",
        ClusterRecord,
        "ClusterID",
    ),
    "retention": (
        "agg_customer_retention",
        RetentionRecord,
        "RetentionPriority",
    ),
    "value": (
        "agg_customer_value",
        CustomerValueRecord,
        "CustomerValueClass",
    ),
}


class CustomerDataError(Exception):
    """Customer intelligence data unavailable or invalid."""


def require(condition, message):

    if not condition:
        raise CustomerDataError(message)


def load_manifest(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_manifests():

    intelligence = load_manifest(
        INTELLIGENCE_MANIFEST
    )

    integration = load_manifest(
        INTEGRATION_MANIFEST
    )

    require(
        intelligence["schema_version"] == 1
        and integration["schema_version"] == 1,
        "Unsupported customer schema version",
    )

    require(
        intelligence["intelligence_sha256"]
        == integration["source_sha256"],
        "Customer manifest source mismatch",
    )

    require(
        intelligence["cutoff_date"]
        == integration["snapshot_date"],
        "Customer snapshot mismatch",
    )

    require(
        intelligence["customers"]
        == integration["customers"],
        "Customer count mismatch",
    )

    require(
        intelligence["customer_level_data_public"]
        is False
        and integration["customer_level_data_public"]
        is False,
        "Customer privacy policy mismatch",
    )

    require(
        intelligence["future_outcomes_available"]
        is False
        and integration["future_outcomes_available"]
        is False,
        "Unexpected future outcomes",
    )

    require(
        integration["historical_snapshot"] is True,
        "Expected historical snapshot",
    )

    require(
        intelligence["retention_effectiveness_validated"]
        is False,
        "Unexpected retention validation status",
    )

    return intelligence, integration


def build_metadata(intelligence):

    return CustomerMetadata(
        SnapshotDate=intelligence["cutoff_date"],
        Customers=intelligence["customers"],
        ObservationWindowDays=intelligence[
            "observation_window_days"
        ],
        PredictionWindowDays=intelligence[
            "prediction_window_days"
        ],
        PredictionEndExclusive=intelligence[
            "prediction_end_exclusive"
        ],
        ModelFamily=intelligence["model_family"],
        CalibrationMethod=intelligence[
            "calibration_method"
        ],
        ClassificationThreshold=intelligence[
            "classification_threshold"
        ],
        Currency="GBP",
        SnapshotType="Historical",
        FutureOutcomesAvailable=False,
        CustomerLevelDataPublic=False,
        RetentionEffectivenessValidated=False,
        InterpretationWarning=(
            "Historical retention screening only. "
            "Model scores are not observed churn "
            "outcomes. Calibration deteriorated "
            "on the reserved temporal test. "
            "Flagged historical revenue is not "
            "predicted revenue loss."
        ),
    ).model_dump(mode="json")


def load_aggregate(name, integration):

    require(
        name in TABLE_CONFIG,
        "Aggregate table not permitted",
    )

    table, schema, group_key = TABLE_CONFIG[name]

    matches = [
        item
        for item in integration["exports"]
        if item["Table"] == table
    ]

    require(
        len(matches) == 1,
        "Missing or duplicate export metadata",
    )

    export = matches[0]

    require(
        export["CustomerLevel"] is False,
        "Customer-level data access prohibited",
    )

    filename = f"{table}.csv"

    require(
        export["Filename"] == filename,
        "Unexpected export filename",
    )

    path = CUSTOMER_INTEGRATION_DIR / filename

    content = path.read_bytes()

    actual_hash = hashlib.sha256(
        content
    ).hexdigest()

    require(
        actual_hash == export["SHA256"],
        "Customer aggregate fingerprint mismatch",
    )

    frame = pd.read_csv(
        io.BytesIO(content)
    )

    require(
        frame.shape == (
            export["Rows"],
            export["Columns"],
        ),
        "Customer aggregate shape mismatch",
    )

    require(
        set(frame.columns)
        == set(schema.model_fields),
        "Customer aggregate schema mismatch",
    )

    require(
        not frame.isna().any().any(),
        "Missing customer aggregate values",
    )

    require(
        frame[group_key].is_unique,
        "Duplicate customer aggregate groups",
    )

    require(
        frame["SnapshotDate"].eq(
            integration["snapshot_date"]
        ).all(),
        "Unexpected snapshot date",
    )

    records = [
        schema.model_validate(record).model_dump(
            mode="json"
        )
        for record in frame.to_dict(
            orient="records"
        )
    ]

    for record in records:

        require(
            record["FlaggedCustomers"]
            <= record["Customers"],
            "Invalid flagged customer count",
        )

        require(
            record["FlaggedHistoricalRevenue"]
            <= record["HistoricalRevenue"] + 0.01,
            "Invalid flagged historical revenue",
        )

        expected_pct = (
            record["FlaggedCustomers"]
            / record["Customers"]
            * 100
        )

        require(
            math.isclose(
                record["FlaggedCustomerPct"],
                expected_pct,
                rel_tol=0,
                abs_tol=0.0001,
            ),
            "Flagged percentage mismatch",
        )

    return records


def reconcile_group(records, portfolio):

    for field in [
        "Customers",
        "FlaggedCustomers",
    ]:

        require(
            sum(row[field] for row in records)
            == portfolio[field],
            f"Customer group mismatch: {field}",
        )

    for field in [
        "HistoricalRevenue",
        "FlaggedHistoricalRevenue",
    ]:

        require(
            math.isclose(
                sum(row[field] for row in records),
                portfolio[field],
                rel_tol=0,
                abs_tol=0.01,
            ),
            f"Revenue reconciliation failed: {field}",
        )

    for field in [
        "CustomerSharePct",
        "RevenueSharePct",
    ]:

        require(
            math.isclose(
                sum(row[field] for row in records),
                100.0,
                rel_tol=0,
                abs_tol=0.001,
            ),
            f"Share reconciliation failed: {field}",
        )

    weighted_probability = sum(
        row["MeanChurnProbability"]
        * row["Customers"]
        for row in records
    ) / portfolio["Customers"]

    require(
        math.isclose(
            weighted_probability,
            portfolio["MeanChurnProbability"],
            rel_tol=0,
            abs_tol=0.000001,
        ),
        "Mean churn probability mismatch",
    )


def load_customer_intelligence():

    try:

        intelligence, integration = load_manifests()

        tables = {
            name: load_aggregate(
                name,
                integration,
            )
            for name in TABLE_CONFIG
        }

        require(
            len(tables["summary"]) == 1,
            "Expected one portfolio record",
        )

        portfolio = tables["summary"][0]

        require(
            portfolio["Customers"]
            == intelligence["customers"],
            "Portfolio customer count mismatch",
        )

        require(
            portfolio["FlaggedCustomers"]
            == intelligence["flagged_customers"],
            "Portfolio flagged count mismatch",
        )

        require(
            portfolio["CriticalRetentionCustomers"]
            == intelligence[
                "critical_retention_customers"
            ],
            "Critical retention count mismatch",
        )

        require(
            len(tables["segments"])
            == intelligence["rfm_segments"],
            "RFM segment count mismatch",
        )

        require(
            len(tables["clusters"])
            == intelligence["kmeans_clusters"],
            "Cluster count mismatch",
        )

        for name in [
            "segments",
            "clusters",
            "retention",
            "value",
        ]:

            reconcile_group(
                tables[name],
                portfolio,
            )

        critical = sum(
            row["Customers"]
            for row in tables["retention"]
            if row["RetentionPriority"]
            == "Critical Retention"
        )

        require(
            critical
            == portfolio["CriticalRetentionCustomers"],
            "Critical retention reconciliation failed",
        )

        return {
            "metadata": build_metadata(intelligence),
            "summary": portfolio,
            "segments": tables["segments"],
            "clusters": tables["clusters"],
            "retention": tables["retention"],
            "value": tables["value"],
        }

    except CustomerDataError:
        raise

    except Exception as exc:

        raise CustomerDataError(
            "Customer intelligence data unavailable "
            "or invalid"
        ) from exc


def get_customer_summary():

    data = load_customer_intelligence()

    return {
        "metadata": data["metadata"],
        "summary": data["summary"],
    }


def get_customer_group(name):

    require(
        name in [
            "segments",
            "clusters",
            "retention",
            "value",
        ],
        "Unsupported customer group",
    )

    data = load_customer_intelligence()

    records = data[name]

    return {
        "metadata": data["metadata"],
        "count": len(records),
        "records": records,
    }


def get_customer_intelligence():

    return load_customer_intelligence()