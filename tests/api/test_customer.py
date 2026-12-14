"""Integration tests for aggregate customer intelligence."""

import json

import pytest

from fastapi.testclient import TestClient

from src.api.main import create_app

from src.api.services import customer_service as service


client = TestClient(create_app())

PREFIX = "/api/v1/customers"


@pytest.mark.parametrize(
    "endpoint",
    [
        "summary",
        "segments",
        "clusters",
        "retention",
        "value",
        "intelligence",
    ],
)
def test_customer_endpoints(endpoint):

    response = client.get(
        f"{PREFIX}/{endpoint}"
    )

    assert response.status_code == 200


def test_customer_summary():

    response = client.get(
        f"{PREFIX}/summary"
    )

    summary = response.json()["summary"]

    assert summary["Customers"] == 3478

    assert summary["FlaggedCustomers"] == 2561

    assert summary[
        "CriticalRetentionCustomers"
    ] == 726


def test_customer_revenue():

    response = client.get(
        f"{PREFIX}/summary"
    )

    summary = response.json()["summary"]

    assert summary["HistoricalRevenue"] == (
        pytest.approx(5113244.833, abs=0.01)
    )

    assert summary["FlaggedHistoricalRevenue"] == (
        pytest.approx(1756590.822, abs=0.01)
    )


def test_customer_metadata():

    response = client.get(
        f"{PREFIX}/summary"
    )

    metadata = response.json()["metadata"]

    assert metadata["SnapshotDate"] == "2011-12-09"

    assert metadata["ObservationWindowDays"] == 180

    assert metadata["PredictionWindowDays"] == 90

    assert metadata["ClassificationThreshold"] == (
        pytest.approx(0.34)
    )

    assert metadata["Currency"] == "GBP"

    assert metadata["SnapshotType"] == "Historical"

    assert metadata["FutureOutcomesAvailable"] is False

    assert metadata["CustomerLevelDataPublic"] is False


@pytest.mark.parametrize(
    "endpoint,expected_count",
    [
        ("segments", 5),
        ("clusters", 2),
        ("retention", 5),
        ("value", 3),
    ],
)
def test_group_counts(
    endpoint,
    expected_count,
):

    response = client.get(
        f"{PREFIX}/{endpoint}"
    )

    data = response.json()

    assert data["count"] == expected_count

    assert len(data["records"]) == expected_count


@pytest.mark.parametrize(
    "endpoint",
    [
        "segments",
        "clusters",
        "retention",
        "value",
    ],
)
def test_group_customer_reconciliation(endpoint):

    response = client.get(
        f"{PREFIX}/{endpoint}"
    )

    records = response.json()["records"]

    assert sum(
        row["Customers"]
        for row in records
    ) == 3478

    assert sum(
        row["FlaggedCustomers"]
        for row in records
    ) == 2561


@pytest.mark.parametrize(
    "endpoint",
    [
        "segments",
        "clusters",
        "retention",
        "value",
    ],
)
def test_group_revenue_reconciliation(endpoint):

    response = client.get(
        f"{PREFIX}/{endpoint}"
    )

    records = response.json()["records"]

    assert sum(
        row["HistoricalRevenue"]
        for row in records
    ) == pytest.approx(
        5113244.833,
        abs=0.01,
    )


def test_critical_retention():

    response = client.get(
        f"{PREFIX}/retention"
    )

    records = response.json()["records"]

    critical = next(
        row
        for row in records
        if row["RetentionPriority"]
        == "Critical Retention"
    )

    assert critical["Customers"] == 726

    assert critical["FlaggedCustomers"] == 726


def test_unified_intelligence():

    response = client.get(
        f"{PREFIX}/intelligence"
    )

    data = response.json()

    assert data["summary"]["Customers"] == 3478

    assert len(data["segments"]) == 5

    assert len(data["clusters"]) == 2

    assert len(data["retention"]) == 5

    assert len(data["value"]) == 3


def test_no_customer_identifiers():

    response = client.get(
        f"{PREFIX}/intelligence"
    )

    data = response.json()

    forbidden = {
        "customerid",
        "customeridentifier",
        "customerkey",
    }

    def inspect_keys(value):

        if isinstance(value, dict):

            for key, item in value.items():

                normalized = (
                    key.lower()
                    .replace(" ", "")
                    .replace("_", "")
                )

                assert normalized not in forbidden

                inspect_keys(item)

        elif isinstance(value, list):

            for item in value:

                inspect_keys(item)

    inspect_keys(data)


def test_private_table_not_allowed():

    _, integration = service.load_manifests()

    with pytest.raises(service.CustomerDataError):

        service.load_aggregate(
            "fact_customer_intelligence",
            integration,
        )


def test_private_endpoint_not_available():

    response = client.get(
        f"{PREFIX}/fact_customer_intelligence"
    )

    assert response.status_code == 404


def test_missing_manifest(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        service,
        "INTELLIGENCE_MANIFEST",
        tmp_path / "missing.json",
    )

    response = client.get(
        f"{PREFIX}/summary"
    )

    assert response.status_code == 503


def test_missing_aggregate(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        service,
        "CUSTOMER_INTEGRATION_DIR",
        tmp_path,
    )

    response = client.get(
        f"{PREFIX}/summary"
    )

    assert response.status_code == 503


def test_corrupted_aggregate(
    monkeypatch,
    tmp_path,
):

    filename = "agg_customer_portfolio.csv"

    original = (
        service.CUSTOMER_INTEGRATION_DIR
        / filename
    )

    corrupted = tmp_path / filename

    corrupted.write_bytes(
        original.read_bytes()
        + b"\ncorrupted"
    )

    monkeypatch.setattr(
        service,
        "CUSTOMER_INTEGRATION_DIR",
        tmp_path,
    )

    response = client.get(
        f"{PREFIX}/summary"
    )

    assert response.status_code == 503


def test_manifest_source_mismatch(
    monkeypatch,
    tmp_path,
):

    manifest = json.loads(
        service.INTEGRATION_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    manifest["source_sha256"] = "invalid"

    path = tmp_path / "integration.json"

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "INTEGRATION_MANIFEST",
        path,
    )

    response = client.get(
        f"{PREFIX}/summary"
    )

    assert response.status_code == 503


def test_openapi_registration():

    response = client.get("/openapi.json")

    paths = response.json()["paths"]

    for endpoint in [
        "summary",
        "segments",
        "clusters",
        "retention",
        "value",
        "intelligence",
    ]:

        assert f"{PREFIX}/{endpoint}" in paths