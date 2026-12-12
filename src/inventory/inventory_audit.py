
"""Independent audit of generated inventory artifacts."""

from pathlib import Path

import pandas as pd

from PIL import Image

from src.inventory.inventory_config import REPORT_DIR


def audit_inventory_reports():

    csv_files = sorted(
        REPORT_DIR.glob("*.csv")
    )

    png_files = sorted(
        (REPORT_DIR / "figures").glob("*.png")
    )

    validation_files = sorted(
        REPORT_DIR.glob("*validation.csv")
    )

    assert csv_files, "No CSV reports found."

    assert png_files, "No PNG figures found."

    assert validation_files, "No validation reports found."

    validation_rows = 0

    individual_trace_checks = 0

    for path in csv_files:

        data = pd.read_csv(path)

        assert not data.empty, (
            f"Empty report: {path.name}"
        )

    for path in validation_files:

        data = pd.read_csv(path)

        assert "Status" in data.columns, (
            f"Missing Status column: {path.name}"
        )

        assert data["Status"].eq("PASSED").all(), (
            f"Failed validation: {path.name}"
        )

        validation_rows += len(data)

        if "PassedExperiments" in data.columns:

            assert data["PassedExperiments"].eq(
                data["ExpectedExperiments"]
            ).all()

            individual_trace_checks += int(
                data["PassedExperiments"].sum()
            )

        print(
            f"PASSED: {path.name} "
            f"({len(data)} validation rows)"
        )

    for path in png_files:

        with Image.open(path) as image:

            image.verify()

        with Image.open(path) as image:

            image.load()

            assert image.width >= 800

            assert image.height >= 400

    policies = pd.read_csv(
        REPORT_DIR / "inventory_integrated_policies.csv",
        dtype={"StockCode": str},
    )

    simulations = pd.read_csv(
        REPORT_DIR
        / "inventory_simulation_product_metrics.csv",
        dtype={"StockCode": str},
    )

    assert policies["StockCode"].is_unique

    assert set(simulations["StockCode"]) == set(
        policies["StockCode"]
    )

    assert simulations.groupby(
        "StockCode"
    ).size().eq(4).all()

    assert not simulations.duplicated([
        "StockCode",
        "Policy",
    ]).any()

    assert simulations["SimulationDays"].eq(130).all()

    assert simulations["TotalDemandUnits"].eq(
        simulations["FulfilledUnits"]
        + simulations["LostSalesUnits"]
    ).all()

    assert simulations["EndingInventory"].eq(
        simulations["InitialInventory"]
        + simulations["ReceivedUnits"]
        - simulations["FulfilledUnits"]
    ).all()

    summary = {
        "CSVReports": len(csv_files),
        "PNGFigures": len(png_files),
        "ValidationReports": len(validation_files),
        "ValidationReportRows": validation_rows,
        "IndividualTraceChecks": individual_trace_checks,
        "EligibleProducts": len(policies),
        "SimulationExperiments": len(simulations),
        "SimulatedProductPolicyDays": int(
            simulations["SimulationDays"].sum()
        ),
    }

    print("\n" + "=" * 60)

    print("INDEPENDENT INVENTORY AUDIT")

    print("=" * 60)

    for name, value in summary.items():

        print(f"{name}: {value:,}")

    print("\nALL INVENTORY ARTIFACT CHECKS PASSED")

    return summary


if __name__ == "__main__":
    audit_inventory_reports()
