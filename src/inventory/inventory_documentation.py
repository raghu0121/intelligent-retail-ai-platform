
"""Generate inventory documentation from verified reports."""

from pathlib import Path

import pandas as pd

from src.inventory.inventory_config import REPORT_DIR

from src.inventory.inventory_audit import (
    audit_inventory_reports,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCS_DIR = PROJECT_ROOT / "docs" / "inventory"


def main():

    audit = audit_inventory_reports()

    summary = pd.read_csv(
        REPORT_DIR
        / "inventory_simulation_policy_summary.csv"
    )

    comparison = pd.read_csv(
        REPORT_DIR
        / "inventory_simulation_policy_comparison.csv"
    )

    lines = [
        "# Inventory Simulation Results",
        "",
        "## Evaluation period",
        "",
        "1 August 2011 to 8 December 2011.",
        "",
        "Results represent hypothetical inventory "
        "performance using historical recorded sales.",
        "",
        "## Verified implementation artifacts",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]

    for name, value in audit.items():

        lines.append(
            f"| {name} | {value:,} |"
        )

    lines.extend([
        "",
        "## Inventory policy performance",
        "",
        "| Policy | Fill rate (%) | Lost sales units | "
        "Orders placed | Relevant cost (GBP) |",
        "|---|---:|---:|---:|---:|",
    ])

    for row in summary.itertuples(index=False):

        lines.append(
            f"| {row.Policy} "
            f"| {row.FillRatePct:.4f} "
            f"| {row.LostSalesUnits:,.0f} "
            f"| {row.OrdersPlaced:,.0f} "
            f"| {row.TotalRelevantInventoryCost:,.2f} |"
        )

    lines.extend([
        "",
        "## Comparison with default policy",
        "",
        "| Policy | Fill rate change (pp) | "
        "Lost sales change | Relevant cost change (%) |",
        "|---|---:|---:|---:|",
    ])

    for row in comparison.itertuples(index=False):

        lines.append(
            f"| {row.Policy} "
            f"| {row.FillRateChangePP:.4f} "
            f"| {row.LostSalesChangeUnits:,.0f} "
            f"| {row.RelevantCostChangePct:.4f} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "These experiments illustrate the trade-off "
        "between inventory availability and relevant "
        "inventory costs.",
        "",
        "No policy is declared globally optimal.",
        "",
        "Actual inventory balances, supplier lead times "
        "and procurement costs were unavailable.",
        "",
        "Selecting a policy using these retrospective "
        "results requires additional unseen data for "
        "independent validation.",
        "",
    ])

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = DOCS_DIR / "SIMULATION_RESULTS.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nDocumentation generated:", path)


if __name__ == "__main__":
    main()
