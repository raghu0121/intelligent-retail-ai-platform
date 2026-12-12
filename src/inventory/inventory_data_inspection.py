
"""Assess retail dataset suitability for inventory intelligence."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.demand.merchandise_classifier import (
    get_merchandise_transactions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "inventory"

REQUIRED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Revenue",
    "Country",
]


def prepare_inventory_transactions(data):
    """Extract eligible merchandise sales transactions."""

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    merchandise = get_merchandise_transactions(data)

    result = merchandise[REQUIRED_COLUMNS].copy()

    result["StockCode"] = (
        result["StockCode"].astype(str)
    )

    result["InvoiceDate"] = pd.to_datetime(
        result["InvoiceDate"]
    )

    result["DemandDate"] = (
        result["InvoiceDate"].dt.normalize()
    )

    if result.empty:
        raise ValueError(
            "No eligible merchandise transactions."
        )

    return result


def summarize_inventory_data(data):
    """Summarize observed sales information."""

    records = [
        ("EligibleTransactions", len(data)),
        ("UniqueProducts", data["StockCode"].nunique()),
        ("UniqueInvoices", data["Invoice"].nunique()),
        ("Countries", data["Country"].nunique()),
        ("TotalUnitsSold", data["Quantity"].sum()),
        ("TotalSalesRevenue", data["Revenue"].sum()),
        ("FirstTransaction", data["InvoiceDate"].min()),
        ("LastTransaction", data["InvoiceDate"].max()),
        ("RecordedSalesDays", data["DemandDate"].nunique()),
    ]

    return pd.DataFrame(
        records,
        columns=["Metric", "Value"],
    )


def create_product_profiles(data):
    """Build historical product-level sales profiles."""

    profiles = (
        data.groupby("StockCode", sort=True)
        .agg(
            TotalUnitsSold=("Quantity", "sum"),
            TotalSalesRevenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "size"),
            UniqueOrders=("Invoice", "nunique"),
            ActiveSalesDays=("DemandDate", "nunique"),
            FirstSaleDate=("DemandDate", "min"),
            LastSaleDate=("DemandDate", "max"),
            MinimumSellingPrice=("Price", "min"),
            MaximumSellingPrice=("Price", "max"),
            MeanTransactionPrice=("Price", "mean"),
        )
        .reset_index()
    )

    profiles["ObservedLifetimeDays"] = (
        profiles["LastSaleDate"]
        - profiles["FirstSaleDate"]
    ).dt.days + 1

    profiles["WeightedSellingPrice"] = (
        profiles["TotalSalesRevenue"]
        / profiles["TotalUnitsSold"]
    )

    profiles["SalesDayFrequency"] = (
        profiles["ActiveSalesDays"]
        / profiles["ObservedLifetimeDays"]
    )

    profiles["MeanUnitsPerObservedLifetimeDay"] = (
        profiles["TotalUnitsSold"]
        / profiles["ObservedLifetimeDays"]
    )

    profiles["RevenueSharePct"] = (
        profiles["TotalSalesRevenue"]
        / profiles["TotalSalesRevenue"].sum()
        * 100
    )

    profiles = profiles.sort_values(
        ["TotalSalesRevenue", "StockCode"],
        ascending=[False, True],
    ).reset_index(drop=True)

    return profiles


def create_data_availability_report():
    """Distinguish observed data from missing inventory inputs."""

    records = [
        (
            "ProductIdentifier",
            "Observed",
            "StockCode",
            "Product-level inventory analysis",
        ),
        (
            "TransactionDate",
            "Observed",
            "InvoiceDate",
            "Historical sales timing",
        ),
        (
            "SalesQuantity",
            "Observed",
            "Quantity",
            "Recorded sales demand proxy",
        ),
        (
            "SellingPrice",
            "Observed",
            "Price",
            "Revenue and economic importance",
        ),
        (
            "SalesRevenue",
            "Derived",
            "Quantity multiplied by Price",
            "Revenue-based segmentation",
        ),
        (
            "DemandForecast",
            "ModelEstimated",
            "Existing forecasting pipeline",
            "Expected future recorded sales",
        ),
        (
            "DemandVariability",
            "Derived",
            "Regularized historical sales",
            "Inventory uncertainty analysis",
        ),
        (
            "CurrentStock",
            "Unavailable",
            "Not present",
            "Requires scenario input",
        ),
        (
            "InventoryPosition",
            "Unavailable",
            "Not present",
            "Requires scenario input",
        ),
        (
            "SupplierLeadTime",
            "Unavailable",
            "Not present",
            "Requires scenario assumption",
        ),
        (
            "ProcurementUnitCost",
            "Unavailable",
            "Not present",
            "Requires scenario assumption",
        ),
        (
            "OrderingCost",
            "Unavailable",
            "Not present",
            "Requires scenario assumption",
        ),
        (
            "HoldingCost",
            "Unavailable",
            "Not present",
            "Requires scenario assumption",
        ),
        (
            "TargetServiceLevel",
            "Unavailable",
            "Not present",
            "Requires policy assumption",
        ),
        (
            "HistoricalStockouts",
            "Unavailable",
            "Not present",
            "Cannot measure actual stockout rates",
        ),
        (
            "UnfulfilledDemand",
            "Unavailable",
            "Not present",
            "Cannot estimate actual lost sales directly",
        ),
        (
            "SupplierReliability",
            "Unavailable",
            "Not present",
            "Requires scenario assumption",
        ),
        (
            "MinimumOrderQuantity",
            "Unavailable",
            "Not present",
            "Requires scenario input",
        ),
    ]

    return pd.DataFrame(
        records,
        columns=[
            "InventoryVariable",
            "Availability",
            "Source",
            "IntendedUse",
        ],
    )


def validate_inventory_data(
    data,
    profiles,
    availability,
):
    """Validate inventory preparation and reconciliation."""

    checks = {
        "TransactionsNotEmpty":
            not data.empty,

        "RequiredColumnsPresent":
            set(REQUIRED_COLUMNS).issubset(data.columns),

        "NoMissingStockCodes":
            data["StockCode"].notna().all(),

        "PositiveQuantities":
            data["Quantity"].gt(0).all(),

        "PositiveSellingPrices":
            data["Price"].gt(0).all(),

        "PositiveRevenue":
            data["Revenue"].gt(0).all(),

        "ValidTransactionDates":
            data["InvoiceDate"].notna().all(),

        "ValidDemandDates":
            data["DemandDate"].notna().all(),

        "DemandDatesNormalized":
            data["DemandDate"].eq(
                data["DemandDate"].dt.normalize()
            ).all(),

        "RevenueCalculationCorrect":
            np.allclose(
                data["Revenue"],
                data["Quantity"] * data["Price"],
            ),

        "ProfilesNotEmpty":
            not profiles.empty,

        "UniqueProductProfiles":
            profiles["StockCode"].is_unique,

        "ProductCountReconciled":
            len(profiles) == data["StockCode"].nunique(),

        "QuantityReconciled":
            profiles["TotalUnitsSold"].sum()
            == data["Quantity"].sum(),

        "RevenueReconciled":
            np.isclose(
                profiles["TotalSalesRevenue"].sum(),
                data["Revenue"].sum(),
            ),

        "TransactionCountReconciled":
            profiles["TransactionCount"].sum()
            == len(data),

        "RevenueShareReconciled":
            np.isclose(
                profiles["RevenueSharePct"].sum(),
                100.0,
            ),

        "PositiveObservedLifetime":
            profiles["ObservedLifetimeDays"].gt(0).all(),

        "ValidProductDateOrder":
            profiles["FirstSaleDate"].le(
                profiles["LastSaleDate"]
            ).all(),

        "ValidSalesDayFrequency":
            profiles["SalesDayFrequency"].between(
                0, 1
            ).all(),

        "PositiveWeightedSellingPrice":
            profiles["WeightedSellingPrice"].gt(0).all(),

        "WeightedPriceWithinObservedRange":
            (
                profiles["WeightedSellingPrice"].ge(
                    profiles["MinimumSellingPrice"] - 1e-8
                )
                & profiles["WeightedSellingPrice"].le(
                    profiles["MaximumSellingPrice"] + 1e-8
                )
            ).all(),

        "UniqueAvailabilityVariables":
            availability["InventoryVariable"].is_unique,

        "InventoryPositionMarkedUnavailable":
            availability.loc[
                availability["InventoryVariable"].eq(
                    "InventoryPosition"
                ),
                "Availability",
            ].eq("Unavailable").all(),

        "ProcurementCostMarkedUnavailable":
            availability.loc[
                availability["InventoryVariable"].eq(
                    "ProcurementUnitCost"
                ),
                "Availability",
            ].eq("Unavailable").all(),

        "StockoutsMarkedUnavailable":
            availability.loc[
                availability["InventoryVariable"].eq(
                    "HistoricalStockouts"
                ),
                "Availability",
            ].eq("Unavailable").all(),
    }

    results = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    failed = results.loc[
        results["Status"].eq("FAILED")
    ]

    if not failed.empty:
        raise AssertionError(
            failed.to_string(index=False)
        )

    return results


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("INVENTORY INTELLIGENCE - DATASET INSPECTION")
    print("=" * 70)

    print("\nLoading cleaned retail data...")

    raw = load_processed_data()

    print("Cleaned transactions:", len(raw))

    print("\nExtracting merchandise transactions...")

    data = prepare_inventory_transactions(raw)

    summary = summarize_inventory_data(data)

    profiles = create_product_profiles(data)

    availability = create_data_availability_report()

    checks = validate_inventory_data(
        data,
        profiles,
        availability,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = {
        "inventory_dataset_summary.csv": summary,

        "inventory_product_profiles.csv": profiles,

        "inventory_data_availability.csv": availability,

        "inventory_data_validation.csv": checks,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        print("Saved:", filename)

    print("\nDATASET SUMMARY")

    print(summary.to_string(index=False))

    print("\nTOP 10 PRODUCTS BY SALES REVENUE")

    print(
        profiles[
            [
                "StockCode",
                "TotalUnitsSold",
                "TotalSalesRevenue",
                "WeightedSellingPrice",
                "ActiveSalesDays",
            ]
        ].head(10).round(2).to_string(index=False)
    )

    print("\nINVENTORY DATA AVAILABILITY")

    print(
        availability["Availability"]
        .value_counts()
        .to_string()
    )

    print("\nVALIDATION RESULTS")

    print(checks.to_string(index=False))

    print("\nValidation checks passed:", len(checks))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nINVENTORY DATASET INSPECTION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
