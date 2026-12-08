
"""Prepare merchandise transactions for demand forecasting."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data
from src.demand.merchandise_classifier import (
    get_merchandise_transactions,
)


DEMAND_COLUMNS = [
    "Invoice",
    "StockCode",
    "InvoiceDate",
    "DemandDate",
    "Quantity",
    "Price",
    "Revenue",
    "Country",
]

REQUIRED_COLUMNS = [
    column
    for column in DEMAND_COLUMNS
    if column != "DemandDate"
]


def prepare_demand_data(df):
    """Create a chronological merchandise demand dataset."""

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Reuse the existing merchandise classifier.
    merchandise = get_merchandise_transactions(df)

    # Retain only columns required for demand analysis.
    demand = merchandise[REQUIRED_COLUMNS].copy()

    # Ensure that transaction timestamps are valid.
    demand["InvoiceDate"] = pd.to_datetime(
        demand["InvoiceDate"],
        errors="raise",
    )

    # Convert timestamps into calendar dates.
    demand["DemandDate"] = (
        demand["InvoiceDate"].dt.normalize()
    )

    # Establish a consistent chronological order.
    demand = (
        demand[DEMAND_COLUMNS]
        .sort_values(
            ["InvoiceDate", "StockCode", "Invoice"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    return demand


def summarize_demand_data(demand):
    """Calculate demand dataset characteristics."""

    first_date = demand["DemandDate"].min()
    last_date = demand["DemandDate"].max()

    calendar_days = (last_date - first_date).days + 1
    active_days = demand["DemandDate"].nunique()

    summary = {
        "Transactions": len(demand),
        "UniqueStockCodes": demand["StockCode"].nunique(),
        "UniqueInvoices": demand["Invoice"].nunique(),
        "UniqueCountries": demand["Country"].nunique(),
        "TotalQuantity": demand["Quantity"].sum(),
        "TotalRevenue": demand["Revenue"].sum(),
        "FirstDemandDate": first_date,
        "LastDemandDate": last_date,
        "CalendarDays": calendar_days,
        "ActiveDemandDays": active_days,
        "DaysWithoutRecordedDemand": (
            calendar_days - active_days
        ),
        "AverageQuantityPerTransaction": (
            demand["Quantity"].mean()
        ),
        "AverageDailyQuantity": (
            demand["Quantity"].sum() / calendar_days
        ),
        "MemoryUsageMiB": (
            demand.memory_usage(deep=True).sum()
            / (1024 ** 2)
        ),
    }

    return summary


def validate_demand_data(demand):
    """Validate forecasting dataset structure and values."""

    checks = {
        "Dataset is not empty":
            not demand.empty,

        "Expected column structure":
            list(demand.columns) == DEMAND_COLUMNS,

        "No missing required values":
            not demand.isna().any().any(),

        "Positive quantities":
            demand["Quantity"].gt(0).all(),

        "Integer quantities":
            pd.api.types.is_integer_dtype(
                demand["Quantity"]
            ),

        "Positive prices":
            demand["Price"].gt(0).all(),

        "Positive revenue":
            demand["Revenue"].gt(0).all(),

        "Valid transaction datetime":
            pd.api.types.is_datetime64_any_dtype(
                demand["InvoiceDate"]
            ),

        "Valid demand datetime":
            pd.api.types.is_datetime64_any_dtype(
                demand["DemandDate"]
            ),

        "Demand dates normalized":
            demand["DemandDate"].eq(
                demand["InvoiceDate"].dt.normalize()
            ).all(),

        "Chronological ordering":
            demand["InvoiceDate"].is_monotonic_increasing,

        "No cancellation invoices":
            not demand["Invoice"]
            .astype("string")
            .str.upper()
            .str.startswith("C", na=False)
            .any(),

        "Revenue calculation consistent":
            np.allclose(
                demand["Revenue"],
                demand["Quantity"] * demand["Price"],
                rtol=0,
                atol=1e-6,
            ),

        "Continuous dataframe index":
            demand.index.equals(
                pd.RangeIndex(len(demand))
            ),

        "No empty stock codes":
            demand["StockCode"]
            .astype("string")
            .str.strip()
            .ne("")
            .all(),
    }

    validation = pd.DataFrame(
        [
            {
                "Check": name,
                "Status": "PASSED" if passed else "FAILED",
            }
            for name, passed in checks.items()
        ]
    )

    print("\nDEMAND DATASET VALIDATION")
    print("-" * 70)
    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):
        raise AssertionError(
            "Demand dataset validation failed"
        )

    return validation


def main():
    """Prepare and inspect the demand forecasting dataset."""

    start_time = perf_counter()

    df = load_processed_data()

    demand = prepare_demand_data(df)

    print("\nDEMAND DATASET STRUCTURE")
    print("-" * 70)

    print(f"Original shape: {df.shape}")
    print(f"Demand dataset shape: {demand.shape}")

    print("\nColumn data types:")
    print(demand.dtypes.to_string())

    print("\nFirst five chronological transactions:")
    print(demand.head().to_string(index=False))

    summary = summarize_demand_data(demand)

    print("\nDEMAND DATASET SUMMARY")
    print("-" * 70)

    for name, value in summary.items():

        if isinstance(value, (float, np.floating)):
            print(f"{name}: {value:,.4f}")

        elif isinstance(value, (int, np.integer)):
            print(f"{name}: {value:,}")

        else:
            print(f"{name}: {value}")

    validate_demand_data(demand)

    elapsed = perf_counter() - start_time

    print(f"\nExecution time: {elapsed:.4f} seconds")

    print("\nDEMAND DATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    main()

