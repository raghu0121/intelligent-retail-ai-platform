
"""Aggregate merchandise transactions into demand time series."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data
from src.demand.demand_preparation import prepare_demand_data


DAILY_COLUMNS = [
    "StockCode",
    "DemandDate",
    "DemandQuantity",
    "Revenue",
    "TransactionCount",
    "OrderCount",
]

WEEKLY_COLUMNS = [
    "StockCode",
    "WeekStart",
    "DemandQuantity",
    "Revenue",
    "TransactionCount",
    "OrderCount",
]


def aggregate_daily_demand(demand):
    """Aggregate transactions by product and calendar date."""

    daily = (
        demand.groupby(
            ["StockCode", "DemandDate"],
            as_index=False,
        )
        .agg(
            DemandQuantity=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "size"),
            OrderCount=("Invoice", "nunique"),
        )
        .sort_values(
            ["StockCode", "DemandDate"]
        )
        .reset_index(drop=True)
    )

    return daily[DAILY_COLUMNS]


def aggregate_weekly_demand(demand):
    """Aggregate transactions into Monday-Sunday weeks."""

    weekly_input = demand.assign(
        WeekStart=(
            demand["DemandDate"]
            - pd.to_timedelta(
                demand["DemandDate"].dt.day_of_week,
                unit="D",
            )
        )
    )

    weekly = (
        weekly_input.groupby(
            ["StockCode", "WeekStart"],
            as_index=False,
        )
        .agg(
            DemandQuantity=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            TransactionCount=("Invoice", "size"),
            OrderCount=("Invoice", "nunique"),
        )
        .sort_values(
            ["StockCode", "WeekStart"]
        )
        .reset_index(drop=True)
    )

    return weekly[WEEKLY_COLUMNS]


def summarize_aggregation(data, date_column):
    """Summarize an aggregated demand dataset."""

    summary = {
        "Observations": len(data),
        "UniqueStockCodes": data["StockCode"].nunique(),
        "ObservedPeriods": data[date_column].nunique(),
        "FirstPeriod": data[date_column].min(),
        "LastPeriod": data[date_column].max(),
        "TotalDemandQuantity": data["DemandQuantity"].sum(),
        "TotalRevenue": data["Revenue"].sum(),
        "TotalTransactions": data["TransactionCount"].sum(),
        "AverageDemandPerObservation": (
            data["DemandQuantity"].mean()
        ),
        "MedianDemandPerObservation": (
            data["DemandQuantity"].median()
        ),
        "MaximumDemandPerObservation": (
            data["DemandQuantity"].max()
        ),
        "MemoryUsageMiB": (
            data.memory_usage(deep=True).sum()
            / (1024 ** 2)
        ),
    }

    return summary


def validate_aggregations(demand, daily, weekly):
    """Validate aggregation structure and reconciliation."""

    total_quantity = demand["Quantity"].sum()
    total_revenue = demand["Revenue"].sum()
    total_transactions = len(demand)

    original_codes = set(demand["StockCode"])

    checks = {
        "Daily dataset not empty":
            not daily.empty,

        "Weekly dataset not empty":
            not weekly.empty,

        "Daily column structure":
            list(daily.columns) == DAILY_COLUMNS,

        "Weekly column structure":
            list(weekly.columns) == WEEKLY_COLUMNS,

        "Daily keys are unique":
            not daily.duplicated(
                ["StockCode", "DemandDate"]
            ).any(),

        "Weekly keys are unique":
            not weekly.duplicated(
                ["StockCode", "WeekStart"]
            ).any(),

        "Daily dataset has no missing values":
            not daily.isna().any().any(),

        "Weekly dataset has no missing values":
            not weekly.isna().any().any(),

        "Daily stock codes preserved":
            set(daily["StockCode"]) == original_codes,

        "Weekly stock codes preserved":
            set(weekly["StockCode"]) == original_codes,

        "Daily quantity reconciliation":
            daily["DemandQuantity"].sum()
            == total_quantity,

        "Weekly quantity reconciliation":
            weekly["DemandQuantity"].sum()
            == total_quantity,

        "Daily revenue reconciliation":
            np.isclose(
                daily["Revenue"].sum(),
                total_revenue,
                rtol=0,
                atol=1e-6,
            ),

        "Weekly revenue reconciliation":
            np.isclose(
                weekly["Revenue"].sum(),
                total_revenue,
                rtol=0,
                atol=1e-6,
            ),

        "Daily transaction reconciliation":
            daily["TransactionCount"].sum()
            == total_transactions,

        "Weekly transaction reconciliation":
            weekly["TransactionCount"].sum()
            == total_transactions,

        "Daily demand is positive":
            daily["DemandQuantity"].gt(0).all(),

        "Weekly demand is positive":
            weekly["DemandQuantity"].gt(0).all(),

        "Daily quantities are integers":
            pd.api.types.is_integer_dtype(
                daily["DemandQuantity"]
            ),

        "Weekly quantities are integers":
            pd.api.types.is_integer_dtype(
                weekly["DemandQuantity"]
            ),

        "Daily order counts are valid":
            (
                daily["OrderCount"].gt(0)
                & daily["OrderCount"].le(
                    daily["TransactionCount"]
                )
            ).all(),

        "Weekly order counts are valid":
            (
                weekly["OrderCount"].gt(0)
                & weekly["OrderCount"].le(
                    weekly["TransactionCount"]
                )
            ).all(),

        "All weekly periods start on Monday":
            weekly["WeekStart"].dt.day_of_week.eq(0).all(),

        "Daily observations do not exceed transactions":
            len(daily) <= total_transactions,

        "Weekly observations do not exceed daily observations":
            len(weekly) <= len(daily),
    }

    # Independently reconcile daily and weekly quantities.
    daily_weekly = (
        daily.assign(
            WeekStart=(
                daily["DemandDate"]
                - pd.to_timedelta(
                    daily["DemandDate"].dt.day_of_week,
                    unit="D",
                )
            )
        )
        .groupby(["StockCode", "WeekStart"])[
            "DemandQuantity"
        ]
        .sum()
        .sort_index()
    )

    direct_weekly = (
        weekly.set_index(
            ["StockCode", "WeekStart"]
        )["DemandQuantity"]
        .sort_index()
    )

    checks["Daily-to-weekly quantity consistency"] = (
        daily_weekly.equals(direct_weekly)
    )

    validation = pd.DataFrame(
        [
            {
                "Check": name,
                "Status": "PASSED" if passed else "FAILED",
            }
            for name, passed in checks.items()
        ]
    )

    print("\nAGGREGATION VALIDATION")
    print("-" * 70)
    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):
        raise AssertionError("Demand aggregation failed")

    return validation


def print_summary(title, summary):
    """Display summary statistics."""

    print(f"\n{title}")
    print("-" * 70)

    for name, value in summary.items():

        if isinstance(value, (float, np.floating)):
            print(f"{name}: {value:,.4f}")

        elif isinstance(value, (int, np.integer)):
            print(f"{name}: {value:,}")

        else:
            print(f"{name}: {value}")


def main():
    """Prepare and aggregate merchandise demand."""

    start_time = perf_counter()

    df = load_processed_data()

    demand = prepare_demand_data(df)

    daily = aggregate_daily_demand(demand)
    weekly = aggregate_weekly_demand(demand)

    print("\nDEMAND AGGREGATION STRUCTURE")
    print("-" * 70)

    print(f"Transaction-level shape: {demand.shape}")
    print(f"Daily demand shape: {daily.shape}")
    print(f"Weekly demand shape: {weekly.shape}")

    print_summary(
        "DAILY DEMAND SUMMARY",
        summarize_aggregation(daily, "DemandDate"),
    )

    print_summary(
        "WEEKLY DEMAND SUMMARY",
        summarize_aggregation(weekly, "WeekStart"),
    )

    example_code = "22423"

    print(f"\nDAILY DEMAND EXAMPLE: {example_code}")
    print("-" * 70)

    print(
        daily.loc[
            daily["StockCode"].eq(example_code)
        ].head(10).to_string(index=False)
    )

    print(f"\nWEEKLY DEMAND EXAMPLE: {example_code}")
    print("-" * 70)

    print(
        weekly.loc[
            weekly["StockCode"].eq(example_code)
        ].head(10).to_string(index=False)
    )

    validate_aggregations(demand, daily, weekly)

    elapsed = perf_counter() - start_time

    print(f"\nExecution time: {elapsed:.4f} seconds")

    print("\nDEMAND AGGREGATION COMPLETED")


if __name__ == "__main__":
    main()
