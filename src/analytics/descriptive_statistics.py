
from pathlib import Path

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "sales_analytics"


def calculate_descriptive_statistics(df):

    print("\n" + "=" * 65)
    print("RETAIL SALES - DESCRIPTIVE STATISTICS")
    print("=" * 65)

    identified = df[df["Customer ID"].notna()]

    total_revenue = df["Revenue"].sum()
    total_orders = df["Invoice"].nunique()

    statistics = {
        "TransactionRecords": len(df),
        "UniqueInvoices": total_orders,
        "UniqueProducts": df["StockCode"].nunique(),
        "UniqueCustomers": identified["Customer ID"].nunique(),
        "UniqueCountries": df["Country"].nunique(),
        "TotalQuantitySold": df["Quantity"].sum(),
        "TotalRevenue": total_revenue,
        "AverageOrderValue": total_revenue / total_orders,
        "AverageTransactionRevenue": df["Revenue"].mean(),
        "MedianTransactionRevenue": df["Revenue"].median(),
        "AverageUnitPrice": df["Price"].mean(),
        "MedianUnitPrice": df["Price"].median(),
        "IdentifiedTransactions": len(identified),
        "UnidentifiedTransactions": df["Customer ID"].isna().sum(),
        "IdentifiedCustomerRevenue": identified["Revenue"].sum(),
        "UnidentifiedCustomerRevenue": (
            df.loc[df["Customer ID"].isna(), "Revenue"].sum()
        ),
        "StartDate": df["InvoiceDate"].min(),
        "EndDate": df["InvoiceDate"].max(),
    }

    summary = pd.DataFrame(
        list(statistics.items()),
        columns=["Metric", "Value"]
    )

    print("\nBUSINESS SUMMARY")
    print("-" * 65)
    print(summary.to_string(index=False))

    return summary


def calculate_numeric_statistics(df):

    columns = ["Quantity", "Price", "Revenue"]

    statistics = df[columns].describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T

    statistics["variance"] = df[columns].var()
    statistics["skewness"] = df[columns].skew()
    statistics["kurtosis"] = df[columns].kurt()
    statistics["missing_values"] = df[columns].isna().sum()

    statistics.index.name = "Feature"

    print("\nNUMERICAL DESCRIPTIVE STATISTICS")
    print("-" * 65)
    print(statistics.round(4).to_string())

    return statistics


def calculate_order_statistics(df):

    orders = (
        df.groupby("Invoice")
        .agg(
            OrderRevenue=("Revenue", "sum"),
            OrderQuantity=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique"),
            TransactionLines=("StockCode", "size"),
        )
        .reset_index()
    )

    statistics = orders.drop(columns="Invoice").describe().T
    statistics.index.name = "Feature"

    print("\nORDER-LEVEL STATISTICS")
    print("-" * 65)
    print(statistics.round(4).to_string())

    return orders, statistics


def validate_statistics(df, summary, numeric_stats, orders):

    checks = {
        "Dataset is not empty": len(df) > 0,
        "Expected transaction count": len(df) == 1007913,
        "Expected dataset columns": df.shape[1] == 9,
        "Revenue is positive": df["Revenue"].gt(0).all(),
        "Quantity is positive": df["Quantity"].gt(0).all(),
        "Price is positive": df["Price"].gt(0).all(),
        "Revenue values are finite": np.isfinite(df["Revenue"]).all(),
        "Revenue calculation is correct": np.allclose(
            df["Revenue"],
            df["Quantity"] * df["Price"],
            rtol=0,
            atol=1e-8,
        ),
        "Correct order count": len(orders) == df["Invoice"].nunique(),
        "Order revenue reconciliation": np.isclose(
            orders["OrderRevenue"].sum(),
            df["Revenue"].sum(),
            rtol=0,
            atol=1e-6,
        ),
        "Order quantity reconciliation": (
            orders["OrderQuantity"].sum() == df["Quantity"].sum()
        ),
        "Transaction count reconciliation": (
            orders["TransactionLines"].sum() == len(df)
        ),
        "Correct numerical feature count": len(numeric_stats) == 3,
        "Unique summary metrics": summary["Metric"].is_unique,
        "No missing numerical statistics": (
            numeric_stats.notna().all().all()
        ),
    }

    results = pd.DataFrame(
        [
            {
                "Check": name,
                "Status": "PASSED" if result else "FAILED"
            }
            for name, result in checks.items()
        ]
    )

    print("\nVALIDATION RESULTS")
    print("-" * 65)
    print(results.to_string(index=False))

    passed = results["Status"].eq("PASSED").sum()

    print(f"\nValidation checks passed: {passed}/{len(results)}")

    if passed != len(results):
        raise ValueError("Descriptive statistics validation failed.")

    return results


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_processed_data()

    summary = calculate_descriptive_statistics(df)
    numeric_stats = calculate_numeric_statistics(df)
    orders, order_stats = calculate_order_statistics(df)

    validation = validate_statistics(
        df,
        summary,
        numeric_stats,
        orders,
    )

    summary.to_csv(
        REPORT_DIR / "business_summary.csv",
        index=False,
    )

    numeric_stats.to_csv(
        REPORT_DIR / "numerical_statistics.csv"
    )

    order_stats.to_csv(
        REPORT_DIR / "order_statistics.csv"
    )

    validation.to_csv(
        REPORT_DIR / "descriptive_statistics_validation.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("DESCRIPTIVE STATISTICS COMPLETED")
    print("=" * 65)

    print("CSV reports generated: 4")
    print(f"Report directory: {REPORT_DIR}")


if __name__ == "__main__":
    main()
