"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Purchase Interval Analysis

Purpose:
    Analyze customer purchasing intervals and inactivity
    to support a data-driven churn definition.
"""

import pandas as pd

from src.etl.data_storage import load_processed_data


def analyze_purchase_intervals(df):

    print("\n" + "=" * 60)
    print("CUSTOMER PURCHASE INTERVAL ANALYSIS")
    print("=" * 60)

    # Retain identified customers
    customer_df = df.dropna(
        subset=["Customer ID", "InvoiceDate"]
    ).copy()

    # Convert transaction timestamps into calendar dates
    customer_df["PurchaseDate"] = (
        customer_df["InvoiceDate"].dt.normalize()
    )

    # One purchasing event per customer per day
    purchases = (
        customer_df[
            ["Customer ID", "PurchaseDate"]
        ]
        .drop_duplicates()
        .sort_values(["Customer ID", "PurchaseDate"])
        .reset_index(drop=True)
    )

    print("\n1. PURCHASE EVENTS")
    print("-" * 60)

    print(f"Customer transactions: {len(customer_df):,}")
    print(f"Unique customer purchase days: {len(purchases):,}")
    print(f"Unique customers: {purchases['Customer ID'].nunique():,}")

    # Calculate days between consecutive purchases
    purchases["PurchaseInterval"] = (
        purchases.groupby("Customer ID")["PurchaseDate"]
        .diff()
        .dt.days
    )

    intervals = purchases["PurchaseInterval"].dropna()

    print("\n2. PURCHASE INTERVAL STATISTICS")
    print("-" * 60)

    print(f"Valid purchase intervals: {len(intervals):,}")
    print(f"Average interval: {intervals.mean():.2f} days")
    print(f"Median interval: {intervals.median():.2f} days")
    print(f"Minimum interval: {intervals.min():.0f} days")
    print(f"Maximum interval: {intervals.max():.0f} days")
    print(f"Standard deviation: {intervals.std():.2f} days")

    print("\n3. PURCHASE INTERVAL PERCENTILES")
    print("-" * 60)

    percentiles = [
        0.25,
        0.50,
        0.75,
        0.80,
        0.90,
        0.95,
        0.99
    ]

    for percentile in percentiles:

        value = intervals.quantile(percentile)

        print(
            f"{percentile * 100:.0f}th percentile: "
            f"{value:.2f} days"
        )

    print("\n4. PURCHASE INTERVAL DISTRIBUTION")
    print("-" * 60)

    bins = [0, 7, 14, 30, 60, 90, 120, 180, float("inf")]

    labels = [
        "1-7 days",
        "8-14 days",
        "15-30 days",
        "31-60 days",
        "61-90 days",
        "91-120 days",
        "121-180 days",
        "Above 180 days"
    ]

    interval_groups = pd.cut(
        intervals,
        bins=bins,
        labels=labels
    )

    distribution = interval_groups.value_counts(
        sort=False
    )

    for category, count in distribution.items():

        percentage = count / len(intervals) * 100

        print(
            f"{str(category):<20}"
            f"{count:>8,} intervals "
            f"({percentage:>6.2f}%)"
        )

    print("\n5. CUSTOMER INACTIVITY ANALYSIS")
    print("-" * 60)

    reference_date = (
        df["InvoiceDate"].max().normalize()
        + pd.Timedelta(days=1)
    )

    last_purchase = (
        purchases.groupby("Customer ID")["PurchaseDate"]
        .max()
    )

    inactivity = (
        reference_date - last_purchase
    ).dt.days

    print(f"Reference date: {reference_date.date()}")
    print(f"Average inactivity: {inactivity.mean():.2f} days")
    print(f"Median inactivity: {inactivity.median():.2f} days")

    print("\n6. CANDIDATE INACTIVITY THRESHOLDS")
    print("-" * 60)

    thresholds = [30, 60, 90, 120, 180]

    for threshold in thresholds:

        inactive_count = (
            inactivity >= threshold
        ).sum()

        inactive_percentage = (
            inactive_count / len(inactivity) * 100
        )

        observed_return_percentage = (
            intervals <= threshold
        ).mean() * 100

        print(f"\nThreshold: {threshold} days")

        print(
            f"Inactive customers: "
            f"{inactive_count:,} "
            f"({inactive_percentage:.2f}%)"
        )

        print(
            f"Observed purchase intervals within threshold: "
            f"{observed_return_percentage:.2f}%"
        )

    print("\n7. VALIDATION CHECKS")
    print("-" * 60)

    assert len(intervals) > 0, "No purchase intervals found"

    assert (
        intervals > 0
    ).all(), "Invalid purchase intervals detected"

    assert (
        inactivity >= 0
    ).all(), "Negative inactivity detected"

    assert (
        distribution.sum() == len(intervals)
    ), "Interval distribution count mismatch"

    assert (
        len(inactivity) == customer_df["Customer ID"].nunique()
    ), "Customer count mismatch"

    print("All 5 validation checks: PASSED")

    print("\nPurchase interval analysis completed!")

    return purchases, intervals, inactivity


if __name__ == "__main__":

    retail_df = load_processed_data()

    purchases, intervals, inactivity = (
        analyze_purchase_intervals(retail_df)
    )