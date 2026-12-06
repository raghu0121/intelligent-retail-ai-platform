"""
Intelligent Retail AI Platform
Customer Churn Intelligence
Module: Customer Data Inspection

Purpose:
    Inspect customer-level transaction data
    before feature engineering and churn prediction.
"""

from src.etl.data_storage import load_processed_data


def inspect_customer_data(df):

    print("\n" + "=" * 60)
    print("CUSTOMER DATA INSPECTION")
    print("=" * 60)

    total_records = len(df)

    # Identify transactions with valid customer IDs
    customer_df = df.dropna(
        subset=["Customer ID"]
    ).copy()

    identified_records = len(customer_df)
    unidentified_records = total_records - identified_records

    print("\n1. CUSTOMER IDENTIFICATION")
    print("-" * 60)

    print(f"Total records: {total_records:,}")
    print(f"Identified records: {identified_records:,}")
    print(f"Unidentified records: {unidentified_records:,}")

    print(
        f"Customer identification rate: "
        f"{identified_records / total_records * 100:.2f}%"
    )

    print("\n2. CUSTOMER OVERVIEW")
    print("-" * 60)

    print(
        f"Unique customers: "
        f"{customer_df['Customer ID'].nunique():,}"
    )

    print(
        f"Unique invoices: "
        f"{customer_df['Invoice'].nunique():,}"
    )

    print(
        f"Unique products: "
        f"{customer_df['StockCode'].nunique():,}"
    )

    print(
        f"Countries: "
        f"{customer_df['Country'].nunique():,}"
    )

    print("\n3. TRANSACTION DATE RANGE")
    print("-" * 60)

    print(f"First transaction: {customer_df['InvoiceDate'].min()}")
    print(f"Last transaction: {customer_df['InvoiceDate'].max()}")

    print("\n4. CUSTOMER REVENUE")
    print("-" * 60)

    print(f"Total sales revenue: £{df['Revenue'].sum():,.2f}")

    print(
        f"Identified customer revenue: "
        f"£{customer_df['Revenue'].sum():,.2f}"
    )

    print(
        f"Unidentified customer revenue: "
        f"£{df.loc[df['Customer ID'].isna(), 'Revenue'].sum():,.2f}"
    )

    print("\n5. CUSTOMER PURCHASE FREQUENCY")
    print("-" * 60)

    customer_frequency = (
        customer_df.groupby("Customer ID")["Invoice"]
        .nunique()
    )

    print(customer_frequency.describe())

    single_purchase = (customer_frequency == 1).sum()
    repeat_purchase = (customer_frequency > 1).sum()

    print(f"\nSingle-purchase customers: {single_purchase:,}")
    print(f"Repeat-purchase customers: {repeat_purchase:,}")

    print(
        f"Repeat customer rate: "
        f"{repeat_purchase / len(customer_frequency) * 100:.2f}%"
    )

    print("\n6. TOP 10 CUSTOMERS BY REVENUE")
    print("-" * 60)

    top_customers = (
        customer_df.groupby("Customer ID")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print(top_customers.to_string())

    print("\nCustomer data inspection completed!")

    return customer_df


if __name__ == "__main__":

    retail_df = load_processed_data()

    customer_df = inspect_customer_data(retail_df)