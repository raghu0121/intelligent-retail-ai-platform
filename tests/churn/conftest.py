"""
Reusable synthetic retail transaction fixtures.
"""

import pandas as pd
import pytest


@pytest.fixture
def cutoff_date():

    return pd.Timestamp("2010-09-01")


@pytest.fixture
def retail_df():

    records = [
        # Historical coverage
        ("10001", "A", 1, "2010-03-01", 10, 9000),

        # Customer 1001: returning customer
        ("10002", "A", 2, "2010-06-01", 10, 1001),
        ("10003", "B", 3, "2010-08-01", 20, 1001),
        ("10004", "A", 1, "2010-08-20", 10, 1001),

        # Customer 1002: churned customer
        ("10005", "C", 5, "2010-07-01", 10, 1002),

        # Customer 1003: returning customer
        ("10006", "A", 2, "2010-08-15", 15, 1003),

        # Customer 1004: churned customer
        ("10007", "B", 4, "2010-08-10", 5, 1004),

        # Customer 1005: returning customer
        ("10008", "D", 2, "2010-07-15", 25, 1005),
        ("10009", "A", 3, "2010-08-25", 10, 1005),

        # Customer 1006: churned customer
        ("10010", "C", 1, "2010-06-15", 10, 1006),

        # Unidentified customer
        ("10011", "A", 2, "2010-08-20", 10, None),

        # Prediction window
        ("10012", "A", 2, "2010-09-01", 10, 1001),
        ("10013", "B", 1, "2010-10-01", 20, 1003),
        ("10014", "D", 2, "2010-11-29", 25, 1005),

        # New customer in prediction window
        ("10015", "A", 1, "2010-09-10", 10, 2001),

        # Outside prediction window
        ("10016", "C", 5, "2010-11-30", 10, 1002),

        # Dataset coverage
        ("10017", "A", 1, "2010-12-01", 10, 9001)
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "Invoice",
            "StockCode",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID"
        ]
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"]
    )

    df["Customer ID"] = df[
        "Customer ID"
    ].astype("Int64")

    df["Invoice"] = df["Invoice"].astype("string")

    df["StockCode"] = df[
        "StockCode"
    ].astype("string")

    df["Description"] = "Synthetic Product"

    df["Country"] = "United Kingdom"

    df["Revenue"] = (
        df["Quantity"] * df["Price"]
    )

    return df