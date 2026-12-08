
"""Classify retail stock codes for physical demand forecasting."""

import re

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data


MERCHANDISE = "Merchandise"
NON_MERCHANDISE = "NonMerchandise"
NEEDS_REVIEW = "NeedsReview"

ADMINISTRATIVE_CODES = {
    "M": "Manual adjustment",
    "DOT": "Dotcom postage",
    "POST": "Postage",
    "AMAZONFEE": "Amazon service fee",
    "C2": "Carriage charge",
    "B": "Bad debt adjustment",
    "ADJUST": "Administrative adjustment",
    "ADJUST2": "Administrative adjustment",
    "BANK CHARGES": "Financial charge",
    "D": "Discount",
    "23444": "Next day carriage",
    "22016": "Gift voucher",
    "TEST001": "Test product",
    "TEST002": "Test product",
}

AMBIGUOUS_CODES = {
    "S": "Samples require business confirmation",
    "PADS": "Physical product candidate with unusual pricing",
}

REVIEWED_MERCHANDISE_CODES = {
    "DCGSSGIRL",
    "DCGSSBOY",
    "DCGS0076",
    "DCGS0069",
    "DCGS0004",
    "DCGS0058",
    "DCGS0003",
    "DCGS0070",
    "DCGS0072",
    "DCGS0066N",
    "DCGS0068",
    "DCGS0037",
    "DCGS0075",
    "DCGS0041",
    "DCGS0044",
    "DCGS0062",
    "SP1002",
}

STANDARD_PRODUCT_PATTERN = re.compile(r"[0-9]{5}[A-Z]*")


def classify_stock_code(stock_code):
    """Return classification and reason for one stock code."""

    if pd.isna(stock_code):
        return NEEDS_REVIEW, "Missing stock code"

    code = str(stock_code).strip().upper()

    if not code:
        return NEEDS_REVIEW, "Empty stock code"

    if code in ADMINISTRATIVE_CODES:
        return NON_MERCHANDISE, ADMINISTRATIVE_CODES[code]

    if code.startswith("GIFT_0001_"):
        return NON_MERCHANDISE, "Gift voucher"

    if code in AMBIGUOUS_CODES:
        return NEEDS_REVIEW, AMBIGUOUS_CODES[code]

    if STANDARD_PRODUCT_PATTERN.fullmatch(code):
        return MERCHANDISE, "Standard product code pattern"

    if code in REVIEWED_MERCHANDISE_CODES:
        return MERCHANDISE, "Reviewed unusual merchandise code"

    return NEEDS_REVIEW, "Unrecognized stock code"


def classify_transactions(df):
    """Classify transactions without modifying the input dataset."""

    if "StockCode" not in df.columns:
        raise ValueError("StockCode column is required")

    result = df.copy()

    unique_codes = result["StockCode"].dropna().unique()

    classification_map = {}
    reason_map = {}

    for code in unique_codes:
        classification, reason = classify_stock_code(code)

        classification_map[code] = classification
        reason_map[code] = reason

    result["ProductType"] = (
        result["StockCode"]
        .map(classification_map)
        .fillna(NEEDS_REVIEW)
    )

    result["ClassificationReason"] = (
        result["StockCode"]
        .map(reason_map)
        .fillna("Missing stock code")
    )

    return result


def get_merchandise_transactions(df):
    """Return only transactions eligible for demand forecasting."""

    classified = classify_transactions(df)

    return classified.loc[
        classified["ProductType"].eq(MERCHANDISE)
    ].copy()


def summarize_classification(df):
    """Summarize transactions, stock codes, quantity and revenue."""

    summary = (
        df.groupby("ProductType")
        .agg(
            Transactions=("StockCode", "size"),
            UniqueStockCodes=("StockCode", "nunique"),
            QuantitySold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
        )
        .reset_index()
    )

    summary["TransactionSharePct"] = (
        summary["Transactions"] / len(df) * 100
    )

    summary["RevenueSharePct"] = (
        summary["Revenue"] / df["Revenue"].sum() * 100
    )

    return summary


def validate_classification(original, classified, summary):
    """Verify classification integrity and data reconciliation."""

    checks = {
        "Original transaction count preserved":
            len(original) == len(classified),

        "Original columns preserved":
            original.equals(classified[original.columns]),

        "Every transaction classified":
            classified["ProductType"].notna().all(),

        "Every classification has a reason":
            classified["ClassificationReason"].notna().all(),

        "Valid classification categories":
            classified["ProductType"].isin(
                [MERCHANDISE, NON_MERCHANDISE, NEEDS_REVIEW]
            ).all(),

        "Transaction count reconciliation":
            summary["Transactions"].sum() == len(original),

        "Stock code count reconciliation":
            summary["UniqueStockCodes"].sum()
            == original["StockCode"].nunique(),

        "Quantity reconciliation":
            summary["QuantitySold"].sum()
            == original["Quantity"].sum(),

        "Revenue reconciliation":
            np.isclose(
                summary["Revenue"].sum(),
                original["Revenue"].sum(),
                rtol=0,
                atol=1e-6,
            ),

        "Transaction shares sum to 100":
            np.isclose(
                summary["TransactionSharePct"].sum(), 100
            ),

        "Revenue shares sum to 100":
            np.isclose(
                summary["RevenueSharePct"].sum(), 100
            ),

        "Manual code case-insensitive":
            classify_stock_code("m")[0] == NON_MERCHANDISE,

        "Numeric carriage code excluded":
            classify_stock_code("23444")[0] == NON_MERCHANDISE,

        "Numeric gift voucher excluded":
            classify_stock_code("22016")[0] == NON_MERCHANDISE,

        "Physical carriage lantern retained":
            classify_stock_code("23099")[0] == MERCHANDISE,

        "Unusual merchandise retained":
            classify_stock_code("DCGS0076")[0] == MERCHANDISE,

        "Samples require review":
            classify_stock_code("S")[0] == NEEDS_REVIEW,

        "Unknown codes require review":
            classify_stock_code("UNKNOWN")[0] == NEEDS_REVIEW,

        "Missing codes require review":
            classify_stock_code(None)[0] == NEEDS_REVIEW,

        "Empty codes require review":
            classify_stock_code(" ")[0] == NEEDS_REVIEW,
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

    print("\nVALIDATION RESULTS")
    print("-" * 70)
    print(validation.to_string(index=False))

    passed_count = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed_count}/{len(validation)}"
    )

    if passed_count != len(validation):
        raise AssertionError("Merchandise classification failed")

    return validation


def main():
    """Execute merchandise classification and validation."""

    df = load_processed_data()

    classified = classify_transactions(df)

    summary = summarize_classification(classified)

    print("\nMERCHANDISE CLASSIFICATION SUMMARY")
    print("-" * 70)
    print(summary.round(4).to_string(index=False))

    print("\nNON-MERCHANDISE STOCK CODES")
    print("-" * 70)

    excluded = (
        classified.loc[
            classified["ProductType"].eq(NON_MERCHANDISE)
        ]
        .groupby(
            ["StockCode", "ClassificationReason"]
        )
        .agg(
            Transactions=("Quantity", "size"),
            QuantitySold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
        )
        .reset_index()
        .sort_values("Revenue", ascending=False)
    )

    print(excluded.to_string(index=False))

    print("\nSTOCK CODES REQUIRING REVIEW")
    print("-" * 70)

    review = (
        classified.loc[
            classified["ProductType"].eq(NEEDS_REVIEW)
        ]
        .groupby(
            ["StockCode", "ClassificationReason"],
            dropna=False,
        )
        .agg(
            Transactions=("Quantity", "size"),
            QuantitySold=("Quantity", "sum"),
            Revenue=("Revenue", "sum"),
        )
        .reset_index()
    )

    print(review.to_string(index=False))

    validate_classification(df, classified, summary)

    merchandise = classified.loc[
        classified["ProductType"].eq(MERCHANDISE)
    ]

    print("\nDEMAND FORECASTING ELIGIBILITY")
    print("-" * 70)

    print(f"Eligible transactions: {len(merchandise):,}")

    print(
        f"Eligible stock codes: "
        f"{merchandise['StockCode'].nunique():,}"
    )

    print(
        f"Eligible quantity: "
        f"{merchandise['Quantity'].sum():,}"
    )

    print(
        f"Eligible revenue: "
        f"GBP {merchandise['Revenue'].sum():,.2f}"
    )

    print("\nMERCHANDISE CLASSIFICATION COMPLETED")


if __name__ == "__main__":
    main()

