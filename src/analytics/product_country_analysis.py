
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "sales_analytics"


def add_revenue_rankings(table):

    table = table.sort_values(
        "Revenue", ascending=False
    ).reset_index(drop=True)

    table["RevenueRank"] = np.arange(1, len(table) + 1)

    table["RevenueSharePct"] = (
        table["Revenue"] / table["Revenue"].sum() * 100
    )

    table["CumulativeRevenueSharePct"] = (
        table["RevenueSharePct"].cumsum()
    )

    return table


def analyze_product_sales(df):

    products = (
        df.groupby("StockCode")
        .agg(
            Revenue=("Revenue", "sum"),
            QuantitySold=("Quantity", "sum"),
            Orders=("Invoice", "nunique"),
            UniqueCustomers=("Customer ID", "nunique"),
            Countries=("Country", "nunique"),
            TransactionRecords=("Invoice", "size"),
            AverageUnitPrice=("Price", "mean"),
        )
        .reset_index()
    )

    # Select the most frequently recorded description
    # for each stock code.

    descriptions = (
        df.groupby(["StockCode", "Description"])
        .size()
        .reset_index(name="Occurrences")
        .sort_values(
            ["StockCode", "Occurrences", "Description"],
            ascending=[True, False, True],
        )
        .drop_duplicates("StockCode")
        [["StockCode", "Description"]]
    )

    products = products.merge(
        descriptions,
        on="StockCode",
        how="left",
        validate="one_to_one",
    )

    products["RevenuePerUnit"] = (
        products["Revenue"] / products["QuantitySold"]
    )

    products = add_revenue_rankings(products)

    products["QuantityRank"] = (
        products["QuantitySold"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    print("\nPRODUCT SALES ANALYSIS")
    print("-" * 65)
    print(f"Unique stock codes: {len(products):,}")

    print("\nTop 10 products by revenue:")

    print(
        products.head(10)[
            [
                "StockCode",
                "Description",
                "Revenue",
                "QuantitySold",
                "RevenueSharePct",
            ]
        ].round(2).to_string(index=False)
    )

    return products


def analyze_country_sales(df):

    countries = (
        df.groupby("Country")
        .agg(
            Revenue=("Revenue", "sum"),
            QuantitySold=("Quantity", "sum"),
            Orders=("Invoice", "nunique"),
            UniqueCustomers=("Customer ID", "nunique"),
            UniqueProducts=("StockCode", "nunique"),
            TransactionRecords=("Invoice", "size"),
        )
        .reset_index()
    )

    countries["AverageOrderValue"] = (
        countries["Revenue"] / countries["Orders"]
    )

    countries = add_revenue_rankings(countries)

    print("\nCOUNTRY SALES ANALYSIS")
    print("-" * 65)
    print(f"Country categories: {len(countries)}")

    print("\nTop 10 countries by revenue:")

    print(
        countries.head(10)[
            [
                "Country",
                "Revenue",
                "Orders",
                "UniqueCustomers",
                "RevenueSharePct",
            ]
        ].round(2).to_string(index=False)
    )

    return countries


def analyze_abc_products(products):

    abc = products.copy()

    previous_share = (
        abc["CumulativeRevenueSharePct"]
        - abc["RevenueSharePct"]
    )

    abc["ABCClass"] = np.select(
        [
            previous_share.lt(80),
            previous_share.lt(95),
        ],
        ["A", "B"],
        default="C",
    )

    summary = (
        abc.groupby("ABCClass")
        .agg(
            ProductCount=("StockCode", "size"),
            Revenue=("Revenue", "sum"),
            QuantitySold=("QuantitySold", "sum"),
            RevenueSharePct=("RevenueSharePct", "sum"),
        )
        .reset_index()
    )

    summary["ProductSharePct"] = (
        summary["ProductCount"] / len(abc) * 100
    )

    print("\nABC PRODUCT CLASSIFICATION")
    print("-" * 65)
    print(summary.round(2).to_string(index=False))

    return abc, summary


def analyze_revenue_concentration(products, countries):

    records = []

    for dimension, table in [
        ("Product", products),
        ("Country", countries),
    ]:

        shares = table["RevenueSharePct"]

        for top_n in [1, 5, 10, 20]:

            records.append({
                "Dimension": dimension,
                "Metric": f"Top{top_n}RevenueSharePct",
                "Value": shares.head(top_n).sum(),
            })

        # HHI ranges from near zero to 10,000.

        records.append({
            "Dimension": dimension,
            "Metric": "HHI",
            "Value": shares.pow(2).sum(),
        })

    concentration = pd.DataFrame(records)

    print("\nREVENUE CONCENTRATION")
    print("-" * 65)
    print(concentration.round(4).to_string(index=False))

    return concentration


def analyze_country_product_sales(df):

    country_products = (
        df.groupby(["Country", "StockCode"])
        .agg(
            Revenue=("Revenue", "sum"),
            QuantitySold=("Quantity", "sum"),
            Orders=("Invoice", "nunique"),
            TransactionRecords=("Invoice", "size"),
        )
        .reset_index()
        .sort_values(
            ["Country", "Revenue", "StockCode"],
            ascending=[True, False, True],
        )
        .reset_index(drop=True)
    )

    country_products["CountryProductRank"] = (
        country_products.groupby("Country")
        .cumcount()
        .add(1)
    )

    country_products["CountryRevenueSharePct"] = (
        country_products["Revenue"]
        / country_products.groupby("Country")[
            "Revenue"
        ].transform("sum")
        * 100
    )

    top_products = country_products.loc[
        country_products["CountryProductRank"].le(10)
    ].copy()

    print("\nCOUNTRY-PRODUCT ANALYSIS")
    print("-" * 65)

    print(
        f"Country-product combinations: "
        f"{len(country_products):,}"
    )

    print(
        f"Top country-product records: "
        f"{len(top_products):,}"
    )

    return country_products, top_products


def validate_analysis(
    df,
    products,
    countries,
    abc,
    abc_summary,
    concentration,
    country_products,
    top_products,
):

    total_revenue = df["Revenue"].sum()
    total_quantity = df["Quantity"].sum()
    total_records = len(df)

    checks = {}

    for name, table in [
        ("Product", products),
        ("Country", countries),
        ("Country-product", country_products),
    ]:

        checks[f"{name}: Revenue reconciliation"] = (
            np.isclose(
                table["Revenue"].sum(),
                total_revenue,
                rtol=0,
                atol=1e-6,
            )
        )

        checks[f"{name}: Quantity reconciliation"] = (
            table["QuantitySold"].sum() == total_quantity
        )

        checks[f"{name}: Transaction reconciliation"] = (
            table["TransactionRecords"].sum() == total_records
        )

        checks[f"{name}: Positive revenue"] = (
            table["Revenue"].gt(0).all()
        )

    checks["Correct product count"] = (
        len(products) == df["StockCode"].nunique()
    )

    checks["Correct country count"] = (
        len(countries) == df["Country"].nunique()
    )

    checks["Unique stock codes"] = (
        products["StockCode"].is_unique
    )

    checks["Unique country categories"] = (
        countries["Country"].is_unique
    )

    checks["Product descriptions available"] = (
        products["Description"].notna().all()
    )

    checks["Product revenue shares sum to 100"] = (
        np.isclose(products["RevenueSharePct"].sum(), 100)
    )

    checks["Country revenue shares sum to 100"] = (
        np.isclose(countries["RevenueSharePct"].sum(), 100)
    )

    checks["Product revenue ranking correct"] = (
        products["Revenue"].is_monotonic_decreasing
    )

    checks["Country revenue ranking correct"] = (
        countries["Revenue"].is_monotonic_decreasing
    )

    checks["All products assigned ABC classes"] = (
        abc["ABCClass"].isin(["A", "B", "C"]).all()
        and len(abc) == len(products)
    )

    checks["ABC product count reconciliation"] = (
        abc_summary["ProductCount"].sum() == len(products)
    )

    checks["ABC revenue reconciliation"] = np.isclose(
        abc_summary["Revenue"].sum(),
        total_revenue,
        rtol=0,
        atol=1e-6,
    )

    checks["ABC revenue shares sum to 100"] = np.isclose(
        abc_summary["RevenueSharePct"].sum(), 100
    )

    checks["Valid concentration indices"] = (
        concentration["Value"].between(0, 10000).all()
        and np.isfinite(concentration["Value"]).all()
    )

    checks["Unique country-product combinations"] = (
        not country_products.duplicated(
            ["Country", "StockCode"]
        ).any()
    )

    checks["Country-product revenue shares sum to 100"] = (
        np.allclose(
            country_products.groupby("Country")[
                "CountryRevenueSharePct"
            ].sum(),
            100,
        )
    )

    checks["Maximum ten top products per country"] = (
        top_products.groupby("Country").size().le(10).all()
    )

    checks["All countries represented in top products"] = (
        top_products["Country"].nunique() == len(countries)
    )

    results = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if result else "FAILED",
        }
        for name, result in checks.items()
    ])

    print("\nVALIDATION RESULTS")
    print("-" * 65)
    print(results.to_string(index=False))

    passed = results["Status"].eq("PASSED").sum()

    print(f"\nValidation checks passed: {passed}/{len(results)}")

    if passed != len(results):
        raise ValueError("Product-country analysis failed.")

    return results


def main():

    start = perf_counter()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_processed_data()

    products = analyze_product_sales(df)
    countries = analyze_country_sales(df)

    abc, abc_summary = analyze_abc_products(products)

    concentration = analyze_revenue_concentration(
        products, countries
    )

    country_products, top_products = (
        analyze_country_product_sales(df)
    )

    validation = validate_analysis(
        df,
        products,
        countries,
        abc,
        abc_summary,
        concentration,
        country_products,
        top_products,
    )

    reports = {
        "product_sales.csv": products,
        "country_sales.csv": countries,
        "abc_product_classification.csv": abc,
        "abc_product_summary.csv": abc_summary,
        "revenue_concentration.csv": concentration,
        "country_product_sales.csv": country_products,
        "top_products_by_country.csv": top_products,
        "product_country_validation.csv": validation,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        print(f"Report saved: {filename}")

    print("\n" + "=" * 65)
    print("PRODUCT AND COUNTRY ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Products analyzed: {len(products):,}")
    print(f"Countries analyzed: {len(countries)}")
    print(f"New CSV reports: {len(reports)}")
    print(
        f"Total execution time: "
        f"{perf_counter() - start:.4f} seconds"
    )


if __name__ == "__main__":
    main()
