import calendar
from pathlib import Path
from time import perf_counter


import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "sales_analytics"


def aggregate_sales(df, frequency):

    sales = (
        df.set_index("InvoiceDate")
        .resample(frequency)
        .agg(
            Revenue=("Revenue", "sum"),
            QuantitySold=("Quantity", "sum"),
            Orders=("Invoice", "nunique"),
            TransactionRecords=("Invoice", "size"),
            UniqueCustomers=("Customer ID", "nunique"),
            UniqueProducts=("StockCode", "nunique"),
        )
        .reset_index()
        .rename(columns={"InvoiceDate": "Period"})
    )

    sales["AverageOrderValue"] = (
        sales["Revenue"]
        .div(sales["Orders"].replace(0, np.nan))
        .fillna(0)
    )

    previous_revenue = sales["Revenue"].shift(1)

    sales["RevenueGrowthPct"] = (
        sales["Revenue"]
        .sub(previous_revenue)
        .div(previous_revenue.replace(0, np.nan))
        .mul(100)
    )

    return sales


def analyze_daily_sales(df):

    daily = aggregate_sales(df, "D")

    daily["RevenueRolling7Days"] = (
        daily["Revenue"].rolling(7, min_periods=7).mean()
    )

    daily["RevenueRolling30Days"] = (
        daily["Revenue"].rolling(30, min_periods=30).mean()
    )

    daily["DayOfWeek"] = daily["Period"].dt.day_name()
    daily["Year"] = daily["Period"].dt.year
    daily["Month"] = daily["Period"].dt.month

    daily["IsPartialPeriod"] = (
        daily["Period"].eq(df["InvoiceDate"].min().normalize())
        | daily["Period"].eq(df["InvoiceDate"].max().normalize())
    )

    print("\nDAILY SALES ANALYSIS")
    print("-" * 65)
    print(f"Calendar days: {len(daily):,}")
    print(f"Days with sales: {daily['Orders'].gt(0).sum():,}")
    print(f"Days without recorded sales: {daily['Orders'].eq(0).sum():,}")
    print(f"Average daily revenue: £{daily['Revenue'].mean():,.2f}")

    print("\nTop 5 revenue days:")
    print(
        daily.nlargest(5, "Revenue")[
            ["Period", "Revenue", "Orders", "QuantitySold"]
        ].to_string(index=False)
    )

    return daily


def analyze_weekly_sales(df):

    weekly = aggregate_sales(df, "W-SUN")

    weekly["WeekStart"] = weekly["Period"] - pd.Timedelta(days=6)

    weekly["RevenueRolling4Weeks"] = (
        weekly["Revenue"].rolling(4, min_periods=4).mean()
    )

    weekly["IsPartialPeriod"] = (
        weekly["WeekStart"].lt(df["InvoiceDate"].min().normalize())
        | weekly["Period"].gt(df["InvoiceDate"].max().normalize())
    )

    print("\nWEEKLY SALES ANALYSIS")
    print("-" * 65)
    print(f"Calendar weeks: {len(weekly):,}")
    print(f"Average weekly revenue: £{weekly['Revenue'].mean():,.2f}")

    print("\nTop 5 revenue weeks:")
    print(
        weekly.nlargest(5, "Revenue")[
            ["WeekStart", "Period", "Revenue", "Orders"]
        ].to_string(index=False)
    )

    return weekly


def analyze_monthly_sales(df):

    monthly = aggregate_sales(df, "MS")

    monthly["Year"] = monthly["Period"].dt.year
    monthly["Month"] = monthly["Period"].dt.month
    monthly["MonthName"] = monthly["Period"].dt.month_name()

    monthly["RevenueRolling3Months"] = (
        monthly["Revenue"].rolling(3, min_periods=3).mean()
    )

    previous_year_revenue = monthly["Revenue"].shift(12)

    monthly["YearOverYearGrowthPct"] = (
        monthly["Revenue"]
        .sub(previous_year_revenue)
        .div(previous_year_revenue.replace(0, np.nan))
        .mul(100)
    )

    monthly["IsPartialPeriod"] = (
        monthly["Period"].lt(df["InvoiceDate"].min().normalize())
        | (
            monthly["Period"] + pd.offsets.MonthEnd(0)
        ).gt(df["InvoiceDate"].max().normalize())
    )

    # Conservatively flag both dataset boundary months.
    monthly.loc[
        monthly.index[[0, -1]], "IsPartialPeriod"
    ] = True

    monthly["GrowthComparable"] = (
        ~monthly["IsPartialPeriod"]
        & ~monthly["IsPartialPeriod"].shift(1, fill_value=True)
    )

    monthly["YoYComparable"] = (
        ~monthly["IsPartialPeriod"]
        & ~monthly["IsPartialPeriod"].shift(12, fill_value=True)
    )

    print("\nMONTHLY SALES ANALYSIS")
    print("-" * 65)

    print(
        monthly[
            [
                "Period",
                "Revenue",
                "Orders",
                "RevenueGrowthPct",
                "YearOverYearGrowthPct",
                "IsPartialPeriod",
            ]
       ].round({
    "Revenue": 2,
    "RevenueGrowthPct": 2,
    "YearOverYearGrowthPct": 2,
}).to_string(index=False)
    )

    return monthly


def analyze_weekday_patterns(daily):

    complete_days = daily.loc[~daily["IsPartialPeriod"]]

    weekday = (
        complete_days.groupby("DayOfWeek")
        .agg(
            TotalRevenue=("Revenue", "sum"),
            AverageDailyRevenue=("Revenue", "mean"),
            TotalOrders=("Orders", "sum"),
            AverageDailyOrders=("Orders", "mean"),
            TotalQuantity=("QuantitySold", "sum"),
            CalendarDays=("Period", "size"),
        )
        .reindex(
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
        )
        .reset_index()
    )

    print("\nWEEKDAY SALES PATTERNS")
    print("-" * 65)
    print(weekday.round(2).to_string(index=False))

    return weekday


def analyze_monthly_seasonality(monthly):

    complete_months = monthly.loc[
        ~monthly["IsPartialPeriod"]
    ]

    seasonality = (
        complete_months.groupby("Month")
        .agg(
            AverageMonthlyRevenue=("Revenue", "mean"),
            TotalRevenue=("Revenue", "sum"),
            AverageMonthlyOrders=("Orders", "mean"),
            AverageMonthlyQuantity=("QuantitySold", "mean"),
            ObservedMonths=("Period", "size"),
        )
        .reset_index()
    )

    seasonality["MonthName"] = seasonality["Month"].map(
        lambda month: calendar.month_name[int(month)]
    )


    overall_average = complete_months["Revenue"].mean()

    seasonality["SeasonalityIndex"] = (
        seasonality["AverageMonthlyRevenue"] / overall_average
    )

    print("\nMONTHLY SEASONALITY")
    print("-" * 65)
    print(seasonality.round(4).to_string(index=False))

    return seasonality


def validate_sales_trends(df, daily, weekly, monthly, weekday, seasonality):

    total_revenue = df["Revenue"].sum()
    total_quantity = df["Quantity"].sum()
    total_records = len(df)

    checks = {}

    for name, table in [
        ("Daily", daily),
        ("Weekly", weekly),
        ("Monthly", monthly),
    ]:

        checks[f"{name}: Revenue reconciliation"] = np.isclose(
            table["Revenue"].sum(),
            total_revenue,
            rtol=0,
            atol=1e-6,
        )

        checks[f"{name}: Quantity reconciliation"] = (
            table["QuantitySold"].sum() == total_quantity
        )

        checks[f"{name}: Transaction reconciliation"] = (
            table["TransactionRecords"].sum() == total_records
        )

        checks[f"{name}: Unique periods"] = (
            table["Period"].is_unique
        )

        checks[f"{name}: Chronological order"] = (
            table["Period"].is_monotonic_increasing
        )

        checks[f"{name}: Nonnegative revenue"] = (
            table["Revenue"].ge(0).all()
        )

        checks[f"{name}: Finite revenue"] = (
            np.isfinite(table["Revenue"]).all()
        )

    checks["Seven weekday categories"] = len(weekday) == 7

    checks["Valid seasonality indices"] = (
        np.isfinite(seasonality["SeasonalityIndex"]).all()
        and seasonality["SeasonalityIndex"].ge(0).all()
    )

    checks["Final month flagged as partial"] = bool(
        monthly["IsPartialPeriod"].iloc[-1]
    )

    checks["Continuous daily calendar"] = (
        len(daily)
        == (
            df["InvoiceDate"].max().normalize()
            - df["InvoiceDate"].min().normalize()
        ).days + 1
    )

    results = pd.DataFrame(
        [
            {
                "Check": name,
                "Status": "PASSED" if result else "FAILED",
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
        raise ValueError("Sales trends validation failed.")

    return results


def main():

    start = perf_counter()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_processed_data()

    daily = analyze_daily_sales(df)
    weekly = analyze_weekly_sales(df)
    monthly = analyze_monthly_sales(df)

    weekday = analyze_weekday_patterns(daily)
    seasonality = analyze_monthly_seasonality(monthly)

    validation = validate_sales_trends(
        df,
        daily,
        weekly,
        monthly,
        weekday,
        seasonality,
    )

    reports = {
        "daily_sales.csv": daily,
        "weekly_sales.csv": weekly,
        "monthly_sales.csv": monthly,
        "weekday_sales_patterns.csv": weekday,
        "monthly_seasonality.csv": seasonality,
        "sales_trends_validation.csv": validation,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        print(f"Report saved: {filename}")

    print("\n" + "=" * 65)
    print("SALES TREND ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Daily periods: {len(daily):,}")
    print(f"Weekly periods: {len(weekly):,}")
    print(f"Monthly periods: {len(monthly):,}")
    print(f"New CSV reports: {len(reports)}")
    print(f"Total execution time: {perf_counter() - start:.4f} seconds")


if __name__ == "__main__":
    main()
