
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from PIL import Image

from src.etl.data_storage import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "sales_analytics"
FIGURE_DIR = REPORT_DIR / "figures"

PRIMARY = "#2563eb"
SECONDARY = "#0d9488"
ACCENT = "#f59e0b"

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "figure.facecolor": "white",
})


def currency_formatter(value, position):

    if abs(value) >= 1_000_000:
        return f"£{value / 1_000_000:.1f}M"

    if abs(value) >= 1_000:
        return f"£{value / 1_000:.0f}K"

    return f"£{value:,.0f}"


def format_currency(ax, axis="y"):

    formatter = ticker.FuncFormatter(currency_formatter)

    if axis == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def save_figure(fig, filename):

    fig.tight_layout()

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Figure saved: {filename}")

    return path


def load_reports():

    filenames = [
        "daily_sales",
        "weekly_sales",
        "monthly_sales",
        "weekday_sales_patterns",
        "monthly_seasonality",
        "product_sales",
        "country_sales",
        "abc_product_summary",
        "revenue_concentration",
    ]

    reports = {}

    for name in filenames:

        path = REPORT_DIR / f"{name}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        reports[name] = pd.read_csv(
            path,
            dtype={"StockCode": "string"}
            if name == "product_sales"
            else None,
        )

    for name in [
        "daily_sales",
        "weekly_sales",
        "monthly_sales",
    ]:

        reports[name]["Period"] = pd.to_datetime(
            reports[name]["Period"]
        )

    return reports


# 1. Daily revenue

def plot_daily_revenue(daily):

    fig, ax = plt.subplots()

    ax.plot(
        daily["Period"],
        daily["Revenue"],
        color=PRIMARY,
        linewidth=0.8,
        alpha=0.8,
    )

    ax.set_title("Daily Retail Revenue")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue")

    format_currency(ax)

    return save_figure(fig, "01_daily_revenue.png")


# 2. Daily rolling averages

def plot_rolling_revenue(daily):

    fig, ax = plt.subplots()

    ax.plot(
        daily["Period"],
        daily["Revenue"],
        color="gray",
        alpha=0.2,
        label="Daily revenue",
    )

    ax.plot(
        daily["Period"],
        daily["RevenueRolling7Days"],
        color=PRIMARY,
        linewidth=1.5,
        label="7-day rolling average",
    )

    ax.plot(
        daily["Period"],
        daily["RevenueRolling30Days"],
        color=SECONDARY,
        linewidth=2.5,
        label="30-day rolling average",
    )

    ax.set_title("Daily Revenue and Rolling Averages")
    ax.set_ylabel("Revenue")
    ax.set_xlabel("Date")

    ax.legend()

    format_currency(ax)

    return save_figure(fig, "02_rolling_revenue.png")


# 3. Weekly revenue

def plot_weekly_revenue(weekly):

    fig, ax = plt.subplots()

    ax.plot(
        weekly["Period"],
        weekly["Revenue"],
        color=PRIMARY,
        alpha=0.65,
        label="Weekly revenue",
    )

    ax.plot(
        weekly["Period"],
        weekly["RevenueRolling4Weeks"],
        color=SECONDARY,
        linewidth=2.5,
        label="4-week rolling average",
    )

    partial = weekly.loc[weekly["IsPartialPeriod"]]

    ax.scatter(
        partial["Period"],
        partial["Revenue"],
        color=ACCENT,
        label="Partial week",
        zorder=5,
    )

    ax.set_title("Weekly Retail Revenue")
    ax.set_ylabel("Revenue")
    ax.set_xlabel("Week ending Sunday")

    ax.legend()

    format_currency(ax)

    return save_figure(fig, "03_weekly_revenue.png")


# 4. Monthly revenue

def plot_monthly_revenue(monthly):

    fig, ax = plt.subplots(figsize=(14, 6))

    labels = monthly["Period"].dt.strftime("%b %Y")

    colors = np.where(
        monthly["IsPartialPeriod"],
        ACCENT,
        PRIMARY,
    )

    ax.bar(labels, monthly["Revenue"], color=colors)

    ax.set_title("Monthly Retail Revenue")
    ax.set_ylabel("Revenue")

    ax.tick_params(axis="x", rotation=60)

    ax.text(
        0.01,
        0.98,
        "Orange bars indicate boundary months",
        transform=ax.transAxes,
        va="top",
    )

    format_currency(ax)

    return save_figure(fig, "04_monthly_revenue.png")


# 5. Monthly revenue growth

def plot_monthly_growth(monthly):

    comparable = monthly.loc[
        monthly["GrowthComparable"]
    ].copy()

    fig, ax = plt.subplots(figsize=(14, 6))

    growth = comparable["RevenueGrowthPct"]

    colors = np.where(
        growth >= 0,
        SECONDARY,
        "#dc2626",
    )

    ax.bar(
        comparable["Period"].dt.strftime("%b %Y"),
        growth,
        color=colors,
    )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_title("Month-over-Month Revenue Growth")
    ax.set_ylabel("Revenue growth (%)")

    ax.tick_params(axis="x", rotation=60)

    return save_figure(fig, "05_monthly_growth.png")


# 6. Monthly seasonality

def plot_monthly_seasonality(seasonality):

    fig, ax = plt.subplots()

    colors = np.where(
        seasonality["SeasonalityIndex"] >= 1,
        SECONDARY,
        PRIMARY,
    )

    ax.bar(
        seasonality["MonthName"].str[:3],
        seasonality["SeasonalityIndex"],
        color=colors,
    )

    ax.axhline(
        1,
        color="black",
        linestyle="--",
        label="Overall monthly average",
    )

    ax.set_title("Monthly Revenue Seasonality")
    ax.set_ylabel("Seasonality index")
    ax.set_xlabel("Month")

    ax.legend()

    return save_figure(fig, "06_monthly_seasonality.png")


# 7. Weekday sales patterns

def plot_weekday_sales(weekday):

    fig, ax = plt.subplots()

    ax.bar(
        weekday["DayOfWeek"],
        weekday["AverageDailyRevenue"],
        color=SECONDARY,
    )

    ax.set_title("Average Revenue by Day of Week")
    ax.set_ylabel("Average daily revenue")

    format_currency(ax)

    return save_figure(fig, "07_weekday_sales.png")


# 8. Top products by revenue

def plot_top_products_revenue(products):

    top = products.head(15).sort_values("Revenue")

    labels = (
        top["StockCode"].astype(str)
        + " - "
        + top["Description"].str.slice(0, 35)
    )

    fig, ax = plt.subplots(figsize=(13, 8))

    ax.barh(labels, top["Revenue"], color=PRIMARY)

    ax.set_title("Top 15 Stock Codes by Revenue")
    ax.set_xlabel("Revenue")

    format_currency(ax, axis="x")

    return save_figure(fig, "08_top_products_revenue.png")


# 9. Top products by quantity

def plot_top_products_quantity(products):

    top = products.nlargest(
        15, "QuantitySold"
    ).sort_values("QuantitySold")

    labels = (
        top["StockCode"].astype(str)
        + " - "
        + top["Description"].str.slice(0, 35)
    )

    fig, ax = plt.subplots(figsize=(13, 8))

    ax.barh(
        labels,
        top["QuantitySold"],
        color=SECONDARY,
    )

    ax.set_title("Top 15 Stock Codes by Quantity Sold")
    ax.set_xlabel("Quantity sold")

    ax.xaxis.set_major_formatter(
        ticker.StrMethodFormatter("{x:,.0f}")
    )

    return save_figure(fig, "09_top_products_quantity.png")


# 10. Country revenue

def plot_country_revenue(countries):

    top = countries.head(10).sort_values("Revenue")

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(
        top["Country"],
        top["Revenue"],
        color=PRIMARY,
    )

    ax.set_title("Top 10 Country Categories by Revenue")
    ax.set_xlabel("Revenue")

    format_currency(ax, axis="x")

    return save_figure(fig, "10_country_revenue.png")


# 11. UK versus other markets

def plot_geographical_dependency(countries):

    uk_revenue = countries.loc[
        countries["Country"].eq("United Kingdom"),
        "Revenue",
    ].sum()

    other_revenue = (
        countries["Revenue"].sum() - uk_revenue
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.pie(
        [uk_revenue, other_revenue],
        labels=["United Kingdom", "Other markets"],
        colors=[PRIMARY, "#94a3b8"],
        autopct="%1.2f%%",
        startangle=90,
        wedgeprops={"width": 0.45},
        pctdistance=0.78,
    )

    ax.set_title("Geographical Revenue Dependency")

    ax.text(
        0,
        0,
        "Revenue\nshare",
        ha="center",
        va="center",
        fontsize=14,
    )

    return save_figure(
        fig, "11_geographical_dependency.png"
    )


# 12. ABC classification

def plot_abc_classification(abc):

    abc = abc.sort_values("ABCClass")

    x = np.arange(len(abc))

    fig, ax = plt.subplots()

    ax.bar(
        x - 0.18,
        abc["ProductSharePct"],
        width=0.36,
        color=PRIMARY,
        label="Product share",
    )

    ax.bar(
        x + 0.18,
        abc["RevenueSharePct"],
        width=0.36,
        color=SECONDARY,
        label="Revenue share",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(abc["ABCClass"])

    ax.set_title("ABC Product Classification")
    ax.set_xlabel("ABC class")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)

    ax.legend()

    return save_figure(fig, "12_abc_classification.png")


# 13. Pareto curve

def plot_pareto_curve(products):

    product_share = np.concatenate([
        [0],
        products["RevenueRank"].to_numpy()
        / len(products) * 100,
    ])

    cumulative_revenue = np.concatenate([
        [0],
        products["CumulativeRevenueSharePct"].to_numpy(),
    ])

    fig, ax = plt.subplots()

    ax.plot(
        product_share,
        cumulative_revenue,
        color=PRIMARY,
        linewidth=2.5,
        label="Cumulative revenue",
    )

    ax.axhline(
        80,
        color=SECONDARY,
        linestyle="--",
        label="80% revenue threshold",
    )

    ax.axhline(
        95,
        color=ACCENT,
        linestyle="--",
        label="95% revenue threshold",
    )

    ax.plot(
        [0, 100],
        [0, 100],
        color="gray",
        linestyle=":",
        label="Equal contribution reference",
    )

    ax.set_title("Product Revenue Pareto Analysis")
    ax.set_xlabel("Cumulative stock codes (%)")
    ax.set_ylabel("Cumulative revenue (%)")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)

    ax.legend()

    return save_figure(fig, "13_product_pareto.png")


# 14. Revenue concentration comparison

def plot_revenue_concentration(concentration):

    metrics = [
        "Top1RevenueSharePct",
        "Top5RevenueSharePct",
        "Top10RevenueSharePct",
        "Top20RevenueSharePct",
    ]

    comparison = (
        concentration.loc[
            concentration["Metric"].isin(metrics)
        ]
        .pivot(
            index="Metric",
            columns="Dimension",
            values="Value",
        )
        .reindex(metrics)
    )

    x = np.arange(len(metrics))

    fig, ax = plt.subplots()

    ax.bar(
        x - 0.18,
        comparison["Product"],
        width=0.36,
        color=PRIMARY,
        label="Products",
    )

    ax.bar(
        x + 0.18,
        comparison["Country"],
        width=0.36,
        color=SECONDARY,
        label="Countries",
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Top 1", "Top 5", "Top 10", "Top 20"
    ])

    ax.set_title("Product vs Country Revenue Concentration")
    ax.set_ylabel("Revenue share (%)")
    ax.set_ylim(0, 110)

    ax.legend()

    return save_figure(
        fig, "14_revenue_concentration.png"
    )


# 15. Numerical distributions

def plot_numerical_distributions(df):

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    columns = ["Quantity", "Price", "Revenue"]

    for ax, column in zip(axes, columns):

        values = np.log1p(
            df[column].to_numpy(dtype=float)
        )

        ax.hist(
            values,
            bins=60,
            color=PRIMARY,
            alpha=0.85,
        )

        ax.set_title(column)
        ax.set_xlabel(f"log(1 + {column})")
        ax.set_ylabel("Transaction records")

    fig.suptitle(
        "Retail Numerical Feature Distributions",
        fontsize=16,
    )

    return save_figure(
        fig, "15_numerical_distributions.png"
    )


def validate_figures(paths):

    results = []

    for path in paths:

        exists = path.exists()

        nonempty = (
            exists and path.stat().st_size > 0
        )

        readable = False
        width = 0
        height = 0

        if nonempty:

            try:

                with Image.open(path) as image:
                    image.verify()

                with Image.open(path) as image:
                    image.load()
                    width, height = image.size

                readable = True

            except Exception:
                readable = False

        passed = (
            exists
            and nonempty
            and readable
            and width >= 800
            and height >= 400
        )

        results.append({
            "Figure": path.name,
            "Exists": exists,
            "Readable": readable,
            "Width": width,
            "Height": height,
            "SizeKiB": round(
                path.stat().st_size / 1024, 2
            ) if exists else 0,
            "Status": "PASSED" if passed else "FAILED",
        })

    validation = pd.DataFrame(results)

    validation.to_csv(
        REPORT_DIR / "visualization_validation.csv",
        index=False,
    )

    print("\nVISUALIZATION VALIDATION")
    print("-" * 65)

    print(validation.to_string(index=False))

    if (
        len(validation) != 15
        or not validation["Status"].eq("PASSED").all()
    ):

        raise ValueError(
            "Visualization validation failed."
        )

    return validation


def main():

    start = perf_counter()

    FIGURE_DIR.mkdir(
        parents=True, exist_ok=True
    )

    reports = load_reports()

    df = load_processed_data()

    daily = reports["daily_sales"]
    weekly = reports["weekly_sales"]
    monthly = reports["monthly_sales"]
    weekday = reports["weekday_sales_patterns"]
    seasonality = reports["monthly_seasonality"]
    products = reports["product_sales"]
    countries = reports["country_sales"]
    abc = reports["abc_product_summary"]
    concentration = reports["revenue_concentration"]

    paths = [
        plot_daily_revenue(daily),
        plot_rolling_revenue(daily),
        plot_weekly_revenue(weekly),
        plot_monthly_revenue(monthly),
        plot_monthly_growth(monthly),
        plot_monthly_seasonality(seasonality),
        plot_weekday_sales(weekday),
        plot_top_products_revenue(products),
        plot_top_products_quantity(products),
        plot_country_revenue(countries),
        plot_geographical_dependency(countries),
        plot_abc_classification(abc),
        plot_pareto_curve(products),
        plot_revenue_concentration(concentration),
        plot_numerical_distributions(df),
    ]

    validation = validate_figures(paths)

    print("\n" + "=" * 65)
    print("SALES EDA VISUALIZATIONS COMPLETED")
    print("=" * 65)

    print(f"Figures generated: {len(paths)}")

    print(
        f"Figures verified: "
        f"{validation['Status'].eq('PASSED').sum()}/15"
    )

    print(f"Figure directory: {FIGURE_DIR}")

    print(
        f"Total execution time: "
        f"{perf_counter() - start:.4f} seconds"
    )


if __name__ == "__main__":
    main()
