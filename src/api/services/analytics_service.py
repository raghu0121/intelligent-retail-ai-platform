"""Service layer for historical retail sales analytics."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.api.config import REPORT_DIR


ANALYTICS_DIR = REPORT_DIR / "sales_analytics"

TREND_FILES = {
    "daily": "daily_sales.csv",
    "weekly": "weekly_sales.csv",
    "monthly": "monthly_sales.csv",
}


class AnalyticsDataError(Exception):
    """Raised when an analytics report is unavailable or invalid."""


def load_report(
    filename: str,
    required_columns: list[str],
) -> pd.DataFrame:
    """Load and validate an existing analytics report."""

    path: Path = ANALYTICS_DIR / filename

    if not path.is_file():
        raise AnalyticsDataError(
            f"Required analytics report unavailable: {filename}"
        )

    try:
        header = pd.read_csv(path, nrows=0)

        dtype = {}

        for column in ["StockCode", "Country", "Metric"]:
            if column in header.columns:
                dtype[column] = str

        data = pd.read_csv(path, dtype=dtype)

    except (OSError, ValueError) as exc:
        raise AnalyticsDataError(
            f"Unable to read analytics report: {filename}"
        ) from exc

    missing = set(required_columns) - set(data.columns)

    if missing:
        raise AnalyticsDataError(
            f"Invalid report schema: {filename}"
        )

    if data.empty:
        raise AnalyticsDataError(
            f"Analytics report is empty: {filename}"
        )

    return data


def to_records(data: pd.DataFrame) -> list[dict]:
    """Convert report rows into JSON-compatible records."""

    clean = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    clean = clean.astype(object).where(
        pd.notna(clean),
        None,
    )

    return clean.to_dict(orient="records")


def get_business_summary() -> dict:
    """Return existing business summary metrics."""

    data = load_report(
        "business_summary.csv",
        ["Metric", "Value"],
    )

    return {
        "currency": "GBP",
        "data_basis": "Historical cleaned positive sales",
        "source": "business_summary.csv",
        "metrics": to_records(data[["Metric", "Value"]]),
    }


def get_sales_trends(
    frequency: str,
    start_date=None,
    end_date=None,
    include_partial: bool = True,
) -> dict:
    """Return historical sales trends."""

    filename = TREND_FILES[frequency]

    columns = [
        "Period",
        "Revenue",
        "QuantitySold",
        "Orders",
        "TransactionRecords",
        "UniqueCustomers",
        "UniqueProducts",
        "AverageOrderValue",
        "RevenueGrowthPct",
        "IsPartialPeriod",
    ]

    data = load_report(filename, columns)

    data = data[columns].copy()

    try:
        data["Period"] = pd.to_datetime(
            data["Period"],
            errors="raise",
        )
    except ValueError as exc:
        raise AnalyticsDataError(
            f"Invalid period values in {filename}"
        ) from exc

    if start_date is not None:
        data = data[
            data["Period"] >= pd.Timestamp(start_date)
        ]

    if end_date is not None:
        data = data[
            data["Period"] <= pd.Timestamp(end_date)
        ]

    if not include_partial:
        data = data[
            ~data["IsPartialPeriod"].astype(bool)
        ]

    data = data.sort_values("Period")

    data["Period"] = data["Period"].dt.strftime(
        "%Y-%m-%d"
    )

    return {
        "frequency": frequency,
        "currency": "GBP",
        "source": filename,
        "count": len(data),
        "records": to_records(data),
    }


def get_top_products(limit: int = 10) -> dict:
    """Return products ranked by historical revenue."""

    columns = [
        "StockCode",
        "Description",
        "Revenue",
        "QuantitySold",
        "Orders",
        "UniqueCustomers",
        "RevenueRank",
        "RevenueSharePct",
    ]

    data = load_report(
        "product_sales.csv",
        columns,
    )

    data = (
        data[columns]
        .sort_values(["RevenueRank", "StockCode"])
        .head(limit)
    )

    return {
        "currency": "GBP",
        "source": "product_sales.csv",
        "ranking_basis": "Revenue",
        "count": len(data),
        "records": to_records(data),
    }


def get_top_countries(limit: int = 10) -> dict:
    """Return countries ranked by historical revenue."""

    columns = [
        "Country",
        "Revenue",
        "QuantitySold",
        "Orders",
        "UniqueCustomers",
        "UniqueProducts",
        "AverageOrderValue",
        "RevenueRank",
        "RevenueSharePct",
    ]

    data = load_report(
        "country_sales.csv",
        columns,
    )

    data = (
        data[columns]
        .sort_values(["RevenueRank", "Country"])
        .head(limit)
    )

    return {
        "currency": "GBP",
        "source": "country_sales.csv",
        "ranking_basis": "Revenue",
        "count": len(data),
        "records": to_records(data),
    }