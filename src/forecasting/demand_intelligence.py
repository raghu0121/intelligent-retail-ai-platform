
"""Convert demand forecasts into retail decision intelligence."""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.recursive_forecast import (
    load_daily_history,
)

from src.forecasting.final_model_refit import (
    calculate_hash,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "future_forecasts"
)

MANIFEST_PATH = (
    REPORT_DIR / "future_forecast_manifest.json"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "future_product_forecasts.csv"
)

DAILY_PATH = (
    OUTPUT_DIR / "future_daily_forecasts.parquet"
)

TREND_THRESHOLD = 20.0

LOW_DEMAND_QUANTILE = 0.20

HIGH_DEMAND_QUANTILE = 0.80

TOP_PRODUCTS = 20


# ==========================================================
# LOAD VERIFIED FORECASTS
# ==========================================================


def load_verified_forecasts():

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported forecast schema.")

    if manifest["future_actuals_used"] is not False:
        raise ValueError("Invalid forecast provenance.")

    if (
        calculate_hash(SUMMARY_PATH)
        != manifest["product_summary_sha256"]
    ):
        raise ValueError("Forecast summary hash mismatch.")

    if (
        calculate_hash(DAILY_PATH)
        != manifest["daily_forecast_sha256"]
    ):
        raise ValueError("Daily forecast hash mismatch.")

    summary = pd.read_csv(
        SUMMARY_PATH,
        dtype={"StockCode": str},
        parse_dates=[
            "ForecastOrigin",
            "ForecastStart",
            "ForecastEnd",
        ],
    )

    origin = pd.Timestamp(
        manifest["forecast_origin"]
    )

    if len(summary) != manifest["product_summary_rows"]:
        raise ValueError("Forecast row count mismatch.")

    if summary.duplicated([
        "StockCode",
        "HorizonDays",
    ]).any():
        raise ValueError("Duplicate forecast keys.")

    if not summary["ForecastOrigin"].eq(origin).all():
        raise ValueError("Forecast origin mismatch.")

    if not summary["Strategy"].eq(
        manifest["strategy"]
    ).all():
        raise ValueError("Forecast strategy mismatch.")

    if not summary["Model"].eq(
        manifest["model"]
    ).all():
        raise ValueError("Forecast model mismatch.")

    if set(summary["HorizonDays"]) != {7, 30}:
        raise ValueError("Unexpected forecast horizons.")

    if not summary.groupby(
        "StockCode"
    ).size().eq(2).all():
        raise ValueError("Incomplete product horizons.")

    quantities = summary["ForecastQuantity"].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(quantities).all():
        raise ValueError("Nonfinite forecast quantities.")

    if (quantities < 0).any():
        raise ValueError("Negative forecast quantities.")

    return summary, manifest


# ==========================================================
# HISTORICAL DEMAND
# ==========================================================


def calculate_recent_demand(history, origin, products):

    origin = pd.Timestamp(origin)

    products = set(products)

    available = history.loc[
        history["DemandDate"].le(origin)
        & history["StockCode"].isin(products)
    ].copy()

    recent = available.loc[
        available["DemandDate"].gt(
            origin - pd.Timedelta(days=30)
        )
    ]

    recent = recent.assign(
        RecordedSalesDay=recent["DemandQuantity"].gt(0)
    )

    statistics = (
        recent.groupby(
            "StockCode",
            as_index=False,
        )
        .agg(
            HistoricalDemand30=(
                "DemandQuantity", "sum"
            ),
            HistoricalDays30=(
                "DemandDate", "size"
            ),
            HistoricalNonzeroDays30=(
                "RecordedSalesDay", "sum"
            ),
        )
    )

    last_seven = (
        recent.loc[
            recent["DemandDate"].gt(
                origin - pd.Timedelta(days=7)
            )
        ]
        .groupby("StockCode")["DemandQuantity"]
        .sum()
        .rename("HistoricalDemand7")
        .reset_index()
    )

    last_sale = (
        available.loc[
            available["DemandQuantity"].gt(0)
        ]
        .groupby("StockCode")["DemandDate"]
        .max()
        .rename("LastRecordedSale")
        .reset_index()
    )

    statistics = statistics.merge(
        last_seven,
        on="StockCode",
        how="left",
        validate="one_to_one",
    )

    statistics = statistics.merge(
        last_sale,
        on="StockCode",
        how="left",
        validate="one_to_one",
    )

    statistics["DaysSinceLastSale"] = (
        origin - statistics["LastRecordedSale"]
    ).dt.days

    if set(statistics["StockCode"]) != products:
        raise ValueError("Historical product mismatch.")

    if statistics["HistoricalDemand7"].isna().any():
        raise ValueError("Missing seven-day history.")

    return statistics


# ==========================================================
# DEMAND TREND CLASSIFICATION
# ==========================================================


def classify_demand_trend(
    historical,
    forecast,
    threshold=TREND_THRESHOLD,
):

    historical = float(historical)

    forecast = float(forecast)

    if not np.isfinite([historical, forecast]).all():
        raise ValueError("Nonfinite demand values.")

    if historical < 0 or forecast < 0:
        raise ValueError("Negative demand values.")

    if not 0 < threshold <= 100:
        raise ValueError("Invalid trend threshold.")

    if historical == 0:

        if forecast == 0:
            return "No Demand"

        return "Emerging"

    change = (
        (forecast - historical)
        / historical
        * 100
    )

    if change >= threshold:
        return "Increasing"

    if change <= -threshold:
        return "Decreasing"

    return "Stable"


# ==========================================================
# DEMAND VOLUME CLASSIFICATION
# ==========================================================


def classify_demand_volume(quantities):

    quantities = np.asarray(
        quantities,
        dtype="float64",
    )

    if not np.isfinite(quantities).all():
        raise ValueError("Nonfinite demand quantities.")

    if (quantities < 0).any():
        raise ValueError("Negative demand quantities.")

    positive = quantities[quantities > 0]

    if len(positive) == 0:

        return (
            np.full(
                len(quantities),
                "No Demand",
                dtype=object,
            ),
            0.0,
            0.0,
        )

    low = float(
        np.quantile(
            positive,
            LOW_DEMAND_QUANTILE,
        )
    )

    high = float(
        np.quantile(
            positive,
            HIGH_DEMAND_QUANTILE,
        )
    )

    labels = np.full(
        len(quantities),
        "Medium Demand",
        dtype=object,
    )

    if low < high:

        labels[
            (quantities > 0)
            & (quantities <= low)
        ] = "Low Demand"

        labels[
            quantities >= high
        ] = "High Demand"

    # If both thresholds are identical, retain
    # Medium Demand rather than arbitrarily splitting ties.

    labels[quantities == 0] = "No Demand"

    return labels, low, high


# ==========================================================
# BUSINESS RECOMMENDATIONS
# ==========================================================


def assign_stocking_priority(volume, trend):

    if volume == "No Demand":
        return "Review Inactive Product"

    if (
        volume == "High Demand"
        and trend in {"Increasing", "Emerging"}
    ):
        return "Urgent Planning Review"

    if volume == "High Demand":
        return "High Priority"

    if trend in {"Increasing", "Emerging"}:
        return "Monitor Increasing Demand"

    if trend == "Decreasing":
        return "Review Stocking Levels"

    if volume == "Low Demand":
        return "Low Priority"

    return "Routine Monitoring"


def recommend_action(volume, trend):

    if volume == "No Demand":
        return "Review product activity before replenishment"

    if trend == "Emerging":
        return "Investigate renewed demand and stock availability"

    if trend == "Decreasing":
        return "Review procurement to limit excess inventory"

    if volume == "High Demand" and trend == "Increasing":
        return "Prioritize availability and review replenishment"

    if volume == "High Demand":
        return "Maintain availability and monitor inventory"

    if trend == "Increasing":
        return "Review future stocking requirements"

    if volume == "Low Demand":
        return "Avoid unnecessary stock accumulation"

    return "Maintain routine inventory monitoring"


# ==========================================================
# BUILD PRODUCT INTELLIGENCE
# ==========================================================


def build_demand_intelligence(summary, history, origin):

    seven = summary.loc[
        summary["HorizonDays"].eq(7),
        ["StockCode", "ForecastQuantity"],
    ].rename(
        columns={
            "ForecastQuantity": "ForecastDemand7"
        }
    )

    thirty = summary.loc[
        summary["HorizonDays"].eq(30),
        [
            "StockCode",
            "ForecastOrigin",
            "ForecastStart",
            "ForecastEnd",
            "ForecastQuantity",
            "AverageDailyForecast",
            "PeakDailyForecast",
            "Model",
            "Strategy",
            "DemandBasis",
        ],
    ].rename(
        columns={
            "ForecastQuantity": "ForecastDemand30"
        }
    )

    if set(seven["StockCode"]) != set(thirty["StockCode"]):
        raise ValueError("Forecast populations differ.")

    result = thirty.merge(
        seven,
        on="StockCode",
        validate="one_to_one",
    )

    recent = calculate_recent_demand(
        history,
        origin,
        result["StockCode"],
    )

    result = result.merge(
        recent,
        on="StockCode",
        validate="one_to_one",
    )

    for horizon in (7, 30):

        historical = result[
            f"HistoricalDemand{horizon}"
        ]

        forecast = result[
            f"ForecastDemand{horizon}"
        ]

        result[f"DemandChangeUnits{horizon}"] = (
            forecast - historical
        )

        result[f"DemandChangePct{horizon}"] = (
            100
            * (forecast - historical)
            / historical.where(historical.gt(0))
        )

    result["ComparableHistory30"] = (
        result["HistoricalDays30"].eq(30)
    )

    result["DemandTrend"] = [
        classify_demand_trend(actual, forecast)
        if comparable
        else "Insufficient History"
        for actual, forecast, comparable in zip(
            result["HistoricalDemand30"],
            result["ForecastDemand30"],
            result["ComparableHistory30"],
        )
    ]

    labels, low, high = classify_demand_volume(
        result["ForecastDemand30"]
    )

    result["DemandVolumeClass"] = labels

    result["StockingPriority"] = [
        assign_stocking_priority(volume, trend)
        for volume, trend in zip(
            result["DemandVolumeClass"],
            result["DemandTrend"],
        )
    ]

    result["RecommendedAction"] = [
        recommend_action(volume, trend)
        for volume, trend in zip(
            result["DemandVolumeClass"],
            result["DemandTrend"],
        )
    ]

    result["DemandRank30"] = (
        result["ForecastDemand30"]
        .rank(method="min", ascending=False)
        .astype("int64")
    )

    result["DemandRank7"] = (
        result["ForecastDemand7"]
        .rank(method="min", ascending=False)
        .astype("int64")
    )

    total = result["ForecastDemand30"].sum()

    result["ForecastDemandSharePct"] = (
        result["ForecastDemand30"] / total * 100
        if total > 0
        else 0.0
    )

    result["DemandTrendThresholdPct"] = TREND_THRESHOLD

    result["LowDemandThreshold"] = low

    result["HighDemandThreshold"] = high

    result = result.sort_values([
        "DemandRank30",
        "StockCode",
    ]).reset_index(drop=True)

    return result


# ==========================================================
# BUSINESS REPORTS
# ==========================================================


def build_business_reports(data):

    volume = (
        data.groupby(
            "DemandVolumeClass",
            as_index=False,
        )
        .agg(
            Products=("StockCode", "size"),
            ForecastDemand7=("ForecastDemand7", "sum"),
            ForecastDemand30=("ForecastDemand30", "sum"),
        )
    )

    trend = (
        data.groupby(
            "DemandTrend",
            as_index=False,
        )
        .agg(
            Products=("StockCode", "size"),
            HistoricalDemand30=(
                "HistoricalDemand30", "sum"
            ),
            ForecastDemand30=(
                "ForecastDemand30", "sum"
            ),
        )
    )

    priority = (
        data.groupby(
            "StockingPriority",
            as_index=False,
        )
        .agg(
            Products=("StockCode", "size"),
            ForecastDemand7=("ForecastDemand7", "sum"),
            ForecastDemand30=("ForecastDemand30", "sum"),
        )
    )

    for frame in (volume, trend, priority):

        frame["ProductSharePct"] = (
            frame["Products"] / len(data) * 100
        )

    columns = [
        "StockCode",
        "ForecastDemand7",
        "ForecastDemand30",
        "HistoricalDemand30",
        "DemandChangeUnits30",
        "DemandChangePct30",
        "DemandVolumeClass",
        "DemandTrend",
        "StockingPriority",
    ]

    high = data.loc[
        data["DemandVolumeClass"].eq("High Demand")
    ].head(TOP_PRODUCTS)

    low = (
        data.loc[
            data["DemandVolumeClass"].eq("Low Demand")
        ]
        .sort_values(["ForecastDemand30", "StockCode"])
        .head(TOP_PRODUCTS)
    )

    increasing = (
        data.loc[
            data["DemandTrend"].eq("Increasing")
        ]
        .sort_values(
            ["DemandChangeUnits30", "StockCode"],
            ascending=[False, True],
        )
        .head(TOP_PRODUCTS)
    )

    decreasing = (
        data.loc[
            data["DemandTrend"].eq("Decreasing")
        ]
        .sort_values(
            ["DemandChangeUnits30", "StockCode"]
        )
        .head(TOP_PRODUCTS)
    )

    emerging = (
        data.loc[
            data["DemandTrend"].eq("Emerging")
        ]
        .sort_values(
            ["ForecastDemand30", "StockCode"],
            ascending=[False, True],
        )
        .head(TOP_PRODUCTS)
    )

    return {
        "demand_volume_summary.csv": volume,
        "demand_trend_summary.csv": trend,
        "demand_stocking_priority_summary.csv": priority,
        "top_high_demand_products.csv": high[columns],
        "top_low_demand_products.csv": low[columns],
        "top_increasing_demand_products.csv": increasing[columns],
        "top_decreasing_demand_products.csv": decreasing[columns],
        "top_emerging_demand_products.csv": emerging[columns],
    }


# ==========================================================
# VALIDATION
# ==========================================================


def validate_intelligence(data, summary, reports, origin):

    historical = data["HistoricalDemand30"]

    positive = historical.gt(0)

    zero = historical.eq(0)

    expected_change = (
        100
        * (
            data.loc[positive, "ForecastDemand30"]
            - historical.loc[positive]
        )
        / historical.loc[positive]
    )

    expected_seven = summary.loc[
        summary["HorizonDays"].eq(7),
        "ForecastQuantity",
    ].sum()

    expected_thirty = summary.loc[
        summary["HorizonDays"].eq(30),
        "ForecastQuantity",
    ].sum()

    checks = {
        "Nonempty intelligence output":
            not data.empty,

        "Unique product keys":
            data["StockCode"].is_unique,

        "Correct product population":
            set(data["StockCode"]) == set(summary["StockCode"]),

        "Correct forecast origin":
            data["ForecastOrigin"].eq(origin).all(),

        "Seven-day quantities reconciled":
            np.isclose(
                data["ForecastDemand7"].sum(),
                expected_seven,
            ),

        "Thirty-day quantities reconciled":
            np.isclose(
                data["ForecastDemand30"].sum(),
                expected_thirty,
            ),

        "Nonnegative forecasts":
            data[
                ["ForecastDemand7", "ForecastDemand30"]
            ].ge(0).all().all(),

        "Nonnegative historical demand":
            data[
                ["HistoricalDemand7", "HistoricalDemand30"]
            ].ge(0).all().all(),

        "Seven-day forecast within thirty-day":
            (
                data["ForecastDemand7"]
                <= data["ForecastDemand30"] + 1e-8
            ).all(),

        "Seven-day history within thirty-day":
            (
                data["HistoricalDemand7"]
                <= data["HistoricalDemand30"]
            ).all(),

        "Historical days valid":
            data["HistoricalDays30"].between(1, 30).all(),

        "Nonzero days valid":
            (
                data["HistoricalNonzeroDays30"]
                <= data["HistoricalDays30"]
            ).all(),

        "Historical dates do not exceed origin":
            data["LastRecordedSale"].dropna().le(origin).all(),

        "Correct percentage calculations":
            np.allclose(
                data.loc[positive, "DemandChangePct30"],
                expected_change,
            ),

        "Undefined zero-base percentages preserved":
            data.loc[zero, "DemandChangePct30"].isna().all(),

        "Correct zero-demand classification":
            data["DemandVolumeClass"].eq("No Demand").equals(
                data["ForecastDemand30"].eq(0)
            ),

        "Correct trend classification":
            all(
                trend == (
                    classify_demand_trend(actual, forecast)
                    if comparable
                    else "Insufficient History"
                )
                for actual, forecast, comparable, trend in zip(
                    historical,
                    data["ForecastDemand30"],
                    data["ComparableHistory30"],
                    data["DemandTrend"],
                )
            ),

        "Valid demand ranks":
            data["DemandRank30"].between(1, len(data)).all(),

        "Recommendations available":
            data["RecommendedAction"].notna().all(),

        "Stocking priorities available":
            data["StockingPriority"].notna().all(),

        "Volume report reconciled":
            reports["demand_volume_summary.csv"][
                "Products"
            ].sum() == len(data),

        "Trend report reconciled":
            reports["demand_trend_summary.csv"][
                "Products"
            ].sum() == len(data),

        "Priority report reconciled":
            reports["demand_stocking_priority_summary.csv"][
                "Products"
            ].sum() == len(data),

        "Forecast demand shares reconciled":
            np.isclose(
                data["ForecastDemandSharePct"].sum(),
                100 if expected_thirty > 0 else 0,
            ),

        "Top product report sizes valid":
            all(
                len(frame) <= TOP_PRODUCTS
                for name, frame in reports.items()
                if name.startswith("top_")
            ),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nDEMAND INTELLIGENCE VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():
        raise AssertionError("Demand intelligence validation failed.")

    return validation


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    summary, manifest = load_verified_forecasts()

    origin = pd.Timestamp(
        manifest["forecast_origin"]
    )

    history = load_daily_history()

    if history["DemandDate"].max() < origin:
        raise ValueError("Historical forecast origin unavailable.")

    intelligence = build_demand_intelligence(
        summary,
        history,
        origin,
    )

    reports = build_business_reports(intelligence)

    validation = validate_intelligence(
        intelligence,
        summary,
        reports,
        origin,
    )

    reports["demand_intelligence_validation.csv"] = (
        validation
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "product_demand_intelligence.csv"
    )

    intelligence.to_csv(
        output_path,
        index=False,
    )

    for filename, frame in reports.items():

        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        print("Saved:", filename)

    print("\nDEMAND VOLUME DISTRIBUTION")

    print(
        intelligence["DemandVolumeClass"]
        .value_counts()
        .to_string()
    )

    print("\nDEMAND TREND DISTRIBUTION")

    print(
        intelligence["DemandTrend"]
        .value_counts()
        .to_string()
    )

    print("\nSTOCKING PRIORITIES")

    print(
        intelligence["StockingPriority"]
        .value_counts()
        .to_string()
    )

    print("\nTOP 10 FORECAST PRODUCTS")

    print(
        intelligence[[
            "StockCode",
            "ForecastDemand7",
            "ForecastDemand30",
            "DemandTrend",
            "StockingPriority",
        ]]
        .head(10)
        .round({
            "ForecastDemand7": 2,
            "ForecastDemand30": 2,
        })
        .to_string(index=False)
    )

    metadata = {
        "schema_version": 1,
        "forecast_origin": str(origin.date()),
        "strategy": manifest["strategy"],
        "products": len(intelligence),
        "trend_threshold_pct": TREND_THRESHOLD,
        "low_demand_quantile": LOW_DEMAND_QUANTILE,
        "high_demand_quantile": HIGH_DEMAND_QUANTILE,
        "low_demand_threshold": float(
            intelligence["LowDemandThreshold"].iloc[0]
        ),
        "high_demand_threshold": float(
            intelligence["HighDemandThreshold"].iloc[0]
        ),
        "validation_checks": len(validation),
        "forecast_manifest_sha256": calculate_hash(
            MANIFEST_PATH
        ),
        "intelligence_sha256": calculate_hash(
            output_path
        ),
        "actual_inventory_available": False,
        "automatic_purchase_orders": False,
    }

    (
        REPORT_DIR / "demand_intelligence_manifest.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nProducts analyzed:", len(intelligence))

    print("Validation checks passed:", len(validation))

    print("CSV reports generated:", len(reports))

    print("Integration CSV files: 1")

    print("JSON manifests: 1")

    print("Models retrained: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("DEMAND INTELLIGENCE COMPLETED")


if __name__ == "__main__":
    main()
