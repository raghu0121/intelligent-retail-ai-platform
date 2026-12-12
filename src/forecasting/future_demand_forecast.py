
"""Generate fixed-origin future retail demand forecasts."""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.recursive_forecast import (
    load_daily_history,
    initialize_history,
    recursive_predict,
    validate_recursive_output,
)

from src.forecasting.multi_horizon_evaluation import (
    create_baseline_predictions,
)

from src.forecasting.forecast_inference import (
    DemandForecastEngine,
)

from src.forecasting.final_model_refit import (
    calculate_hash,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "forecasting"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "future_forecasts"
)

METRICS_PATH = (
    REPORT_DIR
    / "multi_horizon_pooled_metrics.csv"
)

DATE_COLUMN = "DemandDate"

TARGET_COLUMN = "DemandQuantity"

PREDICTION_COLUMN = "PredictedDemand"

SUPPORTED_STRATEGIES = {
    "Recursive",
    "SeasonalNaive",
    "MovingAverage28",
}


# ==========================================================
# STRATEGY SELECTION
# ==========================================================


def select_forecasting_strategy(metrics):
    """Select one strategy for consistent forecast horizons."""

    required = {
        "Strategy",
        "HorizonDays",
        "CumulativeMAE",
    }

    if not required.issubset(metrics.columns):
        raise ValueError("Missing evaluation columns.")

    if metrics.duplicated(
        ["Strategy", "HorizonDays"]
    ).any():
        raise ValueError("Duplicate evaluation records.")

    if set(metrics["Strategy"]) != SUPPORTED_STRATEGIES:
        raise ValueError("Unexpected strategy population.")

    if set(metrics["HorizonDays"]) != {7, 30}:
        raise ValueError("Unexpected evaluation horizons.")

    if len(metrics) != 6:
        raise ValueError("Incomplete evaluation results.")

    errors = metrics["CumulativeMAE"].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite evaluation errors.")

    if (errors < 0).any():
        raise ValueError("Negative evaluation errors.")

    ranking = metrics.pivot(
        index="Strategy",
        columns="HorizonDays",
        values="CumulativeMAE",
    )

    ranking = ranking.rename(
        columns={
            7: "CumulativeMAE7",
            30: "CumulativeMAE30",
        }
    ).reset_index()

    if ranking.isna().any().any():
        raise ValueError("Incomplete strategy ranking.")

    ranking = ranking.sort_values([
        "CumulativeMAE30",
        "CumulativeMAE7",
        "Strategy",
    ]).reset_index(drop=True)

    ranking["Rank"] = np.arange(
        1,
        len(ranking) + 1,
    )

    ranking["Selected"] = ranking["Rank"].eq(1)

    selected = ranking.iloc[0]["Strategy"]

    return selected, ranking


# ==========================================================
# FUTURE FORECAST GENERATION
# ==========================================================


def generate_future_predictions(
    engine,
    histories,
    origin,
    strategy,
):
    """Generate a consistent 30-day forecast path."""

    if strategy == "Recursive":

        predictions = recursive_predict(
            engine,
            histories,
            origin,
            horizon=30,
        )

    elif strategy in {
        "SeasonalNaive",
        "MovingAverage28",
    }:

        predictions = create_baseline_predictions(
            histories,
            origin,
            strategy,
            horizon=30,
        )

    else:

        raise ValueError("Unsupported strategy.")

    validate_recursive_output(
        predictions,
        histories.keys(),
        origin,
        30,
    )

    predictions = predictions.rename(
        columns={
            DATE_COLUMN: "ForecastDate",
        }
    )

    predictions["Frequency"] = "Daily"

    predictions["ForecastType"] = "FixedOrigin"

    predictions["DemandBasis"] = (
        "HistoricalRecordedSales"
    )

    return predictions.sort_values([
        "StockCode",
        "ForecastDate",
    ]).reset_index(drop=True)


# ==========================================================
# PRODUCT-LEVEL HORIZON SUMMARY
# ==========================================================


def summarize_product_forecasts(predictions):
    """Aggregate daily predictions into planning horizons."""

    records = []

    for horizon in (7, 30):

        selected = predictions.loc[
            predictions["HorizonDay"].le(horizon)
        ]

        summary = (
            selected.groupby(
                "StockCode",
                as_index=False,
            )
            .agg(
                ForecastOrigin=(
                    "ForecastOrigin",
                    "first",
                ),
                ForecastStart=(
                    "ForecastDate",
                    "min",
                ),
                ForecastEnd=(
                    "ForecastDate",
                    "max",
                ),
                ForecastDays=(
                    "HorizonDay",
                    "size",
                ),
                ForecastQuantity=(
                    PREDICTION_COLUMN,
                    "sum",
                ),
                AverageDailyForecast=(
                    PREDICTION_COLUMN,
                    "mean",
                ),
                PeakDailyForecast=(
                    PREDICTION_COLUMN,
                    "max",
                ),
                Model=("Model", "first"),
                Strategy=("Strategy", "first"),
            )
        )

        if not summary["ForecastDays"].eq(
            horizon
        ).all():
            raise ValueError("Incomplete product horizon.")

        summary["HorizonDays"] = horizon

        summary["DemandBasis"] = (
            "HistoricalRecordedSales"
        )

        records.append(summary)

    return pd.concat(
        records,
        ignore_index=True,
    ).sort_values([
        "StockCode",
        "HorizonDays",
    ]).reset_index(drop=True)


# ==========================================================
# PORTFOLIO FORECAST
# ==========================================================


def summarize_portfolio(predictions):
    """Calculate total predicted demand for each future day."""

    return (
        predictions.groupby(
            [
                "ForecastOrigin",
                "ForecastDate",
                "HorizonDay",
                "Model",
                "Strategy",
            ],
            as_index=False,
        )
        .agg(
            Products=("StockCode", "nunique"),
            TotalPredictedDemand=(
                PREDICTION_COLUMN,
                "sum",
            ),
        )
        .sort_values("HorizonDay")
        .reset_index(drop=True)
    )


# ==========================================================
# PRODUCT COVERAGE
# ==========================================================


def build_coverage_report(
    history,
    histories,
    engine,
):
    """Document included and excluded historical products."""

    historical = set(
        history["StockCode"].astype(str)
    )

    known = set(engine.known_products)

    forecasted = set(histories)

    records = []

    for code in sorted(historical | known):

        if code in forecasted:

            status = "Forecasted"

        elif code not in known:

            status = "UnknownToSavedModel"

        else:

            status = "InsufficientEligibleHistory"

        records.append({
            "StockCode": code,
            "KnownToSavedModel": code in known,
            "ForecastIncluded": code in forecasted,
            "CoverageStatus": status,
        })

    return pd.DataFrame(records)


# ==========================================================
# VALIDATION
# ==========================================================


def validate_future_forecasts(
    predictions,
    summary,
    portfolio,
    coverage,
    histories,
    origin,
    strategy,
):
    """Validate output integrity and horizon reconciliation."""

    products = set(histories)

    seven = (
        summary.loc[
            summary["HorizonDays"].eq(7)
        ]
        .set_index("StockCode")
        .sort_index()
    )

    thirty = (
        summary.loc[
            summary["HorizonDays"].eq(30)
        ]
        .set_index("StockCode")
        .sort_index()
    )

    expected_seven = (
        predictions.loc[
            predictions["HorizonDay"].le(7)
        ]
        .groupby("StockCode")[PREDICTION_COLUMN]
        .sum()
        .sort_index()
    )

    expected_thirty = (
        predictions.groupby(
            "StockCode"
        )[PREDICTION_COLUMN]
        .sum()
        .sort_index()
    )

    checks = {
        "Nonempty future forecasts":
            not predictions.empty,

        "Correct daily forecast count":
            len(predictions) == len(products) * 30,

        "Correct product summary count":
            len(summary) == len(products) * 2,

        "Correct portfolio forecast count":
            len(portfolio) == 30,

        "Correct forecast product population":
            set(predictions["StockCode"]) == products,

        "Unique product-date keys":
            not predictions.duplicated([
                "StockCode",
                "ForecastDate",
            ]).any(),

        "Unique product-horizon keys":
            not summary.duplicated([
                "StockCode",
                "HorizonDays",
            ]).any(),

        "Correct forecast origin":
            predictions["ForecastOrigin"].eq(
                origin
            ).all(),

        "Correct first forecast date":
            predictions["ForecastDate"].min()
            == origin + pd.Timedelta(days=1),

        "Correct last forecast date":
            predictions["ForecastDate"].max()
            == origin + pd.Timedelta(days=30),

        "All forecast dates after origin":
            predictions["ForecastDate"].gt(
                origin
            ).all(),

        "Correct horizon-day alignment":
            predictions["ForecastDate"].eq(
                origin + pd.to_timedelta(
                    predictions["HorizonDay"],
                    unit="D",
                )
            ).all(),

        "Complete product horizons":
            predictions.groupby(
                "StockCode"
            ).size().eq(30).all(),

        "Correct forecasting strategy":
            predictions["Strategy"].eq(
                strategy
            ).all(),

        "Finite daily predictions":
            np.isfinite(
                predictions[PREDICTION_COLUMN]
            ).all(),

        "Nonnegative daily predictions":
            predictions[PREDICTION_COLUMN]
            .ge(0).all(),

        "Actual future demand excluded":
            TARGET_COLUMN not in predictions.columns,

        "Identical horizon populations":
            seven.index.equals(thirty.index),

        "Seven-day quantity reconciled":
            np.allclose(
                seven["ForecastQuantity"],
                expected_seven,
            ),

        "Thirty-day quantity reconciled":
            np.allclose(
                thirty["ForecastQuantity"],
                expected_thirty,
            ),

        "Thirty-day quantity not below seven-day":
            (
                thirty["ForecastQuantity"] + 1e-8
                >= seven["ForecastQuantity"]
            ).all(),

        "Portfolio quantity reconciled":
            np.isclose(
                portfolio[
                    "TotalPredictedDemand"
                ].sum(),
                predictions[PREDICTION_COLUMN].sum(),
            ),

        "Complete daily portfolio coverage":
            portfolio["Products"].eq(
                len(products)
            ).all(),

        "Coverage report reconciled":
            coverage["ForecastIncluded"].sum()
            == len(products),

        "Unique coverage products":
            coverage["StockCode"].is_unique,
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nFUTURE FORECAST VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():

        raise AssertionError(
            "Future forecast validation failed."
        )

    return validation


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_hash = calculate_hash(METRICS_PATH)

    metrics = pd.read_csv(METRICS_PATH)

    strategy, ranking = (
        select_forecasting_strategy(metrics)
    )

    print("STRATEGY RANKING")

    print(
        ranking.round({
            "CumulativeMAE7": 4,
            "CumulativeMAE30": 4,
        }).to_string(index=False)
    )

    print("\nSelected strategy:", strategy)

    engine = DemandForecastEngine("D")

    history = load_daily_history()

    origin = pd.Timestamp(
        history[DATE_COLUMN].max()
    )

    histories = initialize_history(
        history,
        origin,
        engine.known_products,
    )

    print("Forecast origin:", origin.date())

    print("Historical products:",
          history["StockCode"].nunique())

    print("Eligible forecast products:",
          len(histories))

    predictions = generate_future_predictions(
        engine,
        histories,
        origin,
        strategy,
    )

    summary = summarize_product_forecasts(
        predictions
    )

    portfolio = summarize_portfolio(
        predictions
    )

    coverage = build_coverage_report(
        history,
        histories,
        engine,
    )

    validation = validate_future_forecasts(
        predictions,
        summary,
        portfolio,
        coverage,
        histories,
        origin,
        strategy,
    )

    # Save detailed data locally for integration.

    daily_path = (
        OUTPUT_DIR / "future_daily_forecasts.parquet"
    )

    predictions.to_parquet(
        daily_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    summary_path = (
        OUTPUT_DIR / "future_product_forecasts.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    coverage_path = (
        OUTPUT_DIR / "future_forecast_coverage.csv"
    )

    coverage.to_csv(
        coverage_path,
        index=False,
    )

    # Save compact evaluation and portfolio reports.

    reports = {
        "future_forecast_strategy_ranking.csv":
            ranking,

        "future_portfolio_forecast.csv":
            portfolio,

        "future_forecast_validation.csv":
            validation,

        "future_forecast_coverage_summary.csv":
            coverage["CoverageStatus"]
            .value_counts()
            .rename_axis("CoverageStatus")
            .reset_index(name="Products"),
    }

    for filename, frame in reports.items():

        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    # Verify persistence of the detailed forecasts.

    restored = pd.read_parquet(daily_path)

    pd.testing.assert_frame_equal(
        predictions,
        restored,
    )

    assert calculate_hash(
        METRICS_PATH
    ) == metrics_hash

    manifest = {
        "schema_version": 1,

        "forecast_origin": str(origin.date()),

        "forecast_start": str(
            predictions["ForecastDate"].min().date()
        ),

        "forecast_end": str(
            predictions["ForecastDate"].max().date()
        ),

        "strategy": strategy,

        "model": str(
            predictions["Model"].iloc[0]
        ),

        "horizons_days": [7, 30],

        "forecast_products": len(histories),

        "daily_forecast_rows": len(predictions),

        "product_summary_rows": len(summary),

        "selection_metric": "CumulativeMAE30",

        "secondary_metric": "CumulativeMAE7",

        "selection_evidence":
            "RetrospectiveMultiHorizonEvaluation",

        "independent_test_after_selection": False,

        "model_retrained": False,

        "future_actuals_used": False,

        "prediction_intervals_generated": False,

        "evaluation_sha256": metrics_hash,

        "reference_model_sha256":
            engine.model_hash,

        "daily_forecast_sha256":
            calculate_hash(daily_path),

        "product_summary_sha256":
            calculate_hash(summary_path),

        "coverage_sha256":
            calculate_hash(coverage_path),
    }

    manifest_path = (
        REPORT_DIR / "future_forecast_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nFORECAST HORIZON SUMMARY")

    totals = (
        summary.groupby(
            "HorizonDays",
            as_index=False,
        )
        .agg(
            Products=("StockCode", "nunique"),
            TotalForecastQuantity=(
                "ForecastQuantity",
                "sum",
            ),
        )
    )

    print(
        totals.round({
            "TotalForecastQuantity": 2,
        }).to_string(index=False)
    )

    print("\nPRODUCT COVERAGE")

    print(
        reports[
            "future_forecast_coverage_summary.csv"
        ].to_string(index=False)
    )

    print("\nForecast rows:", len(predictions))

    print("Product summary rows:", len(summary))

    print("Validation checks passed:", len(validation))

    print("Parquet persistence: PASSED")

    print("Models retrained: NO")

    print("Future actual demand used: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("FUTURE DEMAND FORECASTING COMPLETED")


if __name__ == "__main__":
    main()

