
"""Evaluate fixed-origin multi-step demand forecasts."""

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

from src.forecasting.forecast_inference import (
    DemandForecastEngine,
)

from src.forecasting.forecast_metrics import (
    evaluate_forecast,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT / "reports" / "forecasting"
)

PREDICTION_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "multi_horizon"
)

FORECAST_ORIGINS = [
    pd.Timestamp("2011-07-31"),
    pd.Timestamp("2011-08-31"),
    pd.Timestamp("2011-09-30"),
    pd.Timestamp("2011-10-31"),
]

HORIZONS = (7, 30)

STRATEGIES = (
    "Recursive",
    "SeasonalNaive",
    "MovingAverage28",
)

DATE_COLUMN = "DemandDate"

TARGET_COLUMN = "DemandQuantity"

PREDICTION_COLUMN = "PredictedDemand"

KEY_COLUMNS = [
    "StockCode",
    DATE_COLUMN,
    "ForecastOrigin",
    "HorizonDay",
]


def create_baseline_predictions(
    histories,
    origin,
    strategy,
    horizon=30,
):
    """Generate fixed-origin baseline predictions."""

    if strategy not in (
        "SeasonalNaive",
        "MovingAverage28",
    ):
        raise ValueError("Unknown baseline strategy.")

    if not 1 <= horizon <= 30:
        raise ValueError("Invalid forecast horizon.")

    origin = pd.Timestamp(origin)

    records = []

    for code, history in histories.items():

        values = np.asarray(
            history,
            dtype="float64",
        )

        if len(values) < 28:
            raise ValueError(
                "Insufficient baseline history."
            )

        if not np.isfinite(values).all():
            raise ValueError("Nonfinite demand.")

        if (values < 0).any():
            raise ValueError("Negative demand.")

        last_week = values[-7:]

        average = values[-28:].mean()

        for step in range(1, horizon + 1):

            if strategy == "SeasonalNaive":

                prediction = last_week[
                    (step - 1) % 7
                ]

            else:

                prediction = average

            records.append({
                "StockCode": code,
                DATE_COLUMN: (
                    origin
                    + pd.Timedelta(days=step)
                ),
                "ForecastOrigin": origin,
                "HorizonDay": step,
                PREDICTION_COLUMN: float(prediction),
                "Model": strategy,
                "Strategy": strategy,
            })

    result = pd.DataFrame(records)

    validate_recursive_output(
        result,
        histories.keys(),
        origin,
        horizon,
    )

    return result


def attach_actual_demand(
    predictions,
    history,
):
    """Attach actual demand only after forecasting."""

    actual = history[
        [
            "StockCode",
            DATE_COLUMN,
            TARGET_COLUMN,
        ]
    ]

    result = predictions.merge(
        actual,
        on=["StockCode", DATE_COLUMN],
        how="left",
        validate="many_to_one",
    )

    if result[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Missing evaluation observations."
        )

    if len(result) != len(predictions):
        raise ValueError(
            "Unexpected evaluation row count."
        )

    result["Error"] = (
        result[PREDICTION_COLUMN]
        - result[TARGET_COLUMN]
    )

    result["AbsoluteError"] = (
        result["Error"].abs()
    )

    return result


def evaluate_horizon(data, horizon):
    """Calculate daily and cumulative accuracy."""

    selected = data.loc[
        data["HorizonDay"].le(horizon)
    ].copy()

    if selected.empty:
        raise ValueError("Empty evaluation horizon.")

    daily_metrics = evaluate_forecast(
        selected[TARGET_COLUMN],
        selected[PREDICTION_COLUMN],
    )

    cumulative = (
        selected.groupby(
            ["ForecastOrigin", "StockCode"],
            as_index=False,
        )
        .agg(
            ActualDemand=(TARGET_COLUMN, "sum"),
            PredictedDemand=(
                PREDICTION_COLUMN,
                "sum",
            ),
            ForecastDays=("HorizonDay", "size"),
        )
    )

    if not cumulative["ForecastDays"].eq(
        horizon
    ).all():
        raise ValueError(
            "Incomplete cumulative horizon."
        )

    cumulative_metrics = evaluate_forecast(
        cumulative["ActualDemand"],
        cumulative["PredictedDemand"],
    )

    return {
        "HorizonDays": horizon,
        "Products": selected["StockCode"].nunique(),
        "ForecastOrigins": (
            selected["ForecastOrigin"].nunique()
        ),
        "DailyObservations": len(selected),
        "ProductOriginObservations": len(cumulative),
        "ActualQuantity": daily_metrics[
            "ActualQuantity"
        ],
        "PredictedQuantity": daily_metrics[
            "PredictedQuantity"
        ],
        "DailyMAE": daily_metrics["MAE"],
        "DailyRMSE": daily_metrics["RMSE"],
        "DailyWAPE": daily_metrics["WAPE"],
        "DailyBiasPct": daily_metrics["BiasPct"],
        "CumulativeMAE": cumulative_metrics["MAE"],
        "CumulativeRMSE": cumulative_metrics["RMSE"],
        "CumulativeWAPE": cumulative_metrics["WAPE"],
        "CumulativeBiasPct": cumulative_metrics[
            "BiasPct"
        ],
    }


def build_evaluation_reports(predictions):
    """Create origin-level and pooled evaluation reports."""

    origin_records = []

    pooled_records = []

    for (origin, strategy), group in (
        predictions.groupby(
            ["ForecastOrigin", "Strategy"]
        )
    ):

        for horizon in HORIZONS:

            origin_records.append({
                "ForecastOrigin": origin,
                "Strategy": strategy,
                **evaluate_horizon(group, horizon),
            })

    for strategy, group in predictions.groupby(
        "Strategy"
    ):

        for horizon in HORIZONS:

            pooled_records.append({
                "Strategy": strategy,
                **evaluate_horizon(group, horizon),
            })

    origin_metrics = pd.DataFrame(
        origin_records
    )

    pooled_metrics = pd.DataFrame(
        pooled_records
    )

    pooled_metrics = pooled_metrics.sort_values(
        ["HorizonDays", "CumulativeMAE"]
    ).reset_index(drop=True)

    return origin_metrics, pooled_metrics


def build_horizon_day_metrics(predictions):
    """Measure error accumulation by forecast day."""

    records = []

    for (strategy, day), group in (
        predictions.groupby(
            ["Strategy", "HorizonDay"]
        )
    ):

        metrics = evaluate_forecast(
            group[TARGET_COLUMN],
            group[PREDICTION_COLUMN],
        )

        records.append({
            "Strategy": strategy,
            "HorizonDay": day,
            "Observations": len(group),
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "WAPE": metrics["WAPE"],
            "BiasPct": metrics["BiasPct"],
        })

    return pd.DataFrame(records)


def build_strategy_comparison(pooled_metrics):
    """Compare recursive forecasts against both baselines."""

    records = []

    for horizon in HORIZONS:

        selected = pooled_metrics.loc[
            pooled_metrics["HorizonDays"].eq(horizon)
        ]

        recursive = selected.loc[
            selected["Strategy"].eq("Recursive")
        ].iloc[0]

        for baseline in (
            "SeasonalNaive",
            "MovingAverage28",
        ):

            reference = selected.loc[
                selected["Strategy"].eq(baseline)
            ].iloc[0]

            baseline_mae = reference["CumulativeMAE"]

            improvement = (
                100
                * (
                    baseline_mae
                    - recursive["CumulativeMAE"]
                )
                / baseline_mae
                if baseline_mae > 0
                else np.nan
            )

            records.append({
                "HorizonDays": horizon,
                "ReferenceStrategy": baseline,
                "RecursiveCumulativeMAE": (
                    recursive["CumulativeMAE"]
                ),
                "BaselineCumulativeMAE": baseline_mae,
                "MAEImprovementPct": improvement,
                "RecursiveBetter": (
                    recursive["CumulativeMAE"]
                    < baseline_mae
                ),
            })

    return pd.DataFrame(records)


def validate_evaluation(
    predictions,
    origin_metrics,
    pooled_metrics,
    day_metrics,
    comparison,
    population,
):
    """Verify coverage and evaluation consistency."""

    expected_rows = (
        len(population)
        * len(FORECAST_ORIGINS)
        * len(STRATEGIES)
        * 30
    )

    checks = {
        "Predictions not empty":
            not predictions.empty,

        "Expected prediction row count":
            len(predictions) == expected_rows,

        "Expected forecast origins":
            set(predictions["ForecastOrigin"])
            == set(FORECAST_ORIGINS),

        "Expected forecasting strategies":
            set(predictions["Strategy"])
            == set(STRATEGIES),

        "Expected forecast days":
            set(predictions["HorizonDay"])
            == set(range(1, 31)),

        "No duplicate prediction keys":
            not predictions.duplicated(
                KEY_COLUMNS + ["Strategy"]
            ).any(),

        "All predictions finite":
            np.isfinite(
                predictions[PREDICTION_COLUMN]
            ).all(),

        "All predictions nonnegative":
            predictions[PREDICTION_COLUMN]
            .ge(0).all(),

        "Actual demand finite":
            np.isfinite(
                predictions[TARGET_COLUMN]
            ).all(),

        "Actual demand nonnegative":
            predictions[TARGET_COLUMN].ge(0).all(),

        "Actual demand after forecast origin":
            predictions[DATE_COLUMN].gt(
                predictions["ForecastOrigin"]
            ).all(),

        "Correct horizon dates":
            predictions[DATE_COLUMN].eq(
                predictions["ForecastOrigin"]
                + pd.to_timedelta(
                    predictions["HorizonDay"],
                    unit="D",
                )
            ).all(),

        "Evaluation starts in test period":
            predictions[DATE_COLUMN].min()
            >= pd.Timestamp("2011-08-01"),

        "Evaluation ends in test period":
            predictions[DATE_COLUMN].max()
            <= pd.Timestamp("2011-12-08"),

        "Identical product population":
            set(predictions["StockCode"])
            == set(population),

        "Complete product-origin-strategy coverage":
            predictions.groupby([
                "StockCode",
                "ForecastOrigin",
                "Strategy",
            ]).size().eq(30).all(),

        "Identical actuals across strategies":
            predictions.groupby(
                KEY_COLUMNS
            )[TARGET_COLUMN].nunique().eq(1).all(),

        "All strategies evaluated per key":
            predictions.groupby(
                KEY_COLUMNS
            ).size().eq(len(STRATEGIES)).all(),

        "Correct origin-level metric count":
            len(origin_metrics) == 24,

        "Correct pooled metric count":
            len(pooled_metrics) == 6,

        "Correct horizon-day metric count":
            len(day_metrics) == 90,

        "Correct baseline comparison count":
            len(comparison) == 4,

        "Nonnegative cumulative MAE":
            pooled_metrics["CumulativeMAE"]
            .ge(0).all(),

        "Nonnegative daily MAE":
            pooled_metrics["DailyMAE"].ge(0).all(),

        "Daily and cumulative RMSE finite":
            np.isfinite(
                pooled_metrics[
                    ["DailyRMSE", "CumulativeRMSE"]
                ].to_numpy()
            ).all(),

        "Correct error calculation":
            np.allclose(
                predictions["Error"],
                predictions[PREDICTION_COLUMN]
                - predictions[TARGET_COLUMN],
            ),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": (
                "PASSED" if passed else "FAILED"
            ),
        }
        for name, passed in checks.items()
    ])

    print("\nEVALUATION VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():

        raise AssertionError(
            "Multi-horizon evaluation failed."
        )

    return validation


def main():
    """Execute retrospective multi-horizon evaluation."""

    start_time = perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    engine = DemandForecastEngine("D")

    history = load_daily_history()

    # Freeze the evaluation population using information
    # available at the first forecast origin only.

    initial_histories = initialize_history(
        history,
        FORECAST_ORIGINS[0],
        engine.known_products,
    )

    population = set(initial_histories)

    del initial_histories

    print("Selected model:", engine.model_name)

    print("Evaluation products:", len(population))

    print("Forecast origins:", len(FORECAST_ORIGINS))

    print("Strategies:", len(STRATEGIES))

    prediction_frames = []

    for origin in FORECAST_ORIGINS:

        print("\nFORECAST ORIGIN:", origin.date())

        histories = initialize_history(
            history,
            origin,
            population,
        )

        if set(histories) != population:
            raise ValueError(
                "Evaluation population changed."
            )

        original_histories = {
            code: values.copy()
            for code, values in histories.items()
        }

        recursive = recursive_predict(
            engine,
            histories,
            origin,
            horizon=30,
        )

        assert histories == original_histories

        seasonal = create_baseline_predictions(
            histories,
            origin,
            "SeasonalNaive",
        )

        moving_average = create_baseline_predictions(
            histories,
            origin,
            "MovingAverage28",
        )

        # Predictions are complete before actual
        # future observations are attached.

        for forecast in (
            recursive,
            seasonal,
            moving_average,
        ):

            evaluated = attach_actual_demand(
                forecast,
                history,
            )

            prediction_frames.append(evaluated)

            print(
                forecast["Strategy"].iloc[0],
                "rows:",
                len(evaluated),
            )

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    origin_metrics, pooled_metrics = (
        build_evaluation_reports(predictions)
    )

    day_metrics = build_horizon_day_metrics(
        predictions
    )

    comparison = build_strategy_comparison(
        pooled_metrics
    )

    validation = validate_evaluation(
        predictions,
        origin_metrics,
        pooled_metrics,
        day_metrics,
        comparison,
        population,
    )

    reports = {
        "multi_horizon_origin_metrics.csv":
            origin_metrics,

        "multi_horizon_pooled_metrics.csv":
            pooled_metrics,

        "multi_horizon_day_metrics.csv":
            day_metrics,

        "multi_horizon_strategy_comparison.csv":
            comparison,

        "multi_horizon_validation.csv":
            validation,
    }

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        frame.to_csv(path, index=False)

        print("Saved:", path.name)

    prediction_path = (
        PREDICTION_DIR
        / "historical_multi_horizon_predictions.parquet"
    )

    predictions.to_parquet(
        prediction_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    print("\nPOOLED MULTI-HORIZON METRICS")

    print(
        pooled_metrics[
            [
                "Strategy",
                "HorizonDays",
                "DailyMAE",
                "DailyWAPE",
                "CumulativeMAE",
                "CumulativeWAPE",
                "CumulativeBiasPct",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nBASELINE COMPARISON")

    print(
        comparison.round({
            "RecursiveCumulativeMAE": 4,
            "BaselineCumulativeMAE": 4,
            "MAEImprovementPct": 4,
        }).to_string(index=False)
    )

    print(
        "\nValidation checks:",
        len(validation),
        "/",
        len(validation),
    )

    print("Total prediction rows:", len(predictions))

    print("CSV reports:", len(reports))

    print("Parquet prediction files: 1")

    print("Models retrained: NO")

    print(
        "Execution time:",
        round(perf_counter() - start_time, 4),
        "seconds",
    )

    print("MULTI-HORIZON EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
