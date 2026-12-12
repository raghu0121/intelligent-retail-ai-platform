
"""Fixed-origin recursive daily demand forecasting."""

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.demand.demand_preparation import (
    prepare_demand_data,
)

from src.demand.demand_aggregation import (
    aggregate_daily_demand,
)

from src.demand.demand_patterns import (
    regularize_demand,
    mark_complete_periods,
)

from src.demand.demand_features import (
    FEATURE_CONFIG,
    get_feature_columns,
    create_demand_features,
)

from src.forecasting.forecast_inference import (
    DemandForecastEngine,
    predict_ml,
)


FREQUENCY = "D"

DATE_COLUMN = "DemandDate"

TARGET_COLUMN = "DemandQuantity"

HORIZONS = (7, 30)

MAX_HORIZON = max(HORIZONS)

FEATURE_COLUMNS = get_feature_columns(FREQUENCY)

LAGS = FEATURE_CONFIG[FREQUENCY]["Lags"]

WINDOWS = FEATURE_CONFIG[FREQUENCY]["Windows"]

MINIMUM_HISTORY = max(max(LAGS), max(WINDOWS))


def load_daily_history():
    """Reuse existing demand preparation and aggregation."""

    raw = load_processed_data()

    dataset_start = (
        raw["InvoiceDate"].min().normalize()
        + pd.Timedelta(days=1)
    )

    observation_end = (
        raw["InvoiceDate"].max().normalize()
    )

    dataset_end = (
        observation_end - pd.Timedelta(days=1)
    )

    demand = prepare_demand_data(raw)

    del raw

    daily = aggregate_daily_demand(demand)

    del demand

    regular = regularize_demand(
        daily,
        DATE_COLUMN,
        FREQUENCY,
        observation_end,
    )

    regular = mark_complete_periods(
        regular,
        DATE_COLUMN,
        FREQUENCY,
        dataset_start,
        dataset_end,
    )

    history = regular.loc[
        regular["IsCompletePeriod"],
        ["StockCode", DATE_COLUMN, TARGET_COLUMN],
    ].copy()

    history["StockCode"] = (
        history["StockCode"].astype(str)
    )

    history = history.sort_values(
        ["StockCode", DATE_COLUMN]
    ).reset_index(drop=True)

    if history.empty:
        raise ValueError("Empty demand history.")

    if history[DATE_COLUMN].max() != dataset_end:
        raise ValueError("Unexpected history boundary.")

    return history


def initialize_history(history, origin, known_products):
    """Initialize product histories using only available data."""

    origin = pd.Timestamp(origin)

    available = history.loc[
        history[DATE_COLUMN].le(origin)
        & history["StockCode"].isin(known_products),
        ["StockCode", DATE_COLUMN, TARGET_COLUMN],
    ].copy()

    if available.empty:
        raise ValueError("No available product history.")

    if available.duplicated(
        ["StockCode", DATE_COLUMN]
    ).any():
        raise ValueError("Duplicate historical keys.")

    available = available.sort_values(
        ["StockCode", DATE_COLUMN]
    )

    values = available[TARGET_COLUMN].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite historical demand.")

    if (values < 0).any():
        raise ValueError("Negative historical demand.")

    histories = {}

    for code, product in available.groupby(
        "StockCode",
        sort=True,
    ):

        if len(product) < MINIMUM_HISTORY:
            continue

        if product[DATE_COLUMN].iloc[-1] != origin:
            continue

        intervals = (
            product[DATE_COLUMN].diff().dropna()
        )

        if not intervals.eq(
            pd.Timedelta(days=1)
        ).all():
            raise ValueError(
                f"Nonconsecutive history: {code}"
            )

        histories[str(code)] = (
            product[TARGET_COLUMN]
            .to_numpy(dtype="float64", copy=True)
            .tolist()
        )

    if not histories:
        raise ValueError("No eligible products.")

    return histories


def build_next_features(histories, forecast_date):
    """Reproduce the original daily feature definitions."""

    date = pd.Timestamp(forecast_date)

    angle = 2 * np.pi * (date.month - 1) / 12

    records = []

    for code, history in histories.items():

        values = np.asarray(
            history,
            dtype="float64",
        )

        if len(values) < MINIMUM_HISTORY:
            raise ValueError(
                f"Insufficient history: {code}"
            )

        record = {
            "StockCode": code,
            DATE_COLUMN: date,
        }

        for lag in LAGS:

            record[f"Lag_{lag}"] = values[-lag]

        for window in WINDOWS:

            recent = values[-window:]

            record[f"RollingMean_{window}"] = (
                recent.mean()
            )

            record[f"RollingStd_{window}"] = (
                recent.std(ddof=0)
            )

            record[f"RollingMin_{window}"] = (
                recent.min()
            )

            record[f"RollingMax_{window}"] = (
                recent.max()
            )

            record[f"NonzeroRate_{window}"] = (
                np.mean(recent > 0)
            )

        record.update({
            "Month": date.month,
            "Quarter": date.quarter,
            "WeekOfYear": date.isocalendar().week,
            "MonthSin": np.sin(angle),
            "MonthCos": np.cos(angle),
            "CalendarPosition": date.day_of_week,
            "HistoryPeriods": len(values),
            "HistoricalMeanDemand": values.mean(),
            "HistoricalNonzeroRate": (
                np.mean(values > 0)
            ),
        })

        records.append(record)

    frame = pd.DataFrame(
        records,
        columns=[
            "StockCode",
            DATE_COLUMN,
            *FEATURE_COLUMNS,
        ],
    )

    if not np.isfinite(
        frame[FEATURE_COLUMNS].to_numpy(
            dtype="float64"
        )
    ).all():
        raise ValueError("Nonfinite forecast features.")

    return frame


def recursive_predict(
    engine,
    histories,
    origin,
    horizon=30,
):
    """Forecast without accessing actual future demand."""

    if not isinstance(horizon, int):
        raise ValueError("Horizon must be an integer.")

    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError("Unsupported forecast horizon.")

    if engine.frequency != FREQUENCY:
        raise ValueError("Daily model required.")

    if engine.family != "XGBoost":
        raise ValueError("Expected locked XGBoost model.")

    if engine.artifact["features"] != FEATURE_COLUMNS:
        raise ValueError("Feature schema mismatch.")

    origin = pd.Timestamp(origin)

    if origin < max(
        pd.Timestamp(date)
        for date in engine.last_dates.values()
    ):
        raise ValueError(
            "Forecast origin precedes model training cutoff."
        )

    # Copy history so the caller's actual observations
    # remain unchanged.

    working = {
        code: list(values)
        for code, values in histories.items()
    }

    if not working:
        raise ValueError("Empty forecast population.")

    if not set(working).issubset(
        engine.known_products
    ):
        raise ValueError("Unknown forecast products.")

    records = []

    for step in range(1, horizon + 1):

        forecast_date = (
            origin + pd.Timedelta(days=step)
        )

        features = build_next_features(
            working,
            forecast_date,
        )

        predicted = np.asarray(
            predict_ml(
                features,
                engine.artifact,
            ),
            dtype="float64",
        )

        if predicted.shape != (len(features),):
            raise ValueError("Prediction shape mismatch.")

        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite predictions.")

        predicted = np.maximum(predicted, 0)

        for code, quantity in zip(
            features["StockCode"],
            predicted,
        ):

            working[code].append(float(quantity))

        result = features[
            ["StockCode", DATE_COLUMN]
        ].copy()

        result["ForecastOrigin"] = origin

        result["HorizonDay"] = step

        result["PredictedDemand"] = predicted

        result["Model"] = engine.model_name

        result["Strategy"] = "Recursive"

        records.append(result)

    output = pd.concat(
        records,
        ignore_index=True,
    )

    validate_recursive_output(
        output,
        working.keys(),
        origin,
        horizon,
    )

    return output


def validate_recursive_output(
    output,
    products,
    origin,
    horizon,
):
    """Validate forecast dates, coverage and quantities."""

    products = set(products)

    assert len(output) == len(products) * horizon

    assert set(output["StockCode"]) == products

    assert not output.duplicated([
        "StockCode",
        DATE_COLUMN,
    ]).any()

    assert output.groupby(
        "StockCode"
    ).size().eq(horizon).all()

    assert output["ForecastOrigin"].eq(origin).all()

    assert output[DATE_COLUMN].eq(
        origin + pd.to_timedelta(
            output["HorizonDay"],
            unit="D",
        )
    ).all()

    assert set(output["HorizonDay"]) == set(
        range(1, horizon + 1)
    )

    assert np.isfinite(
        output["PredictedDemand"]
    ).all()

    assert output["PredictedDemand"].ge(0).all()

    assert TARGET_COLUMN not in output.columns


def validate_feature_parity(histories, origin):
    """Compare recursive features with original feature code."""

    forecast_date = (
        pd.Timestamp(origin)
        + pd.Timedelta(days=1)
    )

    sample = dict(
        list(histories.items())[:20]
    )

    records = []

    for code, values in sample.items():

        dates = pd.date_range(
            end=forecast_date,
            periods=len(values) + 1,
            freq="D",
        )

        # The final zero is only a placeholder.
        # Shifted features must not depend on it.

        frame = pd.DataFrame({
            "StockCode": code,
            DATE_COLUMN: dates,
            TARGET_COLUMN: [*values, 0.0],
            "IsCompletePeriod": True,
        })

        records.append(frame)

    original = create_demand_features(
        pd.concat(records, ignore_index=True),
        FREQUENCY,
    )

    original = original.loc[
        original[DATE_COLUMN].eq(forecast_date)
    ].sort_values("StockCode")

    recursive = build_next_features(
        sample,
        forecast_date,
    ).sort_values("StockCode")

    assert original["StockCode"].tolist() == (
        recursive["StockCode"].tolist()
    )

    np.testing.assert_allclose(
        original[FEATURE_COLUMNS].to_numpy(
            dtype="float64"
        ),
        recursive[FEATURE_COLUMNS].to_numpy(
            dtype="float64"
        ),
        rtol=1e-7,
        atol=1e-7,
    )

    print(
        "Feature parity PASSED:",
        len(sample) * len(FEATURE_COLUMNS),
        "feature values compared",
    )


def main():
    """Verify the recursive engine on a historical origin."""

    engine = DemandForecastEngine(FREQUENCY)

    history = load_daily_history()

    origin = pd.Timestamp("2011-07-31")

    histories = initialize_history(
        history,
        origin,
        engine.known_products,
    )

    print("Model:", engine.model_name)

    print("Eligible products:", len(histories))

    print("Forecast origin:", origin.date())

    validate_feature_parity(
        histories,
        origin,
    )

    sample = dict(
        list(histories.items())[:20]
    )

    original_history = {
        code: values.copy()
        for code, values in sample.items()
    }

    forecasts = recursive_predict(
        engine,
        sample,
        origin,
        horizon=30,
    )

    assert sample == original_history

    seven_day = recursive_predict(
        engine,
        sample,
        origin,
        horizon=7,
    )

    first_seven = forecasts.loc[
        forecasts["HorizonDay"].le(7)
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        seven_day,
        first_seven,
    )

    print("Historical input unchanged: PASSED")

    print("7-day and 30-day consistency: PASSED")

    print("Forecast rows:", len(forecasts))

    print(
        "Forecast start:",
        forecasts[DATE_COLUMN].min().date(),
    )

    print(
        "Forecast end:",
        forecasts[DATE_COLUMN].max().date(),
    )

    print(
        forecasts.head(5).to_string(index=False)
    )

    print("Models retrained: NO")

    print("RECURSIVE FORECAST ENGINE VERIFIED")


if __name__ == "__main__":
    main()
