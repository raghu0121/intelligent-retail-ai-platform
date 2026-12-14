"""Read-only integration with existing forecasting artifacts."""

import hashlib
import json

import numpy as np
import pandas as pd

from src.api.config import FORECAST_DIR, REPORT_DIR

from src.api.schemas.forecasting import (
    ForecastMetadata,
    ProductForecastRecord,
    InventoryRecord,
)


MANIFEST_DIR = REPORT_DIR / "forecasting"

FORECAST_MANIFEST = (
    MANIFEST_DIR / "future_forecast_manifest.json"
)

INVENTORY_MANIFEST = (
    MANIFEST_DIR / "forecast_inventory_manifest.json"
)

PRODUCT_FILE = (
    FORECAST_DIR / "future_product_forecasts.csv"
)

DAILY_FILE = (
    FORECAST_DIR / "future_daily_forecasts.parquet"
)

INVENTORY_FILE = (
    FORECAST_DIR / "forecast_inventory_recommendations.csv"
)

PRODUCT_COLUMNS = list(
    ProductForecastRecord.model_fields
)

INVENTORY_COLUMNS = list(
    InventoryRecord.model_fields
)


class ForecastDataError(Exception):
    """Missing, corrupted or invalid forecasting artifact."""


class ProductNotFoundError(Exception):
    """Requested stock code is unavailable."""


def calculate_sha256(path):

    try:
        return hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    except OSError as exc:
        raise ForecastDataError(
            f"Artifact unavailable: {path.name}"
        ) from exc


def load_manifest(path):

    try:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if not isinstance(data, dict):
            raise ValueError("Invalid manifest")

        if data.get("schema_version") != 1:
            raise ValueError("Unsupported schema version")

        return data

    except (OSError, ValueError) as exc:
        raise ForecastDataError(
            f"Invalid manifest: {path.name}"
        ) from exc


def verify_artifact(path, expected_hash):

    if calculate_sha256(path) != expected_hash:
        raise ForecastDataError(
            f"Integrity verification failed: {path.name}"
        )


def load_csv(path, columns):

    try:
        data = pd.read_csv(
            path,
            dtype={"StockCode": str},
        )

    except (OSError, ValueError) as exc:
        raise ForecastDataError(
            f"Unable to read: {path.name}"
        ) from exc

    if not set(columns).issubset(data.columns):
        raise ForecastDataError(
            f"Invalid schema: {path.name}"
        )

    if data.empty:
        raise ForecastDataError(
            f"Empty artifact: {path.name}"
        )

    return data[columns].copy()


def to_records(data):

    clean = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    clean = clean.astype(object).where(
        pd.notna(clean),
        None,
    )

    return clean.to_dict(orient="records")


def get_metadata(manifest):

    try:
        fields = ForecastMetadata.model_fields

        return ForecastMetadata.model_validate({
            key: manifest[key]
            for key in fields
        }).model_dump(mode="json")

    except (KeyError, ValueError) as exc:
        raise ForecastDataError(
            "Invalid forecast metadata"
        ) from exc


def load_product_forecasts():

    manifest = load_manifest(FORECAST_MANIFEST)

    verify_artifact(
        PRODUCT_FILE,
        manifest.get("product_summary_sha256"),
    )

    data = load_csv(
        PRODUCT_FILE,
        PRODUCT_COLUMNS,
    )

    if len(data) != manifest.get("product_summary_rows"):
        raise ForecastDataError(
            "Product forecast row count mismatch"
        )

    if data.duplicated(
        ["StockCode", "HorizonDays"]
    ).any():
        raise ForecastDataError(
            "Duplicate product forecast keys"
        )

    if data["StockCode"].isna().any():
        raise ForecastDataError(
            "Missing stock codes"
        )

    if set(data["HorizonDays"]) != {7, 30}:
        raise ForecastDataError(
            "Invalid forecast horizons"
        )

    if not data.groupby("StockCode").size().eq(2).all():
        raise ForecastDataError(
            "Incomplete product forecast horizons"
        )

    if (
        data["StockCode"].nunique()
        != manifest.get("forecast_products")
    ):
        raise ForecastDataError(
            "Forecast product count mismatch"
        )

    quantities = data[
        [
            "ForecastQuantity",
            "AverageDailyForecast",
            "PeakDailyForecast",
        ]
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(quantities).all()
        or (quantities < 0).any()
    ):
        raise ForecastDataError(
            "Invalid forecast quantities"
        )

    if not data["Strategy"].eq(
        manifest.get("strategy")
    ).all():
        raise ForecastDataError(
            "Forecast strategy mismatch"
        )

    if not data["Model"].eq(
        manifest.get("model")
    ).all():
        raise ForecastDataError(
            "Forecast model mismatch"
        )

    return data, manifest


def get_forecast_summary():

    data, manifest = load_product_forecasts()

    totals = data.groupby(
        "HorizonDays"
    )["ForecastQuantity"].sum()

    return {
        "metadata": get_metadata(manifest),
        "total_forecast_7_days": float(totals.loc[7]),
        "total_forecast_30_days": float(totals.loc[30]),
        "historical_snapshot": True,
    }


def get_product_forecasts(
    horizon=30,
    limit=20,
    offset=0,
):

    data, manifest = load_product_forecasts()

    data = data[
        data["HorizonDays"] == horizon
    ]

    data = data.sort_values(
        ["ForecastQuantity", "StockCode"],
        ascending=[False, True],
    )

    total = len(data)

    page = data.iloc[offset:offset + limit]

    return {
        "metadata": get_metadata(manifest),
        "count": len(page),
        "total_products": total,
        "offset": offset,
        "records": to_records(page),
    }


def get_product_demand(stock_code, horizon=30):

    data, manifest = load_product_forecasts()

    selected = data[
        (data["StockCode"] == stock_code)
        & (data["HorizonDays"] == horizon)
    ]

    if selected.empty:
        raise ProductNotFoundError(
            "Product forecast not found"
        )

    verify_artifact(
        DAILY_FILE,
        manifest.get("daily_forecast_sha256"),
    )

    columns = [
        "StockCode",
        "ForecastDate",
        "HorizonDay",
        "PredictedDemand",
    ]

    try:
        daily = pd.read_parquet(
            DAILY_FILE,
            columns=columns,
            filters=[
                ("StockCode", "==", stock_code),
                ("HorizonDay", "<=", horizon),
            ],
        )

    except (OSError, ValueError) as exc:
        raise ForecastDataError(
            "Unable to load daily forecasts"
        ) from exc

    daily = daily.sort_values("HorizonDay")

    if len(daily) != horizon:
        raise ForecastDataError(
            "Incomplete daily forecast"
        )

    if daily["HorizonDay"].tolist() != list(
        range(1, horizon + 1)
    ):
        raise ForecastDataError(
            "Invalid daily forecast sequence"
        )

    expected_dates = pd.date_range(
        start=manifest["forecast_start"],
        periods=horizon,
        freq="D",
    )

    actual_dates = pd.DatetimeIndex(
        pd.to_datetime(daily["ForecastDate"])
    )

    if not actual_dates.equals(expected_dates):
        raise ForecastDataError(
            "Forecast date mismatch"
        )

    predictions = daily[
        "PredictedDemand"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(predictions).all()
        or (predictions < 0).any()
    ):
        raise ForecastDataError(
            "Invalid daily forecast quantities"
        )

    summary = to_records(selected)[0]

    if not np.isclose(
        predictions.sum(),
        summary["ForecastQuantity"],
        rtol=1e-6,
        atol=1e-6,
    ):
        raise ForecastDataError(
            "Daily and horizon forecasts disagree"
        )

    daily["ForecastDate"] = actual_dates.strftime(
        "%Y-%m-%d"
    )

    return {
        "metadata": get_metadata(manifest),
        "summary": summary,
        "daily_forecasts": to_records(
            daily.drop(columns=["StockCode"])
        ),
    }


def load_inventory_recommendations():

    manifest = load_manifest(INVENTORY_MANIFEST)

    verify_artifact(
        FORECAST_MANIFEST,
        manifest.get("forecast_manifest_sha256"),
    )

    verify_artifact(
        INVENTORY_FILE,
        manifest.get("recommendations_sha256"),
    )

    data = load_csv(
        INVENTORY_FILE,
        INVENTORY_COLUMNS,
    )

    if len(data) != manifest.get("forecast_products"):
        raise ForecastDataError(
            "Inventory row count mismatch"
        )

    if (
        data["StockCode"].isna().any()
        or data["StockCode"].duplicated().any()
    ):
        raise ForecastDataError(
            "Invalid inventory product keys"
        )

    if manifest.get("actual_inventory_available") is not False:
        raise ForecastDataError(
            "Unexpected inventory availability"
        )

    if manifest.get("automatic_purchase_orders") is not False:
        raise ForecastDataError(
            "Unexpected purchasing configuration"
        )

    return data, manifest


def build_inventory_response(
    data,
    manifest,
    total,
    offset,
):

    return {
        "forecast_origin": manifest["forecast_origin"],
        "strategy": manifest["strategy"],
        "actual_inventory_available": (
            manifest["actual_inventory_available"]
        ),
        "automatic_purchase_orders": (
            manifest["automatic_purchase_orders"]
        ),
        "safety_stock_recalibrated": (
            manifest["safety_stock_recalibrated"]
        ),
        "eoq_recalculated": manifest["eoq_recalculated"],
        "count": len(data),
        "total_products": total,
        "offset": offset,
        "records": to_records(data),
    }


def get_inventory_recommendations(
    limit=20,
    offset=0,
):

    data, manifest = load_inventory_recommendations()

    data = data.sort_values(
        ["ForecastDemand30", "StockCode"],
        ascending=[False, True],
    )

    total = len(data)

    page = data.iloc[offset:offset + limit]

    return build_inventory_response(
        page,
        manifest,
        total,
        offset,
    )


def get_product_inventory(stock_code):

    data, manifest = load_inventory_recommendations()

    selected = data[
        data["StockCode"] == stock_code
    ]

    if selected.empty:
        raise ProductNotFoundError(
            "Product inventory policy not found"
        )

    return build_inventory_response(
        selected,
        manifest,
        total=1,
        offset=0,
    )
