"""Response schemas for forecasting and inventory intelligence."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ForecastSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


class ForecastMetadata(ForecastSchema):

    forecast_origin: date
    forecast_start: date
    forecast_end: date
    strategy: str
    model: str
    forecast_products: int
    daily_forecast_rows: int
    product_summary_rows: int
    horizons_days: list[int]
    selection_metric: str
    selection_evidence: str
    independent_test_after_selection: bool
    prediction_intervals_generated: bool


class ForecastSummaryResponse(ForecastSchema):

    metadata: ForecastMetadata
    total_forecast_7_days: float
    total_forecast_30_days: float
    historical_snapshot: Literal[True]


class ProductForecastRecord(ForecastSchema):

    StockCode: str
    ForecastOrigin: date
    ForecastStart: date
    ForecastEnd: date
    HorizonDays: Literal[7, 30]
    ForecastQuantity: float = Field(ge=0)
    AverageDailyForecast: float = Field(ge=0)
    PeakDailyForecast: float = Field(ge=0)
    Model: str
    Strategy: str
    DemandBasis: str


class ProductForecastResponse(ForecastSchema):

    metadata: ForecastMetadata
    count: int
    total_products: int
    offset: int
    records: list[ProductForecastRecord]


class DailyForecastRecord(ForecastSchema):

    ForecastDate: date
    HorizonDay: int = Field(ge=1, le=30)
    PredictedDemand: float = Field(ge=0)


class ProductDemandResponse(ForecastSchema):

    metadata: ForecastMetadata
    summary: ProductForecastRecord
    daily_forecasts: list[DailyForecastRecord]


class InventoryRecord(ForecastSchema):

    StockCode: str
    ForecastOrigin: date
    ForecastDemand7: float
    ForecastDemand30: float
    DemandTrend: str
    StockingPriority: str
    RecommendedAction: str
    ABCClass: str | None
    XYZClass: str | None
    InventorySegment: str | None
    LeadTimeDays: int | None
    TargetServiceLevel: float | None
    SafetyStockUnits: int | None
    ReorderPointUnits: int | None
    EOQUnits: int | None
    ForecastLeadTimeDemand: float | None
    ForecastReorderPointUnits: int | None
    ReorderPointChangeUnits: float | None
    InventoryPolicyAction: str | None
    InventoryPolicyAvailable: bool
    ForecastPolicyAvailable: bool
    InventoryPositionAvailable: bool
    PurchaseQuantityAvailable: bool
    PolicyBasis: str | None


class InventoryResponse(ForecastSchema):

    forecast_origin: date
    strategy: str
    actual_inventory_available: bool
    automatic_purchase_orders: bool
    safety_stock_recalibrated: bool
    eoq_recalculated: bool
    count: int
    total_products: int
    offset: int
    records: list[InventoryRecord]