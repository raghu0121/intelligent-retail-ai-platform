"""Response schemas for retail analytics endpoints."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AnalyticsSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


class BusinessMetric(AnalyticsSchema):

    Metric: str

    Value: str | int | float | bool | None


class BusinessSummaryResponse(AnalyticsSchema):

    currency: Literal["GBP"]

    data_basis: str

    source: str

    metrics: list[BusinessMetric]


class SalesTrendRecord(AnalyticsSchema):

    Period: date

    Revenue: float

    QuantitySold: int

    Orders: int

    TransactionRecords: int

    UniqueCustomers: int

    UniqueProducts: int

    AverageOrderValue: float | None

    RevenueGrowthPct: float | None

    IsPartialPeriod: bool


class SalesTrendResponse(AnalyticsSchema):

    frequency: Literal["daily", "weekly", "monthly"]

    currency: Literal["GBP"]

    source: str

    count: int = Field(ge=0)

    records: list[SalesTrendRecord]


class ProductSalesRecord(AnalyticsSchema):

    StockCode: str

    Description: str | None

    Revenue: float

    QuantitySold: int

    Orders: int

    UniqueCustomers: int

    RevenueRank: int

    RevenueSharePct: float


class ProductSalesResponse(AnalyticsSchema):

    currency: Literal["GBP"]

    source: str

    ranking_basis: Literal["Revenue"]

    count: int = Field(ge=0)

    records: list[ProductSalesRecord]


class CountrySalesRecord(AnalyticsSchema):

    Country: str

    Revenue: float

    QuantitySold: int

    Orders: int

    UniqueCustomers: int

    UniqueProducts: int

    AverageOrderValue: float | None

    RevenueRank: int

    RevenueSharePct: float


class CountrySalesResponse(AnalyticsSchema):

    currency: Literal["GBP"]

    source: str

    ranking_basis: Literal["Revenue"]

    count: int = Field(ge=0)

    records: list[CountrySalesRecord]