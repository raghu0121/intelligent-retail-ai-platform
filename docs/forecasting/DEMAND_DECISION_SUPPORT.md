
# Demand Decision Support and Integration

## Overview

The demand decision-support module extends the existing
daily forecasting system with fixed-origin 7-day and
30-day demand forecasts, product demand intelligence,
and forecast-driven inventory recommendations.

## Execution Order

Run from the project root:

1. python -m src.forecasting.recursive_forecast
2. python -m src.forecasting.multi_horizon_evaluation
3. python -m src.forecasting.future_demand_forecast
4. python -m src.forecasting.demand_intelligence
5. python -m src.forecasting.forecast_inventory_integration

## Integration Directory

data/processed/demand/future_forecasts/

Generated integration datasets are local processed
artifacts and should not be committed to Git.

## Integration Tables

### fact_demand_forecast_daily

Source: future_daily_forecasts.parquet

Grain: one product per forecast origin and forecast date.

Primary key:
- StockCode
- ForecastOrigin
- ForecastDate

Important fields:
- StockCode: TEXT
- ForecastOrigin: DATE
- ForecastDate: DATE
- HorizonDay: INTEGER
- PredictedDemand: DOUBLE PRECISION
- Model: TEXT
- Strategy: TEXT
- Frequency: TEXT
- ForecastType: TEXT
- DemandBasis: TEXT

### fact_demand_forecast_horizon

Source: future_product_forecasts.csv

Grain: one product per forecast origin and horizon.

Primary key:
- StockCode
- ForecastOrigin
- HorizonDays

Important fields:
- StockCode: TEXT
- ForecastOrigin: DATE
- ForecastStart: DATE
- ForecastEnd: DATE
- HorizonDays: INTEGER
- ForecastDays: INTEGER
- ForecastQuantity: DOUBLE PRECISION
- AverageDailyForecast: DOUBLE PRECISION
- PeakDailyForecast: DOUBLE PRECISION
- Model: TEXT
- Strategy: TEXT
- DemandBasis: TEXT

### fact_product_demand_intelligence

Source: product_demand_intelligence.csv

Grain: one product per forecast origin.

Primary key:
- StockCode
- ForecastOrigin

Important fields:
- ForecastDemand7: DOUBLE PRECISION
- ForecastDemand30: DOUBLE PRECISION
- HistoricalDemand7: DOUBLE PRECISION
- HistoricalDemand30: DOUBLE PRECISION
- DemandChangeUnits30: DOUBLE PRECISION
- DemandChangePct30: DOUBLE PRECISION, nullable
- DemandRank30: INTEGER
- DemandVolumeClass: TEXT
- DemandTrend: TEXT
- StockingPriority: TEXT
- RecommendedAction: TEXT

### fact_forecast_inventory_policy

Source: forecast_inventory_recommendations.csv

Grain: one product per forecast origin.

Primary key:
- StockCode
- ForecastOrigin

Important fields:
- InventorySegment: TEXT, nullable
- ABCClass: TEXT, nullable
- XYZClass: TEXT, nullable
- LeadTimeDays: INTEGER, nullable
- SafetyStockUnits: BIGINT, nullable
- ReorderPointUnits: BIGINT, nullable
- ForecastLeadTimeDemand: DOUBLE PRECISION, nullable
- ForecastReorderPointUnits: BIGINT, nullable
- ReorderPointChangeUnits: BIGINT, nullable
- ReorderPointChangePct: DOUBLE PRECISION, nullable
- EOQUnits: BIGINT, nullable
- PlanningDemand7Units: BIGINT
- PlanningDemand30Units: BIGINT
- InventoryPolicyAvailable: BOOLEAN
- ForecastPolicyAvailable: BOOLEAN
- InventoryPolicyAction: TEXT
- InventoryPositionAvailable: BOOLEAN
- PurchaseQuantityAvailable: BOOLEAN

The integrated table also preserves the demand
intelligence fields.

## Power BI Relationships

Use a product dimension containing unique StockCode values.

Connect the product dimension to each forecast fact table
using one-to-many relationships.

Use ForecastDate for daily forecast charts.

Use ForecastOrigin and HorizonDays as report filters.

Avoid direct many-to-many relationships between fact tables.

Do not sum the 7-day and 30-day forecasts together because
the seven-day forecast is included in the thirty-day forecast.

## Suggested Dashboard Components

- Seven-day predicted demand
- Thirty-day predicted demand
- Forecasted product count
- High-demand product count
- Increasing and decreasing demand products
- Daily forecast trend
- Historical versus predicted demand
- Product demand ranking
- ABC-XYZ inventory segmentation
- Historical versus forecast-driven reorder points
- Inventory policy coverage
- Products requiring reorder point review

## Data Handling

StockCode must be imported as text.

Missing numeric values must remain NULL.

A missing inventory policy must not be interpreted as
a zero inventory requirement.

Forecast quantities may contain fractional values.
Planning quantities are rounded upward.

## Limitations

Forecasts estimate recorded sales rather than unconstrained
customer demand.

Multi-horizon strategy selection uses retrospective
historical evaluation and is not independently validated
after selection.

Inventory lead times, procurement costs and service-level
targets are scenario assumptions.

Existing safety stock and EOQ values are preserved.
The forecast-driven reorder point is an advisory policy
calculation, not a validated service-level guarantee.

Actual inventory balances, outstanding purchase orders,
backorders and supplier information are unavailable.

No actual purchase quantities or purchase orders are
generated.

## Integration Responsibility

The analytics and machine learning branch provides
forecast datasets, inventory recommendations and schema
guidance.

PostgreSQL ingestion, database constraints, ETL integration
and Power BI dashboard development remain separate
integration tasks.
