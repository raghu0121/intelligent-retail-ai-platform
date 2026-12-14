-- Intelligent Retail AI Platform
-- Power BI reporting layer

CREATE SCHEMA IF NOT EXISTS retail_reporting;


-- 1. DAILY FORECAST TREND

CREATE OR REPLACE VIEW
retail_reporting.vw_daily_demand_forecast AS

SELECT
    "ForecastOrigin",
    "ForecastDate",
    "HorizonDay",
    "Strategy",
    COUNT(DISTINCT "StockCode") AS "Products",
    SUM("PredictedDemand") AS "ForecastQuantity"

FROM retail_ml.fact_demand_forecast_daily

GROUP BY
    "ForecastOrigin",
    "ForecastDate",
    "HorizonDay",
    "Strategy";


-- 2. FORECAST HORIZON KPIs

CREATE OR REPLACE VIEW
retail_reporting.vw_demand_horizon_kpis AS

SELECT
    "ForecastOrigin",
    "HorizonDays",
    "Strategy",
    COUNT(DISTINCT "StockCode") AS "Products",
    SUM("ForecastQuantity") AS "ForecastQuantity",
    SUM("AverageDailyForecast") AS "AverageDailyDemand"

FROM retail_ml.fact_demand_forecast_horizon

GROUP BY
    "ForecastOrigin",
    "HorizonDays",
    "Strategy";


-- 3. PRODUCT DEMAND INTELLIGENCE

CREATE OR REPLACE VIEW
retail_reporting.vw_product_demand AS

SELECT
    "StockCode",
    "ForecastOrigin",
    "ForecastDemand7",
    "ForecastDemand30",
    "HistoricalDemand7",
    "HistoricalDemand30",
    "DemandChangePct7",
    "DemandChangePct30",
    "DemandTrend",
    "DemandVolumeClass",
    "StockingPriority",
    "RecommendedAction",
    "DemandRank30",
    "DemandRank7",
    "Strategy"

FROM retail_ml.fact_product_demand_intelligence;


-- 4. INVENTORY RECOMMENDATIONS

CREATE OR REPLACE VIEW
retail_reporting.vw_inventory_recommendations AS

SELECT
    "StockCode",
    "ForecastOrigin",
    "ABCClass",
    "XYZClass",
    "InventorySegment",
    "StockingPriority",
    "LeadTimeDays",
    "TargetServiceLevel",
    "SafetyStockUnits",
    "ReorderPointUnits",
    "ForecastReorderPointUnits",
    "ReorderPointChangeUnits",
    "ReorderPointChangePct",
    "EOQUnits",
    "ForecastLeadTimeDemand",
    "PlanningDemand7Units",
    "PlanningDemand30Units",
    "InventoryPolicyAction",
    "InventoryPositionAvailable",
    "PurchaseQuantityAvailable",
    "PolicyBasis"

FROM retail_ml.fact_forecast_inventory_policy;


-- 5. INVENTORY POLICY DISTRIBUTION

CREATE OR REPLACE VIEW
retail_reporting.vw_inventory_policy_summary AS

SELECT
    "ForecastOrigin",
    "ABCClass",
    "XYZClass",
    "InventoryPolicyAction",
    COUNT(*) AS "Products",
    SUM("ForecastDemand7") AS "ForecastDemand7",
    SUM("ForecastDemand30") AS "ForecastDemand30"

FROM retail_ml.fact_forecast_inventory_policy

GROUP BY
    "ForecastOrigin",
    "ABCClass",
    "XYZClass",
    "InventoryPolicyAction";


-- 6. CUSTOMER PORTFOLIO

CREATE OR REPLACE VIEW
retail_reporting.vw_customer_portfolio AS

SELECT *
FROM retail_ml.agg_customer_portfolio;


-- 7. RFM SEGMENTATION

CREATE OR REPLACE VIEW
retail_reporting.vw_customer_segments AS

SELECT *
FROM retail_ml.agg_customer_rfm;


-- 8. CUSTOMER CLUSTERS

CREATE OR REPLACE VIEW
retail_reporting.vw_customer_clusters AS

SELECT *
FROM retail_ml.agg_customer_cluster;


-- 9. RETENTION PRIORITIES

CREATE OR REPLACE VIEW
retail_reporting.vw_customer_retention AS

SELECT *
FROM retail_ml.agg_customer_retention;


-- 10. CUSTOMER VALUE CLASSES

CREATE OR REPLACE VIEW
retail_reporting.vw_customer_value AS

SELECT *
FROM retail_ml.agg_customer_value;