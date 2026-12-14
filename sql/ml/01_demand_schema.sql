-- Intelligent Retail AI Platform
-- Demand forecasting and inventory intelligence schema

CREATE SCHEMA IF NOT EXISTS retail_ml;


-- =====================================================
-- TABLE 1: DAILY DEMAND FORECASTS
-- =====================================================

CREATE TABLE IF NOT EXISTS retail_ml.fact_demand_forecast_daily (

    "StockCode" TEXT NOT NULL,

    "ForecastDate" DATE NOT NULL,

    "ForecastOrigin" DATE NOT NULL,

    "HorizonDay" INTEGER NOT NULL
        CHECK ("HorizonDay" BETWEEN 1 AND 30),

    "PredictedDemand" DOUBLE PRECISION NOT NULL
        CHECK ("PredictedDemand" >= 0),

    "Model" TEXT NOT NULL,

    "Strategy" TEXT NOT NULL,

    "Frequency" TEXT NOT NULL,

    "ForecastType" TEXT NOT NULL,

    "DemandBasis" TEXT NOT NULL,

    PRIMARY KEY (
        "StockCode",
        "ForecastOrigin",
        "ForecastDate"
    ),

    CHECK (
        "ForecastDate" =
        "ForecastOrigin" + "HorizonDay"
    )
);


-- =====================================================
-- TABLE 2: FORECAST HORIZON SUMMARY
-- =====================================================

CREATE TABLE IF NOT EXISTS retail_ml.fact_demand_forecast_horizon (

    "StockCode" TEXT NOT NULL,

    "ForecastOrigin" DATE NOT NULL,

    "ForecastStart" DATE NOT NULL,

    "ForecastEnd" DATE NOT NULL,

    "ForecastDays" INTEGER NOT NULL,

    "ForecastQuantity" DOUBLE PRECISION NOT NULL
        CHECK ("ForecastQuantity" >= 0),

    "AverageDailyForecast" DOUBLE PRECISION NOT NULL
        CHECK ("AverageDailyForecast" >= 0),

    "PeakDailyForecast" DOUBLE PRECISION NOT NULL
        CHECK ("PeakDailyForecast" >= 0),

    "Model" TEXT NOT NULL,

    "Strategy" TEXT NOT NULL,

    "HorizonDays" INTEGER NOT NULL
        CHECK ("HorizonDays" IN (7, 30)),

    "DemandBasis" TEXT NOT NULL,

    PRIMARY KEY (
        "StockCode",
        "ForecastOrigin",
        "HorizonDays"
    ),

    CHECK ("ForecastDays" = "HorizonDays"),

    CHECK ("ForecastStart" = "ForecastOrigin" + 1),

    CHECK (
        "ForecastEnd" =
        "ForecastOrigin" + "HorizonDays"
    )
);


-- =====================================================
-- TABLE 3: PRODUCT DEMAND INTELLIGENCE
-- =====================================================

CREATE TABLE IF NOT EXISTS retail_ml.fact_product_demand_intelligence (

    "StockCode" TEXT NOT NULL,

    "ForecastOrigin" DATE NOT NULL,

    "ForecastStart" DATE NOT NULL,

    "ForecastEnd" DATE NOT NULL,

    "ForecastDemand30" DOUBLE PRECISION NOT NULL
        CHECK ("ForecastDemand30" >= 0),

    "AverageDailyForecast" DOUBLE PRECISION NOT NULL,

    "PeakDailyForecast" DOUBLE PRECISION NOT NULL,

    "Model" TEXT NOT NULL,

    "Strategy" TEXT NOT NULL,

    "DemandBasis" TEXT NOT NULL,

    "ForecastDemand7" DOUBLE PRECISION NOT NULL
        CHECK ("ForecastDemand7" >= 0),

    "HistoricalDemand30" BIGINT NOT NULL,

    "HistoricalDays30" INTEGER NOT NULL,

    "HistoricalNonzeroDays30" INTEGER NOT NULL,

    "HistoricalDemand7" BIGINT NOT NULL,

    "LastRecordedSale" DATE NOT NULL,

    "DaysSinceLastSale" INTEGER NOT NULL,

    "DemandChangeUnits7" DOUBLE PRECISION NOT NULL,

    "DemandChangePct7" DOUBLE PRECISION,

    "DemandChangeUnits30" DOUBLE PRECISION NOT NULL,

    "DemandChangePct30" DOUBLE PRECISION,

    "ComparableHistory30" BOOLEAN NOT NULL,

    "DemandTrend" TEXT NOT NULL,

    "DemandVolumeClass" TEXT NOT NULL,

    "StockingPriority" TEXT NOT NULL,

    "RecommendedAction" TEXT NOT NULL,

    "DemandRank30" INTEGER NOT NULL,

    "DemandRank7" INTEGER NOT NULL,

    "ForecastDemandSharePct" DOUBLE PRECISION NOT NULL,

    "DemandTrendThresholdPct" DOUBLE PRECISION NOT NULL,

    "LowDemandThreshold" DOUBLE PRECISION NOT NULL,

    "HighDemandThreshold" DOUBLE PRECISION NOT NULL,

    PRIMARY KEY (
        "StockCode",
        "ForecastOrigin"
    ),

    CHECK (
        "ForecastDemand30" >= "ForecastDemand7"
    ),

    CHECK (
        "LastRecordedSale" <= "ForecastOrigin"
    )
);


-- =====================================================
-- TABLE 4: FORECAST INVENTORY POLICY
-- =====================================================

CREATE TABLE IF NOT EXISTS retail_ml.fact_forecast_inventory_policy (

    LIKE retail_ml.fact_product_demand_intelligence
        INCLUDING CONSTRAINTS,

    "ABCClass" TEXT NOT NULL,

    "XYZClass" TEXT NOT NULL,

    "InventorySegment" TEXT NOT NULL,

    "MeanDailyDemand" DOUBLE PRECISION NOT NULL,

    "LeadTimeDays" INTEGER NOT NULL
        CHECK ("LeadTimeDays" > 0),

    "TargetServiceLevel" DOUBLE PRECISION NOT NULL
        CHECK (
            "TargetServiceLevel" > 0
            AND "TargetServiceLevel" < 1
        ),

    "SafetyStockUnits" BIGINT NOT NULL
        CHECK ("SafetyStockUnits" >= 0),

    "ReorderPointUnits" BIGINT NOT NULL
        CHECK ("ReorderPointUnits" >= 0),

    "EOQUnits" BIGINT NOT NULL
        CHECK ("EOQUnits" > 0),

    "AssumedProcurementUnitCost" DOUBLE PRECISION NOT NULL,

    "AnalysisCutoff" DATE NOT NULL,

    "InventoryPolicyAvailable" BOOLEAN NOT NULL,

    "ForecastLeadTimeDemand" DOUBLE PRECISION NOT NULL,

    "ForecastLeadTimeDays" INTEGER NOT NULL,

    "ForecastPolicyAvailable" BOOLEAN NOT NULL,

    "ForecastReorderPointUnits" DOUBLE PRECISION NOT NULL,

    "ReorderPointChangeUnits" DOUBLE PRECISION NOT NULL,

    "ReorderPointChangePct" DOUBLE PRECISION NOT NULL,

    "InventoryPolicyAction" TEXT NOT NULL,

    "PlanningDemand7Units" BIGINT NOT NULL,

    "PlanningDemand30Units" BIGINT NOT NULL,

    "InventoryPositionAvailable" BOOLEAN NOT NULL,

    "PurchaseQuantityAvailable" BOOLEAN NOT NULL,

    "SafetyStockBasis" TEXT NOT NULL,

    "PolicyBasis" TEXT NOT NULL,

    PRIMARY KEY (
        "StockCode",
        "ForecastOrigin"
    ),

    CHECK (
        "AnalysisCutoff" <= "ForecastOrigin"
    )
);


-- =====================================================
-- INDEXES FOR DATABASE QUERIES AND POWER BI
-- =====================================================

CREATE INDEX IF NOT EXISTS idx_daily_forecast_date
ON retail_ml.fact_demand_forecast_daily (
    "ForecastDate"
);

CREATE INDEX IF NOT EXISTS idx_daily_forecast_origin
ON retail_ml.fact_demand_forecast_daily (
    "ForecastOrigin"
);

CREATE INDEX IF NOT EXISTS idx_forecast_horizon
ON retail_ml.fact_demand_forecast_horizon (
    "ForecastOrigin",
    "HorizonDays"
);

CREATE INDEX IF NOT EXISTS idx_demand_priority
ON retail_ml.fact_product_demand_intelligence (
    "StockingPriority"
);

CREATE INDEX IF NOT EXISTS idx_inventory_action
ON retail_ml.fact_forecast_inventory_policy (
    "InventoryPolicyAction"
);