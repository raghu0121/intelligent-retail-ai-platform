-- Intelligent Retail AI Platform
-- Customer intelligence integration schema

CREATE SCHEMA IF NOT EXISTS retail_ml;


-- 1. CUSTOMER INTELLIGENCE FACT

CREATE TABLE IF NOT EXISTS retail_ml.fact_customer_intelligence (

    "CustomerID" TEXT NOT NULL,
    "SnapshotDate" DATE NOT NULL,

    "Recency" BIGINT NOT NULL,
    "Frequency" BIGINT NOT NULL,
    "HistoricalRevenueGBP" DOUBLE PRECISION NOT NULL,
    "AverageOrderValueGBP" DOUBLE PRECISION NOT NULL,
    "CustomerTenure" BIGINT NOT NULL,
    "TotalQuantity" BIGINT NOT NULL,
    "UniqueProducts" BIGINT NOT NULL,

    "R_Score" BIGINT NOT NULL
        CHECK ("R_Score" BETWEEN 1 AND 4),

    "F_Score" BIGINT NOT NULL
        CHECK ("F_Score" BETWEEN 1 AND 4),

    "M_Score" BIGINT NOT NULL
        CHECK ("M_Score" BETWEEN 1 AND 4),

    "RFM_Score" BIGINT NOT NULL
        CHECK ("RFM_Score" BETWEEN 3 AND 12),

    "CustomerSegment" TEXT NOT NULL,
    "ClusterID" BIGINT NOT NULL,
    "ClusterProfile" TEXT NOT NULL,
    "CustomerValueClass" TEXT NOT NULL,

    "RawChurnProbability" DOUBLE PRECISION NOT NULL
        CHECK ("RawChurnProbability" BETWEEN 0 AND 1),

    "ChurnProbability" DOUBLE PRECISION NOT NULL
        CHECK ("ChurnProbability" BETWEEN 0 AND 1),

    "PredictedChurn" BIGINT NOT NULL
        CHECK ("PredictedChurn" IN (0, 1)),

    "ClassificationThreshold" DOUBLE PRECISION NOT NULL
        CHECK ("ClassificationThreshold" BETWEEN 0 AND 1),

    "ChurnRiskClass" TEXT NOT NULL,
    "RetentionPriority" TEXT NOT NULL,
    "RetentionPriorityOrder" BIGINT NOT NULL,
    "RetentionRank" BIGINT NOT NULL,
    "RetentionRecommendedAction" TEXT NOT NULL,

    "ChurnModel" TEXT NOT NULL,
    "ChurnCandidateID" TEXT NOT NULL,
    "CalibrationMethod" TEXT NOT NULL,

    "ObservationWindowDays" BIGINT NOT NULL,
    "PredictionWindowDays" BIGINT NOT NULL,
    "PredictionStart" DATE NOT NULL,
    "PredictionEndExclusive" DATE NOT NULL,
    "PredictionTarget" TEXT NOT NULL,

    "OutcomeObserved" BOOLEAN NOT NULL,
    "ProbabilityInterpretation" TEXT NOT NULL,
    "Currency" TEXT NOT NULL,
    "SnapshotType" TEXT NOT NULL,
    "DecisionSupportOnly" BOOLEAN NOT NULL,

    PRIMARY KEY ("CustomerID", "SnapshotDate"),

    CHECK (
        "RFM_Score" =
        "R_Score" + "F_Score" + "M_Score"
    ),

    CHECK (
        "PredictedChurn" =
        CASE
            WHEN "ChurnProbability" >=
                 "ClassificationThreshold"
            THEN 1
            ELSE 0
        END
    ),

    CHECK (
        "PredictionEndExclusive" - "PredictionStart"
        = "PredictionWindowDays"
    ),

    CHECK ("HistoricalRevenueGBP" >= 0),
    CHECK ("Recency" >= 0),
    CHECK ("Frequency" > 0),
    CHECK ("Currency" = 'GBP')
);


-- 2. RFM AGGREGATES

CREATE TABLE IF NOT EXISTS retail_ml.agg_customer_rfm (

    "CustomerSegment" TEXT NOT NULL,
    "Customers" BIGINT NOT NULL,
    "FlaggedCustomers" BIGINT NOT NULL,
    "MeanChurnProbability" DOUBLE PRECISION NOT NULL,
    "HistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "MeanRecency" DOUBLE PRECISION NOT NULL,
    "MeanFrequency" DOUBLE PRECISION NOT NULL,
    "MeanRFMScore" DOUBLE PRECISION NOT NULL,
    "FlaggedHistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "FlaggedCustomerPct" DOUBLE PRECISION NOT NULL,
    "CustomerSharePct" DOUBLE PRECISION NOT NULL,
    "RevenueSharePct" DOUBLE PRECISION NOT NULL,
    "SnapshotDate" DATE NOT NULL,
    "Currency" TEXT NOT NULL,
    "SnapshotType" TEXT NOT NULL,

    PRIMARY KEY ("CustomerSegment", "SnapshotDate"),

    CHECK ("Customers" > 0),

    CHECK (
        "FlaggedCustomers"
        BETWEEN 0 AND "Customers"
    ),

    CHECK ("MeanChurnProbability" BETWEEN 0 AND 1),
    CHECK ("FlaggedCustomerPct" BETWEEN 0 AND 100),
    CHECK ("HistoricalRevenue" >= 0)
);


-- 3. CUSTOMER CLUSTER AGGREGATES

CREATE TABLE IF NOT EXISTS retail_ml.agg_customer_cluster (

    "ClusterID" BIGINT NOT NULL,

    "Customers" BIGINT NOT NULL,
    "FlaggedCustomers" BIGINT NOT NULL,
    "MeanChurnProbability" DOUBLE PRECISION NOT NULL,
    "HistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "MeanRecency" DOUBLE PRECISION NOT NULL,
    "MeanFrequency" DOUBLE PRECISION NOT NULL,
    "MeanRFMScore" DOUBLE PRECISION NOT NULL,
    "FlaggedHistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "FlaggedCustomerPct" DOUBLE PRECISION NOT NULL,
    "CustomerSharePct" DOUBLE PRECISION NOT NULL,
    "RevenueSharePct" DOUBLE PRECISION NOT NULL,
    "SnapshotDate" DATE NOT NULL,
    "Currency" TEXT NOT NULL,
    "SnapshotType" TEXT NOT NULL,

    PRIMARY KEY ("ClusterID", "SnapshotDate"),

    CHECK ("Customers" > 0),

    CHECK (
        "FlaggedCustomers"
        BETWEEN 0 AND "Customers"
    ),

    CHECK ("MeanChurnProbability" BETWEEN 0 AND 1)
);


-- 4. RETENTION PRIORITY AGGREGATES

CREATE TABLE IF NOT EXISTS retail_ml.agg_customer_retention (

    "RetentionPriority" TEXT NOT NULL,
    "Customers" BIGINT NOT NULL,
    "FlaggedCustomers" BIGINT NOT NULL,
    "MeanChurnProbability" DOUBLE PRECISION NOT NULL,
    "HistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "MeanRecency" DOUBLE PRECISION NOT NULL,
    "MeanFrequency" DOUBLE PRECISION NOT NULL,
    "MeanRFMScore" DOUBLE PRECISION NOT NULL,
    "FlaggedHistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "FlaggedCustomerPct" DOUBLE PRECISION NOT NULL,
    "CustomerSharePct" DOUBLE PRECISION NOT NULL,
    "RevenueSharePct" DOUBLE PRECISION NOT NULL,
    "SnapshotDate" DATE NOT NULL,
    "Currency" TEXT NOT NULL,
    "SnapshotType" TEXT NOT NULL,

    PRIMARY KEY ("RetentionPriority", "SnapshotDate"),

    CHECK ("Customers" > 0),

    CHECK (
        "FlaggedCustomers"
        BETWEEN 0 AND "Customers"
    ),

    CHECK ("MeanChurnProbability" BETWEEN 0 AND 1)
);


-- 5. CUSTOMER VALUE AGGREGATES

CREATE TABLE IF NOT EXISTS retail_ml.agg_customer_value (

    "CustomerValueClass" TEXT NOT NULL,
    "Customers" BIGINT NOT NULL,
    "FlaggedCustomers" BIGINT NOT NULL,
    "MeanChurnProbability" DOUBLE PRECISION NOT NULL,
    "HistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "MeanRecency" DOUBLE PRECISION NOT NULL,
    "MeanFrequency" DOUBLE PRECISION NOT NULL,
    "MeanRFMScore" DOUBLE PRECISION NOT NULL,
    "FlaggedHistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "FlaggedCustomerPct" DOUBLE PRECISION NOT NULL,
    "CustomerSharePct" DOUBLE PRECISION NOT NULL,
    "RevenueSharePct" DOUBLE PRECISION NOT NULL,
    "SnapshotDate" DATE NOT NULL,
    "Currency" TEXT NOT NULL,
    "SnapshotType" TEXT NOT NULL,

    PRIMARY KEY ("CustomerValueClass", "SnapshotDate"),

    CHECK ("Customers" > 0),

    CHECK (
        "FlaggedCustomers"
        BETWEEN 0 AND "Customers"
    ),

    CHECK ("MeanChurnProbability" BETWEEN 0 AND 1)
);


-- 6. CUSTOMER PORTFOLIO SUMMARY

CREATE TABLE IF NOT EXISTS retail_ml.agg_customer_portfolio (

    "SnapshotDate" DATE NOT NULL,
    "Customers" BIGINT NOT NULL,
    "FlaggedCustomers" BIGINT NOT NULL,
    "FlaggedCustomerPct" DOUBLE PRECISION NOT NULL,
    "MeanChurnProbability" DOUBLE PRECISION NOT NULL,
    "HistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "FlaggedHistoricalRevenue" DOUBLE PRECISION NOT NULL,
    "CriticalRetentionCustomers" BIGINT NOT NULL,
    "ObservedFutureOutcomesAvailable" BOOLEAN NOT NULL,
    "Currency" TEXT NOT NULL,
    "SnapshotType" TEXT NOT NULL,

    PRIMARY KEY ("SnapshotDate"),

    CHECK ("Customers" > 0),

    CHECK (
        "FlaggedCustomers"
        BETWEEN 0 AND "Customers"
    ),

    CHECK (
        "CriticalRetentionCustomers"
        BETWEEN 0 AND "FlaggedCustomers"
    ),

    CHECK ("MeanChurnProbability" BETWEEN 0 AND 1)
);


-- INDEXES

CREATE INDEX IF NOT EXISTS idx_customer_snapshot
ON retail_ml.fact_customer_intelligence ("SnapshotDate");

CREATE INDEX IF NOT EXISTS idx_customer_segment
ON retail_ml.fact_customer_intelligence ("CustomerSegment");

CREATE INDEX IF NOT EXISTS idx_customer_retention
ON retail_ml.fact_customer_intelligence ("RetentionPriority");

CREATE INDEX IF NOT EXISTS idx_customer_churn
ON retail_ml.fact_customer_intelligence ("PredictedChurn");


-- Explicitly prevent public access to customer-level data

REVOKE ALL
ON retail_ml.fact_customer_intelligence
FROM PUBLIC;