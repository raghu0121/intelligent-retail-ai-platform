-- ============================================================
-- INTELLIGENT RETAIL AI PLATFORM
-- FILE: 04_customer_analytics_validation.sql
-- PURPOSE: Validate customer analytics and RFM segmentation
-- DATABASE: intelligent_retail_db
-- SCHEMA: retail
-- ============================================================

-- ============================================================
-- SECTION 1: CUSTOMER ANALYTICS VALIDATION
-- ============================================================

SELECT
    COUNT(*) AS total_customers,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (WHERE customer_id IS NULL) AS missing_customer_ids,
    COUNT(*) FILTER (WHERE total_orders <= 0) AS invalid_orders,
    COUNT(*) FILTER (WHERE total_items <= 0) AS invalid_items,
    COUNT(*) FILTER (WHERE total_spending < 0) AS negative_spending,
    COUNT(*) FILTER (WHERE first_purchase IS NULL) AS missing_first_purchase,
    COUNT(*) FILTER (WHERE last_purchase IS NULL) AS missing_last_purchase
FROM retail.customer_analytics;

-- ============================================================
-- SECTION 2: CUSTOMER REVENUE RECONCILIATION
-- ============================================================

WITH staging_revenue AS (
    SELECT
        SUM(revenue) AS staging_revenue,
        COUNT(*) AS staging_records
    FROM retail.online_retail_staging
    WHERE customer_id IS NOT NULL
      AND price > 0
      AND quantity > 0
),
analytics_revenue AS (
    SELECT
        SUM(total_spending) AS analytics_revenue,
        COUNT(*) AS analytics_customers
    FROM retail.customer_analytics
)
SELECT
    s.staging_records,
    a.analytics_customers,
    ROUND(s.staging_revenue, 2) AS staging_revenue,
    ROUND(a.analytics_revenue, 2) AS analytics_revenue,
    ROUND(s.staging_revenue - a.analytics_revenue, 2)
        AS revenue_difference
FROM staging_revenue s
CROSS JOIN analytics_revenue a;

-- ============================================================
-- SECTION 3: PURCHASE DATE VALIDATION
-- ============================================================

WITH staging_dates AS (
    SELECT
        customer_id,
        MIN(invoice_date) AS calculated_first_purchase,
        MAX(invoice_date) AS calculated_last_purchase
    FROM retail.online_retail_staging
    WHERE customer_id IS NOT NULL
      AND price > 0
      AND quantity > 0
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS matched_customers,

    COUNT(*) FILTER (
        WHERE ca.first_purchase = sd.calculated_first_purchase
    ) AS matching_first_purchase_dates,

    COUNT(*) FILTER (
        WHERE ca.last_purchase = sd.calculated_last_purchase
    ) AS matching_last_purchase_dates,

    COUNT(*) FILTER (
        WHERE ca.first_purchase <> sd.calculated_first_purchase
    ) AS first_purchase_mismatches,

    COUNT(*) FILTER (
        WHERE ca.last_purchase <> sd.calculated_last_purchase
    ) AS last_purchase_mismatches

FROM retail.customer_analytics ca
JOIN staging_dates sd
    ON ca.customer_id = sd.customer_id;

-- ============================================================
-- SECTION 4: RFM DATA QUALITY VALIDATION
-- ============================================================

SELECT
    COUNT(*) AS total_rfm_customers,
    COUNT(DISTINCT customer_id) AS unique_customers,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE recency < 0
    ) AS invalid_recency,

    COUNT(*) FILTER (
        WHERE frequency <= 0
    ) AS invalid_frequency,

    COUNT(*) FILTER (
        WHERE monetary < 0
    ) AS negative_monetary,

    COUNT(*) FILTER (
        WHERE r_score NOT BETWEEN 1 AND 5
    ) AS invalid_r_scores,

    COUNT(*) FILTER (
        WHERE f_score NOT BETWEEN 1 AND 5
    ) AS invalid_f_scores,

    COUNT(*) FILTER (
        WHERE m_score NOT BETWEEN 1 AND 5
    ) AS invalid_m_scores,

    COUNT(*) FILTER (
        WHERE rfm_score IS NULL OR TRIM(rfm_score) = ''
    ) AS missing_rfm_scores,

    COUNT(*) FILTER (
        WHERE customer_segment IS NULL
           OR TRIM(customer_segment) = ''
    ) AS missing_segments

FROM retail.customer_rfm_segments;

-- ============================================================
-- SECTION 5: CUSTOMER SEGMENT DISTRIBUTION
-- ============================================================

SELECT
    customer_segment,
    COUNT(*) AS customer_count,
    ROUND(
        COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
        2
    ) AS customer_percentage,
    SUM(monetary) AS total_segment_revenue,
    ROUND(AVG(monetary), 2) AS average_customer_spending
FROM retail.customer_rfm_segments
GROUP BY customer_segment
ORDER BY customer_count DESC;

-- ============================================================
-- SECTION 6: STAGING-TO-ANALYTICS RECONCILIATION
-- ============================================================

WITH staging_revenue AS (
    SELECT
        COUNT(*) AS staging_records,
        COUNT(DISTINCT customer_id) AS staging_customers,
        SUM(revenue) AS total_staging_revenue
    FROM retail.online_retail_staging
    WHERE customer_id IS NOT NULL
      AND price > 0
      AND quantity > 0
),
analytics_revenue AS (
    SELECT
        COUNT(*) AS analytics_customers,
        SUM(total_spending) AS total_analytics_revenue
    FROM retail.customer_analytics
)
SELECT
    s.staging_records,
    s.staging_customers,
    a.analytics_customers,
    ROUND(s.total_staging_revenue, 2) AS staging_revenue,
    ROUND(a.total_analytics_revenue, 2) AS analytics_revenue,
    ROUND(
        s.total_staging_revenue - a.total_analytics_revenue,
        2
    ) AS revenue_difference
FROM staging_revenue s
CROSS JOIN analytics_revenue a;

-- SECTION 7: PRIMARY KEYS AND TABLE CONSTRAINTS

SELECT
    tc.table_name,
    tc.constraint_name,
    tc.constraint_type,
    kcu.column_name
FROM information_schema.table_constraints tc
LEFT JOIN information_schema.key_column_usage kcu
    ON tc.constraint_name = kcu.constraint_name
    AND tc.table_schema = kcu.table_schema
    AND tc.table_name = kcu.table_name
WHERE tc.table_schema = 'retail'
  AND tc.table_name IN (
      'online_retail_staging',
      'online_retail_staging_backup',
      'customer_analytics',
      'customer_rfm_segments'
  )
ORDER BY tc.table_name, tc.constraint_type;

-- ============================================================
-- SECTION 8: INDEX AND UNIQUE KEY VALIDATION
-- ============================================================

SELECT
    tablename,
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'retail'
  AND tablename IN (
      'online_retail_staging',
      'online_retail_staging_backup',
      'customer_analytics',
      'customer_rfm_segments'
  )
ORDER BY tablename, indexname;

-- ============================================================
-- SECTION 9: COMPLETE TABLE COLUMN DEFINITIONS
-- ============================================================

SELECT
    table_name,
    ordinal_position,
    column_name,
    data_type,
    character_maximum_length,
    numeric_precision,
    numeric_scale,
    is_nullable,
    column_default
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name IN (
      'online_retail_staging',
      'online_retail_staging_backup',
      'customer_analytics',
      'customer_rfm_segments'
  )
ORDER BY table_name, ordinal_position;

-- ============================================================
-- SECTION 10: IDENTITY COLUMN VALIDATION
-- ============================================================

SELECT
    table_name,
    column_name,
    data_type,
    is_nullable,
    is_identity,
    identity_generation,
    column_default
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND column_name = 'staging_id'
ORDER BY table_name;

-- ============================================================
-- SECTION 11: PRIMARY KEY, UNIQUE AND FOREIGN KEY VALIDATION
-- ============================================================

SELECT
    tc.table_name,
    tc.constraint_name,
    tc.constraint_type,
    kcu.column_name
FROM information_schema.table_constraints tc
LEFT JOIN information_schema.key_column_usage kcu
    ON tc.constraint_name = kcu.constraint_name
    AND tc.table_schema = kcu.table_schema
    AND tc.table_name = kcu.table_name
WHERE tc.table_schema = 'retail'
  AND tc.table_name IN (
      'online_retail_staging',
      'online_retail_staging_backup',
      'customer_analytics',
      'customer_rfm_segments'
  )
  AND tc.constraint_type IN (
      'PRIMARY KEY',
      'UNIQUE',
      'FOREIGN KEY'
  )
ORDER BY tc.table_name, tc.constraint_type;