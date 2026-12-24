
-- =====================================================
-- INTELLIGENT RETAIL AI PLATFORM
-- MODULE: DATA ENGINEERING AND SQL
-- DEVELOPER: SNEHA
-- DATABASE: intelligent_retail_db
-- SCHEMA: retail
-- FILE: 03_staging_data_investigations.sql
-- PURPOSE: Detailed investigation of staging data
-- =====================================================

-- INVESTIGATION 1:
-- Missing Customer IDs by country

SELECT
    country,
    COUNT(*) AS missing_customer_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    SUM(revenue) AS missing_customer_revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL
GROUP BY country
ORDER BY missing_customer_revenue DESC;

-- FINDINGS:
-- Missing Customer IDs are concentrated in the United Kingdom.
-- UK: 102,369 records across 1,678 invoices.
-- UK revenue without Customer IDs: 143,067.40.
-- Missing Customer IDs do not mean missing transaction revenue.
-- Preserve these records for overall financial analytics.

-- Percentage of records missing customer IDs
SELECT
    country,
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_records,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS missing_customer_percentage

FROM retail.online_retail_staging
GROUP BY country
ORDER BY missing_customer_percentage DESC;

-- FINDINGS:
-- 40 countries were returned.
-- Lebanon, Bermuda and Hong Kong have 100% missing Customer IDs.
-- These countries have relatively small transaction counts.
-- United Kingdom has 21.94% missing Customer IDs.
-- UK has the largest number of missing records: 102,369.
-- Missing ID percentage and missing revenue should be
-- considered together when evaluating data quality.

-- INVESTIGATION 2:
-- Zero-price PADS transactions
-- Investigate zero-price transactions

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
    revenue
FROM retail.online_retail_staging
WHERE price = 0
ORDER BY invoice_date;

-- FINDINGS:
-- 14 zero-price records were identified.
-- All 14 records have stock_code = 'PADS'.
-- Description: PADS TO MATCH ALL CUSHIONS.
-- Each record has quantity = 1.
-- All records have zero revenue.
-- 13 records are from the United Kingdom.
-- 1 record is from Germany.
-- All 14 records have a Customer ID.
-- These may be supplementary items associated with
-- cushion purchases. Further invoice-level investigation is required.

-- Investigate whether PADS records
-- are associated with cushion purchases

SELECT
    pads.invoice,
    pads.customer_id,
    pads.country,
    pads.invoice_date,
    pads.quantity AS pads_quantity,
    pads.revenue AS pads_revenue,
    COUNT(cushions.stock_code) AS cushion_product_types,
    STRING_AGG(
        DISTINCT cushions.description,
        ', '
    ) AS cushion_products
FROM retail.online_retail_staging AS pads
LEFT JOIN retail.online_retail_staging AS cushions
    ON pads.invoice = cushions.invoice
    AND cushions.stock_code <> 'PADS'
    AND LOWER(cushions.description) LIKE '%cushion%'
WHERE pads.stock_code = 'PADS'
GROUP BY
    pads.invoice,
    pads.customer_id,
    pads.country,
    pads.invoice_date,
    pads.quantity,
    pads.revenue
ORDER BY pads.invoice;

-- FINDINGS:
-- 14 zero-price PADS records were identified.
-- 12 invoices contain matching cushion products.
-- 2 invoices have no matching cushion products
-- under the current description-based matching condition.
--
-- Two unmatched invoices were identified.
-- Individual invoice identifiers are excluded.

-- Most PADS records appear to be associated with
-- cushion purchases. The two unmatched invoices
-- require further investigation before classification.

-- Investigate PADS invoices without matching cushion products

-- Aggregate investigation of unmatched PADS invoices

WITH unmatched_invoices AS (
    SELECT DISTINCT pads.invoice
    FROM retail.online_retail_staging AS pads
    WHERE pads.stock_code = 'PADS'
      AND NOT EXISTS (
          SELECT 1
          FROM retail.online_retail_staging AS cushions
          WHERE cushions.invoice = pads.invoice
            AND cushions.stock_code <> 'PADS'
            AND LOWER(cushions.description) LIKE '%cushion%'
      )
)
SELECT
    COUNT(DISTINCT u.invoice) AS unmatched_invoice_count,
    COUNT(DISTINCT u.invoice) FILTER (
        WHERE s.stock_code <> 'PADS'
    ) AS invoices_with_other_products,
    COUNT(*) FILTER (
        WHERE s.stock_code <> 'PADS'
    ) AS other_product_records
FROM unmatched_invoices AS u
JOIN retail.online_retail_staging AS s
    ON u.invoice = s.invoice;

-- FURTHER INVESTIGATION:
-- Both unmatched invoices contained other products.
-- No matching cushion products were identified.

-- CONCLUSION:
-- 12 of 14 zero-price PADS invoices contain matching
-- cushion products under the current matching condition.
-- 2 invoices contain other products but no matching
-- cushion products.
-- All 14 PADS records have zero revenue.
-- Do not automatically remove these records.
-- Further business-rule confirmation is required.


-- INVESTIGATION 3:
-- High-volume transactions and customers

--- investigate these customers

-- Aggregate investigation of high-volume customers

WITH customer_totals AS (
    SELECT
        customer_id,
        COUNT(DISTINCT invoice) AS total_invoices,
        SUM(quantity) AS total_units,
        SUM(revenue) AS total_revenue,
        AVG(quantity) AS avg_quantity_per_record,
        MAX(quantity) AS highest_quantity
    FROM retail.online_retail_staging
    WHERE customer_id IS NOT NULL
    GROUP BY customer_id
),
high_volume_customers AS (
    SELECT *
    FROM customer_totals
    ORDER BY total_units DESC, customer_id
    LIMIT 2
)
SELECT
    COUNT(*) AS customers_examined,
    SUM(total_invoices) AS combined_customer_invoice_count,
    SUM(total_units) AS combined_units,
    ROUND(SUM(total_revenue)::numeric, 2)
        AS combined_revenue,
    MAX(highest_quantity) AS maximum_transaction_quantity
FROM high_volume_customers;

-- FINDINGS:
-- Repeated high-volume purchasing activity was identified.
-- Individual customer profiles are excluded.

-- INTERPRETATION:
-- Both customers demonstrate unusually high purchasing
-- volumes. These may represent wholesale or bulk orders.
-- High quantities alone do not establish data errors.
-- Further product-level investigation is required.

--- investigate other unusually large orders

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    price,
    revenue,
    customer_id,
    country,
    invoice_date
FROM retail.online_retail_staging
ORDER BY quantity DESC
LIMIT 10;

-- FINDINGS:
-- The highest individual transaction quantity was 19,152
-- units for BLACK AND WHITE PAISLEY FLOWER MUG.
--
-- Multiple high-volume product purchases were identified.
-- Customer-specific details are excluded.

-- INTERPRETATION:
-- These transactions may represent wholesale or bulk orders.
-- High quantities should be flagged for business review,
-- not automatically treated as invalid records.
-- No evidence from this query alone establishes data errors.

-- INVESTIGATION 4:
-- Cancellation and return investigation

-- Investigate invoice numbers beginning with C

SELECT
    COUNT(DISTINCT invoice) AS cancellation_invoices,
    COUNT(*) AS cancellation_records,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_records,
    ROUND(
        SUM(revenue)::numeric, 2
    ) AS cancellation_revenue
FROM retail.online_retail_staging
WHERE TRIM(invoice) ILIKE 'C%';

--- Check the original Excel source
SELECT
    COUNT(*) AS total_records,
    COUNT(*) FILTER (
        WHERE TRIM(invoice) ILIKE 'C%'
    ) AS cancellation_records,
    COUNT(DISTINCT invoice) FILTER (
        WHERE TRIM(invoice) ILIKE 'C%'
    ) AS cancellation_invoices
FROM retail.online_retail_staging;

-- Check for possible return-related records

SELECT
    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantity_records,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE revenue < 0
    ) AS negative_revenue_records,

    COUNT(*) FILTER (
        WHERE quantity = 0
    ) AS zero_quantity_records

FROM retail.online_retail_staging;

-- INVESTIGATION 4 FINDINGS:
-- Total staging records: 504,730.
-- C-prefixed cancellation invoices: 0.
-- C-prefixed cancellation records: 0.
-- Negative quantity records: 0.
-- Negative price records: 0.
-- Negative revenue records: 0.
-- Zero quantity records: 0.
--
-- CONCLUSION:
-- No cancellation or return indicators were identified
-- using the checks above.
-- Further source-level confirmation would be needed
-- before concluding that no returns occurred.

-- INVESTIGATION 5:
-- Duplicate transaction investigation

-- Identify exact duplicate transaction rows

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
    revenue,
    COUNT(*) AS duplicate_count
FROM retail.online_retail_staging
GROUP BY
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
    revenue
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

-- Inspect duplicate transaction keys

SELECT
    invoice,
    stock_code,
    quantity,
    invoice_date,
    customer_id,
    COUNT(*) AS occurrence_count
FROM retail.online_retail_staging
GROUP BY
    invoice,
    stock_code,
    quantity,
    invoice_date,
    customer_id
HAVING COUNT(*) > 1
ORDER BY occurrence_count DESC, invoice
LIMIT 50;

-- Inspect all records belonging to repeated transaction keys

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
    revenue,
    COUNT(*) OVER (
        PARTITION BY
            invoice,
            stock_code,
            quantity,
            invoice_date,
            customer_id
    ) AS occurrence_count
FROM retail.online_retail_staging
WHERE (
    invoice,
    stock_code,
    quantity,
    invoice_date,
    customer_id
) IN (
    SELECT
        invoice,
        stock_code,
        quantity,
        invoice_date,
        customer_id
    FROM retail.online_retail_staging
    GROUP BY
        invoice,
        stock_code,
        quantity,
        invoice_date,
        customer_id
    HAVING COUNT(*) > 1
)
ORDER BY invoice, stock_code, invoice_date
LIMIT 100;

-- Investigation 5: Confirm exact duplicate records
-- Includes NULL-safe comparison through window partitioning

WITH duplicate_check AS (
    SELECT
        *,
        COUNT(*) OVER (
            PARTITION BY
                invoice,
                stock_code,
                description,
                quantity,
                invoice_date,
                price,
                customer_id,
                country,
                revenue
        ) AS exact_duplicate_count
    FROM retail.online_retail_staging
)
SELECT *
FROM duplicate_check
WHERE exact_duplicate_count > 1
ORDER BY invoice, stock_code
LIMIT 100;

-- DUPLICATE INVESTIGATION CONCLUSION
--
-- 1. Repeated transaction keys were identified.
-- 2. Some repeated keys have different prices and revenues.
-- 3. These records may represent legitimate transaction lines.
-- 4. Exact duplicate check across all business columns returned
--    zero records.
-- 5. No records should be removed as duplicates based on
--    the current investigation.
