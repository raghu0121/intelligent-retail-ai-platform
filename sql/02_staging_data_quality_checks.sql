
-- =====================================================
-- PROJECT: INTELLIGENT RETAIL AI PLATFORM
-- FILE: 02_staging_data_quality_checks.sql
-- PURPOSE: Check the quality of staging data
-- =====================================================


-- QUERY 1: Check total number of records

SELECT
    COUNT(*) AS total_rows
FROM retail.online_retail_staging;


-- QUERY 2: Check missing values

SELECT
    COUNT(*) FILTER (WHERE invoice IS NULL) AS missing_invoice,
    COUNT(*) FILTER (WHERE stock_code IS NULL) AS missing_stock_code,
    COUNT(*) FILTER (WHERE invoice_date IS NULL) AS missing_invoice_date,
    COUNT(*) FILTER (WHERE customer_id IS NULL) AS missing_customer_id,
    COUNT(*) FILTER (WHERE country IS NULL) AS missing_country
FROM retail.online_retail_staging;


-- QUERY 3: Check zero or negative quantities

SELECT
    COUNT(*) AS non_positive_quantity
FROM retail.online_retail_staging
WHERE quantity <= 0;


-- QUERY 4: Check zero or negative prices

SELECT
    COUNT(*) AS non_positive_price
FROM retail.online_retail_staging
WHERE price <= 0;


-- QUERY 5: Check duplicate records

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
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
    country
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

-- QUERY 6: Inspect records with zero or negative prices

SELECT *
FROM retail.online_retail_staging
WHERE price <= 0
ORDER BY invoice, stock_code
LIMIT 30;

-- QUERY 7: Check negative prices separately

SELECT
    COUNT(*) AS negative_price_records
FROM retail.online_retail_staging
WHERE price < 0;


-- QUERY 8: Check negative quantities separately

SELECT
    COUNT(*) AS negative_quantity_records
FROM retail.online_retail_staging
WHERE quantity < 0;


-- QUERY 9: Check missing descriptions

SELECT
    COUNT(*) AS missing_descriptions
FROM retail.online_retail_staging
WHERE description IS NULL;

-- QUERY 10: Calculate missing Customer ID percentage

SELECT
    COUNT(*) AS total_records,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / COUNT(*), 2
    ) AS missing_customer_percentage
FROM retail.online_retail_staging;

-- QUERY 11: Check duplicate invoice and stock code combinations

SELECT
    invoice,
    stock_code,
    COUNT(*) AS duplicate_count
FROM retail.online_retail_staging
GROUP BY invoice, stock_code
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

-- Inspect repeated invoice and stock-code combinations

SELECT *
FROM retail.online_retail_staging
WHERE invoice = '536162'
  AND stock_code = 'M'
ORDER BY invoice_date;

-- QUERY 12: Check exact duplicate records

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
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
    country
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

-- QUERY 13: Count negative quantities

SELECT
    COUNT(*) AS negative_quantity_records
FROM retail.online_retail_staging
WHERE quantity < 0;

-- QUERY 14: Count negative prices

SELECT
    COUNT(*) AS negative_price_records
FROM retail.online_retail_staging
WHERE price < 0;


-- QUERY 15: Check cancelled invoices
SELECT
    COUNT(*) AS cancelled_invoice_records
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%';

-- QUERY 16: Check zero quantities
SELECT
    COUNT(*) AS zero_quantity_records
FROM retail.online_retail_staging
WHERE quantity = 0;

-- QUERY 17: Check zero prices
SELECT
    COUNT(*) AS zero_price_records
FROM retail.online_retail_staging
WHERE price = 0;

---- check 14 records have a zero price
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price = 0
ORDER BY invoice_date
LIMIT 30;

---- inspect cancelled invoices
SELECT
    COUNT(*) AS cancelled_invoice_records
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%';

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%'
ORDER BY invoice_date
LIMIT 15;

--- verify zero-quantity records
SELECT
    COUNT(*) AS zero_quantity_records
FROM retail.online_retail_staging
WHERE quantity = 0;

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE quantity < 0
ORDER BY invoice_date
LIMIT 15;

-- Inspect all zero-price records
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price = 0
ORDER BY invoice_date
LIMIT 30;

-- Check missing values in staging table
SELECT
    COUNT(*) AS total_records,
    COUNT(*) FILTER (WHERE invoice IS NULL) AS missing_invoice,
    COUNT(*) FILTER (WHERE stock_code IS NULL) AS missing_stock_code,
    COUNT(*) FILTER (WHERE description IS NULL) AS missing_description,
    COUNT(*) FILTER (WHERE quantity IS NULL) AS missing_quantity,
    COUNT(*) FILTER (WHERE invoice_date IS NULL) AS missing_invoice_date,
    COUNT(*) FILTER (WHERE price IS NULL) AS missing_price,
    COUNT(*) FILTER (WHERE customer_id IS NULL) AS missing_customer_id,
    COUNT(*) FILTER (WHERE country IS NULL) AS missing_country
FROM retail.online_retail_staging;

---verify the remaining missing values
SELECT
    COUNT(*) FILTER (WHERE price IS NULL) AS missing_price,
    COUNT(*) FILTER (WHERE customer_id IS NULL) AS missing_customer_id,
    COUNT(*) FILTER (WHERE country IS NULL) AS missing_country
FROM retail.online_retail_staging;

-- Inspect transactions without customer IDs
SELECT
    COUNT(*) AS total_missing_customer_records,
    COUNT(DISTINCT invoice) AS distinct_invoices,
    COUNT(DISTINCT stock_code) AS distinct_products,
    COUNT(DISTINCT country) AS distinct_countries,
    SUM(revenue) AS total_revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL;

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    country,
    revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL
ORDER BY invoice_date
LIMIT 20;

--- Check cancelled invoices
SELECT
    COUNT(*) AS cancelled_records,
    COUNT(DISTINCT invoice) AS cancelled_invoices
FROM retail.online_retail_staging
WHERE invoice::text LIKE 'C%';

--- Check negative quantities (possible returns)
SELECT
    COUNT(*) AS negative_quantity_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    SUM(quantity * price) AS negative_revenue
FROM retail.online_retail_staging
WHERE quantity < 0;

--- Check negative prices
SELECT COUNT(*) AS negative_price_records
FROM retail.online_retail_staging
WHERE price < 0;

--- Investigate zero-price records
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price = 0
ORDER BY invoice_date
LIMIT 30;

--- Check the date range
SELECT
    MIN(invoice_date) AS first_transaction,
    MAX(invoice_date) AS last_transaction,
    COUNT(DISTINCT invoice_date::date) AS transaction_days
FROM retail.online_retail_staging;


-- 1. Inspect invoice values containing C
SELECT DISTINCT invoice
FROM retail.online_retail_staging
WHERE invoice::text ILIKE '%C%'
LIMIT 30;


-- 2. Check the actual invoice data type
SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name = 'online_retail_staging'
  AND column_name = 'invoice';


-- 3. Inspect zero-price records
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price = 0
LIMIT 30;


-- 4. Check the distribution of missing customer IDs
SELECT
    country,
    COUNT(*) AS transaction_records,
    COUNT(DISTINCT invoice) AS distinct_invoices,
    SUM(quantity * price) AS revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL
GROUP BY country
ORDER BY revenue DESC
LIMIT 15;


-- 1. Check the total number of staging records
SELECT COUNT(*) AS total_records
FROM retail.online_retail_staging;

-- 2. Check invoice values beginning with C
SELECT
    COUNT(*) AS cancelled_records,
    COUNT(DISTINCT invoice) AS cancelled_invoices
FROM retail.online_retail_staging
WHERE UPPER(TRIM(invoice)) LIKE 'C%';

-- 3. Check invoice values containing spaces or unusual formats
SELECT DISTINCT invoice
FROM retail.online_retail_staging
WHERE invoice IS NULL
   OR TRIM(invoice) = ''
   OR invoice !~ '^[0-9]+$'
LIMIT 30;

-- 4. Check zero-price records
SELECT
    COUNT(*) AS zero_price_records,
    COUNT(DISTINCT invoice) AS affected_invoices
FROM retail.online_retail_staging
WHERE price = 0;

-- 5. Check negative quantities
SELECT
    COUNT(*) AS negative_quantity_records,
    COUNT(DISTINCT invoice) AS affected_invoices
FROM retail.online_retail_staging
WHERE quantity < 0;

-- 6. Check duplicate transaction rows
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
    COUNT(*) AS duplicate_count
FROM retail.online_retail_staging
GROUP BY
    invoice, stock_code, description, quantity,
    invoice_date, price, customer_id, country
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

--- complete the staging quality checks
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE invoice IS NULL OR TRIM(invoice) = ''
    ) AS missing_invoice_ids,

    COUNT(*) FILTER (
        WHERE UPPER(TRIM(invoice)) LIKE 'C%'
    ) AS cancelled_records,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,

    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantity_records,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE stock_code IS NULL OR TRIM(stock_code) = ''
    ) AS missing_stock_codes,

    COUNT(*) FILTER (
        WHERE description IS NULL OR TRIM(description) = ''
    ) AS missing_descriptions

FROM retail.online_retail_staging;

--- Check duplicate transaction rows
SELECT
    COUNT(*) AS duplicate_groups
FROM (
    SELECT
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country
    FROM retail.online_retail_staging
    GROUP BY
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country
    HAVING COUNT(*) > 1
) AS duplicates;

--- Check missing invoice dates
SELECT
    COUNT(*) AS missing_invoice_dates
FROM retail.online_retail_staging
WHERE invoice_date IS NULL;

--- Check unusual invoice dates
SELECT
    MIN(invoice_date) AS earliest_invoice,
    MAX(invoice_date) AS latest_invoice
FROM retail.online_retail_staging;

--- inspect the staging table structure
SELECT
    column_name,
    data_type,
    is_nullable
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name = 'online_retail_staging'
ORDER BY ordinal_position;

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT stock_code) AS unique_products,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(DISTINCT country) AS unique_countries
FROM retail.online_retail_staging;

--- investigate zero-price records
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
ORDER BY invoice_date
LIMIT 20;


-- Investigate records with missing customer IDs
SELECT
    COUNT(*) AS missing_customer_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    COUNT(DISTINCT stock_code) AS affected_products,
    COUNT(DISTINCT country) AS affected_countries,
    SUM(revenue) AS total_missing_customer_revenue,
    MIN(invoice_date) AS earliest_date,
    MAX(invoice_date) AS latest_date
FROM retail.online_retail_staging
WHERE customer_id IS NULL;


-- Compare records with and without customer IDs
SELECT
    CASE
        WHEN customer_id IS NULL THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END AS customer_id_status,
    COUNT(*) AS total_records,
    SUM(revenue) AS total_revenue
FROM retail.online_retail_staging
GROUP BY
    CASE
        WHEN customer_id IS NULL THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END
ORDER BY total_records DESC;

-- Missing customer IDs by country
SELECT
    country,
    COUNT(*) AS missing_customer_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    SUM(revenue) AS missing_customer_revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL
GROUP BY country
ORDER BY missing_customer_revenue DESC;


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

-- Check duplicate transaction records

SELECT
    invoice,
    stock_code,
    quantity,
    invoice_date,
    price,
    customer_id,
    COUNT(*) AS duplicate_count
FROM retail.online_retail_staging
GROUP BY
    invoice,
    stock_code,
    quantity,
    invoice_date,
    price,
    customer_id
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

-- Check negative quantity records

SELECT
    COUNT(*) AS negative_quantity_records,
    SUM(revenue) AS negative_quantity_revenue
FROM retail.online_retail_staging
WHERE quantity < 0;

-- Check negative price records

SELECT
    COUNT(*) AS negative_price_records
FROM retail.online_retail_staging
WHERE price < 0;

-- Check missing values in important columns

SELECT
    COUNT(*) FILTER (WHERE invoice IS NULL) AS missing_invoice,
    COUNT(*) FILTER (WHERE stock_code IS NULL) AS missing_stock_code,
    COUNT(*) FILTER (WHERE invoice_date IS NULL) AS missing_invoice_date,
    COUNT(*) FILTER (WHERE quantity IS NULL) AS missing_quantity,
    COUNT(*) FILTER (WHERE price IS NULL) AS missing_price,
    COUNT(*) FILTER (WHERE country IS NULL) AS missing_country
FROM retail.online_retail_staging;


-- Consolidated staging data quality summary
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS missing_customer_percentage,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantity_records,

    COUNT(*) FILTER (
        WHERE invoice IS NULL
           OR stock_code IS NULL
           OR invoice_date IS NULL
           OR quantity IS NULL
           OR price IS NULL
           OR country IS NULL
    ) AS records_with_missing_transaction_fields,

    ROUND(SUM(revenue), 2) AS total_revenue,

    ROUND(
        SUM(revenue) FILTER (
            WHERE customer_id IS NULL
        ),
        2
    ) AS revenue_without_customer_ids

FROM retail.online_retail_staging;


-- Investigate all zero-price transactions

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


-- Summarise zero-price transactions

SELECT
    country,
    COUNT(*) AS zero_price_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    COUNT(DISTINCT customer_id) AS identified_customers,
    SUM(quantity) AS total_quantity
FROM retail.online_retail_staging
WHERE price = 0
GROUP BY country
ORDER BY zero_price_records DESC;


-- FINAL STAGING DATA QUALITY SUMMARY

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS missing_customer_percentage,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,

    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantity_records,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE invoice IS NULL
           OR stock_code IS NULL
           OR invoice_date IS NULL
           OR quantity IS NULL
           OR price IS NULL
           OR country IS NULL
    ) AS records_with_missing_transaction_fields,

    SUM(revenue) AS total_revenue,

    SUM(revenue) FILTER (
        WHERE customer_id IS NULL
    ) AS revenue_without_customer_ids

FROM retail.online_retail_staging;

-- Check duplicate transaction lines
SELECT
    invoice,
    stock_code,
    COUNT(*) AS duplicate_count
FROM retail.online_retail_staging
GROUP BY invoice, stock_code
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 20;

-- Inspect repeated invoice and stock-code combinations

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
WHERE invoice = '536162'
  AND stock_code = 'M'
ORDER BY invoice_date;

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

-- Overall staging data validation summary

SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT invoice) AS unique_invoices,

    COUNT(DISTINCT customer_id) AS unique_customers,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE quantity <= 0
    ) AS non_positive_quantity_records,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,

    COUNT(*) FILTER (
        WHERE invoice_date IS NULL
    ) AS missing_invoice_dates

FROM retail.online_retail_staging;

-- Analyse transactions without customer IDs

SELECT
    country,
    COUNT(*) AS missing_customer_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    SUM(quantity) AS total_quantity,
    ROUND(SUM(revenue)::numeric, 2) AS total_revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL
GROUP BY country
ORDER BY total_revenue DESC;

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


-- Check overall staging-table statistics
SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,
    COUNT(*) FILTER (
        WHERE quantity <= 0
    ) AS non_positive_quantities,
    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,
    COUNT(*) FILTER (
        WHERE invoice LIKE 'C%'
    ) AS cancellation_records
FROM retail.online_retail_staging;


-- 1. Check the percentage of missing customer IDs
SELECT
    COUNT(*) AS total_records,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / COUNT(*),
        2
    ) AS missing_customer_percentage
FROM retail.online_retail_staging;


-- 2. Check invoice numbers beginning with C
SELECT
    COUNT(*) AS cancellation_records
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%';


-- 3. Inspect zero-price records
SELECT *
FROM retail.online_retail_staging
WHERE price = 0
LIMIT 20;


-- 4. Check date range
SELECT
    MIN(invoice_date) AS earliest_invoice,
    MAX(invoice_date) AS latest_invoice
FROM retail.online_retail_staging;


-- 5. Check the number of distinct products
SELECT
    COUNT(DISTINCT stock_code) AS unique_products
FROM retail.online_retail_staging;

SELECT
    invoice,
    COUNT(*) AS record_count
FROM retail.online_retail_staging
WHERE invoice::TEXT LIKE 'C%'
GROUP BY invoice
ORDER BY invoice
LIMIT 20;

--- Check negative quantities
SELECT
    COUNT(*) AS negative_quantity_records
FROM retail.online_retail_staging
WHERE quantity < 0;

--- Check duplicate transaction groups
SELECT
    COUNT(*) AS duplicate_groups
FROM (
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
) AS duplicates;

-- Check NULL values in important staging columns

SELECT
    COUNT(*) FILTER (WHERE invoice IS NULL) AS missing_invoices,
    COUNT(*) FILTER (WHERE stock_code IS NULL) AS missing_stock_codes,
    COUNT(*) FILTER (WHERE description IS NULL) AS missing_descriptions,
    COUNT(*) FILTER (WHERE quantity IS NULL) AS missing_quantities,
    COUNT(*) FILTER (WHERE invoice_date IS NULL) AS missing_invoice_dates,
    COUNT(*) FILTER (WHERE price IS NULL) AS missing_prices,
    COUNT(*) FILTER (WHERE country IS NULL) AS missing_countries
FROM retail.online_retail_staging;

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price = 0
ORDER BY invoice_date;

--- Check whether PADS transactions are always free
SELECT
    stock_code,
    description,
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    ROUND(MIN(price)::numeric, 2) AS minimum_price,
    ROUND(MAX(price)::numeric, 2) AS maximum_price,
    SUM(quantity) AS total_quantity
FROM retail.online_retail_staging
WHERE stock_code = 'PADS'
GROUP BY stock_code, description;

--- Check the date range and transaction patterns
SELECT
    MIN(invoice_date) AS first_pads_transaction,
    MAX(invoice_date) AS last_pads_transaction,
    COUNT(DISTINCT country) AS countries_involved,
    COUNT(DISTINCT customer_id) AS unique_customers
FROM retail.online_retail_staging
WHERE stock_code = 'PADS';

SELECT
    COUNT(*) AS missing_customer_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    SUM(quantity) AS total_quantity,
    ROUND(SUM(revenue)::numeric, 2) AS total_revenue,
    COUNT(DISTINCT country) AS countries_involved
FROM retail.online_retail_staging
WHERE customer_id IS NULL;

-- Check the percentage of records with missing customer IDs

SELECT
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

FROM retail.online_retail_staging;

-- Missing customer IDs by year

SELECT
    EXTRACT(YEAR FROM invoice_date) AS transaction_year,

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

GROUP BY EXTRACT(YEAR FROM invoice_date)

ORDER BY transaction_year;

-- Compare revenue from identified and unidentified customers

SELECT
    CASE
        WHEN customer_id IS NULL
        THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END AS customer_status,

    COUNT(*) AS total_records,

    ROUND(SUM(quantity * price)::numeric, 2)
        AS total_revenue,

    ROUND(AVG(quantity * price)::numeric, 2)
        AS average_line_revenue

FROM retail.online_retail_staging

GROUP BY customer_status

ORDER BY customer_status;

-- Analyse cancelled invoices

SELECT
    COUNT(DISTINCT invoice) AS cancelled_invoice_count,

    COUNT(*) AS cancelled_records,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS cancelled_transaction_value,

    COUNT(DISTINCT customer_id)
        AS affected_customers

FROM retail.online_retail_staging

WHERE invoice::TEXT LIKE 'C%';

--- check transaction anomalies
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE invoice::TEXT LIKE 'C%'
    ) AS cancelled_invoices,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,

    COUNT(*) FILTER (
        WHERE quantity = 0
    ) AS zero_quantity_records,

    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantity_records

FROM retail.online_retail_staging;

--- inspect zero-price records
SELECT
    stock_code,
    description,
    COUNT(*) AS records,
    SUM(quantity) AS total_quantity,
    MIN(price) AS minimum_price,
    MAX(price) AS maximum_price,
    COUNT(DISTINCT invoice) AS unique_invoices
FROM retail.online_retail_staging
WHERE price = 0
GROUP BY stock_code, description
ORDER BY records DESC;

--- inspect the transaction details
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE stock_code = 'PADS'
ORDER BY invoice_date;

--- investigate invoice identifiers
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE invoice::TEXT LIKE 'C%'
    ) AS invoices_starting_with_c,

    COUNT(*) FILTER (
        WHERE invoice::TEXT ~ '[^0-9]'
    ) AS invoices_with_non_numeric_characters,

    MIN(invoice::TEXT) AS smallest_invoice,
    MAX(invoice::TEXT) AS largest_invoice

FROM retail.online_retail_staging;

-- =====================================================
-- DUPLICATE RECORD INVESTIGATION
-- =====================================================

-- Check for exact duplicate transaction rows
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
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
    country
HAVING COUNT(*) > 1
ORDER BY duplicate_count DESC
LIMIT 50;

-- Calculate the number of duplicated transaction groups
SELECT
    COUNT(*) AS duplicate_groups,
    SUM(duplicate_count - 1) AS excess_duplicate_rows
FROM (
    SELECT COUNT(*) AS duplicate_count
    FROM retail.online_retail_staging
    GROUP BY
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country
    HAVING COUNT(*) > 1
) AS duplicates;


-- Check missing values across all staging columns

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE invoice IS NULL
    ) AS missing_invoice,

    COUNT(*) FILTER (
        WHERE stock_code IS NULL
    ) AS missing_stock_code,

    COUNT(*) FILTER (
        WHERE description IS NULL
    ) AS missing_description,

    COUNT(*) FILTER (
        WHERE quantity IS NULL
    ) AS missing_quantity,

    COUNT(*) FILTER (
        WHERE invoice_date IS NULL
    ) AS missing_invoice_date,

    COUNT(*) FILTER (
        WHERE price IS NULL
    ) AS missing_price,

    COUNT(*) FILTER (
        WHERE country IS NULL
    ) AS missing_country

FROM retail.online_retail_staging;


-- Investigate zero-price transactions

SELECT
    stock_code,
    description,
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT customer_id) AS unique_customers,
    SUM(quantity) AS total_quantity,
    MIN(invoice_date) AS first_transaction,
    MAX(invoice_date) AS last_transaction
FROM retail.online_retail_staging
WHERE price = 0
GROUP BY stock_code, description
ORDER BY total_records DESC;

-- Inspect all zero-price PADS transactions
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price = 0
  AND stock_code = 'PADS'
ORDER BY invoice_date;

--- check the staging load
SELECT
    COUNT(*) AS total_records,
    MIN(invoice_date) AS first_invoice_date,
    MAX(invoice_date) AS last_invoice_date,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(DISTINCT country) AS unique_countries
FROM retail.online_retail_staging;

-- 1. Investigate negative quantities
SELECT
    COUNT(*) AS negative_quantity_records,
    SUM(quantity) AS total_negative_quantity
FROM retail.online_retail_staging
WHERE quantity < 0;

-- 2. Investigate negative prices
SELECT
    COUNT(*) AS negative_price_records,
    MIN(price) AS minimum_price
FROM retail.online_retail_staging
WHERE price < 0;

-- 3. Investigate missing customer IDs
SELECT
    COUNT(*) AS missing_customer_records,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM retail.online_retail_staging),
        2
    ) AS missing_customer_percentage
FROM retail.online_retail_staging
WHERE customer_id IS NULL;

-- Investigate cancelled invoices
SELECT
    COUNT(*) AS cancelled_records,
    COUNT(DISTINCT invoice) AS cancelled_invoices,
    COUNT(DISTINCT customer_id) AS affected_customers,
    SUM(quantity * price) AS cancelled_transaction_value
FROM retail.online_retail_staging
WHERE invoice::TEXT LIKE 'C%';

-- Inspect cancelled invoice examples
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE invoice::TEXT LIKE 'C%'
ORDER BY invoice_date
LIMIT 20;

--- verify the cleaned dataset against PostgreSQL

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(DISTINCT country) AS unique_countries,
    SUM(quantity) AS total_quantity,
    ROUND(SUM(quantity * price)::numeric, 2) AS total_revenue,
    COUNT(*) FILTER (WHERE customer_id IS NULL)
        AS missing_customer_ids,
    COUNT(*) FILTER (WHERE price = 0)
        AS zero_price_records
FROM retail.online_retail_staging;


-- Check exact duplicate records in staging

SELECT
    COUNT(*) AS total_records,
    COUNT(*) - COUNT(DISTINCT (
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country
    )) AS duplicate_records
FROM retail.online_retail_staging;


-- Check missing descriptions

SELECT
    COUNT(*) AS missing_descriptions
FROM retail.online_retail_staging
WHERE description IS NULL;

-- Investigate zero-price transactions

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    customer_id,
    country,
    revenue
FROM retail.online_retail_staging
WHERE price = 0
ORDER BY invoice_date
LIMIT 30;


-- Investigate zero-price records in PostgreSQL staging

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    customer_id,
    country,
    price,
    revenue
FROM retail.online_retail_staging
WHERE price = 0
LIMIT 20;

SELECT
    stock_code,
    description,
    COUNT(*) AS record_count,
    SUM(quantity) AS total_quantity,
    SUM(price) AS total_price
FROM retail.online_retail_staging
WHERE price = 0
GROUP BY stock_code, description
ORDER BY record_count DESC;

-- Investigate revenue from transactions
-- with missing customer IDs

SELECT
    COUNT(*) AS missing_customer_records,
    SUM(quantity) AS total_quantity,
    ROUND(SUM(quantity * price)::numeric, 2)
        AS missing_customer_revenue,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT country) AS unique_countries
FROM retail.online_retail_staging
WHERE customer_id IS NULL;

--- revenue reconciliation


SELECT
    CASE
        WHEN customer_id IS NULL
        THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END AS customer_group,

    COUNT(*) AS total_records,

    COUNT(DISTINCT invoice) AS unique_invoices,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS total_revenue

FROM retail.online_retail_staging

GROUP BY
    CASE
        WHEN customer_id IS NULL
        THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END

ORDER BY customer_group;

--- revenue reconciliation

SELECT
    CASE
        WHEN customer_id IS NULL
        THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END AS customer_group,

    COUNT(*) AS total_records,

    COUNT(DISTINCT invoice) AS unique_invoices,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS total_revenue

FROM retail.online_retail_staging

GROUP BY
    CASE
        WHEN customer_id IS NULL
        THEN 'Missing Customer ID'
        ELSE 'Customer ID Available'
    END

ORDER BY customer_group;


-- ============================================
-- FINAL STAGING DATA QUALITY SUMMARY
-- ============================================

SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT invoice) AS unique_invoices,

    COUNT(DISTINCT customer_id) AS unique_customers,

    COUNT(DISTINCT country) AS unique_countries,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE description IS NULL
    ) AS missing_descriptions,

    COUNT(*) FILTER (
        WHERE price <= 0
    ) AS invalid_price_records,

    COUNT(*) FILTER (
        WHERE quantity <= 0
    ) AS invalid_quantity_records,

    COUNT(*) FILTER (
        WHERE invoice::TEXT LIKE 'C%'
    ) AS cancelled_invoice_records,

    COUNT(*) - COUNT(
        DISTINCT (
            invoice,
            stock_code,
            quantity,
            invoice_date,
            customer_id
        )
    ) AS duplicate_key_records

FROM retail.online_retail_staging;


-- ============================================
-- INVESTIGATE DUPLICATE KEY RECORDS
-- ============================================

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

ORDER BY occurrence_count DESC

LIMIT 30;


-- Inspect records with invalid prices

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    price,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price <= 0
ORDER BY price, invoice
LIMIT 50;


-- Investigate all transactions for PADS

SELECT
    stock_code,
    description,
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    SUM(quantity) AS total_quantity,
    MIN(price) AS minimum_price,
    MAX(price) AS maximum_price,
    ROUND(SUM(quantity * price)::numeric, 2)
        AS total_revenue
FROM retail.online_retail_staging
WHERE stock_code = 'PADS'
GROUP BY stock_code, description;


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


-- FINAL STAGING DATA QUALITY SUMMARY

SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT invoice) AS unique_invoices,

    COUNT(DISTINCT customer_id) AS unique_customers,

    COUNT(DISTINCT country) AS unique_countries,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE description IS NULL OR TRIM(description) = ''
    ) AS missing_descriptions,

    COUNT(*) FILTER (
        WHERE price <= 0
    ) AS invalid_price_records,

    COUNT(*) FILTER (
        WHERE quantity <= 0
    ) AS invalid_quantity_records,

    COUNT(*) FILTER (
        WHERE invoice LIKE 'C%'
    ) AS cancelled_invoice_records,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS total_revenue

FROM retail.online_retail_staging;


-- STEP 1: INVESTIGATE INVALID PRICE RECORDS

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    price,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price <= 0
ORDER BY price, invoice;


-- INVESTIGATE PADS PRODUCT PRICING

SELECT
    stock_code,
    description,
    COUNT(*) AS total_records,
    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,
    COUNT(*) FILTER (
        WHERE price > 0
    ) AS positive_price_records,
    MIN(price) AS minimum_price,
    MAX(price) AS maximum_price,
    SUM(quantity) AS total_quantity,
    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS total_revenue
FROM retail.online_retail_staging
WHERE stock_code = 'PADS'
GROUP BY stock_code, description;


-- INVESTIGATE NEGATIVE PRICE RECORDS

SELECT
    COUNT(*) AS negative_price_records,

    COUNT(DISTINCT invoice) AS affected_invoices,

    COUNT(DISTINCT customer_id) AS affected_customers,

    SUM(quantity) AS total_quantity,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS total_negative_revenue

FROM retail.online_retail_staging

WHERE price < 0;


-- INVESTIGATE NEGATIVE QUANTITIES

SELECT
    COUNT(*) AS negative_quantity_records,

    COUNT(DISTINCT invoice) AS affected_invoices,

    COUNT(DISTINCT customer_id) AS affected_customers,

    SUM(quantity) AS total_negative_quantity,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS total_return_value

FROM retail.online_retail_staging

WHERE quantity < 0;


-- CANCELLED INVOICE ANALYSIS

SELECT
    COUNT(*) AS cancelled_records,

    COUNT(DISTINCT invoice) AS cancelled_invoices,

    COUNT(DISTINCT customer_id) AS affected_customers,

    SUM(quantity) AS total_cancelled_quantity,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS cancelled_revenue

FROM retail.online_retail_staging

WHERE invoice LIKE 'C%';

---Investigate the 14 invalid-price records
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    price,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price <= 0
ORDER BY price, invoice
LIMIT 50;

--- Check missing customer IDs
SELECT
    COUNT(*) AS missing_customer_records,

    COUNT(DISTINCT invoice) AS unique_invoices,

    COUNT(DISTINCT country) AS unique_countries,

    SUM(quantity) AS total_quantity,

    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS missing_customer_revenue

FROM retail.online_retail_staging
WHERE customer_id IS NULL;

--- Check duplicate records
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

--- Verify exact duplicates

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
    COUNT(*) AS occurrence_count

FROM retail.online_retail_staging

GROUP BY
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country

HAVING COUNT(*) > 1

ORDER BY occurrence_count DESC, invoice

LIMIT 50;

--- Investigate the 14 zero-price records

SELECT
    stock_code,
    description,
    COUNT(*) AS record_count,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(DISTINCT country) AS unique_countries,
    MIN(invoice_date) AS first_occurrence,
    MAX(invoice_date) AS last_occurrence
FROM retail.online_retail_staging
WHERE price = 0
GROUP BY stock_code, description
ORDER BY record_count DESC;

---- Check whether zero-price records have positive quantities

SELECT
    COUNT(*) AS zero_price_records,
    COUNT(*) FILTER (
        WHERE quantity > 0
    ) AS positive_quantity_records,
    COUNT(*) FILTER (
        WHERE quantity <= 0
    ) AS non_positive_quantity_records,
    SUM(quantity) AS total_quantity,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(DISTINCT country) AS unique_countries
FROM retail.online_retail_staging
WHERE price = 0;

--- Investigate missing customer IDs

SELECT
    COUNT(*) AS missing_customer_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT stock_code) AS unique_products,
    COUNT(DISTINCT country) AS unique_countries,
    SUM(quantity) AS total_quantity,
    ROUND(
        SUM(quantity * price)::numeric, 2
    ) AS missing_customer_revenue,
    MIN(invoice_date) AS first_occurrence,
    MAX(invoice_date) AS last_occurrence
FROM retail.online_retail_staging
WHERE customer_id IS NULL;

--- Measure the missing customer ID percentage

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NOT NULL
    ) AS identified_customer_records,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / COUNT(*),
        2
    ) AS missing_customer_percentage,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NOT NULL
        ) / COUNT(*),
        2
    ) AS identified_customer_percentage

FROM retail.online_retail_staging;

--- Check duplicate transaction records

-- Check exact duplicate transaction rows

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id,
    country,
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
    country

HAVING COUNT(*) > 1

ORDER BY duplicate_count DESC

LIMIT 50;

--- Check invalid dates

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE invoice_date IS NULL
    ) AS missing_invoice_dates,

    MIN(invoice_date) AS earliest_invoice_date,

    MAX(invoice_date) AS latest_invoice_date

FROM retail.online_retail_staging;

--- Check missing values in every column

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (WHERE invoice IS NULL)
        AS missing_invoice,

    COUNT(*) FILTER (WHERE stock_code IS NULL)
        AS missing_stock_code,

    COUNT(*) FILTER (WHERE description IS NULL)
        AS missing_description,

    COUNT(*) FILTER (WHERE quantity IS NULL)
        AS missing_quantity,

    COUNT(*) FILTER (WHERE invoice_date IS NULL)
        AS missing_invoice_date,

    COUNT(*) FILTER (WHERE price IS NULL)
        AS missing_price,

    COUNT(*) FILTER (WHERE customer_id IS NULL)
        AS missing_customer_id,

    COUNT(*) FILTER (WHERE country IS NULL)
        AS missing_country

FROM retail.online_retail_staging;

---- Investigate customer ID distribution

SELECT
    country,
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE customer_id IS NOT NULL
    ) AS identified_customer_ids,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) / COUNT(*),
        2
    ) AS missing_percentage

FROM retail.online_retail_staging

GROUP BY country

ORDER BY missing_customer_ids DESC

LIMIT 20;


WITH country_missing AS (
    SELECT
        country,
        COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) AS missing_records
    FROM retail.online_retail_staging
    GROUP BY country
)
SELECT
    country,
    missing_records,
    ROUND(
        100.0 * missing_records /
        SUM(missing_records) OVER (),
        2
    ) AS share_of_all_missing_records
FROM country_missing
ORDER BY missing_records DESC
LIMIT 15;


-- Investigate negative quantity records

SELECT
    COUNT(*) AS negative_quantity_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(DISTINCT country) AS unique_countries,
    SUM(quantity) AS total_negative_quantity,
    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS negative_quantity_revenue
FROM retail.online_retail_staging
WHERE quantity < 0;


-- Inspect sample negative quantity transactions

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    price,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE quantity < 0
ORDER BY invoice_date
LIMIT 20;


-- Count cancelled invoices

SELECT
    COUNT(*) AS cancelled_records,
    COUNT(DISTINCT invoice) AS cancelled_invoices,
    COUNT(DISTINCT customer_id) AS affected_customers,
    SUM(quantity) AS cancelled_quantity,
    ROUND(
        SUM(quantity * price)::numeric,
        2
    ) AS cancelled_revenue
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%';


-- Inspect cancelled invoice samples

SELECT
    invoice,
    stock_code,
    description,
    quantity,
    price,
    invoice_date,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%'
ORDER BY invoice_date
LIMIT 20;

-- Inspect invoice number patterns

SELECT
    LEFT(invoice, 1) AS invoice_prefix,
    COUNT(*) AS record_count,
    COUNT(DISTINCT invoice) AS unique_invoices
FROM retail.online_retail_staging
GROUP BY LEFT(invoice, 1)
ORDER BY record_count DESC;

-- Inspect invoice values containing letters

SELECT
    invoice,
    COUNT(*) AS record_count
FROM retail.online_retail_staging
WHERE invoice ~ '[A-Za-z]'
GROUP BY invoice
ORDER BY invoice
LIMIT 30;

---
SELECT
    COUNT(*) AS total_records,
    ROUND(SUM(revenue)::numeric, 2) AS stored_revenue,
    ROUND(SUM(quantity * price)::numeric, 2) AS calculated_revenue,
    ROUND(
        SUM(revenue - (quantity * price))::numeric, 2
    ) AS revenue_difference
FROM retail.online_retail_staging;

--- Verify the staging table
SELECT COUNT(*) AS total_records
FROM retail.online_retail_staging;


-- FINAL STAGING DATA QUALITY SUMMARY

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE invoice IS NULL OR TRIM(invoice) = ''
    ) AS missing_invoices,

    COUNT(*) FILTER (
        WHERE stock_code IS NULL OR TRIM(stock_code) = ''
    ) AS missing_stock_codes,

    COUNT(*) FILTER (
        WHERE description IS NULL OR TRIM(description) = ''
    ) AS missing_descriptions,

    COUNT(*) FILTER (
        WHERE quantity IS NULL
    ) AS missing_quantities,

    COUNT(*) FILTER (
        WHERE invoice_date IS NULL
    ) AS missing_dates,

    COUNT(*) FILTER (
        WHERE price IS NULL
    ) AS missing_prices,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE country IS NULL OR TRIM(country) = ''
    ) AS missing_countries,

    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantities,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_prices,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_prices,

    COUNT(*) FILTER (
        WHERE invoice LIKE 'C%'
    ) AS cancellation_records,

    MIN(invoice_date) AS first_transaction,
    MAX(invoice_date) AS last_transaction,

    ROUND(SUM(revenue)::numeric, 2) AS total_revenue

FROM retail.online_retail_staging;


-- DUPLICATE TRANSACTION ANALYSIS

SELECT
    COUNT(*) AS total_records,

    COUNT(*) - COUNT(DISTINCT (
        invoice,
        stock_code,
        quantity,
        invoice_date,
        price,
        customer_id
    )) AS duplicate_records

FROM retail.online_retail_staging;

---- Final staging quality summary

SELECT
    COUNT(*) AS total_records,

    ROUND(SUM(revenue)::numeric, 2)
        AS stored_revenue,

    ROUND(SUM(quantity * price)::numeric, 2)
        AS calculated_revenue,

    ROUND(
        SUM(revenue - (quantity * price))::numeric,
        2
    ) AS revenue_difference

FROM retail.online_retail_staging;


-- =====================================================
-- CHECK: INVESTIGATE MISSING CUSTOMER IDs
-- =====================================================

-- 1. Count records with missing Customer IDs

SELECT
    COUNT(*) AS missing_customer_records,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM retail.online_retail_staging),
        2
    ) AS missing_customer_percentage
FROM retail.online_retail_staging
WHERE customer_id IS NULL;


-- 2. Check revenue associated with missing Customer IDs

SELECT
    COUNT(*) AS missing_customer_records,
    ROUND(SUM(revenue)::numeric, 2) AS missing_customer_revenue,
    ROUND(AVG(revenue)::numeric, 2) AS average_revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL;


-- 3. Inspect 10 example records

SELECT *
FROM retail.online_retail_staging
WHERE customer_id IS NULL
LIMIT 10;


-- Investigate cancellation invoice records

SELECT
    COUNT(*) AS cancellation_records,
    ROUND(SUM(revenue)::numeric, 2) AS cancellation_revenue
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%';

-- Inspect sample cancellation invoices

SELECT *
FROM retail.online_retail_staging
WHERE invoice LIKE 'C%'
LIMIT 10;

--- Run this query separately

SELECT
    COUNT(*) AS cancellation_records,
    COUNT(DISTINCT invoice) AS cancellation_invoices,
    ROUND(COALESCE(SUM(revenue), 0)::numeric, 2)
        AS cancellation_revenue
FROM retail.online_retail_staging
WHERE UPPER(TRIM(invoice)) LIKE 'C%';

--- Check the invoice values

SELECT invoice
FROM retail.online_retail_staging
WHERE invoice IS NOT NULL
ORDER BY invoice
LIMIT 20;

--- inspect negative quantities

SELECT
    COUNT(*) AS negative_quantity_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    ROUND(SUM(revenue)::numeric, 2) AS negative_revenue
FROM retail.online_retail_staging
WHERE quantity < 0;

---
SELECT *
FROM retail.online_retail_staging
WHERE quantity < 0
LIMIT 10;

--- Count and quantify zero-price records

SELECT
    COUNT(*) AS zero_price_records,
    COUNT(DISTINCT invoice) AS affected_invoices,
    ROUND(SUM(revenue)::numeric, 2) AS zero_price_revenue
FROM retail.online_retail_staging
WHERE price = 0;

--- Inspect examples

SELECT *
FROM retail.online_retail_staging
WHERE price = 0
LIMIT 20;

--- positive and negative revenue

SELECT
    COUNT(*) FILTER (WHERE revenue > 0) AS positive_revenue_records,
    COUNT(*) FILTER (WHERE revenue = 0) AS zero_revenue_records,
    COUNT(*) FILTER (WHERE revenue < 0) AS negative_revenue_records,
    ROUND(MIN(revenue)::numeric, 2) AS minimum_revenue,
    ROUND(MAX(revenue)::numeric, 2) AS maximum_revenue
FROM retail.online_retail_staging;

--- check NULL revenue first

SELECT
    COUNT(*) AS total_records,
    COUNT(*) FILTER (WHERE revenue IS NULL) AS null_revenue_records,
    COUNT(*) FILTER (WHERE quantity IS NULL) AS null_quantity_records,
    COUNT(*) FILTER (WHERE price IS NULL) AS null_price_records
FROM retail.online_retail_staging;

--- invoice and product identifiers


SELECT
    COUNT(*) AS total_records,
    COUNT(*) FILTER (
        WHERE invoice IS NULL OR TRIM(invoice) = ''
    ) AS missing_invoice_records,
    COUNT(*) FILTER (
        WHERE stock_code IS NULL OR TRIM(stock_code) = ''
    ) AS missing_stock_code_records,
    COUNT(*) FILTER (
        WHERE invoice_date IS NULL
    ) AS missing_invoice_date_records
FROM retail.online_retail_staging;

--- check duplicate invoices and transaction consistency

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(*) - COUNT(DISTINCT invoice)
        AS repeated_invoice_records
FROM retail.online_retail_staging;

--- identify actual duplicate transaction lines

SELECT
    COUNT(*) AS duplicate_groups,
    SUM(group_count - 1) AS excess_duplicate_records
FROM (
    SELECT
        invoice,
        stock_code,
        quantity,
        invoice_date,
        price,
        customer_id,
        COUNT(*) AS group_count
    FROM retail.online_retail_staging
    GROUP BY
        invoice,
        stock_code,
        quantity,
        invoice_date,
        price,
        customer_id
    HAVING COUNT(*) > 1
) AS duplicates;

--- investigate negative and zero quantities

SELECT
    COUNT(*) FILTER (WHERE quantity > 0) AS positive_quantity_records,
    COUNT(*) FILTER (WHERE quantity = 0) AS zero_quantity_records,
    COUNT(*) FILTER (WHERE quantity < 0) AS negative_quantity_records,
    MIN(quantity) AS minimum_quantity,
    MAX(quantity) AS maximum_quantity
FROM retail.online_retail_staging;

---- investigate the maximum quantity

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
WHERE quantity = (
    SELECT MAX(quantity)
    FROM retail.online_retail_staging
);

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

--- investigate customer IDs and missing values

SELECT
    COUNT(*) AS total_records,
    COUNT(customer_id) AS records_with_customer_id,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_id_records,
    COUNT(DISTINCT customer_id) AS unique_customers,
    ROUND(
        COUNT(*) FILTER (WHERE customer_id IS NULL) * 100.0
        / COUNT(*),
        2
    ) AS missing_customer_percentage
FROM retail.online_retail_staging;

--- determine whether missing Customer IDs are concentrated in particular countries

SELECT
    country,
    COUNT(*) AS missing_customer_records,
    ROUND(SUM(revenue)::numeric, 2) AS missing_customer_revenue
FROM retail.online_retail_staging
WHERE customer_id IS NULL
GROUP BY country
ORDER BY missing_customer_records DESC
LIMIT 15;

--- compare UK records with and without Customer IDs

SELECT
    CASE
        WHEN customer_id IS NULL THEN 'Missing Customer ID'
        ELSE 'Customer ID Present'
    END AS customer_id_status,
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS total_invoices,
    ROUND(SUM(revenue)::numeric, 2) AS total_revenue,
    ROUND(AVG(quantity)::numeric, 2) AS average_quantity,
    ROUND(AVG(price)::numeric, 2) AS average_unit_price
FROM retail.online_retail_staging
WHERE country = 'United Kingdom'
GROUP BY
    CASE
        WHEN customer_id IS NULL THEN 'Missing Customer ID'
        ELSE 'Customer ID Present'
    END
ORDER BY total_records DESC;

--- check invoice-level missing IDs

SELECT
    invoice,
    COUNT(*) AS total_records,
    COUNT(customer_id) AS records_with_customer_id,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS records_without_customer_id,
    COUNT(DISTINCT customer_id) AS unique_customers,
    ROUND(SUM(revenue)::numeric, 2) AS invoice_revenue
FROM retail.online_retail_staging
WHERE country = 'United Kingdom'
GROUP BY invoice
HAVING COUNT(*) FILTER (
    WHERE customer_id IS NULL
) > 0
ORDER BY records_without_customer_id DESC
LIMIT 20;

--- quantify the invoice-level pattern
WITH invoice_summary AS (
    SELECT
        invoice,
        COUNT(*) AS total_records,
        COUNT(customer_id) AS identified_records,
        COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) AS missing_id_records
    FROM retail.online_retail_staging
    WHERE country = 'United Kingdom'
    GROUP BY invoice
)
SELECT
    COUNT(*) AS total_invoices,

    COUNT(*) FILTER (
        WHERE identified_records = total_records
    ) AS fully_identified_invoices,

    COUNT(*) FILTER (
        WHERE missing_id_records = total_records
    ) AS fully_missing_id_invoices,

    COUNT(*) FILTER (
        WHERE identified_records > 0
          AND missing_id_records > 0
    ) AS mixed_id_invoices

FROM invoice_summary;

--- investigate cancellation invoices

SELECT
    CASE
        WHEN invoice LIKE 'C%' THEN 'Cancellation'
        ELSE 'Regular Invoice'
    END AS invoice_type,

    COUNT(DISTINCT invoice) AS total_invoices,

    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_records,

    ROUND(
        COUNT(*) FILTER (
            WHERE customer_id IS NULL
        ) * 100.0 / COUNT(*),
        2
    ) AS missing_customer_percentage,

    ROUND(SUM(revenue)::numeric, 2) AS total_revenue

FROM retail.online_retail_staging
WHERE country = 'United Kingdom'
GROUP BY 1
ORDER BY 1;

--- check cancellation invoices separately

SELECT
    COUNT(DISTINCT invoice) AS total_invoices,

    COUNT(DISTINCT invoice) FILTER (
        WHERE invoice LIKE 'C%'
    ) AS cancellation_invoices,

    COUNT(DISTINCT invoice) FILTER (
        WHERE invoice NOT LIKE 'C%'
    ) AS regular_invoices,

    COUNT(*) FILTER (
        WHERE invoice LIKE 'C%'
    ) AS cancellation_records,

    COUNT(*) FILTER (
        WHERE invoice NOT LIKE 'C%'
    ) AS regular_records

FROM retail.online_retail_staging
WHERE country = 'United Kingdom';

--- investigate cancellations across all countries

SELECT
    CASE
        WHEN invoice LIKE 'C%' THEN 'Cancellation'
        ELSE 'Regular Invoice'
    END AS invoice_type,

    COUNT(DISTINCT invoice) AS total_invoices,
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_records,

    ROUND(SUM(revenue)::numeric, 2) AS total_revenue

FROM retail.online_retail_staging
GROUP BY 1
ORDER BY 1;

--- investigate negative and zero revenue

SELECT
    COUNT(*) FILTER (
        WHERE revenue > 0
    ) AS positive_revenue_records,

    COUNT(*) FILTER (
        WHERE revenue = 0
    ) AS zero_revenue_records,

    COUNT(*) FILTER (
        WHERE revenue < 0
    ) AS negative_revenue_records,

    ROUND(
        SUM(revenue) FILTER (
            WHERE revenue < 0
        )::numeric, 2
    ) AS negative_revenue_total,

    ROUND(
        SUM(revenue) FILTER (
            WHERE revenue > 0
        )::numeric, 2
    ) AS positive_revenue_total

FROM retail.online_retail_staging;

--- inspect the 14 zero-revenue records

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
WHERE revenue = 0
ORDER BY invoice_date;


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

---
SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT invoice) AS unique_invoices,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids
FROM retail.online_retail_staging;

--- validate the staging table
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE invoice_date IS NULL
    ) AS missing_invoice_dates,

    COUNT(*) FILTER (
        WHERE quantity <= 0
    ) AS invalid_quantities,

    COUNT(*) FILTER (
        WHERE price <= 0
    ) AS invalid_prices,

    COUNT(*) FILTER (
        WHERE revenue IS NULL
    ) AS missing_revenue,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids

FROM retail.online_retail_staging;

--- investigate the 14 invalid prices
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
WHERE price <= 0
ORDER BY price;

--- check whether they affect customer analytics
SELECT
    COUNT(*) AS zero_price_records,
    COUNT(DISTINCT customer_id) AS affected_customers,
    COUNT(DISTINCT invoice) AS affected_invoices,
    SUM(quantity) AS total_zero_price_quantity,
    SUM(revenue) AS total_zero_price_revenue
FROM retail.online_retail_staging
WHERE price = 0;

--- check negative prices separately
SELECT COUNT(*) AS negative_price_records
FROM retail.online_retail_staging
WHERE price < 0;

--- create a staging data-quality summary
SELECT
    'Total staging records' AS quality_check,
    COUNT(*)::BIGINT AS record_count
FROM retail.online_retail_staging

UNION ALL

SELECT
    'Zero-price records',
    COUNT(*)::BIGINT
FROM retail.online_retail_staging
WHERE price = 0

UNION ALL

SELECT
    'Negative-price records',
    COUNT(*)::BIGINT
FROM retail.online_retail_staging
WHERE price < 0

UNION ALL

SELECT
    'Missing customer IDs',
    COUNT(*)::BIGINT
FROM retail.online_retail_staging
WHERE customer_id IS NULL

UNION ALL

SELECT
    'Invalid quantities',
    COUNT(*)::BIGINT
FROM retail.online_retail_staging
WHERE quantity <= 0;

-- STEP 1: Inspect customer-level data availability

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,
    MIN(invoice_date) AS first_transaction,
    MAX(invoice_date) AS last_transaction
FROM retail.online_retail_staging;

-- STEP 2: Customer purchasing behaviour

SELECT
    customer_id,
    COUNT(DISTINCT invoice) AS total_orders,
    COUNT(*) AS total_items,
    ROUND(SUM(revenue), 2) AS total_spending,
    ROUND(AVG(revenue), 2) AS average_line_revenue,
    MIN(invoice_date) AS first_purchase,
    MAX(invoice_date) AS last_purchase
FROM retail.online_retail_staging
WHERE customer_id IS NOT NULL
GROUP BY customer_id
ORDER BY total_spending DESC
LIMIT 10;


-- STEP 3: Create customer analytics table

CREATE TABLE IF NOT EXISTS retail.customer_analytics AS
SELECT
    customer_id,
    COUNT(DISTINCT invoice) AS total_orders,
    COUNT(*) AS total_items,
    ROUND(SUM(revenue), 2) AS total_spending,
    ROUND(AVG(revenue), 2) AS average_line_revenue,
    MIN(invoice_date) AS first_purchase,
    MAX(invoice_date) AS last_purchase
FROM retail.online_retail_staging
WHERE customer_id IS NOT NULL
GROUP BY customer_id;

---
SELECT *
FROM retail.customer_analytics
ORDER BY total_spending DESC
LIMIT 10;

--- Verify the customer analytics table
SELECT
    COUNT(*) AS total_customers
FROM retail.customer_analytics;

-- STEP 4: RFM CUSTOMER ANALYSIS

WITH reference_date AS (
    SELECT MAX(invoice_date)::date + 1 AS analysis_date
    FROM retail.online_retail_staging
)

SELECT
    c.customer_id,
    (r.analysis_date - c.last_purchase::date) AS recency,
    c.total_orders AS frequency,
    c.total_spending AS monetary
FROM retail.customer_analytics c
CROSS JOIN reference_date r
ORDER BY monetary DESC
LIMIT 20;

-- STEP 5: RFM SCORING

WITH reference_date AS (
    SELECT MAX(invoice_date)::date + 1 AS analysis_date
    FROM retail.online_retail_staging
),
rfm AS (
    SELECT
        c.customer_id,
        (r.analysis_date - c.last_purchase::date) AS recency,
        c.total_orders AS frequency,
        c.total_spending AS monetary
    FROM retail.customer_analytics c
    CROSS JOIN reference_date r
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC) AS r_score,
        NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
        NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
    FROM rfm
)
SELECT
    *,
    CONCAT(r_score, f_score, m_score) AS rfm_score
FROM scored
ORDER BY monetary DESC
LIMIT 20;

-- STEP 6: CUSTOMER SEGMENTATION

WITH reference_date AS (
    SELECT MAX(invoice_date)::date + 1 AS analysis_date
    FROM retail.online_retail_staging
),
rfm AS (
    SELECT
        c.customer_id,
        (r.analysis_date - c.last_purchase::date) AS recency,
        c.total_orders AS frequency,
        c.total_spending AS monetary
    FROM retail.customer_analytics c
    CROSS JOIN reference_date r
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC) AS r_score,
        NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
        NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
    FROM rfm
),
segmented AS (
    SELECT
        *,
        CONCAT(r_score, f_score, m_score) AS rfm_score,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4
                THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 4
                THEN 'Loyal Customers'
            WHEN r_score >= 4 AND f_score <= 2
                THEN 'New Customers'
            WHEN r_score <= 2 AND f_score >= 3
                THEN 'At Risk'
            WHEN r_score <= 2 AND f_score <= 2
                THEN 'Lost Customers'
            ELSE 'Potential Loyalists'
        END AS customer_segment
    FROM scored
)
SELECT
    customer_segment,
    COUNT(*) AS customer_count,
    ROUND(AVG(monetary), 2) AS average_spending
FROM segmented
GROUP BY customer_segment
ORDER BY customer_count DESC;

-- STEP 7: SAVE CUSTOMER RFM SEGMENTS

DROP TABLE IF EXISTS retail.customer_rfm_segments;

CREATE TABLE retail.customer_rfm_segments AS

WITH reference_date AS (
    SELECT MAX(invoice_date)::date + 1 AS analysis_date
    FROM retail.online_retail_staging
),
rfm AS (
    SELECT
        c.customer_id,
        (r.analysis_date - c.last_purchase::date) AS recency,
        c.total_orders AS frequency,
        c.total_spending AS monetary
    FROM retail.customer_analytics c
    CROSS JOIN reference_date r
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC) AS r_score,
        NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
        NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
    FROM rfm
)
SELECT
    *,
    CONCAT(r_score, f_score, m_score) AS rfm_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4
            THEN 'Champions'
        WHEN r_score >= 3 AND f_score >= 4
            THEN 'Loyal Customers'
        WHEN r_score >= 4 AND f_score <= 2
            THEN 'New Customers'
        WHEN r_score <= 2 AND f_score >= 3
            THEN 'At Risk'
        WHEN r_score <= 2 AND f_score <= 2
            THEN 'Lost Customers'
        ELSE 'Potential Loyalists'
    END AS customer_segment
FROM scored;

--- Verify the permanent table
SELECT
    customer_segment,
    COUNT(*) AS customer_count
FROM retail.customer_rfm_segments
GROUP BY customer_segment
ORDER BY customer_count DESC;

--- Check total customers
SELECT
    COUNT(*) AS total_customers,
    COUNT(DISTINCT customer_id) AS unique_customers
FROM retail.customer_rfm_segments;

-- Export RFM customer segmentation data

SELECT *
FROM retail.customer_rfm_segments
ORDER BY monetary DESC;

---
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids
FROM retail.online_retail_staging;

---
SELECT COUNT(*) AS total_rfm_customers
FROM retail.customer_rfm_segments;

--- investigate the staging row count
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT invoice || '-' || stock_code) AS distinct_invoice_products,
    COUNT(*) - COUNT(DISTINCT invoice || '-' || stock_code)
        AS potential_duplicate_rows
FROM retail.online_retail_staging;

---
SELECT
    MIN(invoice_date) AS first_transaction,
    MAX(invoice_date) AS last_transaction,
    COUNT(DISTINCT invoice) AS unique_invoices
FROM retail.online_retail_staging;

-- Investigate repeated invoice-product combinations

SELECT
    invoice,
    stock_code,
    COUNT(*) AS line_count,
    SUM(quantity) AS total_quantity,
    SUM(revenue) AS total_revenue
FROM retail.online_retail_staging
GROUP BY invoice, stock_code
HAVING COUNT(*) > 1
ORDER BY line_count DESC
LIMIT 20;

--- Calculate repeated groups
SELECT
    COUNT(*) AS repeated_groups,
    SUM(line_count - 1) AS extra_rows
FROM (
    SELECT COUNT(*) AS line_count
    FROM retail.online_retail_staging
    GROUP BY invoice, stock_code
    HAVING COUNT(*) > 1
) AS repeated;

--- check exact duplicate records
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
    COUNT(*) AS occurrences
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
ORDER BY occurrences DESC
LIMIT 20;

---
SELECT
    COUNT(*) AS exact_duplicate_groups,
    SUM(occurrences - 1) AS extra_exact_duplicate_rows
FROM (
    SELECT COUNT(*) AS occurrences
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
) AS duplicates;

--- Confirm the duplicate loading
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT staging_id) AS unique_staging_ids
FROM retail.online_retail_staging;

----
SELECT
    COUNT(*) AS exact_duplicate_groups,
    SUM(row_count - 1) AS extra_duplicate_rows
FROM (
    SELECT COUNT(*) AS row_count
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
) AS duplicates;

--- safely correct the staging table
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT (
        invoice,
        stock_code,
        description,
        quantity,
        invoice_date,
        price,
        customer_id,
        country,
        revenue
    )) AS distinct_business_rows
FROM retail.online_retail_staging;

---- Create a backup table
CREATE TABLE retail.online_retail_staging_backup AS
SELECT *
FROM retail.online_retail_staging;

---
SELECT COUNT(*) AS backup_rows
FROM retail.online_retail_staging_backup;

---- check the backup table also contains the duplicated data
SELECT
    'staging' AS table_name,
    COUNT(*) AS total_rows
FROM retail.online_retail_staging

UNION ALL

SELECT
    'backup' AS table_name,
    COUNT(*) AS total_rows
FROM retail.online_retail_staging_backup;

--- inspect the current table structure and backup
SELECT
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name IN (
      'online_retail_staging',
      'online_retail_staging_backup'
  )
ORDER BY table_name, ordinal_position;

---
SELECT
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'retail'
  AND tablename IN (
      'online_retail_staging',
      'online_retail_staging_backup'
  );

  ---
  SELECT
    conrelid::regclass AS table_name,
    conname,
    contype
FROM pg_constraint
WHERE conrelid IN (
    'retail.online_retail_staging'::regclass,
    'retail.online_retail_staging_backup'::regclass
);

---
SELECT
    column_name,
    column_default,
    is_identity,
    identity_generation,
    is_nullable
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name = 'online_retail_staging'
  AND column_name = 'staging_id';

----
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT staging_id) AS unique_ids,
    MIN(staging_id) AS first_id,
    MAX(staging_id) AS last_id
FROM retail.online_retail_staging;

---
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT staging_id) AS unique_ids,
    MIN(staging_id) AS first_id,
    MAX(staging_id) AS last_id
FROM retail.online_retail_staging;

--- staging data quality checks
SELECT
    COUNT(*) AS total_rows,
    COUNT(*) FILTER (WHERE invoice IS NULL) AS missing_invoices,
    COUNT(*) FILTER (WHERE stock_code IS NULL) AS missing_stock_codes,
    COUNT(*) FILTER (WHERE quantity <= 0) AS invalid_quantities,
    COUNT(*) FILTER (WHERE price <= 0) AS invalid_prices,
    COUNT(*) FILTER (WHERE revenue < 0) AS negative_revenue,
    COUNT(*) FILTER (WHERE customer_id IS NULL) AS missing_customer_ids,
    COUNT(*) FILTER (WHERE country IS NULL) AS missing_countries
FROM retail.online_retail_staging;

--- inspect the 14 invalid-price records
SELECT
    staging_id,
    invoice,
    stock_code,
    description,
    quantity,
    price,
    revenue,
    customer_id,
    country
FROM retail.online_retail_staging
WHERE price <= 0
ORDER BY staging_id;

---
SELECT
    COUNT(*) AS invalid_price_rows,
    COUNT(DISTINCT invoice) AS affected_invoices,
    COUNT(DISTINCT stock_code) AS affected_products,
    SUM(quantity) AS total_quantity,
    SUM(revenue) AS total_revenue
FROM retail.online_retail_staging
WHERE price <= 0;

--- verify the zero-price product records
SELECT
    stock_code,
    description,
    COUNT(*) AS transaction_count,
    SUM(quantity) AS total_quantity,
    SUM(revenue) AS total_revenue,
    COUNT(DISTINCT customer_id) AS unique_customers
FROM retail.online_retail_staging
WHERE price = 0
GROUP BY stock_code, description;

---
SELECT
    COUNT(*) AS zero_price_records,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,
    COUNT(*) FILTER (
        WHERE revenue <> 0
    ) AS nonzero_revenue_records
FROM retail.online_retail_staging
WHERE price = 0;

-- STEP 3: Inspect all existing tables in retail schema

SELECT
    table_name
FROM information_schema.tables
WHERE table_schema = 'retail'
  AND table_type = 'BASE TABLE'
ORDER BY table_name;

-- STEP 4: Inspect customer analytics table structure

SELECT
    column_name,
    data_type,
    is_nullable
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name = 'customer_analytics'
ORDER BY ordinal_position;

-- STEP 5: Inspect customer RFM segments structure

SELECT
    column_name,
    data_type,
    is_nullable
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name = 'customer_rfm_segments'
ORDER BY ordinal_position;

--- Validate customer tables
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids
FROM retail.customer_analytics;

--- RFM segmentation row counts
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids
FROM retail.customer_rfm_segments;

--- Compare customer coverage
SELECT
    COUNT(*) AS matching_customers
FROM retail.customer_analytics ca
INNER JOIN retail.customer_rfm_segments rfm
    ON ca.customer_id = rfm.customer_id;

--- Check customer analytics values
SELECT
    COUNT(*) FILTER (
        WHERE total_orders <= 0
    ) AS invalid_orders,

    COUNT(*) FILTER (
        WHERE total_items <= 0
    ) AS invalid_items,

    COUNT(*) FILTER (
        WHERE total_spending < 0
    ) AS negative_spending,

    COUNT(*) FILTER (
        WHERE first_purchase > last_purchase
    ) AS invalid_purchase_dates,

    COUNT(*) FILTER (
        WHERE first_purchase IS NULL
           OR last_purchase IS NULL
    ) AS missing_purchase_dates

FROM retail.customer_analytics;

--- Check RFM values
SELECT
    COUNT(*) FILTER (
        WHERE recency < 0
    ) AS negative_recency,

    COUNT(*) FILTER (
        WHERE frequency <= 0
    ) AS invalid_frequency,

    COUNT(*) FILTER (
        WHERE monetary < 0
    ) AS negative_monetary,

    COUNT(*) FILTER (
        WHERE customer_segment IS NULL
           OR TRIM(customer_segment) = ''
    ) AS missing_segments

FROM retail.customer_rfm_segments;

--- Inspect customer segment distribution
SELECT
    customer_segment,
    COUNT(*) AS customer_count
FROM retail.customer_rfm_segments
GROUP BY customer_segment
ORDER BY customer_count DESC;

--- SQL vs Python reconciliation
SELECT
    COUNT(*) AS total_customers,
    SUM(total_spending) AS total_customer_revenue,
    AVG(total_spending) AS average_customer_spending,
    MAX(total_spending) AS highest_customer_spending,
    MIN(total_spending) AS lowest_customer_spending
FROM retail.customer_analytics;

--- validate the customer analytics table
SELECT
    SUM(revenue) AS staging_total_revenue,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) AS transaction_rows
FROM retail.online_retail_staging
WHERE customer_id IS NOT NULL
  AND price > 0
  AND quantity > 0;

---- validate individual customer spending
SELECT
    s.customer_id,
    SUM(s.revenue) AS staging_revenue,
    c.total_spending AS customer_analytics_revenue,
    SUM(s.revenue) - c.total_spending AS revenue_difference
FROM retail.online_retail_staging s
JOIN retail.customer_analytics c
    ON s.customer_id = c.customer_id
WHERE s.price > 0
  AND s.quantity > 0
GROUP BY
    s.customer_id,
    c.total_spending
HAVING ABS(
    SUM(s.revenue) - c.total_spending
) > 0.01
ORDER BY ABS(
    SUM(s.revenue) - c.total_spending
) DESC
LIMIT 20;

---
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS missing_customer_ids,

    COUNT(*) FILTER (
        WHERE price = 0
    ) AS zero_price_records,

    COUNT(*) FILTER (
        WHERE price < 0
    ) AS negative_price_records,

    COUNT(*) FILTER (
        WHERE quantity < 0
    ) AS negative_quantity_records,

    COUNT(*) FILTER (
        WHERE invoice::TEXT ILIKE 'C%'
    ) AS cancellation_records,

    COUNT(*) FILTER (
        WHERE revenue IS NULL
    ) AS missing_revenue,

    ROUND(SUM(revenue)::numeric, 2)
        AS stored_revenue,

    ROUND(SUM(quantity * price)::numeric, 2)
        AS calculated_revenue,

    ROUND(
        SUM(revenue - quantity * price)::numeric,
        2
    ) AS revenue_difference

FROM retail.online_retail_staging;

-- Final Power BI KPI reconciliation
SELECT
    COUNT(*) AS total_sales_rows,
    ROUND(SUM(revenue), 2) AS total_revenue,
    SUM(quantity) AS total_units_sold,
    COUNT(DISTINCT invoice_number) AS total_orders,
    COUNT(DISTINCT customer_key)
        FILTER (WHERE customer_key <> 0) AS total_customers
FROM retail.fact_sales;

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT staging_id) AS unique_staging_ids,
    SUM(revenue) AS total_revenue
FROM retail.online_retail_staging;

SELECT
    (SELECT COUNT(*)
     FROM retail.online_retail_staging) AS staging_rows,

    (SELECT COUNT(*)
     FROM retail.fact_sales) AS fact_rows,

    (SELECT SUM(revenue)
     FROM retail.online_retail_staging) AS staging_revenue,

    (SELECT SUM(revenue)
     FROM retail.fact_sales) AS fact_revenue;
