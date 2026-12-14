-- =====================================================
-- INTELLIGENT RETAIL AI PLATFORM
-- MODULE: DATA ENGINEERING AND SQL
-- DEVELOPER: SNEHA
-- DATABASE: intelligent_retail_db
-- PURPOSE: Create and inspect the retail staging table
-- =====================================================


-- -----------------------------------------------------
-- QUERY 1: Check database connection
-- -----------------------------------------------------
-- This query checks:
-- 1. Which database we are connected to.
-- 2. Which PostgreSQL user is connected.
-- 3. Which PostgreSQL version is running.

SELECT
    current_database() AS database_name,
    current_user AS connected_user,
    version() AS postgresql_version;


-- -----------------------------------------------------
-- QUERY 2: Create retail schema
-- -----------------------------------------------------
-- A schema is like a folder inside a database.
-- It helps organise related tables.
-- We use the retail schema for our retail project.

CREATE SCHEMA IF NOT EXISTS retail;


-- -----------------------------------------------------
-- QUERY 3: Verify that the retail schema exists
-- -----------------------------------------------------
-- This checks the database metadata to confirm
-- that our retail schema has been created.

SELECT schema_name
FROM information_schema.schemata
WHERE schema_name = 'retail';


-- -----------------------------------------------------
-- QUERY 4: Create the staging table
-- -----------------------------------------------------
-- A staging table temporarily stores raw data
-- imported from our Python ETL pipeline.
--
-- Each row represents a retail transaction item.
--
-- invoice       : Invoice number
-- stock_code    : Product identifier
-- description   : Product description
-- quantity      : Number of items purchased
-- invoice_date  : Transaction date and time
-- price         : Price per item
-- customer_id   : Customer identifier
-- country       : Customer's country
-- revenue       : Quantity multiplied by price

CREATE TABLE IF NOT EXISTS retail.online_retail_staging (
    invoice VARCHAR(20),
    stock_code VARCHAR(30),
    description TEXT,
    quantity INTEGER,
    invoice_date TIMESTAMP,
    price NUMERIC(12,2),
    customer_id BIGINT,
    country VARCHAR(100),
    revenue NUMERIC(14,2)
);


-- -----------------------------------------------------
-- QUERY 5: Check available tables in retail schema
-- -----------------------------------------------------
-- This displays all tables belonging to our
-- retail schema.

SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'retail';


-- -----------------------------------------------------
-- QUERY 6: Inspect staging table columns
-- -----------------------------------------------------
-- This checks the column names and data types
-- of our staging table.

SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'retail'
  AND table_name = 'online_retail_staging'
ORDER BY ordinal_position;


-- -----------------------------------------------------
-- QUERY 7: Add a unique staging row identifier
-- -----------------------------------------------------
-- staging_id gives every imported row its own
-- automatically generated identifier.
--
-- IMPORTANT: This is an ALTER TABLE operation.
-- It should only be added once.

ALTER TABLE retail.online_retail_staging
ADD COLUMN IF NOT EXISTS staging_id BIGINT
GENERATED ALWAYS AS IDENTITY;


-- -----------------------------------------------------
-- QUERY 8: Check the total number of imported rows
-- -----------------------------------------------------
-- This verifies how many records are stored
-- in the staging table.

SELECT COUNT(*) AS total_rows
FROM retail.online_retail_staging;


-- -----------------------------------------------------
-- QUERY 9: Preview the first 10 records
-- -----------------------------------------------------
-- This helps us visually inspect the imported data.

SELECT *
FROM retail.online_retail_staging
LIMIT 10;


