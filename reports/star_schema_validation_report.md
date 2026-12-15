# Star Schema Validation Report

## 1. Fact Table Validation

| Metric | Result |
|---|---:|
| Staging records | 504,730 |
| Fact table records | 504,730 |
| Unique source staging IDs | 504,730 |
| Duplicate source records | 0 |

## 2. Revenue Reconciliation

| Metric | Revenue |
|---|---:|
| Staging revenue | 10,271,762.65 |
| Fact table revenue | 10,271,762.65 |
| Difference | 0.00 |

## 3. Dimension Validation

| Dimension | Total Rows | Unique Keys |
|---|---:|---:|
| dim_date | 308 | 308 |
| dim_customer | 4,313 | 4,313 |
| dim_product | 4,252 | 4,252 |
| dim_country | 41 | 41 |

### Customer Dimension Note

The customer dimension contains 4,313 records:
- 4,312 identified customers.
- 1 default Unknown customer record (customer_key = 0, customer_id = NULL).

The Unknown record supports transactions with missing customer IDs
while preserving their sales data in the fact table.

### Unknown Customer Reconciliation

The staging-to-fact reconciliation confirmed:

- Staging records with missing Customer IDs: 103,814.
- Fact records assigned to the Unknown customer key (0): 103,814.
- Staging revenue for these records: £1,473,528.92.
- Fact-table revenue for these records: £1,473,528.92.
- Revenue difference: £0.00.

All transactions with missing Customer IDs were preserved
and mapped to the Unknown customer record.

### Product Dimension Note

The product dimension contains 4,252 records.
- Total product records: 4,252.
- Unique stock codes: 4,252.
- Duplicate product codes: 0.

Each product record has a unique stock code,
supporting the one-record-per-product structure.

### Date Dimension Note

The date dimension contains 308 records.
- Total date records: 308.
- Unique date keys: 308.
- Duplicate date keys: 0.
- First date: 1900-01-01.
- Last date: 2010-12-09.

All date keys are unique. The date dimension includes
dates before the first retail transaction, which will
be investigated separately.


## Final Fact Table Validation

### Fact Table Integrity

| Validation | Result |
|---|---:|
| Total fact rows | 504,730 |
| Unique source records | 504,730 |
| Duplicate source records | 0 |
| Missing date keys | 0 |
| Missing customer keys | 0 |
| Missing product keys | 0 |
| Missing country keys | 0 |

### Revenue Reconciliation

| Metric | Result |
|---|---:|
| Staging rows | 504,730 |
| Fact rows | 504,730 |
| Staging revenue | 10,271,762.65 |
| Fact revenue | 10,271,762.65 |
| Revenue difference | 0.00 |

**Conclusion:** The fact table contains all 504,730 staging records, with no duplicate source records or missing dimension keys. Total revenue reconciles exactly with the staging table.


## 4. Referential Integrity

| Relationship | Missing References |
|---|---:|
| Fact to Date | 0 |
| Fact to Customer | 0 |
| Fact to Product | 0 |
| Fact to Country | 0 |

## 5. Foreign-Key Constraints

The following four database foreign-key constraints were confirmed:

- fk_sales_date
- fk_sales_customer
- fk_sales_product
- fk_sales_country

## 6. Conclusion

The executed validation queries confirmed matching staging
and fact-table record counts, matching revenue totals,
unique dimension keys, no missing dimension references,
and four database-enforced foreign-key relationships.

These results support the structural and numerical
consistency of the retail star schema for the tested data.