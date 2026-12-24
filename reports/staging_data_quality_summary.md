
# Staging Data Quality Assessment

**Project:** Intelligent Retail AI Platform  
**Module:** Data Engineering and SQL  
**Developer:** Sneha  
**Database:** intelligent_retail_db  
**Schema:** retail  
**Table:** online_retail_staging  
**Distribution:** Public Release

## 1. Dataset Overview

- Total records inspected: 504,730
- First transaction: 2009-12-01
- Last transaction: 2010-12-09
- Total revenue: £10,271,762.65

This assessment documents the data quality, completeness,
consistency and business-rule validation checks performed
on the retail staging dataset.

## 2. Missing Value Assessment

| Column | Missing Records |
|---|---:|
| Invoice | 0 |
| Stock Code | 0 |
| Description | 0 |
| Quantity | 0 |
| Invoice Date | 0 |
| Price | 0 |
| Customer ID | 103,814 |
| Country | 0 |

Records with missing Customer IDs are retained in the
staging layer to preserve eligible transaction-level
financial and operational information.

## 3. Duplicate Assessment

Duplicate records detected using the selected
transaction-column combination: **0**.

No duplicate transaction-line groups were detected using
the combination of invoice, stock code, quantity,
invoice date, price and Customer ID.

Repeated invoice numbers represent multiple transaction
lines within an invoice and should not automatically
be classified as duplicate transactions.

The staging dataset was retained without deleting records
based on the selected duplicate assessment.

## 4. Business Rule Checks

| Check | Result |
|---|---:|
| Negative quantities | 0 |
| Negative prices | 0 |
| Zero prices | 14 |
| Cancellation records identified by current check | 0 |
| Zero quantities | 0 |
| Missing revenue values | 0 |
| Missing quantity values | 0 |
| Missing price values | 0 |

The cancellation result reflects the current validation
method and does not establish that the original source
dataset contains no cancellation records.

## 5. Revenue Consistency

| Metric | Value |
|---|---:|
| Stored revenue | £10,271,762.65 |
| Calculated revenue | £10,271,762.65 |
| Revenue difference | £0.00 |

Revenue was verified using:

`revenue = quantity × price`

### 5.1 Revenue Classification

| Revenue Category | Record Count |
|---|---:|
| Positive revenue | 504,716 |
| Zero revenue | 14 |
| Negative revenue | 0 |
| Total records | 504,730 |

Revenue values range from £0.00 to £25,111.09.

The revenue classification reconciles with the total
staging record count of 504,730.

NULL-value checks identified no missing values in the
revenue, quantity or price columns.

## 6. Detailed Findings and Investigations

### 6.1 Transaction Identifier Completeness

Invoice identifiers, stock codes and invoice dates
were complete across all 504,730 staging records.

No NULL or blank values were detected in these fields
under the completed validation checks.

The staging table contains:

- Total transaction records: 504,730
- Distinct invoice numbers: 20,951

Repeated invoice numbers represent multiple transaction
lines within invoices.

### 6.2 Quantity Distribution and Outlier Assessment

All 504,730 staging records have positive quantities.

| Metric | Result |
|---|---:|
| Minimum quantity | 1 |
| Maximum quantity | 19,152 |
| Zero quantities | 0 |
| Negative quantities | 0 |

Revenue consistency was verified during the outlier
investigation. Unusually large transaction quantities
require further business review before being classified
as invalid.

Individual transaction details are excluded from this
public report.

The revenue calculation is consistent. However, unusually
large transaction quantities require further business
review before being classified as invalid.

### 6.3 High-Volume Customer Investigation

An investigation of unusually large transaction quantities
identified repeated high-volume purchasing activity among
a small number of customers.

Key observations:

- Repeated high-volume purchasing activity was identified.
- These patterns may indicate wholesale or bulk purchasing
  behaviour.
- High quantities alone do not establish data errors.
- Further investigation is recommended before assigning
  customer business categories.

Individual customer identifiers and customer-specific
purchasing statistics are excluded from this public
report for privacy protection.

### 6.4 Customer ID Completeness Analysis

| Metric | Result |
|---|---:|
| Total records | 504,730 |
| Records with Customer IDs | 400,916 |
| Records missing Customer IDs | 103,814 |
| Unique identified customers | 4,312 |
| Missing Customer ID percentage | 20.57% |

Key observations:

- Approximately 20.57% of staging records have missing
  Customer IDs.
- These records cannot be reliably assigned to individual
  customers.
- Records with missing Customer IDs should be retained
  in the staging layer.
- Customer-level analytics and churn modelling should
  use records with valid Customer IDs.
- Overall revenue and product analysis should preserve
  eligible transactions with missing Customer IDs.

### 6.5 Missing Customer IDs by Country

An investigation of records with missing Customer IDs
revealed a strong concentration in the United Kingdom.

| Country | Missing Records | Reported Missing Customer Revenue |
|---|---:|---:|
| United Kingdom | 102,369 | £143,067.40 |
| EIRE | 947 | £24,867.71 |
| United Arab Emirates | 84 | £1,894.94 |
| Portugal | 75 | £421.54 |
| Hong Kong | 74 | £8,202.52 |

Key observations:

- The United Kingdom accounts for approximately 98.61%
  of all records with missing Customer IDs.
- Missing customer identification is heavily concentrated
  in one country.
- The reason for this concentration requires further
  investigation.
- Records with missing Customer IDs should be preserved
  for overall financial and country-level analysis.

**Validation limitation:** The revenue figures in this
country-level investigation are preliminary and require
further reconciliation against the final star-schema
and Power BI revenue totals.

### 6.6 UK Customer ID Comparison

UK transaction records were divided into two groups
based on Customer ID availability.

| Metric | Customer ID Present | Customer ID Missing |
|---|---:|---:|
| Transaction records | 364,233 | 102,369 |
| Distinct invoices | 17,612 | 1,678 |
| Reported total revenue | £7,381,644.42 | £143,067.40 |
| Average quantity | 12.16 | 2.66 |
| Average unit price | £3.16 | £8.01 |

Key observations from the preliminary investigation:

- Transactions with identified customers were reported
  to generate substantially more revenue.
- Records without Customer IDs have lower average
  quantities.
- Records without Customer IDs have higher average
  unit prices.
- These differences suggest distinct transaction
  patterns.
- Further investigation is required before determining
  why Customer IDs are missing.

**Validation limitation:** The reported revenue figures
in this comparison require further reconciliation
against the final star-schema and Power BI revenue
totals. They should be treated as preliminary findings
until independently verified.

**Recommendation:**

Preserve transactions with missing Customer IDs in the
staging dataset. Exclude them only from analyses that
require reliable customer-level identification.

### 6.7 Zero-Revenue PADS Investigation

A total of 14 zero-revenue records were identified in
the staging dataset.

All records contained:

- Stock code: PADS
- Description: PADS TO MATCH ALL CUSHIONS
- Quantity: 1
- Unit price: £0.00

An invoice-level investigation compared PADS records
with other products purchased in the same invoice.

**Findings:**

- 12 of the 14 PADS invoices contained products matching
  cushion-related descriptions.
- Two invoices did not contain matching cushion products.
- Both unmatched invoices contained multiple other
  purchased products.
- Both unmatched invoices were from the United Kingdom.
- Individual invoice numbers and customer identifiers
  are excluded from the public report.

**Interpretation:**

The results suggest that PADS records may represent
complimentary or promotional items associated with
customer purchases.

However, the exact business rule behind their allocation
has not been established.

**Recommendation:**

Preserve these records in the staging dataset. Investigate
the original source documentation or business rules
before deciding how zero-price promotional items should
be classified or treated in revenue analysis.

### 6.8 Missing Customer ID Revenue Investigation

The investigation identified 103,814 records with
missing Customer IDs, representing approximately 20.57%
of the 504,730 staging records.

| Metric | Result |
|---|---:|
| Records missing Customer IDs | 103,814 |
| Total recorded revenue | £1,473,528.92 |
| Average revenue per record | £14.19 |

Sample inspection confirmed that transactions with
missing Customer IDs still contain invoice, product,
quantity, price, date and country information.

**Handling decision:**

- Preserve records with missing Customer IDs in the
  staging layer.
- Do not assign artificial Customer IDs.
- Exclude unidentified customers from customer-level
  analysis where identification is essential.
- Retain their revenue in appropriate transaction-level
  business reporting.
- Investigate the impact on customer analytics separately.

## 7. Findings and Recommendations

1. Preserve records with missing Customer IDs in the
   staging layer.

2. Investigate zero-price transactions before deciding
   how to handle them.

3. Verify cancellation records against the original
   source dataset.

4. Use valid customer identifiers for customer-level
   analytics and churn modelling.

5. Continue using the staging table as the source for
   subsequent validated transformations.

6. Investigate unusually large transaction quantities
   before classifying them as data errors.

7. Preserve eligible transactions for financial,
   product-level and country-level analysis.

8. Reconcile preliminary country-level revenue figures
   against the final star-schema and Power BI results.

9. Maintain aggregate analytical evidence for public
   project documentation.

10. Retain detailed customer-level investigation records
    only in the private project archive.

## 8. Public Release and Data Privacy

This report has been prepared for public distribution
as part of the Intelligent Retail AI Platform project.

The public version excludes:

- Individual customer identifiers.
- Individual invoice numbers.
- Customer-specific purchasing profiles.
- Individual customer spending and purchasing-volume
  comparisons.
- Raw customer-level transaction records.

Aggregate statistical findings, data quality metrics,
business-rule assessments and analytical recommendations
have been retained.

The original detailed investigation report is retained
separately in the private project archive.

## 9. Assessment Conclusion

The staging table contains 504,730 records.

No duplicates were detected under the selected duplicate
definition, and stored revenue matches calculated
revenue at £10,271,762.65.

Missing Customer IDs and zero-price records remain
exceptions requiring further investigation.

The completed checks support the use of the staging
dataset for subsequent validated transformations,
subject to the documented limitations.

Preliminary country-level revenue comparisons require
further reconciliation and should not be treated as
final validated business metrics.

This assessment documents the checks completed; it does
not certify that every business or data-quality rule
has been validated.
