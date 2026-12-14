# Staging Data Quality Assessment

**Project:** Intelligent Retail AI Platform  
**Module:** Data Engineering and SQL  
**Developer:** Sneha  
**Database:** intelligent_retail_db  
**Schema:** retail  
**Table:** online_retail_staging

## 1. Dataset Overview

- Total records inspected: 504,730
- First transaction: 2009-12-01
- Last transaction: 2010-12-09
- Total revenue: 10,271,762.65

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

## 3. Duplicate Assessment

Duplicate records detected using the selected transaction-column combination: **0**.

## 4. Business Rule Checks

| Check | Result |
|---|---:|
| Negative quantities | 0 |
| Negative prices | 0 |
| Zero prices | 14 |
| Cancellation records identified by current check | 0 |

## 5. Revenue Consistency

| Metric | Value |
|---|---:|
| Stored revenue | 10,271,762.65 |
| Calculated revenue | 10,271,762.65 |
| Revenue difference | 0.00 |

Revenue was verified using:

`revenue = quantity × price`




## 6. Findings and Recommendations

1. Preserve records with missing Customer IDs in the staging layer.
2. Investigate zero-price transactions before deciding how to handle them.
3. Verify cancellation records against the original source data.
4. Investigate missing Customer IDs before customer-level analytics and churn modelling.
5. Continue using the staging table as the source for subsequent validated transformations.
6. Investigate 14 zero-price records associated with the product "PADS TO MATCH ALL CUSHIONS". Confirm whether these represent promotional items, complimentary products or other legitimate transactions before deciding how to handle them.
7. Revenue validation identified 504,716 positive-revenue records, 14 zero-revenue records and no negative-revenue records. Revenue values range from 0.00 to 25,111.09.
8. The revenue classification reconciles with the total staging record count of 504,730.
9. NULL-value checks identified no missing values in the revenue, quantity or price columns across all 504,730 staging records.
10. Invoice identifiers, stock codes and invoice dates were complete across all 504,730 staging records. No NULL or blank values were detected in these fields.
11. The staging table contains 504,730 records and 20,951 distinct invoice numbers. Repeated invoice numbers represent multiple line items within invoices and should not automatically be classified as duplicate transactions.
12. No duplicate transaction-line groups were detected using the combination of invoice, stock code, quantity, invoice date, price and customer ID. The staging data was retained without deleting records.
13. All 504,730 staging records have positive quantities. No zero or negative quantities were detected. Quantity values range from 1 to 19,152; the maximum value should be investigated as a potential outlier before analytical use.
14. The maximum quantity was 19,152 units for BLACK AND WHITE PAISLEY FLOWER MUG (stock code 37410), with a unit price of £0.10 and calculated revenue of £1,915.20. The revenue calculation is consistent. This unusually large order is flagged for business review rather than classified as invalid.

### High-Volume Customer Investigation

Two customers identified during the maximum-quantity investigation were examined at customer level.

| Customer ID | Country | Invoices | Total Units | Total Revenue |
|---|---|---:|---:|---:|
| 13902 | Denmark | 5 | 220600 | 34095.26 |
| 17940 | United Kingdom | 6 | 75825 | 26286.75 |

Key observations:

- Customer 13902 recorded the highest total purchasing volume.
- Customer 17940 recorded the highest average quantity per transaction record.
- Both customers have repeated high-volume purchasing activity.
- These patterns may indicate wholesale or bulk purchasing behaviour.
- High quantities alone do not establish data errors.

Further investigation is recommended before assigning customer business categories.


### Customer ID Completeness Analysis

The staging dataset contains 504,730 transaction records.

| Metric | Result |
|---|---:|
| Total records | 504,730 |
| Records with Customer IDs | 400,916 |
| Records missing Customer IDs | 103,814 |
| Unique identified customers | 4,312 |
| Missing Customer ID percentage | 20.57% |

Key observations:

- 20.57% of staging records have missing Customer IDs.
- These records cannot be reliably assigned to individual customers.
- Records with missing Customer IDs should be retained in the staging layer.
- Customer-level analytics and churn modelling should use records with valid Customer IDs.
- Overall revenue and product analysis should preserve eligible transactions with missing Customer IDs.


### Missing Customer IDs by Country

An investigation of records with missing Customer IDs revealed a strong concentration in the United Kingdom.

| Country | Missing Records | Missing Customer Revenue |
|---|---:|---:|
| United Kingdom | 102369 | 143067.40 |
| EIRE | 947 | 24867.71 |
| United Arab Emirates | 84 | 1894.94 |
| Portugal | 75 | 421.54 |
| Hong Kong | 74 | 8202.52 |

Key observations:

- The United Kingdom accounts for approximately 98.61% of all records with missing Customer IDs.
- These UK records represent 143067.40 in revenue.
- Missing customer identification is heavily concentrated in one country.
- The reason for this concentration requires further investigation.
- Records with missing Customer IDs should be preserved for overall financial and country-level analysis.


### UK Customer ID Comparison

UK transaction records were divided into two groups based on Customer ID availability.

| Metric | Customer ID Present | Customer ID Missing |
|---|---:|---:|
| Transaction Records | 364233 | 102369 |
| Distinct Invoices | 17612 | 1678 |
| Total Revenue | 7381644.42 | 143067.40 |
| Average Quantity | 12.16 | 2.66 |
| Average Unit Price | 3.16 | 8.01 |

Key observations:

- Transactions with identified customers generate substantially more revenue.
- Records without Customer IDs have lower average quantities.
- Records without Customer IDs have higher average unit prices.
- These differences suggest distinct transaction patterns.
- Further investigation is required before determining why Customer IDs are missing.

Recommendation:

Preserve transactions with missing Customer IDs in the staging dataset. Exclude them only from analyses that require reliable customer-level identification.


### Zero-Revenue PADS Investigation

A total of 14 zero-revenue records were identified in the staging dataset. All records contained stock code `PADS`, description `PADS TO MATCH ALL CUSHIONS`, quantity 1 and unit price 0.00.

An invoice-level investigation compared PADS records with other products purchased in the same invoice.

**Findings:**
- 12 of the 14 PADS invoices contained products matching cushion-related descriptions.
- 2 invoices (494914 and 499056) did not contain matching cushion products.
- Further investigation showed that both unmatched invoices contained multiple other purchased products.
- Invoice 494914 belonged to customer 16705.
- Invoice 499056 belonged to customer 13765.
- Both invoices were from the United Kingdom.

**Interpretation:**

The results suggest that PADS records may represent complimentary or promotional items associated with customer purchases. However, the exact business rule behind their allocation has not been established.

**Recommendation:**

Preserve these records in the staging dataset. Investigate the original source documentation or business rules before deciding how zero-price promotional items should be classified or treated in revenue analysis.

## 5.1 Missing Customer ID Investigation

The investigation identified 103,814 records with missing
Customer IDs, representing 20.57% of the 504,730 staging
records.

These records account for 1,473,528.92 in recorded revenue,
with an average revenue of 14.19 per record.

Sample inspection confirmed that transactions with missing
Customer IDs still contain invoice, product, quantity, price,
date and country information.

### Handling Decision

- Preserve records with missing Customer IDs in the staging layer.
- Do not assign artificial Customer IDs.
- Exclude unidentified customers from customer-level analysis
  where identification is essential.
- Retain their revenue in appropriate transaction-level
  business reporting.
- Investigate the impact on customer analytics separately.


## 7. Assessment Conclusion

The staging table contains 504,730 records. No duplicates were detected under the selected duplicate definition, and stored revenue matches calculated revenue.

Missing Customer IDs and zero-price records remain exceptions requiring further investigation.

This assessment documents the checks completed; it does not certify that every business or data-quality rule has been validated.