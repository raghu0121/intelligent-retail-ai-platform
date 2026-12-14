# SQL Analytical Database Validation Report

## 1. Database Overview

- Database: intelligent_retail_db
- Schema: retail
- Developer: Sneha
- Database: PostgreSQL

## 2. Validated Tables

- online_retail_staging
- customer_analytics
- customer_rfm_segments

## 3. Customer Analytics Validation

| Metric | Verified Result |
|---|---:|
| Total customers | 4,312 |
| Total customer revenue | 8,798,233.73 |
| Average customer spending | 2,040.41 |
| Highest customer spending | 349,164.35 |
| Lowest customer spending | 2.95 |

## 4. Revenue Reconciliation

The filtered transaction-level revenue was compared with customer-level spending.

| Metric | Result |
|---|---:|
| Staging revenue | 8,798,233.73 |
| Customer analytics revenue | 8,798,233.73 |
| Revenue difference | 0.00 |
| Unique customers | 4,312 |
| Transaction rows | 400,902 |

## 5. Individual Customer Reconciliation

A customer-level comparison was performed between transaction revenue and customer analytics spending.

Result: Zero customers exceeded the revenue-difference tolerance of 0.01.

## 6. RFM Validation

| Customer Segment | Customers |
|---|---:|
| Lost Customers | 1,024 |
| Champions | 949 |
| Potential Loyalists | 841 |
| At Risk | 702 |
| Loyal Customers | 444 |
| New Customers | 352 |
| **Total** | **4,312** |

No invalid RFM values or missing customer segments were found in the executed checks.

## 7. Conclusion

The tested customer analytics and RFM tables passed the documented validation checks. Aggregate revenue and individual customer revenue comparisons showed agreement under the selected filters and tolerance.

Further validation of ETL reproducibility, business definitions, and dashboard outputs remains necessary.