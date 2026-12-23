# Data Engineering and Business Intelligence — Technical Handover

## 1. Project Information

- **Project:** Intelligent Retail AI Platform
- **Contributor:** Sneha Ingale
- **Module:** Data Engineering, SQL and Business Intelligence
- **Handover date:** 23 December 2026

## 2. Database Configuration

| Parameter | Configuration |
|---|---|
| Database engine | PostgreSQL |
| Database name | intelligent_retail_db |
| Schema | retail |
| Default host | localhost |
| Default port | 5432 |
| Credentials | Environment variables |

Database credentials must not be committed to version control.

The integrated Python ETL loader uses the RETAIL_DB_ environment-variable configuration documented in .env.example.

## 3. Data Engineering Deliverables

- Dataset inspection and data quality assessment
- Data cleaning and preprocessing
- Exploratory data analysis
- Advanced retail business analytics
- PostgreSQL staging and ETL
- Customer purchasing behaviour analysis
- Revenue concentration analysis
- RFM customer segmentation
- Dimensional modelling and star schema
- SQL validation reports
- Power BI dashboard development

## 4. PostgreSQL Tables

### Staging and Analytics

- retail.online_retail_staging
- retail.online_retail_staging_backup
- retail.customer_analytics
- retail.customer_rfm_segments

### Dimensional Model

- retail.fact_sales
- retail.dim_date
- retail.dim_customer
- retail.dim_product
- retail.dim_country

## 5. Reported Star Schema Validation Results

| Validation metric | Reported result |
|---|---:|
| Staging records | 504,730 |
| Fact sales records | 504,730 |
| Unique staging identifiers | 504,730 |
| Staging revenue | £10,271,762.65 |
| Fact sales revenue | £10,271,762.65 |
| Revenue reconciliation difference | £0.00 |
| Date dimension records | 308 |
| Customer dimension records | 4,313 |
| Product dimension records | 4,252 |
| Country dimension records | 41 |
| Foreign-key validation | Passed |

The date dimension contains 307 actual calendar dates and one Unknown date record.

The customer dimension contains 4,312 identified customers and one Unknown customer record.

Actual transaction dates range from 1 December 2009 to 9 December 2010.

## 6. Unknown Customer Reconciliation

| Metric | Reported result |
|---|---:|
| Fact records associated with Unknown customer | 103,814 |
| Revenue associated with Unknown customer | £1,473,528.92 |

The Unknown customer dimension record preserves transactions for which customer identification is unavailable.

## 7. RFM Customer Segmentation

| Customer segment | Customers |
|---|---:|
| Champions | 949 |
| Loyal Customers | 444 |
| Potential Loyalists | 841 |
| New Customers | 352 |
| At Risk | 702 |
| Lost Customers | 1,024 |
| Total | 4,312 |

## 8. Power BI Deliverables

The Power BI dashboard contains three reported analytical pages.

### Executive Sales Overview

- Total revenue
- Total orders
- Total customers
- Units sold
- Monthly revenue trends
- Country-level performance

### Customer Analytics

- Average customer spending
- Average order value
- Customer revenue contribution
- RFM customer segmentation

### Product Performance

- Product revenue
- Units sold
- Average unit price
- Product and country-level performance

## 9. Security and Integration Improvements

- Database password rotation was reported as completed by the data engineering contributor.
- Hardcoded credentials were removed from the integrated Python ETL loader.
- Database configuration was migrated to environment variables.
- The PostgreSQL driver was standardized on psycopg 3.
- Two customer-level CSV reports were excluded from the integrated repository snapshot.
- The local .env file is excluded from Git tracking.

## 10. Integration Status

The data engineering and business intelligence deliverables were integrated with the analytics and machine learning implementation in commit efce80e.

The combined repository passed 750 existing automated Python tests with zero failures.

The two analytical modules retain independent PostgreSQL databases and different historical dataset coverage.

## 11. Outstanding Verification and Limitations

- Final Power BI database credential configuration and refresh confirmation.
- DAX measure reconciliation against PostgreSQL.
- Power BI model relationship and filter validation.
- Read-only database access verification.
- Dashboard screenshots and embedded-data privacy review.
- Runtime validation of the modified psycopg 3 ETL loader.
- Automated staging-to-star-schema refresh orchestration.
- Historical credential and customer-level file remediation before public release.

## 12. Supporting Documentation

- reports/sql_validation_report.md
- reports/staging_data_quality_summary.md
- reports/star_schema_validation_report.md
- docs/integration/FINAL_SYSTEM_ARCHITECTURE.md
- docs/testing/FINAL_INTEGRATION_TEST_REPORT.md

## 13. Handover Conclusion

The data engineering module provides a PostgreSQL-based dimensional model, retail business analytics, customer segmentation and Power BI reporting capabilities.

The numerical results recorded in this handover are based on the data engineering contributor's reported validation results. Outstanding Power BI, ETL runtime and publication checks must be confirmed separately.