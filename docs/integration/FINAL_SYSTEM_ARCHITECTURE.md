# Final System Architecture

## 1. Project Overview

The Intelligent Retail AI Platform combines data engineering, business intelligence, predictive analytics and machine learning to support data-driven retail decision-making.

The platform consists of two complementary analytical modules integrated within a common Git repository.

## 2. Dataset Coverage

Both modules use the UCI Online Retail II dataset but operate on different historical data coverage.

| Attribute | Analytics and ML | Data Engineering and BI |
|---|---|---|
| Developer | Ragini Pandit | Sneha Ingale |
| Dataset coverage | Two years | First year |
| Cleaned records | 1,007,913 | 504,730 |
| Historical revenue | £20,476,260.45 | £10,271,762.65 |
| Database | intelligent_retail | intelligent_retail_db |
| Schema | retail_ml | retail |

The differences in transaction counts and revenue reflect different dataset coverage. Cross-module KPI comparisons must use equivalent date ranges and preprocessing definitions.

## 3. Analytics and Machine Learning Module

Developed by Ragini Pandit.

### Components

- Data preprocessing and exploratory analytics
- Feature engineering
- Customer churn prediction
- Demand forecasting
- Customer intelligence
- PostgreSQL analytical storage
- Business reporting views
- FastAPI endpoints
- Automated testing and system validation

### Technology Stack

Python, Pandas, NumPy, scikit-learn, XGBoost, PostgreSQL, SQLAlchemy, psycopg, FastAPI and pytest.

## 4. Data Engineering and Business Intelligence Module

Developed by Sneha Ingale.

### Components

- Dataset inspection and cleaning
- PostgreSQL staging and ETL
- Data quality validation
- Advanced business analytics
- RFM customer segmentation
- Dimensional modelling
- SQL star schema
- Power BI dashboard development

### Star Schema

The dimensional model contains:

- fact_sales
- dim_date
- dim_customer
- dim_product
- dim_country

The data engineering validation reported 504,730 fact records and matching staging and fact-table revenue of £10,271,762.65.

The date dimension includes 307 actual calendar dates and one Unknown date record.

## 5. Power BI Dashboard

The dashboard contains three reported analytical pages:

1. Executive Sales Overview
2. Customer Analytics
3. Product Performance

Final refresh, relationship behaviour, DAX reconciliation and embedded-data privacy verification require separate confirmation.

## 6. Integration Architecture

Both development branches were combined into the integration/final-release branch.

The integration preserves independent PostgreSQL environments for the two analytical modules.

Database configuration is managed through environment variables using separate DB_ and RETAIL_DB_ configuration prefixes.

The PostgreSQL Python driver has been standardized on psycopg 3.

This architecture represents repository-level and functional integration. A shared database, direct FastAPI-to-Power-BI integration and automated cross-module synchronization have not been implemented.

## 7. Final Integration Validation

- Integration commit: efce80e
- Automated tests passed: 750
- Automated tests failed: 0
- Execution time: 31.86 seconds
- Python source compilation: Passed
- Dependency consistency: Passed
- Working tree after testing: Clean

Detailed evidence is available in docs/testing/FINAL_INTEGRATION_TEST_REPORT.md.

## 8. Architectural Limitations

- Independent database environments require separate configuration and refresh procedures.
- Dataset coverage differs between the analytical modules.
- The updated ETL loader requires runtime validation.
- Automated staging-to-star-schema refresh orchestration has not been established.
- Power BI functionality requires separate final verification.
- Forecasting and churn predictions are based on historical data.
- Production deployment has not been performed.

## 9. Conclusion

The Intelligent Retail AI Platform demonstrates complementary capabilities in data engineering, dimensional modelling, business intelligence, predictive machine learning and API-based analytical services.

The integrated Python implementation has passed all existing automated regression tests. The project provides a foundation for future unified data architecture, automated orchestration and production deployment.