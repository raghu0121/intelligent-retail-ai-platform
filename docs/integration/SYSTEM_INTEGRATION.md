# Intelligent Retail AI Platform - System Integration

## 1. Overview

The Intelligent Retail AI Platform integrates historical retail analytics, demand forecasting, inventory decision support, customer churn prediction and customer intelligence through a modular Python, PostgreSQL and FastAPI architecture.

The system provides a local analytical and machine learning decision-support foundation rather than a production retail management system.

## 2. System Architecture

```mermaid
flowchart TD
    A[Online Retail II Dataset] --> B[Python ETL Pipeline]
    B --> C[Validated Retail Data]
    C --> D[Sales Analytics]
    C --> E[Demand Forecasting]
    C --> F[Customer Churn Prediction]
    E --> G[Inventory Decision Support]
    F --> H[Customer Intelligence]
    D --> I[FastAPI]
    E --> I
    G --> I
    F --> I
    H --> I
    E --> J[PostgreSQL Integration]
    G --> J
    H --> J
    J --> K[Business Reporting Views]
    K -. Planned Connection .-> L[Power BI]
    I --> M[Cross-Layer Validation]
    J --> M
```

FastAPI and PostgreSQL consume analytical outputs through separate integration paths.

FastAPI reads validated local artifacts and does not directly query PostgreSQL.

PostgreSQL provides structured storage and reporting views for business intelligence integration.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.12.10 |
| Data processing | Pandas, NumPy, PyArrow |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Explainability | SHAP |
| Database | PostgreSQL |
| Database connectivity | SQLAlchemy, Psycopg |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, Pytest-Cov, HTTPX |
| Reporting interface | PostgreSQL reporting views |
| Business intelligence | Power BI - integration in progress |
| Version control | Git and GitHub |

## 4. API Modules

The API provides:

- System health and application metadata.
- Historical sales analytics.
- Demand forecasting.
- Inventory recommendations.
- Customer churn prediction.
- Customer intelligence and retention screening.

Business endpoints are versioned under `/api/v1`.

Interactive API documentation is available through `/docs` and `/redoc`.

Forecasting endpoints serve previously generated forecasting artifacts. Customer churn prediction endpoints support inference using the trained local churn model.

## 5. Database Architecture

- Database: `intelligent_retail`
- Internal schema: `retail_ml`
- Reporting schema: `retail_reporting`

The integration architecture contains ten internal tables and ten business reporting views.

### Internal Tables

| Table | Purpose |
|---|---|
| fact_demand_forecast_daily | Daily demand forecasts |
| fact_demand_forecast_horizon | Multi-horizon forecast summaries |
| fact_product_demand_intelligence | Product-level demand intelligence |
| fact_forecast_inventory_policy | Forecast-based inventory recommendations |
| fact_customer_intelligence | Internal customer-level intelligence |
| agg_customer_rfm | RFM summaries |
| agg_customer_cluster | Customer cluster summaries |
| agg_customer_retention | Retention screening summaries |
| agg_customer_value | Customer value summaries |
| agg_customer_portfolio | Customer portfolio summaries |

### Business Reporting Views

- `vw_daily_demand_forecast`
- `vw_demand_horizon_kpis`
- `vw_product_demand`
- `vw_inventory_recommendations`
- `vw_inventory_policy_summary`
- `vw_customer_portfolio`
- `vw_customer_segments`
- `vw_customer_clusters`
- `vw_customer_retention`
- `vw_customer_value`

Customer-level intelligence is restricted to the internal schema.

The dedicated reporting role, `retail_bi_reader`, provides restricted read-only reporting access.

## 6. Verified Historical Results

| Metric | Value |
|---|---:|
| Cleaned retail transaction records | 1,007,913 |
| Historical sales revenue | GBP 20,476,260.45 |
| Forecast product coverage | 3,897 |
| Daily forecast records | 116,910 |
| Forecast horizon summary records | 7,794 |
| Seven-day forecast quantity | 125,636.75 |
| Thirty-day forecast quantity | 538,443.21 |
| Customer intelligence population | 3,478 |
| Customers flagged for retention screening | 2,561 |
| Critical retention screening customers | 726 |

Forecast quantities are historical-origin model estimates rather than observed future sales.

Retention screening results represent model-based assessments rather than confirmed customer losses.

## 7. Cross-Layer Validation

Previously recorded integration validation results:

| Validation category | Passed |
|---|---:|
| PostgreSQL validation checks | 123 |
| API reconciliation checks | 78 |
| Total cross-layer checks | 201 |
| Recorded failures | 0 |

Validation includes selected comparisons between analytical source artifacts, API responses and PostgreSQL reporting outputs.

The recorded validation results do not establish that FastAPI reads PostgreSQL directly or that all sales analytics have been reconciled against a PostgreSQL sales fact table.

### Supporting Evidence

- `reports/database/demand_ingestion_validation.csv`
- `reports/database/customer_ingestion_validation.csv`
- `reports/database/kpi_reconciliation.csv`
- `reports/database/kpi_reconciliation_summary.json`
- `reports/database/api_kpi_reconciliation.csv`
- `reports/database/cross_layer_reconciliation.csv`
- `reports/database/cross_layer_reconciliation_summary.json`

## 8. Automated Testing

Latest verified execution: December 15, 2026.

| Metric | Result |
|---|---:|
| Automated tests passed | 750 |
| Test failures | 0 |
| Execution time | 47.33 seconds |
| Measured source statements | 12,034 |
| Covered statements | 3,998 |
| Missed statements | 8,036 |
| Statement coverage | 33.22% |

The previous testing baseline contained 736 tests.

Fourteen forecasting model