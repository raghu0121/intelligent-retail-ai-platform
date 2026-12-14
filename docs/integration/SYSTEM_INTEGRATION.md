# Intelligent Retail AI Platform — System Integration

## 1. Overview

The Intelligent Retail AI Platform integrates historical retail analytics, demand forecasting, inventory decision support, customer churn prediction and customer intelligence through a modular Python, PostgreSQL and FastAPI architecture.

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

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy, PyArrow |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Database | PostgreSQL |
| Database connectivity | SQLAlchemy, Psycopg |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, HTTPX |
| Reporting interface | PostgreSQL reporting views |
| Planned visualization | Power BI |
| Version control | Git and GitHub |

## 4. API Modules

- System health and application metadata
- Historical sales analytics
- Demand forecasting
- Inventory recommendations
- Customer churn prediction
- Customer intelligence and retention screening

The API is versioned under `/api/v1`. Interactive documentation is available through `/docs`.

## 5. Database Architecture

Database: `intelligent_retail`

Internal schema: `retail_ml`

Reporting schema: `retail_reporting`

The integration architecture contains ten internal tables and ten business reporting views.

Customer-level intelligence is restricted to the internal schema. A dedicated reporting role provides read-only access to reporting views.

## 6. Verified Historical Results

| Metric | Value |
|---|---:|
| Cleaned retail transaction records | 1,007,913 |
| Historical sales revenue | £20,476,260.45 |
| Forecast product coverage | 3,897 |
| Daily forecast records | 116,910 |
| Forecast horizon summary records | 7,794 |
| Seven-day forecast quantity | 125,636.75 |
| Thirty-day forecast quantity | 538,443.21 |
| Customer intelligence population | 3,478 |
| Customers flagged for retention screening | 2,561 |
| Critical retention screening customers | 726 |
| PostgreSQL reconciliation checks passed | 123 |
| PostgreSQL reconciliation failures | 0 |

Forecast quantities are historical-origin model estimates rather than observed future sales.

## 7. Validation Evidence

Machine-generated validation reports are maintained in:

- `reports/database/demand_ingestion_validation.csv`
- `reports/database/customer_ingestion_validation.csv`
- `reports/database/kpi_reconciliation.csv`
- `reports/database/kpi_reconciliation_summary.json`
- `reports/database/api_kpi_reconciliation.csv`
- `reports/database/cross_layer_reconciliation_summary.json`
- `reports/testing/testing_summary.json`

Test counts, coverage and reconciliation results must be obtained from the generated reports.

## 8. Local Execution

Configure database credentials using `.env.example` as a reference.

Load the generated demand and customer artifacts:

```bash
python -m src.database.demand_loader
python -m src.database.customer_loader
```

Create the reporting views and configure reporting permissions using the database setup instructions.

Execute validation:

```bash
python -m src.database.database_validation
python -m src.database.api_reconciliation
```

Start the API:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

Run the regression suite:

```bash
python -m pytest tests -q -W error
```

## 9. Limitations

- The platform uses historical retail data rather than live transactions.
- The API reads validated artifacts rather than directly querying PostgreSQL.
- Sales analytics has not yet been reconciled against a PostgreSQL sales fact table.
- Inventory recommendations rely on assumed operational parameters.
- Actual stock balances and supplier lead times are unavailable.
- Customer churn represents a defined future non-purchase window rather than confirmed permanent customer loss.
- Churn probability calibration deteriorated on the reserved temporal test set.
- Retention recommendations have not been validated through real campaigns.
- Power BI reporting views are prepared, but actual Power BI connectivity requires verification.
- Production authentication, deployment and monitoring remain future work.

## 10. Integration Status

This implementation establishes a local analytical and machine learning integration foundation. It supports reproducible validation and future integration with business intelligence and deployment infrastructure without claiming production readiness.