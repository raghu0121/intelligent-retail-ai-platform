# Intelligent Retail AI Platform

An end-to-end retail analytics and machine learning platform integrating historical sales analytics, demand forecasting, inventory optimization, customer churn prediction, customer intelligence and business reporting.

## Project Overview

The Intelligent Retail AI Platform transforms historical retail transactions into actionable business intelligence through a modular data engineering, machine learning and API architecture.

The platform addresses five business challenges:

- Understanding historical sales performance.
- Forecasting future product demand.
- Supporting inventory replenishment decisions.
- Identifying customers at risk of inactivity.
- Developing customer segmentation and retention strategies.

## System Architecture

```mermaid
flowchart TD
    A[Online Retail II Dataset] --> B[ETL and Data Validation]
    B --> C[Processed Retail Data]
    C --> D[Sales Analytics]
    C --> E[Demand Forecasting]
    C --> F[Customer Churn Prediction]
    E --> G[Inventory Intelligence]
    F --> H[Customer Intelligence]
    D --> I[FastAPI]
    E --> I
    F --> I
    G --> I
    H --> I
    E --> J[PostgreSQL]
    G --> J
    H --> J
    J --> K[Business Reporting Views]
    K -. Planned Integration .-> L[Power BI]
    I --> M[Cross-Layer Validation]
    J --> M
```

## Implemented Modules

| Module | Capabilities |
|---|---|
| Data Engineering | Data cleaning, transformation, validation and structured storage |
| Sales Analytics | Historical revenue and business performance analysis |
| Demand Forecasting | Statistical and machine learning models, temporal evaluation and multi-horizon forecasts |
| Inventory Intelligence | ABC-XYZ segmentation, safety stock, reorder points, EOQ and policy simulation |
| Customer Churn | Classification, hyperparameter tuning, probability calibration and SHAP explainability |
| Customer Intelligence | RFM analysis, customer segmentation, retention screening and customer value analysis |
| REST API | Versioned FastAPI endpoints with input validation and error handling |
| Database Integration | PostgreSQL ingestion, reporting views and KPI reconciliation |
| Automated Testing | Regression, integration, API and selected security tests |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data Processing | Pandas, NumPy, PyArrow |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn |
| Database | PostgreSQL |
| Database Connectivity | SQLAlchemy, Psycopg |
| REST API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, Pytest-Cov, HTTPX |
| Development | VS Code, Jupyter, Git, GitHub |
| Business Intelligence | Power BI — integration in progress |

## Dataset

The project uses the Online Retail II dataset from the UCI Machine Learning Repository.

- Creator: Daqing Chen
- Original transaction records: 1,067,371
- Collection period: December 2009 to December 2011
- License: Creative Commons Attribution 4.0 International
- DOI: https://doi.org/10.24432/C5CG6D

See [Dataset Attribution and Licensing](DATASET_LICENSE.md).

## Verified Historical Results

| Metric | Result |
|---|---:|
| Cleaned retail transaction records | 1,007,913 |
| Historical sales revenue | GBP 20,476,260.45 |
| Products covered by forecasts | 3,897 |
| Daily forecast records | 116,910 |
| Forecast horizon summary records | 7,794 |
| Seven-day forecast quantity | 125,636.75 |
| Thirty-day forecast quantity | 538,443.21 |
| Customer intelligence population | 3,478 |
| Customers flagged for retention screening | 2,561 |
| Critical retention screening customers | 726 |
| Internal integration tables | 10 |
| Business reporting views | 10 |

Forecast quantities represent historical-origin model estimates, not observed future sales. Customer retention screening results represent model-based risk assessments, not confirmed customer losses.

## Testing and Validation

Latest verified automated test execution: December 15, 2026.

| Metric | Result |
|---|---:|
| Automated tests passed | 750 |
| Test failures | 0 |
| Execution time | 47.33 seconds |
| Measured statement coverage | 33.22% |
| PostgreSQL validation checks passed | 123 |
| API reconciliation checks passed | 78 |
| Total recorded cross-layer checks passed | 201 |

The cross-layer reconciliation results are from previously recorded integration validation and are separate from the pytest test count.

Significant coverage gaps remain in offline training, ETL and database execution paths.

## Repository Structure

```text
intelligent-retail-ai-platform/
├── src/
│   ├── api/
│   ├── churn/
│   ├── customer/
│   ├── database/
│   ├── forecasting/
│   └── inventory/
├── sql/
├── tests/
├── reports/
├── docs/
├── .env.example
├── .gitignore
├── DATASET_LICENSE.md
├── requirements.txt
├── requirements-lock-windows.txt
├── pytest.ini
└── README.md
```

The structure above highlights selected project components rather than every repository directory.

Raw datasets, processed datasets and serialized model artifacts are maintained locally and excluded from the tracked project files.

## Local Installation

### Prerequisites

- Python 3.12
- PostgreSQL
- Git
- Original dataset and locally generated analytical artifacts

### Clone the Repository

```bash
git clone https://github.com/raghu0121/intelligent-retail-ai-platform.git
cd intelligent-retail-ai-platform
git checkout feature/analytics-ml
```

### Create a Windows Virtual Environment

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Install Dependencies

```bash
python -m pip install -r requirements-lock-windows.txt
python -m pip check
```

The Windows dependency snapshot preserves the tested package versions. Fresh-environment installation has not yet been independently verified. Linux deployment requires a compatible dependency configuration.

### Configure the Database

Create a local `.env` file using `.env.example` as a reference.

Configure the PostgreSQL host, port, database name, user, password and schema.

Never commit the real `.env` file or database credentials.

Consult the module documentation for dataset preparation, feature engineering and model artifact generation before running database loaders or analytical endpoints.

### Start the REST API

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```

Interactive API documentation:

- Swagger UI: http://127.0.0.1:8001/docs
- ReDoc: http://127.0.0.1:8001/redoc

Business API endpoints are versioned under `/api/v1`.

### Run Automated Tests

```bash
python -m pytest tests -q
```

### Measure Test Coverage

```bash
python -m pytest tests -q --cov=src --cov-report=term-missing --durations=10 -ra
```

Some integration tests require configured PostgreSQL access and locally generated analytical artifacts.

## Security and Privacy

The project includes selected security and privacy controls:

- Environment-based database credentials.
- Exclusion of raw data and