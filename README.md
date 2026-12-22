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

## Machine Learning Evaluation

### Customer Churn Prediction

The final customer churn model uses a Random Forest classifier with sigmoid probability calibration, 20 engineered features, a 180-day observation window and a 90-day prediction horizon.

The model was evaluated on a reserved temporal test population of 2,772 customers using a preselected classification threshold of 0.34.

| Metric | Reserved Test Result |
|---|---:|
| ROC-AUC | 0.7360 |
| Average Precision | 0.5988 |
| Accuracy | 58.12% |
| Balanced Accuracy | 64.41% |
| Precision | 48.30% |
| Recall | 93.76% |
| F1 Score | 0.6375 |

The model prioritizes customer retention screening through high recall, with a corresponding precision trade-off. Model-agnostic permutation SHAP supports feature-level explainability.

See the [Final Customer Churn Model Card](docs/churn/FINAL_MODEL_CARD.md) for evaluation methodology, calibration, integrity checks and limitations.

### Demand Forecasting

The forecasting system evaluates 10 forecasting techniques across 59 candidate configurations, with 118 training and validation evaluations and 29 engineered forecasting features.

Final models were selected using chronological validation data and evaluated on reserved temporal test observations.

| Metric | Daily XGBoost | Weekly SES |
|---|---:|---:|
| Test observations | 506,610 | 64,296 |
| Products | 3,897 | 3,572 |
| Test MAE | 4.3987 | 17.7439 |
| Naive baseline MAE | 5.2116 | 21.2065 |
| MAE improvement | 15.60% | 16.33% |
| Test RMSE | 24.9649 | 70.0128 |
| Test WAPE | 119.15% | 67.54% |
| Test MASE | 1.9461 | 1.0119 |
| Forecast bias | +10.70% | -7.75% |

Both selected forecasting models improve aggregate MAE relative to their naive benchmarks. However, both have MASE above one, and daily WAPE exceeds 100%.

The forecasting system uses historical sales as a proxy for demand and provides historical-origin estimates rather than live production forecasts.

See the [Final Demand Forecasting Report](docs/forecasting/FINAL_FORECASTING.md) for temporal evaluation, product-level diagnostics, prediction intervals and model limitations.

Both machine learning systems are intended for research and decision-support demonstrations. Production effectiveness has not been established.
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

The analytics and machine learning implementation includes:

- Environment-based database credential configuration.
- Exclusion of raw and processed datasets from version control.
- Exclusion of generated model binaries.
- Restricted distribution of customer-level SHAP artifacts.
- SHA-256 fingerprint verification for forecasting model artifacts.
- API input validation and structured error handling.
- Selected automated security regression tests.

Serialized model artifacts must only be loaded from trusted sources. Repository-wide security and privacy remediation remains pending before public release.

## Technical Documentation

| Module | Documentation |
|---|---|
| Sales Analytics | [Sales Analytics Guide](docs/sales_analytics/README.md) |
| Customer Churn | [Final Churn Modelling](docs/churn/FINAL_CHURN_MODELLING.md) |
| Model Evaluation | [Final Model Card](docs/churn/FINAL_MODEL_CARD.md) |
| Demand Forecasting | [Final Forecasting Report](docs/forecasting/FINAL_FORECASTING.md) |
| Demand Analytics | [Demand Analytics Guide](docs/demand/README.md) |
| Inventory Intelligence | [Inventory Guide](docs/inventory/README.md) |
| Inventory Simulation | [Simulation Results](docs/inventory/SIMULATION_RESULTS.md) |
| Customer Intelligence | [Customer Integration Guide](docs/customer/INTEGRATION_GUIDE.md) |
| Demand Decision Support | [Decision Support Guide](docs/forecasting/DEMAND_DECISION_SUPPORT.md) |
| System Integration | [Integration Guide](docs/integration/SYSTEM_INTEGRATION.md) |
| Testing | [Testing Summary](docs/testing/TESTING_SUMMARY.md) |

## Contributors and Individual Responsibilities

### Raghu — Analytics, Machine Learning and System Integration

- Python data preprocessing and historical sales analytics.
- Customer churn modelling, calibration and SHAP explainability.
- Statistical and machine learning demand forecasting.
- Inventory intelligence and replenishment policy simulation.
- Customer segmentation and retention decision support.
- FastAPI development and PostgreSQL analytics integration.
- Automated testing, cross-layer reconciliation and selected security controls.
- Model evaluation and technical documentation.

Development branch: `feature/analytics-ml`

### Sneha Ingale — Data Engineering, SQL and Business Intelligence

- Dataset inspection, cleaning and data quality assessment.
- Exploratory data analysis and business visualizations.
- Customer segmentation and revenue concentration analysis.
- PostgreSQL staging and SQL-based business analytics.
- Retail star schema development and validation.
- Power BI development and integration, pending final verification.

Development branch: `feature/data-engineering`

Individual contributions are maintained through Git commit history and module-specific documentation.

## Project Limitations

- The platform uses historical retail transactions from 2009 to 2011.
- Recorded sales are used as a proxy for demand.
- Actual inventory balances, lost sales and supplier lead times are unavailable.
- Models require contemporary validation before operational deployment.
- Inventory recommendations represent scenario-based decision support.
- Automated test coverage remains incomplete.
- Fresh-environment installation has not been independently verified.
- Final collaborative integration and Power BI verification remain pending.
- Docker deployment has been deferred.
- Production effectiveness and live monitoring have not been established.

## Project Status

The platform is a research and portfolio-oriented retail analytics system.

The analytics, machine learning and API implementation has completed its recorded offline evaluation and automated testing.

Final collaborative integration, security remediation, business intelligence verification and public release preparation remain in progress.

## Licensing

The original Online Retail II dataset is distributed under the Creative Commons Attribution 4.0 International license.

See [Dataset Attribution and Licensing](DATASET_LICENSE.md) for attribution and distribution considerations.

Source-code licensing is separate from dataset licensing and remains pending agreement between the contributors.

## Acknowledgements

The project acknowledges Daqing Chen and the UCI Machine Learning Repository for providing the Online Retail II dataset, along with the open-source software communities supporting this implementation.