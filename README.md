# Intelligent Retail AI Platform

A modular retail analytics and machine learning platform integrating historical sales analytics, demand forecasting, inventory optimization, customer churn prediction, customer intelligence and business reporting.

## Project Overview

The Intelligent Retail AI Platform transforms historical retail transactions into actionable business intelligence through a modular data engineering, machine learning and API architecture.

The platform addresses five business challenges:

- Understanding historical sales performance.
- Forecasting future product demand.
- Supporting inventory replenishment decisions.
- Identifying customers at risk of inactivity.
- Developing customer segmentation and retention strategies.

## System Architecture

The platform contains two complementary analytical modules
integrated within a common repository.

```mermaid
flowchart TD
    A[UCI Online Retail II Dataset]

    subgraph ML[Analytics and Machine Learning]
        B[Two-Year Data Processing]
        C[Sales Analytics]
        D[Demand Forecasting]
        E[Customer Churn Prediction]
        F[Inventory Intelligence]
        G[Customer Intelligence]
        H[PostgreSQL intelligent_retail]
        I[Business Reporting Views]
        J[FastAPI]
        K[Automated and Cross-Layer Validation]

        B --> C
        B --> D
        B --> E
        D --> F
        E --> G
        D --> H
        F --> H
        G --> H
        H --> I
        C --> J
        I --> J
        D --> J
        E --> J
        J --> K
        H --> K
    end

    subgraph BI[Data Engineering and Business Intelligence]
        L[First-Year Data Processing]
        M[PostgreSQL intelligent_retail_db]
        N[Staging and Data Quality Validation]
        O[SQL Star Schema]
        P[RFM Customer Segmentation]
        Q[Power BI Dashboards]

        L --> M
        M --> N
        N --> O
        N --> P
        O --> Q
        P --> Q
    end

    A --> B
    A --> L
```

The modules retain independent PostgreSQL databases and
different historical dataset coverage.

Direct FastAPI-to-Power-BI integration, a shared database
and automated cross-module synchronization have not been
implemented.

See the [Final System Architecture](docs/integration/FINAL_SYSTEM_ARCHITECTURE.md).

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
| Dimensional Modelling | SQL star schema, fact and dimension tables |
| Business Intelligence | Power BI |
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
| Business Intelligence | Power BI |

## Dataset

The project uses the Online Retail II dataset from the
UCI Machine Learning Repository.

- Creator: Daqing Chen
- Original transaction records: 1,067,371
- Collection period: December 2009 to December 2011
- License: Creative Commons Attribution 4.0 International
- DOI: https://doi.org/10.24432/C5CG6D

### Analytical Dataset Coverage

| Attribute | Analytics and ML | Data Engineering and BI |
|---|---|---|
| Coverage | Two years | First year |
| Cleaned records | 1,007,913 | 504,730 |
| Historical revenue | GBP 20,476,260.45 | GBP 10,271,762.65 |
| Database | intelligent_retail | intelligent_retail_db |
| Schema | retail_ml | retail |

The modules use different historical coverage and
independent database environments. Their aggregate
results should not be compared without aligning date
ranges and preprocessing definitions.

See [Dataset Attribution and Licensing](DATASET_LICENSE.md).

## Verified Historical Results

### Analytics and Machine Learning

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

### Reported Data Engineering and BI Results

| Metric | Reported Result |
|---|---:|
| PostgreSQL staging records | 504,730 |
| Fact sales records | 504,730 |
| Staging and fact revenue | GBP 10,271,762.65 |
| Revenue reconciliation difference | GBP 0.00 |
| Date dimension records | 308 |
| Customer dimension records | 4,313 |
| Product dimension records | 4,252 |
| Country dimension records | 41 |
| Identified RFM customers | 4,312 |
| Foreign-key validation | Passed |

These results were reported by the data engineering
contributor and are documented in the technical handover.

### Power BI Dashboard

The data engineering contributor completed three analytical dashboard pages and reported functional validation and KPI reconciliation. The public template has undergone static privacy and credential inspection; its runtime refresh has not been independently verified.

[Power BI template (.pbit)](dashboards/Intelligent_Retail_AI_Public_Dashboard.pbit)

#### Executive Sales Overview

![Executive Sales Overview](dashboards/screenshots/01_Executive_Sales_Public_Dashboard.png)

#### Customer Analytics

![Customer Analytics](dashboards/screenshots/02_Customer_Analytics_Public_Dashboard.png)

#### Product Performance

![Product Performance](dashboards/screenshots/03_Product_Performance_Public_Dashboard.png)

See the [Data Engineering Handover](docs/integration/DATA_ENGINEERING_HANDOVER.md).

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

Latest verified automated test execution:
December 23, 2026, following local branch integration.

| Metric | Result |
|---|---:|
| Automated tests passed | 750 |
| Test failures | 0 |
| Execution time | 31.86 seconds |
| Python source compilation | Passed |
| Dependency consistency | Passed |
| Working tree after testing | Clean |
| Previously measured statement coverage | 33.22% |
| Previously recorded PostgreSQL checks | 123 |
| Previously recorded API reconciliation checks | 78 |
| Total previously recorded cross-layer checks | 201 |

The coverage measurement and cross-layer reconciliation
results are from earlier development validation.
They were not remeasured during the final regression run.

The modified ETL loader was syntax-validated but not
runtime-tested during final integration. Power BI requires
separate functional verification.

Significant coverage gaps remain in offline training,
ETL and database execution paths.

See the [Final Integration Test Report](docs/testing/FINAL_INTEGRATION_TEST_REPORT.md).

## Repository Structure

```text
intelligent-retail-ai-platform/
|-- src/
|   |-- api/
|   |-- churn/
|   |-- customer/
|   |-- database/
|   |-- forecasting/
|   `-- inventory/
|-- notebooks/
|-- sql/
|-- tests/
|-- reports/
|-- dashboards/
|   |-- Intelligent_Retail_AI_Public_Dashboard.pbit
|   `-- screenshots/
|-- docs/
|   |-- integration/
|   `-- testing/
|-- .env.example
|-- .gitignore
|-- LICENSE
|-- DATASET_LICENSE.md
|-- requirements.txt
|-- requirements-lock-windows.txt
|-- pytest.ini
`-- README.md
```

The structure highlights selected project components.

Raw datasets, processed datasets and generated model
artifacts are maintained locally and excluded from the
tracked project files.

The repository includes a Power BI template and three aggregate dashboard screenshots. The original PBIX is excluded.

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
```

The integrated release is prepared on `integration/final-release` before publication to the default branch.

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

Configure the appropriate PostgreSQL environment:

- DB_ variables: analytics, machine learning and FastAPI.
- RETAIL_DB_ variables: data engineering and PostgreSQL ETL.

The two configurations refer to independent databases.

The data engineering loader performs a full staging-table
refresh using TRUNCATE TABLE. Run it only when an intentional
refresh is required and the database has been configured
and protected appropriately.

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

Implemented security and privacy measures include:

- Environment-based database credential configuration.
- Exclusion of local .env files from version control.
- Exclusion of raw and processed datasets.
- Exclusion of generated model binaries.
- Restricted distribution of customer-level SHAP artifacts.
- SHA-256 fingerprint verification for forecasting artifacts.
- API input validation and structured error handling.
- Selected automated security regression tests.
- Removal of hardcoded credentials from the integrated ETL loader.
- Exclusion of two customer-level CSV reports from the
  integrated repository snapshot.
- Database password rotation reported by the data engineering
  contributor.

Serialized model artifacts must only be loaded from
trusted sources.

Local Git history has been rewritten to remove known exposed credentials, excluded customer-level exports, the original PBIX and identified sensitive SQL and report content. Targeted checks and repository integrity verification have passed. Original history is retained in private recovery backups. Remote history replacement and final publication verification remain release gates; local remediation alone does not eliminate historical remote exposure or existing copies.

The implemented controls do not constitute a comprehensive
security audit.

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
| Final Architecture | [System Architecture](docs/integration/FINAL_SYSTEM_ARCHITECTURE.md) |
| Data Engineering | [Technical Handover](docs/integration/DATA_ENGINEERING_HANDOVER.md) |
| Staging Data Quality | [Validation Summary](reports/staging_data_quality_summary.md) |
| SQL Validation | [Validation Report](reports/sql_validation_report.md) |
| Star Schema | [Validation Report](reports/star_schema_validation_report.md) |
| Final Regression Testing | [Integration Test Report](docs/testing/FINAL_INTEGRATION_TEST_REPORT.md) |

## Contributors and Individual Responsibilities

### Ragini Pandit - Analytics, Machine Learning and System Integration

- Python data preprocessing and historical sales analytics.
- Customer churn modelling, calibration and SHAP explainability.
- Statistical and machine learning demand forecasting.
- Inventory intelligence and replenishment policy simulation.
- Customer segmentation and retention decision support.
- FastAPI development and PostgreSQL analytics integration.
- Automated testing, cross-layer reconciliation and selected security controls.
- Model evaluation and technical documentation.
- Final branch integration, credential configuration and post-merge regression testing.

Development branch: `feature/analytics-ml`

### Sneha Ingale - Data Engineering, SQL and Business Intelligence

- Dataset inspection, cleaning and data quality assessment.
- Exploratory data analysis and business visualizations.
- Customer segmentation and revenue concentration analysis.
- PostgreSQL staging and SQL-based business analytics.
- Retail star schema development and validation.
- Power BI dashboard development, reported KPI reconciliation and privacy-reviewed template and screenshot handover.

Development branch: `feature/data-engineering`

Individual contributions are documented in module-specific documentation and Git history. Privacy-related history rewriting removed some original file-level commits; the original contribution history is retained in private backups.

## Project Limitations

- The platform uses historical retail transactions from 2009 to 2011.
- Recorded sales are used as a proxy for demand.
- Actual inventory balances, lost sales and supplier lead times are unavailable.
- Models require contemporary validation before operational deployment.
- Inventory recommendations represent scenario-based decision support.
- Automated test coverage remains incomplete.
- Fresh-environment installation has not been independently verified.
- Independent PostgreSQL databases and different dataset coverage.
- Direct FastAPI-to-Power-BI integration is not implemented.
- Automated staging-to-star-schema refresh orchestration is not established.
- Modified ETL loader runtime validation remains pending.
- Public Power BI template runtime refresh has not been independently verified.
- Sanitized SQL investigation queries have not been runtime-tested.
- Preliminary country-level revenue figures in the staging report require reconciliation.
- Docker deployment has been deferred.
- Production effectiveness and live monitoring have not been established.

## Project Status

The platform is a research and portfolio-oriented
retail analytics system.

### Completed

- Analytics and machine learning implementation.
- Historical model evaluation.
- FastAPI and PostgreSQL analytics integration.
- Data engineering and SQL star schema development.
- Local collaborative branch integration.
- Post-merge automated regression testing:
  750 tests passed with zero failures.
- Final architecture and technical handover documentation.
- Power BI dashboard handover, static template inspection and aggregate screenshots.
- MIT source-code licensing and local targeted privacy remediation.

### Release Readiness and Security Verification

- Targeted repository security and privacy verification completed.
- Historical credentials removed from the rewritten repository
  history and affected credentials rotated.
- Customer-level report exports and private Power BI artifacts
  excluded from the public release.
- Sanitized Git history synchronized across all three remote branches.
- Both contributors synchronized with the sanitized repository.
- GitHub Support confirmed server-side garbage collection and
  Git cache invalidation for the reported historical commit.
- All three checked historical commit URLs returned HTTP 404.
- Final public release and publication verification pending.

Outstanding runtime validation of the updated ETL loader, sanitized SQL and public Power BI template is documented under Project Limitations.

Production deployment has not been performed.

## Licensing

The original Online Retail II dataset is distributed under the Creative Commons Attribution 4.0 International license.

See [Dataset Attribution and Licensing](DATASET_LICENSE.md) for attribution and distribution considerations.

Project source code is licensed under the [MIT License](LICENSE). Dataset licensing remains separate.

## Acknowledgements

The project acknowledges Daqing Chen and the UCI Machine Learning Repository for providing the Online Retail II dataset, along with the open-source software communities supporting this implementation.

## Power BI Dashboard Availability and Data Privacy

The business intelligence module includes three Power BI dashboard pages:

- Executive Sales Dashboard
- Customer Analytics Dashboard
- Product Performance Dashboard

The complete functional Power BI dashboard (.pbix) is retained in the private project archive because its Import-mode data model contains customer-level records.

The release candidate excludes the original PBIX and the identified customer-level analytical exports. It includes the [Power BI template](dashboards/Intelligent_Retail_AI_Public_Dashboard.pbit), aggregate dashboard screenshots and validation reports. Static inspection found no embedded imported data payload or hardcoded credentials in the template. Its schema retains customer-level fields; refreshing it against a populated database may import customer-level records. The template is not an anonymization or access-control mechanism. Use authorized local data and credentials only.

The PostgreSQL star-schema scripts and supporting technical documentation are included to support reproducibility.

The project source-code license does not override the licensing terms applicable to the original dataset.
