# Customer Churn Intelligence

## Intelligent Retail AI Platform

**Development branch:** `feature/analytics-ml`  
**Module contributor:** Raghu  
**Milestone date:** 6 December 2026  
**Development status:** Initial baseline implementation completed and locally verified.

---

## 1. Project Overview

The Customer Churn Intelligence module applies customer analytics, feature engineering and supervised machine learning to identify retail customers at risk of future purchasing inactivity.

The module transforms historical retail transactions into temporally separated customer-level datasets and estimates the probability of customers making no purchases within a defined future prediction window.

The implementation emphasizes reproducibility, temporal data leakage prevention, modular software architecture, automated testing and measurable model performance.

## 2. Business Objectives

- Identify customers at risk of purchasing inactivity.
- Support targeted customer retention campaigns.
- Understand historical customer purchasing behaviour.
- Generate actionable customer-level predictive insights.
- Establish a reproducible foundation for advanced machine learning.
- Enable future integration with business intelligence dashboards and APIs.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12.10 | Application development |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| PyArrow | Parquet storage |
| Python Calamine | Excel dataset ingestion |
| Scikit-learn 1.9.1 | Machine learning |
| SciPy | Scientific computing |
| Matplotlib | Data visualization |
| Joblib 1.6.0 | Model serialization |
| Pytest 9.2.0 | Automated testing |
| Pytest-cov 7.1.0 | Code coverage |
| Git and GitHub | Version control and collaboration |

## 4. Dataset

The project uses the Online Retail II dataset, containing historical retail transactions from December 2009 to December 2011.

Both yearly worksheets are included in the ingestion pipeline.

### Verified Dataset Statistics

| Metric | Value |
|---|---:|
| Original transactions | 1,067,371 |
| Cleaned transactions | 1,007,913 |
| Removed transactions | 59,458 |
| Data retention rate | 94.43% |
| Identified customer transactions | 779,425 |
| Transactions without customer IDs | 228,488 |
| Unique identified customers | 5,878 |
| Unique invoices among identified customers | 36,969 |
| Unique products among identified customers | 4,631 |
| Countries among identified customers | 41 |

### Data Cleaning

The preprocessing pipeline performs:

- Duplicate transaction removal.
- Cancellation invoice exclusion.
- Invalid quantity and price filtering.
- Missing product description handling.
- Date conversion and validation.
- Nullable customer identifier conversion.
- Revenue calculation.
- Dataset integrity validation.
- Parquet serialization and round-trip verification.

Revenue represents retained positive-sales transactions rather than net revenue after returns and cancellations.

Transactions without customer identifiers are retained in the general cleaned dataset but excluded from customer-level churn modelling.

The cleaning approach builds upon the project's earlier collaborative data engineering work and extends it to both yearly worksheets.

## 5. ETL Performance Benchmark

Local benchmark results based on three repetitions:

| Operation | Average execution time |
|---|---:|
| Raw Excel loading | 17.2426 seconds |
| Excel loading and cleaning | 19.7215 seconds |
| Processed CSV loading | 0.8632 seconds |
| Processed Parquet loading | 0.1284 seconds |

| Storage format | File size |
|---|---:|
| Original Excel | 43.51 MiB |
| Processed CSV | 91.97 MiB |
| Processed Parquet | 7.73 MiB |

Parquet loading was approximately 6.72 times faster than CSV loading in the recorded local benchmark.

Processed Parquet storage reduced file size by approximately 91.59% relative to the processed CSV.

These measurements are hardware- and environment-dependent.

## 6. Customer Purchasing Behaviour

| Metric | Value |
|---|---:|
| Single-purchase customers | 1,623 |
| Repeat-purchase customers | 4,255 |
| Observed interpurchase intervals | 27,229 |
| Mean interpurchase interval | 59.02 days |
| Median interpurchase interval | 31 days |
| 80th percentile interval | 87 days |
| 90th percentile interval | 147 days |

A separate historical analysis restricted to transactions before the training cutoff found that 89.68% of observed interpurchase intervals were within 90 days.

This supported the initial selection of a 90-day prediction horizon. Observed purchase intervals exclude customers without subsequent observed purchases and are affected by censoring.

The selected horizon is an initial modelling decision rather than an optimized business threshold.

## 7. Churn Definition

The retail dataset does not contain explicit customer subscription cancellation records.

Therefore, churn is operationally defined as the absence of an observed purchase during the future prediction window.

- Observation window: 180 days.
- Prediction window: 90 days.
- Minimum historical purchases: one distinct invoice.
- Churn label 1: no observed purchase within the prediction window.
- Churn label 0: at least one observed purchase within the prediction window.

This definition measures purchasing inactivity rather than permanent customer loss.

## 8. Temporal Dataset Design

All observation and prediction windows use inclusive start dates and exclusive end dates.

| Dataset | Observation start | Cutoff | Prediction end |
|---|---|---|---|
| Training | 2010-03-05 | 2010-09-01 | 2010-11-30 |
| Validation | 2010-09-02 | 2011-03-01 | 2011-05-30 |
| Test — reserved | 2011-03-05 | 2011-09-01 | 2011-11-30 |

### Dataset Distribution

| Metric | Training | Validation |
|---|---:|---:|
| Customer snapshots | 2,831 | 3,349 |
| Returning customers | 1,753 | 1,416 |
| Churned customers | 1,078 | 1,933 |
| Churn rate | 38.08% | 57.72% |
| Machine learning features | 20 | 20 |

The combined datasets contain 6,180 customer snapshots representing 4,255 distinct customers.

There are 1,925 customers appearing in both periods. This is consistent with the intended existing-customer prediction use case. No identical customer-date snapshots occur across the datasets.

The final test dataset has not been constructed or used for model evaluation. Earlier full-dataset exploratory analysis means the reserved period is not completely unseen at the aggregate exploratory level.

## 9. Feature Engineering

### RFM and Customer Value Features

| Feature | Description |
|---|---|
| Recency | Days since the latest observed purchase |
| Frequency | Number of distinct historical invoices |
| Monetary | Total observed positive-sales revenue |
| AverageOrderValue | Monetary value divided by purchase frequency |
| CustomerTenure | Days since the first purchase within the observation window |
| TotalQuantity | Total purchased item quantity |
| UniqueProducts | Number of distinct purchased products |

### Advanced Customer Behaviour Features

| Feature | Description |
|---|---|
| PurchaseDays | Number of distinct purchasing dates |
| AveragePurchaseInterval | Mean days between purchasing dates |
| PurchaseIntervalStd | Standard deviation of purchase intervals |
| MaxPurchaseInterval | Maximum observed purchase interval |
| HasRepeatPurchaseDays | Indicator of multiple purchasing dates |
| AverageBasketSize | Average item quantity per invoice |
| OrderValueStd | Standard deviation of invoice revenue |
| Recent30DayOrders | Distinct invoices in the previous 30 days |
| Recent60DayOrders | Distinct invoices in the previous 60 days |
| Recent30DayRevenue | Revenue in the previous 30 days |
| Recent60DayRevenue | Revenue in the previous 60 days |
| RevenueMomentum | Bounded comparison of consecutive 30-day revenue periods |
| OrderMomentum | Bounded comparison of consecutive 30-day order counts |

Undefined purchase interval and variability statistics are represented using zero in the initial implementation.

## 10. Data Leakage Prevention

The implementation separates historical feature construction from future target construction.

The following safeguards are implemented:

- Chronological training and validation separation.
- Explicit observation and prediction boundaries.
- Historical-only feature engineering.
- Exclusion of customer identifiers, cutoff dates and target labels from predictors.
- Training-only preprocessing parameter estimation.
- Independent reconstruction of features after removing future transactions.
- Independent verification of churn labels.
- Unique customer-date snapshot validation.

### Verified Results

- Temporal validation checks: 64 out of 64 passed.
- Numerical feature values compared: 123,600.
- Reconstructed feature values remained identical.
- Customer populations remained unchanged.
- All 6,180 training and validation target labels were independently verified.

These checks provide evidence against the tested leakage mechanisms but do not prove the absence of every possible leakage mechanism.

## 11. Exploratory Data Analysis

The EDA module investigates:

- Feature distributions.
- Missing values.
- Skewness and kurtosis.
- Interquartile-range outliers.
- Pearson and Spearman correlations.
- Feature redundancy.
- Feature-target relationships.
- Population Stability Index.
- Training and validation distribution differences.

The analysis identified 15 highly correlated feature pairs and substantial skewness in several spending-related features.

The churn rate increased from 38.08% in training to 57.72% in validation, indicating a substantial change in target prevalence.

Recency and CustomerTenure exhibited moderate PSI under the selected thresholds. PSI estimates may underrepresent drift in zero-inflated features when quantile boundaries collapse.

## 12. Machine Learning Architecture

Two initial models were implemented:

### DummyClassifier

A training-prior baseline used to establish minimum predictive performance.

### Logistic Regression

A regularized binary classification model implemented using a Scikit-learn pipeline.

Preprocessing includes:

- Logarithmic transformation of 15 selected non-negative features.
- StandardScaler normalization.
- ColumnTransformer-based preprocessing.
- Training-only estimation of scaling parameters.

Initial configuration:

- Regularization: L2.
- Regularization parameter C: 1.0.
- Solver: LBFGS.
- Maximum iterations: 2,000.
- Random state: 42.
- Classification threshold: 0.50.
- Input features: 20.

These settings have not undergone hyperparameter optimization.

## 13. Verified Model Performance

### Validation Results

| Metric | DummyClassifier | Logistic Regression |
|---|---:|---:|
| Accuracy | 0.4228 | 0.6106 |
| Balanced accuracy | 0.5000 | 0.6381 |
| Precision | 0.0000 | 0.7737 |
| Recall | 0.0000 | 0.4599 |
| F1-score | 0.0000 | 0.5769 |
| ROC-AUC | 0.5000 | 0.7477 |
| Average precision | 0.5772 | 0.7632 |
| Brier score | 0.2826 | 0.2377 |

### Logistic Regression Training Results

| Metric | Value |
|---|---:|
| Accuracy | 0.6747 |
| Precision | 0.5791 |
| Recall | 0.5334 |
| F1-score | 0.5553 |
| ROC-AUC | 0.7308 |
| Average precision | 0.5853 |

### Validation Confusion Matrix

| Actual / Predicted | Returning | Churned |
|---|---:|---:|
| Returning | 1,156 | 260 |
| Churned | 1,044 | 889 |

The initial model improves validation accuracy by 18.78 percentage points over the training-prior baseline.

However, an always-churn classifier would achieve 57.72% accuracy in this validation period. Accuracy alone is therefore insufficient for evaluating business utility.

The Logistic Regression model identifies 889 of the 1,933 observed churners while missing 1,044.

## 14. Model Persistence

Both trained models were serialized using Joblib and successfully reloaded.

| Model | Serialized size |
|---|---:|
| DummyClassifier | 685 bytes |
| Logistic Regression | 2,371 bytes |

Model persistence verification confirmed consistent predictions and probabilities before and after serialization.

Generated model binaries are excluded from Git. They can be regenerated by executing the model training module.

Only trusted serialized model files should be loaded.

## 15. Automated Software Testing

The automated test suite uses synthetic retail transactions and does not require access to the original retail dataset.

| Test category | Tests passed |
|---|---:|
| Configuration | 7 |
| Churn target | 9 |
| Feature engineering | 16 |
| Dataset construction | 7 |
| Machine learning | 14 |
| Total | 53 |

All 53 tests passed, with zero failures, errors or skipped tests.

The complete test suite executed in 10.07 seconds in the recorded local environment.

### Reported Statement Coverage

| Module | Coverage |
|---|---:|
| Behaviour features | 84% |
| RFM features | 78% |
| Dataset builder | 75% |
| Churn target | 55% |
| Churn configuration | 48% |
| Baseline models | 26% |
| Reported total | 54% |

The coverage report includes 661 executable statements across six reported modules, of which 355 were covered.

This is not coverage of the entire platform. Additional testing is required for reporting, visualization, EDA, command-line workflows and other modules.

## 16. Module Architecture

```mermaid
flowchart TD
    A[Online Retail II Excel Dataset] --> B[Dataset Loading]
    B --> C[Data Cleaning]
    C --> D[Data Validation]
    D --> E[Parquet Storage]
    E --> F[Customer Behaviour Analysis]
    F --> G[Temporal Churn Configuration]
    G --> H[Historical Feature Engineering]
    G --> I[Future Churn Target Construction]
    H --> J[ML Dataset Builder]
    I --> J
    J --> K[Exploratory Data Analysis]
    J --> L[Temporal Validation]
    L --> M[Training and Validation Datasets]
    M --> N[DummyClassifier]
    M --> O[Logistic Regression Pipeline]
    N --> P[Model Evaluation]
    O --> P
    P --> Q[Reports and Visualizations]
    P --> R[Model Persistence]
    S[Automated Pytest Suite] -.-> H
    S -.-> I
    S -.-> J
    S -.-> O
```

## 17. Source Code Structure

```text
src/
├── etl/
│   ├── data_loader.py
│   ├── data_cleaner.py
│   ├── data_storage.py
│   └── data_validator.py
└── churn/
    ├── customer_data_inspection.py
    ├── purchase_interval_analysis.py
    ├── churn_config.py
    ├── churn_target.py
    ├── rfm_features.py
    ├── behavior_features.py
    ├── dataset_builder.py
    ├── churn_eda.py
    ├── temporal_validation.py
    └── baseline_models.py
```

## 18. Reproduction Instructions

Create and activate a Python virtual environment on Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Obtain the Online Retail II dataset from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/502/online+retail+ii

Place the Excel file at:

```text
data/raw/online_retail_II.xlsx
```

Generate the processed dataset:

```cmd
python -m src.etl.data_storage
python -m src.etl.data_validator
```

Run customer analysis:

```cmd
python -m src.churn.customer_data_inspection
python -m src.churn.purchase_interval_analysis
python -m src.churn.churn_target
```

Generate and validate machine learning datasets:

```cmd
python -m src.churn.dataset_builder
python -m src.churn.churn_eda
python -m src.churn.temporal_validation
```

Train and evaluate the initial models:

```cmd
python -m src.churn.baseline_models
```

Run automated tests:

```cmd
python -m pytest tests/churn -v
```

Generate coverage:

```cmd
python -m pytest tests/churn --cov=src.churn --cov-report=term-missing
```

## 19. Generated Deliverables

The verified implementation produces:

- Two machine learning Parquet datasets.
- Fifteen aggregate CSV analytical reports.
- Thirty-one PNG visualizations.
- Two serialized baseline models.
- Fifty-three automated tests.
- HTML coverage and XML test reports.

Analytical reports and visualizations are located in `reports/churn/`.

## 20. Current Limitations

- Churn is a purchasing inactivity proxy rather than an explicit customer cancellation event.
- Customers without identifiers cannot be included in customer-level modelling.
- Returns and cancellations are excluded from positive-sales feature calculations.
- Duplicate removal assumptions require further business validation.
- The model has relatively low recall at the default classification threshold.
- Feature multicollinearity may affect coefficient stability.
- Logistic Regression coefficients represent conditional associations, not causal effects.
- Hyperparameter and threshold optimization remain incomplete.
- Probability calibration requires further assessment.
- Final test-period evaluation remains pending.
- Automated test coverage is incomplete.
- Production API integration and deployment have not been implemented.

## 21. Future Development Roadmap

- Random Forest and gradient boosting models.
- Hyperparameter optimization.
- Classification threshold optimization.
- Feature selection and ablation studies.
- Probability calibration.
- Customer-level explainability.
- Final temporal test evaluation.
- Business-oriented retention cost analysis.
- FastAPI prediction services.
- MLflow experiment tracking.
- Docker-based deployment.
- Model monitoring and drift detection.
- Continuous integration using GitHub Actions.

## 22. Individual Contribution Record

### Raghu — Analytics and Machine Learning

Implemented the two-sheet dataset ingestion and validated Parquet-based ETL extension, customer purchasing behaviour analysis, temporal churn target construction, 20-feature customer representation, machine learning dataset construction, exploratory analysis, temporal leakage checks, baseline classification models, model persistence and automated churn testing.

### Collaborative Data Engineering Context

The ETL cleaning approach incorporates concepts from Sneha's earlier data engineering and business analytics implementation.

Her independently developed data engineering, RFM segmentation and revenue concentration work should retain separate attribution in the project's overall contribution records.

---

This document records the verified initial implementation as of 6 December 2026. Planned features are distinguished from completed functionality.