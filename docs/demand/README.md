
# Retail Demand Forecasting — Data Preparation

## 1. Overview

The demand forecasting preparation module transforms cleaned
retail transactions into structured, chronological datasets
for subsequent machine learning and time-series forecasting.

This implementation is part of the Intelligent Retail AI Platform.

The current development phase focuses on data preparation,
demand analysis, historical feature engineering, temporal
integrity and reproducible dataset construction.

Forecasting model training and performance evaluation are
reserved for a subsequent development phase.

## 2. Business Objective

The forecasting module aims to estimate future product-level
sales quantities to support:

- Inventory planning
- Product replenishment
- Demand monitoring
- Identification of intermittent demand
- Reduction of inventory-related operational risks

Recorded positive sales quantities are used as a proxy for
demand because inventory availability and lost-sales data
are not available.

## 3. Data Source

The module reuses the existing validated ETL output:

`data/processed/cleaned_retail_data.parquet`

Previously verified source statistics:

| Metric | Value |
|---|---:|
| Cleaned transactions | 1,007,913 |
| Merchandise transactions | 1,003,260 |
| Eligible merchandise stock codes | 4,893 |
| Merchandise quantity | 11,187,964 |
| Merchandise revenue (GBP) | 19,642,578.29 |
| Historical start | December 2009 |
| Historical end | December 2011 |

The original cleaned dataset remains unchanged.

## 4. Pipeline Architecture

```mermaid
flowchart TD
    A[Cleaned Retail Parquet]
    B[Merchandise Classification]
    C[Demand Preparation]
    D[Daily and Weekly Aggregation]
    E[Calendar Regularization]
    F[Complete Period Selection]
    G[Historical Feature Engineering]
    H[Chronological Splitting]
    I[Training-only Product Eligibility]
    J[Training Dataset]
    K[Validation Dataset]
    L[Test Dataset]
    M[Temporal Integrity Audit]

    A --> B --> C --> D --> E --> F --> G --> H --> I
    I --> J
    I --> K
    I --> L
    J --> M
    K --> M
    L --> M
```

## 5. Module Structure

| Module | Responsibility |
|---|---|
| merchandise_classifier.py | Merchandise classification |
| demand_preparation.py | Transaction preparation |
| demand_aggregation.py | Daily and weekly aggregation |
| demand_patterns.py | Regularization and demand patterns |
| demand_features.py | Historical and calendar features |
| temporal_split.py | Chronological partitioning |
| dataset_builder.py | Integrated dataset construction |
| temporal_validation.py | Historical reconstruction audit |

All production modules are located in `src/demand/`.

## 6. Merchandise Classification

Administrative stock codes, postage, fees, adjustments
and gift vouchers are excluded from merchandise demand.

Uncertain stock codes are assigned a review category.

Classification rules preserve original transaction
identifiers and do not modify the cleaned source dataset.

These rules are heuristic because an authoritative
product catalogue is unavailable.

## 7. Demand Aggregation

Two forecasting frequencies are supported:

- Daily product demand
- Monday-aligned weekly product demand

Aggregation includes:

- Demand quantity
- Revenue
- Transaction count
- Distinct order count

Missing periods after a product's first recorded sale
are represented as zero recorded sales.

Zero recorded sales do not necessarily indicate zero
underlying customer demand.

Incomplete boundary periods are excluded from feature
engineering.

## 8. Demand Pattern Analysis

Product demand patterns are classified using:

- Average Demand Interval (ADI)
- Squared Coefficient of Variation (CV2)

Initial classification thresholds:

- ADI: 1.32
- CV2: 0.49

Supported demand categories:

- Smooth
- Erratic
- Intermittent
- Lumpy
- Insufficient history

Full-history demand pattern analysis is exploratory.
Any future model-selection rules based on these patterns
must be calculated using training information only.

## 9. Feature Engineering

Each forecasting frequency contains 29 input features.

### Daily historical configuration

- Lags: 1, 2, 7, 14 and 28 days
- Rolling windows: 7, 14 and 28 days

### Weekly historical configuration

- Lags: 1, 2, 4, 8 and 13 weeks
- Rolling windows: 4, 8 and 13 weeks

### Feature groups

| Feature group | Count |
|---|---:|
| Lag features | 5 |
| Rolling statistical features | 15 |
| Calendar features | 6 |
| Historical summary features | 3 |
| Total | 29 |

Rolling statistics include mean, standard deviation,
minimum, maximum and nonzero demand rate.

Historical calculations exclude the current target.

Each forecast-ready observation contains 32 columns:

- Product identifier
- Observation date
- Demand quantity target
- 29 input features

Warm-up observations with insufficient historical
information are excluded.

## 10. Chronological Dataset Splitting

| Partition | Date range |
|---|---|
| Training | Before 11 April 2011 |
| Validation | 11 April through 31 July 2011 |
| Testing | 1 August 2011 onwards |

Both split boundaries are aligned to Mondays.

No random shuffling is used.

Product eligibility is determined exclusively from
model-ready training observations.

Initial eligibility requirements:

- Daily: at least 28 training observations
- Weekly: at least 13 training observations
- At least two nonzero training observations

These are initial engineering policies rather than
optimized forecasting parameters.

## 11. Forecasting Evaluation Protocol

The prepared features support one-period-ahead
rolling evaluation.

Previously observed demand may become historical input
for subsequent predictions.

Validation data may support model selection and
hyperparameter tuning.

Test targets must not be used for model fitting,
hyperparameter tuning or model selection.

Fixed-origin multi-step forecasting requires additional
recursive or direct forecasting procedures.

## 12. Temporal Leakage Prevention

The implementation includes:

- Product-specific historical calculations
- Shifted lag and rolling features
- Chronological dataset boundaries
- Training-only product eligibility
- Exclusion of current targets from model inputs
- Exclusion of incomplete observation periods
- Historical training reconstruction
- Saved partition integrity checks

The historical reconstruction audit removes future
transactions before rebuilding training features.

This audit compares reconstructed training observations
against the persisted training dataset.

These checks provide evidence of temporal integrity,
but do not prove the absence of every possible form
of leakage.

## 13. Generated Dataset Structure

```text
data/processed/demand/
    daily/
        train.parquet
        validation.parquet
        test.parquet
    weekly/
        train.parquet
        validation.parquet
        test.parquet
```

Generated datasets use compressed Parquet storage.

They are excluded from Git version control and can be
reproduced using the existing cleaned retail dataset.

## 14. Reproduction

Execute from the repository root with the project's
Python virtual environment activated.

Build forecast-ready datasets:

```bash
python -W error -m src.demand.dataset_builder
```

Run the temporal integrity audit:

```bash
python -W error -m src.demand.temporal_validation
```

Run dedicated demand tests:

```bash
python -m pytest tests/demand -q -W error
```

Run the complete project test suite:

```bash
python -m pytest tests -q -W error
```

## 15. Validation Status

Previously confirmed execution results:

| Component | Passed checks |
|---|---:|
| Merchandise classification | 20/20 |
| Demand preparation | 15/15 |
| Demand aggregation | 26/26 |
| Demand pattern analysis | 40/40 |
| Feature engineering | 68/68 |
| Total confirmed checks | 169/169 |

Additional validation routines are implemented for
chronological splitting, dataset persistence and
end-to-end temporal integrity.

Final execution counts and automated test coverage
should be recorded from actual terminal results.

## 16. Limitations

- Recorded sales are a proxy for underlying demand.
- Inventory availability and stockout information are absent.
- Merchandise classification uses heuristic rules.
- Returns are excluded by the upstream cleaning pipeline.
- Zero-sales periods may include closures or stockouts.
- New products require a separate cold-start strategy.
- Product eligibility thresholds are not optimized.
- Full-history exploratory analysis preceded model development.
- The reserved test period is not completely unseen
  historical information.
- Forecasting accuracy has not yet been evaluated.

## 17. Future Development

The subsequent forecasting phase will focus on:

- Naive forecasting baselines
- Seasonal naive forecasting
- Statistical time-series models
- Machine learning forecasting models
- Rolling-origin evaluation
- Forecast error analysis
- Inventory intelligence integration

## 18. Development Attribution

Demand preparation, historical feature engineering,
chronological splitting and forecasting dataset integration
were developed by Raghu.

The implementation reuses the shared project's ETL
foundation and builds on earlier retail analytics work,
including Sneha's exploratory business analysis.
