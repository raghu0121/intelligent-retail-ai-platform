
# Retail Demand Forecasting — Baseline Models

## 1. Overview

The baseline forecasting module is part of the Intelligent
Retail AI Platform.

It establishes reproducible demand forecasting benchmarks
for future statistical and machine learning models.

The implementation reuses the existing cleaned retail
dataset, chronological forecasting partitions and
historical demand features.

## 2. Business Objectives

- Estimate future product-level sales quantities.
- Establish transparent forecasting benchmarks.
- Compare daily and weekly forecasting performance.
- Identify systematic overforecasting and underforecasting.
- Support future inventory intelligence development.
- Evaluate advanced models against simple baselines.

## 3. Data Source

The implementation uses the Online Retail II dataset
through the existing validated ETL and demand preparation
pipelines.

The forecasting target is DemandQuantity.

Recorded positive sales quantities are used as a proxy
for demand because inventory availability and stockout
information are unavailable.

## 4. Forecasting Architecture

```mermaid
flowchart TD
    A[Cleaned Retail Parquet] --> B[Demand Preparation]
    B --> C[Daily and Weekly Aggregation]
    C --> D[Historical Feature Engineering]
    D --> E[Chronological Dataset Splitting]
    E --> F[Training Dataset]
    E --> G[Validation Dataset]
    E --> H[Reserved Test Dataset]
    F --> I[Training MASE Scales]
    G --> J[Baseline Forecasting]
    I --> K[Forecast Evaluation]
    J --> K
    K --> L[Model Comparison]
    L --> M[Product Diagnostics]
    L --> N[Aggregate Forecast Analysis]
    L --> O[Reports and Visualizations]
```

## 5. Module Structure

| Module | Responsibility |
|---|---|
| forecast_metrics.py | Shared forecasting evaluation metrics |
| naive_forecast.py | Daily and weekly naive forecasting |
| seasonal_naive_forecast.py | Daily seven-day seasonal forecasting |
| moving_average_forecast.py | Six moving average configurations |
| baseline_comparison.py | Consolidated evaluation and reporting |

All forecasting modules are located in:

`src/forecasting/`

## 6. Baseline Forecasting Models

### Naive Forecasting

Predicts demand using the previous observed period.

Historical feature: Lag_1.

Supported frequencies: daily and weekly.

### Seasonal Naive Forecasting

Predicts daily demand using the corresponding weekday
from the previous week.

Historical feature: Lag_7.

Annual weekly seasonal forecasting is deferred because
the current feature dataset does not contain Lag_52.

### Moving Average Forecasting

Predicts demand using the arithmetic mean of historical
observations.

Daily windows:

- 7 days
- 14 days
- 28 days

Weekly windows:

- 4 weeks
- 8 weeks
- 13 weeks

The implementation contains nine baseline configurations
across three forecasting techniques.

## 7. Chronological Evaluation

The existing chronological partitions are reused.

| Partition | Date boundaries |
|---|---|
| Training | Before 11 April 2011 |
| Validation | 11 April to 31 July 2011 |
| Test | From 1 August 2011 |

Only training and validation observations are evaluated
during baseline development.

The test partition is reserved for final evaluation.

Product eligibility is determined using training history.

## 8. Forecasting Protocol

The current implementation follows a one-period-ahead
rolling evaluation protocol.

Previously observed demand can be used when forecasting
the next period.

Current and future target values are not directly used
by the prediction functions.

This protocol is different from fixed-origin multi-step
forecasting, which requires generating multiple future
predictions without observing intermediate actual demand.

## 9. Evaluation Metrics

| Metric | Interpretation |
|---|---|
| MAE | Mean absolute forecasting error |
| RMSE | Root mean squared forecasting error |
| WAPE | Total absolute error relative to actual demand |
| MASE | Error scaled using historical naive errors |
| Bias | Mean signed forecasting error |
| BiasPct | Signed error relative to total actual demand |

WAPE and percentage bias are undefined when total
actual demand equals zero.

MASE denominators are calculated separately for each
product using consecutive training observations.

Products with missing or zero scaling denominators are
excluded from MASE calculations.

MASECoveragePct reports the percentage of observations
with valid scaling denominators.

The reported MASE is observation-weighted and uses a
nonseasonal training naive denominator.

## 10. Model Comparison

Models are evaluated using identical observations
within each frequency and partition.

Validation MAE is the primary ranking criterion.

RMSE and model name are used as deterministic
tie-breaking criteria.

Separate rankings are calculated for RMSE, WAPE,
MASE and absolute forecast bias.

Daily and weekly forecasting results are ranked
separately.

Relative improvement is calculated against the
corresponding naive forecasting benchmark.

Validation leaders are preliminary benchmarks rather
than final production models.

## 11. Product-Level Diagnostics

The comparison module calculates individual product
forecasting metrics.

It identifies products where each forecasting model:

- Improves upon naive forecasting.
- Matches naive forecasting.
- Performs worse than naive forecasting.

Aggregate demand is also evaluated separately.

Aggregate forecasting errors can conceal individual
product-level errors through cancellation.

## 12. Generated Reports

Reports are stored in:

`reports/forecasting/`

| Report | Description |
|---|---|
| baseline_model_metrics.csv | Training and validation metrics |
| baseline_validation_ranking.csv | Ranked validation models |
| baseline_leaders.csv | Leading baseline per frequency |
| product_forecast_metrics.csv | Individual product metrics |
| product_model_comparison.csv | Product-level benchmark comparison |
| aggregate_demand_forecasts.csv | Period-level demand predictions |
| aggregate_forecast_metrics.csv | Aggregate forecasting metrics |
| baseline_comparison_validation.csv | Comparison integrity checks |
| forecast_visualization_validation.csv | Figure integrity checks |

Actual model performance is recorded in the generated
reports rather than hard-coded into the documentation.

## 13. Forecasting Visualizations

### MAE Comparison

![MAE comparison](../../reports/forecasting/figures/mae_comparison.png)

### Improvement over Naive Forecasting

![Naive improvement](../../reports/forecasting/figures/naive_improvement.png)

### Daily Aggregate Forecasting

![Daily forecasts](../../reports/forecasting/figures/daily_actual_vs_forecast.png)

### Weekly Aggregate Forecasting

![Weekly forecasts](../../reports/forecasting/figures/weekly_actual_vs_forecast.png)

### Product-Level Comparison

![Product comparison](../../reports/forecasting/figures/product_level_comparison.png)

Additional visualizations cover RMSE, WAPE, MASE
and forecast bias.

## 14. Reproduction

Run from the repository root using the configured
Python virtual environment.

The forecast-ready demand datasets must already exist.

```bash
python -m src.forecasting.forecast_metrics
python -m src.forecasting.naive_forecast
python -m src.forecasting.seasonal_naive_forecast
python -m src.forecasting.moving_average_forecast
python -m src.forecasting.baseline_comparison
```

Run dedicated forecasting tests:

```bash
python -m pytest tests/forecasting -q -W error
```

Run the complete regression suite:

```bash
python -m pytest tests -q -W error
```

## 15. Validation Strategy

The implementation includes:

- Mathematical metric verification.
- Prediction alignment checks.
- Historical feature consistency checks.
- Current target independence tests.
- Nonnegative prediction validation.
- Chronological partition checks.
- Product cohort verification.
- Benchmark comparability checks.
- Product and aggregate reconciliation.
- Report and visualization integrity checks.
- Automated forecasting unit tests.

Actual validation results are determined by execution.

## 16. Limitations

- Sales quantities are a proxy for unconstrained demand.
- Inventory availability and stockout data are unavailable.
- Zero recorded sales do not necessarily imply zero demand.
- Cold-start products are outside the eligible cohort.
- Fixed-origin multi-step forecasting is not implemented.
- Annual weekly seasonal forecasting is deferred.
- Statistical significance of model improvements has
  not been established.
- Full-history exploratory decisions preceded some
  forecasting partition construction.
- Validation results are not final test performance.

## 17. Future Development

- Exponential smoothing.
- Statistical time-series forecasting.
- Intermittent demand forecasting.
- Machine learning forecasting.
- Forecast horizon evaluation.
- Final temporal test evaluation.
- Inventory intelligence integration.

## 18. Development Attribution

Baseline forecasting implementation: Raghu.

The forecasting module builds on the existing retail
ETL, exploratory analytics and demand preparation work.

Earlier collaborative data engineering and exploratory
analytics contributions are documented separately.
