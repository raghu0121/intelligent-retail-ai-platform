
# Statistical Demand Forecasting

## 1. Overview

The statistical forecasting module extends the Intelligent Retail AI
Platform's existing demand forecasting baselines with stateful
statistical forecasting techniques.

The implementation supports daily and weekly product-level demand
forecasting using existing chronological forecasting datasets.

## 2. Objectives

- Evaluate statistical forecasting techniques against existing baselines.
- Support intermittent retail demand.
- Maintain independent historical states for each product.
- Prevent current and future target leakage.
- Compare models using consistent validation observations.
- Preserve the final test partition for independent evaluation.

## 3. Data Sources

The implementation reuses the existing cleaned retail Parquet dataset
and the forecast-ready chronological datasets.

No additional raw data processing is required.

Forecasting datasets are located under:

data/processed/demand/daily/
data/processed/demand/weekly/

Only training and validation partitions are used in this milestone.

Demand represents recorded positive merchandise sales quantity rather
than unconstrained customer demand.

## 4. Chronological Evaluation

Training:
Periods before 11 April 2011.

Validation:
11 April 2011 through 31 July 2011.

Test:
Periods beginning 1 August 2011.

The final test partition is reserved for subsequent model evaluation.

The forecasting protocol uses rolling one-step-ahead predictions.
Historical validation observations become available only after their
corresponding forecasts have been generated.

## 5. Forecasting Techniques

### 5.1 Naive Forecasting

Uses the previous observed demand as the next forecast.

### 5.2 Seasonal Naive Forecasting

Uses demand from the corresponding previous seasonal period.

Daily forecasting uses a seven-day seasonal lag.

### 5.3 Moving Average Forecasting

Daily windows:
7, 14 and 28 periods.

Weekly windows:
4, 8 and 13 periods.

### 5.4 Simple Exponential Smoothing

SES maintains a smoothed historical demand level.

Level update:

S(t) = alpha * y(t) + (1 - alpha) * S(t-1)

The next forecast equals the current smoothed level.

Candidate alpha values:

0.1, 0.3, 0.5, 0.7 and 0.9.

The first available training observation initializes the state and
is excluded from SES training error calculations.

### 5.5 Croston Forecasting

Croston's method separately smooths positive demand sizes and the
intervals between positive demand events.

Forecast:

DemandSize / DemandInterval

Candidate alpha values:

0.1, 0.2 and 0.3.

The implementation updates smoothed states only when positive
demand occurs.

### 5.6 Syntetos-Boylan Approximation

SBA applies a correction factor to Croston forecasts.

Forecast:

(1 - alpha / 2) * DemandSize / DemandInterval

Candidate alpha values:

0.1, 0.2 and 0.3.

SBA reuses the Croston forecasting engine.

## 6. Candidate Configuration Inventory

| Technique | Daily | Weekly | Total |
|-----------|------:|-------:|------:|
| Naive | 1 | 1 | 2 |
| Seasonal Naive | 1 | 0 | 1 |
| Moving Average | 3 | 3 | 6 |
| SES | 5 | 5 | 10 |
| Croston | 3 | 3 | 6 |
| SBA | 3 | 3 | 6 |
| Total | 16 | 15 | 31 |

The complete comparison contains 31 candidate configurations and
62 training and validation evaluation records.

## 7. Software Architecture

New forecasting modules:

- src/forecasting/exponential_smoothing.py
- src/forecasting/croston_forecast.py
- src/forecasting/sba_forecast.py
- src/forecasting/statistical_comparison.py

Existing reusable components:

- src/forecasting/forecast_metrics.py
- src/forecasting/baseline_comparison.py
- src/demand/dataset_builder.py
- src/demand/demand_features.py
- src/demand/temporal_split.py

The implementation preserves the existing forecasting architecture
and introduces no additional dependencies.

## 8. State Management

Each product maintains independent forecasting states.

SES stores:

- Smoothed demand level.
- Last observed period.

Croston and SBA store:

- Smoothed positive demand size.
- Smoothed demand interval.
- Elapsed periods since positive demand.
- Last observed period.

Training states are carried forward into validation.

Missing product states, duplicate observations and nonconsecutive
state transitions are rejected.

## 9. Temporal Leakage Prevention

Forecasts are generated before observing current demand.

Temporal safety mechanisms include:

- Chronological product-level sequences.
- Independent product states.
- Training-to-validation state continuity.
- Current-target perturbation tests.
- Future-target perturbation tests.
- Split versus uninterrupted execution comparisons.
- Training-only MASE scaling.
- Exclusion of the final test partition.

These checks establish algorithm-level temporal safety under the
implemented one-step-ahead evaluation protocol.

## 10. Evaluation Metrics

The implementation reuses the shared forecasting metrics:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Weighted Absolute Percentage Error (WAPE).
- Mean Absolute Scaled Error (MASE).
- Signed forecast bias.
- Percentage forecast bias.
- MASE coverage percentage.

Positive bias indicates overforecasting.

Negative bias indicates underforecasting.

MASE scales are calculated using training observations only.

Undefined percentage and scaled metrics are handled according to
the existing shared metric implementation.

## 11. Model Selection

Models are ranked separately for daily and weekly frequencies.

Primary selection metric:

Validation MAE.

Tie-breaking criteria:

1. Validation RMSE.
2. Model name.

The comparison also reports performance relative to:

- Naive forecasting.
- The strongest existing baseline.
- Other configurations within each model family.

Validation leaders are provisional candidates rather than final
production models.

## 12. Comparison Reports

Generated reports are stored in reports/forecasting/.

- statistical_model_metrics.csv
- consolidated_forecast_metrics.csv
- consolidated_validation_ranking.csv
- consolidated_forecast_leaders.csv
- forecast_family_leaders.csv
- croston_sba_comparison.csv
- statistical_comparison_validation.csv
- statistical_visualization_validation.csv

The generated CSV files are the authoritative source for measured
forecasting performance.

Performance values should not be manually invented or substituted.

## 13. Visualizations

Generated figures are stored in reports/forecasting/figures/.

- statistical_mae_comparison.png
- statistical_rmse_comparison.png
- statistical_wape_comparison.png
- statistical_mase_comparison.png
- statistical_biaspct_comparison.png
- statistical_baseline_improvement.png
- statistical_alpha_sensitivity.png

Figures support model comparison, parameter sensitivity analysis
and forecast bias interpretation.

## 14. Automated Testing

Dedicated statistical forecasting tests:

tests/forecasting/test_statistical_forecasting.py

Test categories:

- Mathematical correctness.
- Parameter validation.
- Invalid demand inputs.
- Constant and zero-demand sequences.
- Product isolation.
- State continuation.
- Chronological integrity.
- Temporal leakage prevention.
- Model ranking.
- Baseline improvement calculations.
- Croston-SBA correction consistency.

Execute:

python -m pytest tests/forecasting/test_statistical_forecasting.py -q -W error

Execute full platform regression tests:

python -m pytest tests -q -W error

## 15. Reproduction

Run individual forecasting experiments:

python -W error -m src.forecasting.exponential_smoothing

python -W error -m src.forecasting.croston_forecast

python -W error -m src.forecasting.sba_forecast

Generate consolidated reports and figures:

python -W error -m src.forecasting.statistical_comparison

The consolidated comparison reuses existing baseline reports and
recalculates statistical model results.

## 16. Limitations

- Recorded sales are a proxy for demand.
- Inventory availability and stockout information are unavailable.
- Forecasting is rolling one-step-ahead rather than fixed-origin
  multi-step forecasting.
- Initialization uses model-ready training history.
- Training metrics are not directly comparable across all techniques
  because initialization handling differs.
- Croston and SBA do not automatically decay during prolonged
  periods without positive demand.
- Aggregate consistency checks do not independently establish exact
  historical row identity with cached baseline reports.
- Earlier merchandise classification and exploratory analysis used
  the full historical dataset.
- Performance by intermittent-demand category requires further
  evaluation.
- Statistical significance of performance differences has not
  been established.
- Final test performance remains unevaluated.

## 17. Future Development

Subsequent forecasting work will investigate machine learning
forecasting models, stronger temporal evaluation, product-level
model selection and inventory intelligence.

Final test evaluation will occur after model selection and
configuration decisions have been completed.

## 18. Contribution

Statistical forecasting implementation, automated testing,
comparative evaluation and technical documentation:

Raghu.

Project: Intelligent Retail AI Platform.
