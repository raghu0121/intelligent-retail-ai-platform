
# Final Demand Forecasting System

## Intelligent Retail AI Platform

## 1. Overview

The final forecasting system provides daily and weekly
product-level demand forecasts using historical retail
sales observations.

The implementation evaluates baseline, statistical and
machine learning forecasting methods before selecting
the final models using chronological validation data.

## 2. Experimental Scope

- Forecasting frequencies: Daily and weekly
- Forecasting techniques: 10
- Candidate model configurations: 59
- Training and validation evaluations: 118
- Engineered forecasting features: 29
- Forecasting strategy: Rolling one-step forecasting

## 3. Temporal Evaluation Design

Training observations precede April 11, 2011.

Validation observations cover April 11 through
July 31, 2011.

Reserved test observations begin August 1, 2011.

The final complete daily test period ends
December 8, 2011.

The final complete weekly test period begins
November 28, 2011.

Model selection is performed using validation MAE,
with RMSE and model name as deterministic tie-breakers.

Selected models are refitted using training and
validation observations before test evaluation.

## 4. Selected Forecasting Models

| Frequency | Selected Model |
|---|---|
| Daily | XGB_Medium |
| Weekly | SES_0.30 |

The daily model uses gradient-boosted decision trees.

The weekly model uses simple exponential smoothing
with a smoothing parameter of 0.30.

## 5. Reserved Test Performance

| Metric | Daily XGBoost | Weekly SES |
|---|---:|---:|
| Test observations | 506610 | 64296 |
| Products | 3897 | 3572 |
| Validation MAE | 3.404957 | 15.286943 |
| Test MAE | 4.398697 | 17.743907 |
| Naive test MAE | 5.211575 | 21.206514 |
| Test RMSE | 24.964941 | 70.012796 |
| Test WAPE (%) | 119.153930 | 67.538172 |
| Test MASE | 1.946097 | 1.011901 |
| Test bias (%) | 10.700118 | -7.752037 |
| MAE improvement vs Naive (%) | 15.597547 | 16.328035 |

Both selected models improve aggregate test MAE
relative to the Naive benchmark.

However, the daily model performs worse than Naive
under observation-weighted MASE.

Both selected models have test MASE above one.

Daily forecasting WAPE exceeds 100 percent.

The daily model exhibits aggregate overforecasting,
while the weekly model exhibits aggregate
underforecasting.

Test MAE exceeds validation MAE for both models.

These limitations are retained in the evaluation
rather than concealed through test-based model tuning.

Daily and weekly product counts represent different
forecasting populations and must not be interpreted
as distinct products when combined.

## 6. Model Persistence

Final models are stored locally in:

- models/forecasting/daily_model.joblib
- models/forecasting/weekly_model.joblib

Model artifacts include configuration metadata,
historical information, training scales and
model-specific parameters or smoothing states.

SHA-256 fingerprints are used to detect unexpected
artifact changes.

Joblib artifacts must only be loaded from trusted
local sources.

Generated model binaries are excluded from Git.

## 7. Product-Level Diagnostics

The diagnostics module evaluates:

- Product MAE and RMSE
- Product WAPE and MASE
- Forecast bias
- Demand sparsity
- Error contribution
- Performance relative to Naive
- Priority products by total absolute error

Exploratory bias thresholds are set at plus or minus
20 percent.

High relative error is defined as WAPE of at least
100 percent.

Percentage metrics with zero denominators are
reported as undefined.

Diagnostic thresholds are descriptive engineering
choices rather than optimized business policies.

Actual product-level results are available in
reports/forecasting/final_product_diagnostics.csv.

## 8. Forecast Uncertainty

The system estimates empirical prediction intervals
at nominal coverage levels of 80, 90 and 95 percent.

Absolute residuals are generated using temporary
training-only models evaluated on validation data.

Residual quantiles are calculated separately for
daily and weekly forecasting.

The lower interval bound is clipped at zero.

Frozen interval parameters are evaluated against
reserved test predictions without test-based
recalibration.

Actual empirical coverage, interval width and
interval scores are recorded in:

reports/forecasting/forecast_interval_test_metrics.csv

Coverage for zero-demand and positive-demand
observations is reported separately.

These intervals do not provide strict conformal
coverage guarantees because of temporal dependence,
validation-based model selection and model refitting.

## 9. Inference Interface

The reusable inference engine is implemented in:

src/forecasting/forecast_inference.py

The engine loads persisted forecasting artifacts
and calibrated interval parameters.

It supports:

- One-period forecasts
- Batch product forecasting
- Daily machine learning inference
- Weekly SES inference
- Prediction intervals
- Input validation
- Model metadata

Example usage:

```python
from src.forecasting.forecast_inference import (
    DemandForecastEngine,
    create_demo_input,
)

engine = DemandForecastEngine("D")

inputs = create_demo_input(engine).head(5)

predictions = engine.predict(inputs)

print(predictions)
```

This example reproduces historical first-test-period
forecasts.

It does not generate live forecasts for the current
calendar date.

## 10. Reproduction Commands

Run from the project root using the configured
Python virtual environment.

```cmd
python -m src.forecasting.model_selection
python -m src.forecasting.final_model_refit
python -m src.forecasting.final_test_evaluation
python -m src.forecasting.product_diagnostics
python -m src.forecasting.forecast_uncertainty
python -m src.forecasting.forecast_inference
```

These commands require the existing forecasting
datasets, dependencies and model comparison reports.

Refitting may regenerate model artifacts and their
associated fingerprints.

## 11. Automated Testing

```cmd
python -m pytest tests -q -W error
```

Synthetic unit tests are supplemented by dataset
validation, numerical reconciliation, artifact
fingerprints and historical inference checks.

## 12. Limitations

- Recorded sales are a proxy for demand.
- Stock availability and lost sales are unknown.
- Inventory balances and supplier lead times are absent.
- Unknown products are excluded from inference.
- The inference engine uses a frozen historical snapshot.
- Recursive multi-period forecasting is not implemented.
- Prediction intervals are pooled within each frequency.
- Prediction intervals are not guaranteed service levels.
- Test results must not be used for further model tuning.

## 13. Future Integration

The forecasting interface provides a foundation for:

- Inventory intelligence
- Scenario-based safety stock estimation
- Reorder point calculations
- FastAPI integration
- Model monitoring
- Business intelligence dashboards

These are subsequent development objectives and
are not claimed as completed forecasting features.
