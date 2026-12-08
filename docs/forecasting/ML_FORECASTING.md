# Machine Learning Demand Forecasting

## 1. Overview

The machine learning forecasting module extends the Intelligent Retail AI Platform's baseline and statistical forecasting capabilities using supervised regression.

The implementation evaluates global forecasting models across daily and weekly retail demand datasets.

## 2. Objectives

- Predict recorded merchandise sales quantities.
- Compare machine learning and traditional forecasting techniques.
- Maintain chronological evaluation.
- Prevent temporal leakage.
- Support reproducible model comparison.
- Establish a foundation for inventory intelligence.

## 3. Data Source

The implementation reuses the validated retail demand datasets generated from the Online Retail II dataset.

The underlying cleaned dataset contains 1,007,913 transaction records.

Administrative and non-merchandise stock codes are excluded from demand preparation using documented classification rules.

Recorded sales quantities are used as a proxy for demand. Inventory availability and lost sales are not directly observed.

## 4. Forecasting Frequencies

| Frequency | Target |
|---|---|
| Daily | Product-level daily quantity |
| Weekly | Product-level weekly quantity |

Daily and weekly models are evaluated independently.

## 5. Chronological Evaluation

Training observations precede 11 April 2011.

Validation observations begin on 11 April 2011 and precede 1 August 2011.

The reserved test partition begins on 1 August 2011.

The current forecasting experiments use training and validation partitions only.

Model selection is based on validation performance. Final test evaluation is deferred.

## 6. Feature Engineering

Each forecasting frequency uses 29 numerical features derived from:

- Historical demand lags.
- Rolling demand statistics.
- Historical nonzero-demand rates.
- Calendar information.
- Expanding historical demand summaries.

Target-derived features use observations available before the forecast period.

Raw product identifiers are not included as numerical predictors.

## 7. Machine Learning Models

| Model family | Configurations per frequency |
|---|---:|
| Ridge Regression | 5 |
| Random Forest Regression | 3 |
| XGBoost Regression | 3 |
| LightGBM Regression | 3 |

The experiment design contains 28 machine learning configurations across both frequencies.

Ridge Regression uses training-fitted feature scaling.

Tree-based models operate on unscaled numerical features.

## 8. Traditional Forecasting References

The machine learning experiments are compared against:

- Naive forecasting.
- Seasonal naive forecasting.
- Moving average forecasting.
- Simple exponential smoothing.
- Croston forecasting.
- Syntetos-Boylan Approximation.

Seasonal naive forecasting is evaluated at the daily frequency only.

## 9. Evaluation Metrics

The evaluation framework includes:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Weighted Absolute Percentage Error (WAPE).
- Mean Absolute Scaled Error (MASE).
- Forecast bias.
- Percentage forecast bias.
- MASE coverage.

Validation MAE is the primary model-ranking metric.

RMSE is used as the secondary tie-breaker.

Negative machine learning predictions are clipped to zero before final evaluation.

## 10. Consolidated Experiment Design

| Component | Planned configurations |
|---|---:|
| Baseline and statistical forecasting | 31 |
| Machine learning forecasting | 28 |
| Total | 59 |

The consolidated experiment design produces 118 training and validation evaluation records.

Actual performance values are maintained in generated CSV reports rather than hardcoded in this documentation.

## 11. Implementation Structure

| Module | Responsibility |
|---|---|
| ml_utils.py | Shared machine learning forecasting utilities |
| ridge_forecast.py | Regularized linear regression |
| random_forest_forecast.py | Random forest regression |
| xgboost_forecast.py | Gradient-boosted regression |
| lightgbm_forecast.py | Leaf-wise gradient boosting |
| ml_model_comparison.py | Consolidated evaluation and visualization |

## 12. Model Diagnostics

The implementation supports model-family comparisons, validation rankings, training-validation error gaps and improvement over naive forecasting.

Tree-based feature importance and boosting learning curves provide additional diagnostic information where implemented.

Feature importance does not establish causality.

## 13. Leakage Prevention

The evaluation strategy uses chronological partitions and training-only model fitting.

Training-only scaling is applied where required.

Earlier observed demand may be used when generating subsequent one-step forecasts.

The evaluation represents rolling one-step forecasting rather than fixed-origin multi-step forecasting.

## 14. Reproducibility

The implementation uses controlled model configurations, fixed random seeds where applicable and bounded computational resources.

Exact training times and numerical results may depend on hardware and software versions.

## 15. Testing

Automated tests cover synthetic algorithm behaviour, metric calculations, model ranking, feature validation and evaluation API compatibility.

The LightGBM regression tests specifically exercise the tuple-based evaluation API required by the installed library version.

Runtime validation checks complement automated unit tests.

## 16. Results

The principal evaluation artifacts are:

- reports/forecasting/all_forecast_model_metrics.csv
- reports/forecasting/all_forecast_validation_ranking.csv
- reports/forecasting/all_forecast_leaders.csv
- reports/forecasting/all_forecast_family_leaders.csv
- reports/forecasting/all_forecast_source_leaders.csv
- reports/forecasting/all_forecast_generalization_gap.csv

The validation leaders must not be interpreted as independently tested production models.

## 17. Limitations

- Recorded sales are an imperfect proxy for unconstrained demand.
- New products without sufficient historical observations are excluded from the eligible forecasting cohort.
- Hyperparameter exploration is limited to predefined configurations.
- Aggregate cohort consistency does not independently prove exact observation-level identity.
- Training-validation gaps may reflect distribution changes as well as overfitting.
- Statistical significance of model differences has not been established.
- Final test evaluation and production model persistence remain pending.

## 18. Future Development

- Final model selection and persistence.
- Reserved temporal test evaluation.
- Product-level forecasting diagnostics.
- Forecast uncertainty estimation.
- Inventory intelligence.
- System integration and deployment.