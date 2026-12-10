# Final Customer Churn Model Card

## Model details

| Property | Value |
| --- | --- |
| Model family | RandomForest |
| Candidate | Candidate_010 |
| Feature group | AllFeatures |
| Number of features | 20 |
| Weighting | Unweighted |
| Calibration | Sigmoid |
| Threshold | 0.34 |
| Observation window | 180 days |
| Prediction horizon | 90 days |
| Test customers | 2772 |
| Actual churners | 1089 |

## Intended use

Historical retail customer risk scoring, retention campaign
prioritization and business intelligence research.

## Out-of-scope use

The model should not be treated as proof of permanent churn,
used for causal claims, or deployed without contemporary
validation and appropriate operational controls.

## Training and calibration

The base classifier was fitted using the training snapshot.

Calibration was selected using cross-fitted validation
predictions. The final calibrator was fitted using the
validation snapshot when applicable.

The operating threshold was selected before test evaluation.

## Reserved temporal test performance

| Metric | ReservedTest |
| --- | --- |
| ROC_AUC | 0.735955 |
| AveragePrecision | 0.598751 |
| Accuracy | 0.581169 |
| BalancedAccuracy | 0.644061 |
| Precision | 0.482971 |
| Recall | 0.937557 |
| F1 | 0.637527 |
| BrierScore | 0.233949 |
| LogLoss | 0.662787 |
| ExpectedCalibrationError | 0.180150 |

## Explainability

- Method: model-agnostic permutation SHAP.
- Explained output: raw classifier probability.
- Leading feature: MaxPurchaseInterval

## Integrity

- Model retrained during test: No
- Threshold changed during test: No
- Selection locked: Yes
- Evaluation completed: Yes

Model SHA-256:

`557656df2d519e3fb0ab75ec25c19ef34fa1c67d8a49e9d5e73b937162c10f34`

## Risks and limitations

Performance may change with customer behavior, seasonality,
class prevalence and retail operating conditions.

Calibration and classification thresholds require monitoring
before operational deployment.

No randomized retention intervention, live monitoring or
production effectiveness assessment has been completed.

## Status

Research and portfolio model. Offline temporal evaluation
completed. Production deployment remains pending.
