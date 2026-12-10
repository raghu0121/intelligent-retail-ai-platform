# Advanced Customer Churn Modelling

## 1. Project overview

The customer churn module is part of the Intelligent Retail
AI Platform.

It estimates the probability that an eligible retail customer
will make no recorded purchase during the next 90 days.

The target represents purchase inactivity rather than
confirmed permanent customer loss.

## 2. Temporal dataset design

- Observation window: 180 days
- Prediction horizon: 90 days
- Training cutoff: 2010-09-01
- Validation cutoff: 2011-03-01
- Reserved test cutoff: 2011-09-01
- Training customers: 2,831
- Validation customers: 3,349
- Available engineered features: 20

### Reserved test dataset

| Dataset | CutoffDate | ObservationDays | PredictionDays | Customers | Features | ChurnedCustomers | ReturningCustomers | ChurnRatePct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ReservedTest | 2011-09-01 | 180 | 90 | 2772 | 20 | 1089 | 1683 | 39.285714 |

## 3. Advanced modelling workflow

1. Consolidated comparison of seven original classifiers.
2. Hyperparameter tuning across five classifier families.
3. Classification threshold optimization.
4. Class imbalance and sample-weight experiments.
5. RFM and behavioral feature ablation.
6. Cross-fitted validation probability calibration.
7. Model-agnostic permutation SHAP explanations.
8. Final model selection and artifact persistence.
9. Reserved temporal test evaluation.

## 4. Final model configuration

- Classifier: RandomForest
- Candidate: Candidate_010
- Weighting strategy: Unweighted
- Feature group: AllFeatures
- Selected features: 20
- Calibration: Sigmoid
- Threshold policy: MaximumF1
- Classification threshold: 0.34

### Hyperparameters

```json
{
    "max_depth": 4,
    "min_samples_leaf": 20,
    "n_estimators": 300
}
```

### Selected features

- Recency
- Frequency
- Monetary
- AverageOrderValue
- CustomerTenure
- TotalQuantity
- UniqueProducts
- PurchaseDays
- AveragePurchaseInterval
- PurchaseIntervalStd
- MaxPurchaseInterval
- HasRepeatPurchaseDays
- AverageBasketSize
- OrderValueStd
- Recent30DayOrders
- Recent60DayOrders
- Recent30DayRevenue
- Recent60DayRevenue
- RevenueMomentum
- OrderMomentum

## 5. Reserved test performance

| Model | ROC_AUC | AveragePrecision | Accuracy | BalancedAccuracy | Precision | Recall | F1 | BrierScore | LogLoss | ExpectedCalibrationError |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TrainingPriorDummy | 0.500000 | 0.392857 | 0.607143 | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.238666 | 0.670317 | 0.012073 |
| RawClassifier | 0.735955 | 0.598751 | 0.674603 | 0.654567 | 0.590338 | 0.561065 | 0.575330 | 0.200153 | 0.580211 | 0.021361 |
| LockedFinalModel | 0.735955 | 0.598751 | 0.581169 | 0.644061 | 0.482971 | 0.937557 | 0.637527 | 0.233949 | 0.662787 | 0.180150 |

## 6. Final confusion matrix

| Actual class | Predicted returning | Predicted churn |
| --- | ---: | ---: |
| Returning | 590 | 1093 |
| Churn | 68 | 1021 |

## 7. Validation versus test

| Metric | Validation | Test | AbsoluteChange | PreferredDirection |
| --- | --- | --- | --- | --- |
| ROC_AUC | 0.752951 | 0.735955 | -0.016997 | Higher |
| AveragePrecision | 0.771485 | 0.598751 | -0.172735 | Higher |
| BrierScore | 0.193190 | 0.233949 | 0.040759 | Lower |
| LogLoss | 0.569793 | 0.662787 | 0.092993 | Lower |
| F1 | 0.785588 | 0.637527 | -0.148061 | Higher |

Validation results were used during model development.
The reserved temporal test was evaluated after locking the
model, calibration method and threshold.

## 8. Customer risk segmentation

| RiskSegment | Customers | ActualChurners | MeanPredictedProbability | PredictedChurners | ObservedChurnRate | PopulationSharePct |
| --- | --- | --- | --- | --- | --- | --- |
| Low | 458 | 33 | 0.178028 | 0 | 0.072052 | 16.522367 |
| Moderate | 473 | 116 | 0.372974 | 273 | 0.245243 | 17.063492 |
| High | 860 | 359 | 0.635067 | 860 | 0.417442 | 31.024531 |
| VeryHigh | 981 | 581 | 0.799455 | 981 | 0.592253 | 35.389610 |

The probability bands are illustrative risk categories.
They are not optimized intervention policies.

## 9. Explainability

Permutation SHAP was used to estimate feature contributions
to raw classifier probabilities.

SHAP values describe model behavior, not causal effects.

## 10. Reproducibility

The final model, selection manifest, reserved test dataset
and prediction dataset are verified using SHA-256 fingerprints.

The final evaluation does not retrain the classifier or
change its threshold.

Customer-level datasets and serialized model artifacts are
stored locally and excluded from version control.

## 11. Limitations

- Historical retail data may not represent current behavior.
- Churn is a 90-day purchase inactivity proxy.
- Customers without identifiers cannot be scored.
- Customers may appear in multiple temporal snapshots.
- Validation was reused for multiple modelling decisions.
- Calibration may deteriorate under population drift.
- The final candidate search was limited to surviving
  family-level finalists.
- Retention campaign effectiveness has not been measured.
- The model has not been validated in a live deployment.
