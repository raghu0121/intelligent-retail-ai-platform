# Customer Churn Logistic Regression - Model Card

## Model Information
- Developer: Raghu
- Version: 0.1.0
- Framework: Scikit-learn 1.9.1
- Status: Experimental baseline
- Observation window: 180 days
- Prediction horizon: 90 days
- Classification threshold: 0.50
- Input features: 20

## Dataset
- Training snapshots: 2831
- Validation snapshots: 3349
- Final test evaluation: Pending

## Validation Performance
- Accuracy: 61.06%
- Balanced accuracy: 63.81%
- Precision: 77.37%
- Recall: 45.99%
- F1-score: 0.5769
- ROC-AUC: 0.7477
- Average precision: 0.7632
- Brier score: 0.2377

## Confusion Matrix
- True negatives: 1156
- False positives: 260
- False negatives: 1044
- True positives: 889

## Intended Use
Predict purchasing inactivity for exploratory customer retention analysis.

## Limitations
- Churn represents purchasing inactivity, not permanent customer loss.
- The model misses 54.01% of observed churners.
- Threshold optimization and calibration remain pending.
- Feature correlations may affect coefficient stability.
- Production deployment requires further validation.

## Verification
- 64 temporal validation checks passed.
- 20 model integrity checks passed.
- 53 automated tests passed.
- Model serialization verified.
