
"""Generate final churn documentation from verified reports."""

import json
from pathlib import Path

import pandas as pd

from src.churn.final_model_selection import (
    load_final_model,
    calculate_sha256,
    MODEL_PATH,
    MANIFEST_PATH,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

DOC_DIR = PROJECT_ROOT / "docs" / "churn"

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "churn"
)


def read_report(filename):

    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def markdown_table(data):

    columns = list(data.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |",
    ]

    for row in data.itertuples(
        index=False,
        name=None,
    ):

        values = []

        for value in row:

            if pd.isna(value):
                values.append("N/A")

            elif isinstance(value, float):
                values.append(f"{value:.6f}")

            else:
                values.append(
                    str(value).replace("|", "/")
                )

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


def verify_integrity():

    artifact = load_final_model()

    selection = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    evaluation = json.loads(
        (
            REPORT_DIR
            / "final_churn_test_manifest.json"
        ).read_text(encoding="utf-8")
    )

    paths = {
        "ModelSHA256": MODEL_PATH,

        "SelectionManifestSHA256":
            MANIFEST_PATH,

        "TestDatasetSHA256":
            DATA_DIR / "test_dataset.parquet",

        "PredictionsSHA256":
            DATA_DIR
            / "final_churn_test_predictions.parquet",
    }

    for key, path in paths.items():

        if calculate_sha256(path) != evaluation[key]:
            raise ValueError(
                f"Integrity check failed: {key}"
            )

    assert evaluation["EvaluationCompleted"] is True

    assert evaluation["ModelRetrained"] is False

    assert evaluation["ThresholdChanged"] is False

    assert selection["SelectionLocked"] is True

    print("4/4 artifact fingerprints verified")

    return artifact, selection, evaluation


def generate_technical_documentation(
    artifact,
    metrics,
    comparison,
    risk_segments,
    dataset_summary,
):

    selected = metrics.loc[
        metrics["Model"].eq("LockedFinalModel")
    ].iloc[0]

    performance_columns = [
        "Model",
        "ROC_AUC",
        "AveragePrecision",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "BrierScore",
        "LogLoss",
        "ExpectedCalibrationError",
    ]

    content = f"""# Advanced Customer Churn Modelling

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
- Training cutoff: {artifact["TrainCutoff"]}
- Validation cutoff: {artifact["ValidationCutoff"]}
- Reserved test cutoff: {artifact["TestCutoff"]}
- Training customers: 2,831
- Validation customers: 3,349
- Available engineered features: 20

### Reserved test dataset

{markdown_table(dataset_summary)}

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

- Classifier: {artifact["ModelFamily"]}
- Candidate: {artifact["CandidateID"]}
- Weighting strategy: {artifact["Strategy"]}
- Feature group: {artifact["FeatureGroup"]}
- Selected features: {len(artifact["FeatureColumns"])}
- Calibration: {artifact["CalibrationMethod"]}
- Threshold policy: {artifact["ThresholdPolicy"]}
- Classification threshold: {artifact["Threshold"]}

### Hyperparameters

```json
{json.dumps(artifact["Parameters"], indent=4)}
```

### Selected features

{chr(10).join("- " + f for f in artifact["FeatureColumns"])}

## 5. Reserved test performance

{markdown_table(metrics[performance_columns])}

## 6. Final confusion matrix

| Actual class | Predicted returning | Predicted churn |
| --- | ---: | ---: |
| Returning | {int(selected["TN"])} | {int(selected["FP"])} |
| Churn | {int(selected["FN"])} | {int(selected["TP"])} |

## 7. Validation versus test

{markdown_table(comparison)}

Validation results were used during model development.
The reserved temporal test was evaluated after locking the
model, calibration method and threshold.

## 8. Customer risk segmentation

{markdown_table(risk_segments)}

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
"""

    path = DOC_DIR / "FINAL_CHURN_MODELLING.md"

    path.write_text(
        content,
        encoding="utf-8",
    )

    print("Created:", path.name)


def generate_model_card(
    artifact,
    selection,
    evaluation,
    metrics,
):

    final = metrics.loc[
        metrics["Model"].eq("LockedFinalModel")
    ].iloc[0]

    metric_names = [
        "ROC_AUC",
        "AveragePrecision",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "BrierScore",
        "LogLoss",
        "ExpectedCalibrationError",
    ]

    performance = pd.DataFrame({
        "Metric": metric_names,
        "ReservedTest": [
            final[name]
            for name in metric_names
        ],
    })

    content = f"""# Final Customer Churn Model Card

## Model details

| Property | Value |
| --- | --- |
| Model family | {artifact["ModelFamily"]} |
| Candidate | {artifact["CandidateID"]} |
| Feature group | {artifact["FeatureGroup"]} |
| Number of features | {len(artifact["FeatureColumns"])} |
| Weighting | {artifact["Strategy"]} |
| Calibration | {artifact["CalibrationMethod"]} |
| Threshold | {artifact["Threshold"]} |
| Observation window | 180 days |
| Prediction horizon | 90 days |
| Test customers | {evaluation["TestCustomers"]} |
| Actual churners | {evaluation["ActualChurners"]} |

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

{markdown_table(performance)}

## Explainability

- Method: model-agnostic permutation SHAP.
- Explained output: raw classifier probability.
- Leading feature: {selection.get("TopSHAPFeature", "Not recorded")}

## Integrity

- Model retrained during test: No
- Threshold changed during test: No
- Selection locked: Yes
- Evaluation completed: Yes

Model SHA-256:

`{evaluation["ModelSHA256"]}`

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
"""

    path = DOC_DIR / "FINAL_MODEL_CARD.md"

    path.write_text(
        content,
        encoding="utf-8",
    )

    print("Created:", path.name)


def generate_development_log():

    content = """# Advanced Churn Development Log

## Contributor

Raghu — analytics and machine learning development.

## Implementation scope

- Consolidated classifier evaluation.
- Hyperparameter tuning.
- Classification threshold optimization.
- Class imbalance experiments.
- Feature ablation analysis.
- Probability calibration.
- SHAP explainability.
- Final model selection and persistence.
- Reserved temporal test dataset construction.
- Final test evaluation and risk segmentation.
- Automated unit test implementation.
- Technical documentation and model card generation.

## Development principles

- Preserve existing temporal dataset boundaries.
- Exclude customer identifiers from model features.
- Select models using validation data.
- Lock the model before reserved test evaluation.
- Avoid test-driven threshold changes.
- Preserve individual contribution attribution.
- Record measured results rather than invented metrics.

## Collaboration

The churn implementation belongs to the analytics and
machine learning workstream.

The separate data engineering workstream is maintained
by Sneha. Its implementation history and contributions
should be documented independently.

## Verification

Final model configuration and performance are recorded
in the generated reports and final model card.

Automated test counts and coverage must be recorded from
actual test execution output.

## Remaining platform work

- Inventory intelligence and optimization.
- System integration.
- API development.
- Model monitoring and MLOps.
- Deployment and portfolio preparation.
"""

    path = DOC_DIR / "ADVANCED_DEVELOPMENT_LOG.md"

    path.write_text(
        content,
        encoding="utf-8",
    )

    print("Created:", path.name)


def main():

    print("=" * 70)
    print("FINAL CHURN DOCUMENTATION GENERATOR")
    print("=" * 70)

    artifact, selection, evaluation = verify_integrity()

    metrics = read_report(
        "final_churn_test_metrics.csv"
    )

    comparison = read_report(
        "final_churn_validation_test_comparison.csv"
    )

    risk_segments = read_report(
        "final_churn_test_risk_segments.csv"
    )

    dataset_summary = read_report(
        "final_churn_test_dataset_summary.csv"
    )

    checks = read_report(
        "final_churn_test_evaluation_validation.csv"
    )

    if not checks["Status"].eq("PASSED").all():
        raise AssertionError(
            "Evaluation validation failed."
        )

    DOC_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    generate_technical_documentation(
        artifact,
        metrics,
        comparison,
        risk_segments,
        dataset_summary,
    )

    generate_model_card(
        artifact,
        selection,
        evaluation,
        metrics,
    )

    generate_development_log()

    print("\nFINAL MODEL PERFORMANCE")

    print(
        metrics[
            [
                "Model",
                "ROC_AUC",
                "AveragePrecision",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "BrierScore",
            ]
        ].round(6).to_string(index=False)
    )

    print("\nEvaluation checks passed:", len(checks))

    print("Documentation files generated: 3")

    print("Model retrained: NO")

    print("FINAL CHURN DOCUMENTATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
