
"""Evaluate the locked churn model on the reserved temporal test."""

import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)

from src.churn.final_model_selection import (
    MODEL_PATH,
    MANIFEST_PATH,
    load_final_model,
    predict_churn,
    calculate_sha256,
)

from src.churn.test_dataset_builder import TEST_PATH

from src.churn.hyperparameter_tuning import (
    REPORT_DIR,
    identify_target,
    load_datasets,
    prepare_inputs,
    evaluate_probabilities,
)

from src.churn.probability_calibration import (
    calculate_calibration_metrics,
)

from src.churn.threshold_optimization import save_figure

FIGURE_DIR = REPORT_DIR / "figures"

EXPECTED_TEST_ROWS = 2772

EXPECTED_CHURNERS = 1089

EXPECTED_RETURNING = 1683

FINAL_MODEL = "LockedFinalModel"

RAW_MODEL = "RawClassifier"

DUMMY_MODEL = "TrainingPriorDummy"

EVALUATION_MANIFEST = (
    REPORT_DIR / "final_churn_test_manifest.json"
)

def load_test_inputs(artifact):

    train, validation = load_datasets()

    test = pd.read_parquet(TEST_PATH)

    if list(test.columns) != list(train.columns):
        raise ValueError("Test schema mismatch.")

    if list(test.columns) != list(validation.columns):
        raise ValueError("Validation schema mismatch.")

    target = identify_target(test.columns)

    actual = test[target].to_numpy(dtype=int)

    if len(test) != EXPECTED_TEST_ROWS:
        raise ValueError("Unexpected test population.")

    if set(actual) != {0, 1}:
        raise ValueError("Invalid test labels.")

    if actual.sum() != EXPECTED_CHURNERS:
        raise ValueError("Unexpected churn count.")

    if (actual == 0).sum() != EXPECTED_RETURNING:
        raise ValueError("Unexpected returning count.")

    if not test["Customer ID"].is_unique:
        raise ValueError("Duplicate test customers.")

    if not pd.to_datetime(test["CutoffDate"]).eq(
        pd.Timestamp(artifact["TestCutoff"])
    ).all():
        raise ValueError("Incorrect test cutoff.")

    if test.isna().any().any():
        raise ValueError("Missing test values.")

    if not set(artifact["FeatureColumns"]).issubset(
        test.columns
    ):
        raise ValueError("Missing selected features.")

    return train, validation, test, actual

def evaluate_configuration(
    name,
    actual,
    probability,
    threshold,
):

    probability = np.asarray(
        probability,
        dtype=np.float64,
    )

    if not np.isfinite(probability).all():
        raise ValueError("Nonfinite probabilities.")

    if not np.all(
        (probability >= 0)
        & (probability <= 1)
    ):
        raise ValueError("Invalid probabilities.")

    predicted = (
        probability >= threshold
    ).astype(int)

    metrics = evaluate_probabilities(
        actual,
        probability,
        threshold=threshold,
    )

    calibration, _ = calculate_calibration_metrics(
        actual,
        probability,
    )

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    ).ravel()

    return {
        "Model": name,
        "Dataset": "ReservedTest",
        "Customers": len(actual),
        "Threshold": threshold,
        **metrics,
        "LogLoss": calibration["LogLoss"],
        "ExpectedCalibrationError": (
            calibration["ExpectedCalibrationError"]
        ),
        "MeanPredictedProbability": probability.mean(),
        "ObservedChurnRate": actual.mean(),
        "CalibrationBias": (
            probability.mean() - actual.mean()
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Specificity": tn / (tn + fp),
        "PredictedChurners": int(predicted.sum()),
        "PredictedChurnRate": predicted.mean(),
    }

def evaluate_models(
    artifact,
    train,
    test,
    actual,
):

    target = identify_target(train.columns)

    prior = float(train[target].mean())

    dummy_probability = np.full(
        len(test),
        prior,
        dtype=np.float64,
    )

    inference = predict_churn(
        artifact,
        test,
    )

    raw_probability = inference[
        "RawChurnProbability"
    ].to_numpy()

    final_probability = inference[
        "ChurnProbability"
    ].to_numpy()

    probabilities = {
        DUMMY_MODEL: dummy_probability,
        RAW_MODEL: raw_probability,
        FINAL_MODEL: final_probability,
    }

    thresholds = {
        DUMMY_MODEL: 0.5,
        RAW_MODEL: 0.5,
        FINAL_MODEL: float(artifact["Threshold"]),
    }

    records = []

    for name, probability in probabilities.items():

        records.append(
            evaluate_configuration(
                name,
                actual,
                probability,
                thresholds[name],
            )
        )

    metrics = pd.DataFrame(records)

    predictions = test[
        ["Customer ID", "CutoffDate"]
    ].copy()

    predictions["ActualChurn"] = actual

    predictions["DummyProbability"] = (
        dummy_probability
    )

    for column in inference.columns:

        predictions[column] = inference[
            column
        ].to_numpy()

    predictions["PredictionOutcome"] = np.select(
        [
            (actual == 1)
            & (predictions["PredictedChurn"] == 1),

            (actual == 0)
            & (predictions["PredictedChurn"] == 0),

            (actual == 0)
            & (predictions["PredictedChurn"] == 1),

            (actual == 1)
            & (predictions["PredictedChurn"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="Unknown",
    )

    return (
        metrics,
        predictions,
        probabilities,
        thresholds,
    )

def compare_validation_and_test(
    manifest,
    metrics,
):

    final = metrics.loc[
        metrics["Model"].eq(FINAL_MODEL)
    ].iloc[0]

    validation = manifest["SelectionMetrics"]

    metric_pairs = {
        "ROC_AUC": "ROC_AUC",
        "AveragePrecision": "AveragePrecision",
        "BrierScore": "BrierScore",
        "LogLoss": "LogLoss",
        "OptimizedF1": "F1",
    }

    records = []

    for validation_name, test_name in (
        metric_pairs.items()
    ):

        validation_value = float(
            validation[validation_name]
        )

        test_value = float(
            final[test_name]
        )

        records.append({
            "Metric": test_name,
            "Validation": validation_value,
            "Test": test_value,
            "AbsoluteChange": (
                test_value - validation_value
            ),
            "PreferredDirection": (
                "Lower"
                if test_name in [
                    "BrierScore",
                    "LogLoss",
                ]
                else "Higher"
            ),
        })

    return pd.DataFrame(records)

def compare_with_dummy(metrics):

    dummy = metrics.loc[
        metrics["Model"].eq(DUMMY_MODEL)
    ].iloc[0]

    final = metrics.loc[
        metrics["Model"].eq(FINAL_MODEL)
    ].iloc[0]

    records = []

    for metric in [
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
    ]:

        baseline = float(dummy[metric])

        selected = float(final[metric])

        lower_is_better = metric in [
            "BrierScore",
            "LogLoss",
            "ExpectedCalibrationError",
        ]

        improvement = (
            baseline - selected
            if lower_is_better
            else selected - baseline
        )

        records.append({
            "Metric": metric,
            "Dummy": baseline,
            "FinalModel": selected,
            "Improvement": improvement,
            "FinalModelBetter": improvement > 0,
        })

    return pd.DataFrame(records)

def create_reliability_report(
    actual,
    probabilities,
):

    records = []

    edges = np.linspace(0, 1, 11)

    for name, probability in probabilities.items():

        bins = np.clip(
            np.digitize(probability, edges) - 1,
            0,
            9,
        )

        for index in range(10):

            mask = bins == index

            if not mask.any():
                continue

            records.append({
                "Model": name,
                "Bin": index + 1,
                "LowerBound": edges[index],
                "UpperBound": edges[index + 1],
                "Customers": int(mask.sum()),
                "MeanProbability": (
                    probability[mask].mean()
                ),
                "ObservedChurnRate": (
                    actual[mask].mean()
                ),
            })

    return pd.DataFrame(records)

def create_risk_segments(predictions):

    data = predictions.copy()

    data["RiskSegment"] = pd.cut(
        data["ChurnProbability"],
        bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=[
            "Low",
            "Moderate",
            "High",
            "VeryHigh",
        ],
        include_lowest=True,
    )

    summary = data.groupby(
        "RiskSegment",
        observed=False,
        as_index=False,
    ).agg(
        Customers=("ActualChurn", "size"),
        ActualChurners=("ActualChurn", "sum"),
        MeanPredictedProbability=(
            "ChurnProbability",
            "mean",
        ),
        PredictedChurners=("PredictedChurn", "sum"),
    )

    summary["ObservedChurnRate"] = (
        summary["ActualChurners"]
        / summary["Customers"].replace(0, np.nan)
    )

    summary["PopulationSharePct"] = (
        summary["Customers"] / len(data) * 100
    )

    return summary

def create_visualizations(
    actual,
    metrics,
    probabilities,
    thresholds,
    reliability,
    comparison,
    risk_segments,
):

    records = []

    # 1. ROC curves

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, probability in probabilities.items():

        fpr, tpr, _ = roc_curve(
            actual,
            probability,
        )

        auc = metrics.loc[
            metrics["Model"].eq(name),
            "ROC_AUC",
        ].iloc[0]

        ax.plot(
            fpr,
            tpr,
            label=f"{name} ({auc:.3f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Reserved Test: ROC Curves",
    )

    ax.legend()

    records.append(
        save_figure(fig, "final_churn_test_roc.png")
    )

    # 2. Precision-recall curves

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, probability in probabilities.items():

        precision, recall, _ = (
            precision_recall_curve(
                actual,
                probability,
            )
        )

        ax.plot(
            recall,
            precision,
            label=name,
        )

    ax.axhline(
        actual.mean(),
        linestyle="--",
        color="gray",
        label="Test prevalence",
    )

    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Reserved Test: Precision-Recall Curves",
    )

    ax.legend()

    records.append(
        save_figure(
            fig,
            "final_churn_test_precision_recall.png",
        )
    )

    # 3. Confusion matrices

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    for ax, (name, probability) in zip(
        axes,
        probabilities.items(),
    ):

        predicted = (
            probability >= thresholds[name]
        ).astype(int)

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        )

        ConfusionMatrixDisplay(
            matrix,
            display_labels=["Returning", "Churn"],
        ).plot(
            ax=ax,
            colorbar=False,
            cmap="Blues",
        )

        ax.set_title(name)

    fig.tight_layout()

    records.append(
        save_figure(
            fig,
            "final_churn_test_confusion_matrices.png",
        )
    )

    # 4. Reliability diagram

    fig, ax = plt.subplots(figsize=(9, 7))

    for name, group in reliability.groupby("Model"):

        ax.plot(
            group["MeanProbability"],
            group["ObservedChurnRate"],
            marker="o",
            label=name,
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration",
    )

    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed churn rate",
        title="Reserved Test: Probability Calibration",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    ax.legend()

    records.append(
        save_figure(
            fig,
            "final_churn_test_calibration.png",
        )
    )

    # 5. Classification metric comparison

    columns = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    metrics.set_index("Model")[columns].T.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("Reserved Test: Classification Metrics")

    ax.set_ylabel("Score")

    ax.set_ylim(0, 1.05)

    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()

    records.append(
        save_figure(
            fig,
            "final_churn_test_classification_metrics.png",
        )
    )

    # 6. Validation versus test

    fig, ax = plt.subplots(figsize=(11, 7))

    comparison.set_index("Metric")[
        ["Validation", "Test"]
    ].plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("Validation versus Reserved Test")

    ax.set_ylabel("Metric value")

    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()

    records.append(
        save_figure(
            fig,
            "final_churn_validation_test_comparison.png",
        )
    )

    # 7. Probability distributions

    fig, ax = plt.subplots(figsize=(10, 7))

    probability = probabilities[FINAL_MODEL]

    ax.hist(
        probability[actual == 0],
        bins=np.linspace(0, 1, 21),
        alpha=0.6,
        label="Returning customers",
    )

    ax.hist(
        probability[actual == 1],
        bins=np.linspace(0, 1, 21),
        alpha=0.6,
        label="Churned customers",
    )

    ax.axvline(
        thresholds[FINAL_MODEL],
        linestyle="--",
        color="black",
        label="Locked threshold",
    )

    ax.set(
        xlabel="Predicted churn probability",
        ylabel="Customers",
        title="Reserved Test: Probability Distribution",
    )

    ax.legend()

    records.append(
        save_figure(
            fig,
            "final_churn_test_probability_distribution.png",
        )
    )

    # 8. Risk segment comparison

    fig, ax = plt.subplots(figsize=(10, 7))

    risk_segments.set_index("RiskSegment")[
        [
            "MeanPredictedProbability",
            "ObservedChurnRate",
        ]
    ].plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("Observed Churn by Predicted Risk Segment")

    ax.set_ylabel("Churn probability")

    ax.set_ylim(0, 1.05)

    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    records.append(
        save_figure(
            fig,
            "final_churn_test_risk_segments.png",
        )
    )

    # 9. Risk segment population

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        risk_segments["RiskSegment"].astype(str),
        risk_segments["Customers"],
    )

    ax.set(
        xlabel="Risk segment",
        ylabel="Customers",
        title="Reserved Test: Risk Segment Population",
    )

    records.append(
        save_figure(
            fig,
            "final_churn_test_risk_population.png",
        )
    )

    plt.close("all")

    return pd.DataFrame(records)

def validate_evaluation(
    artifact,
    actual,
    metrics,
    predictions,
    comparison,
    baseline,
    reliability,
    risk_segments,
    figures,
    model_hash,
    manifest_hash,
    test_hash,
):

    final = metrics.loc[
        metrics["Model"].eq(FINAL_MODEL)
    ].iloc[0]

    dummy = metrics.loc[
        metrics["Model"].eq(DUMMY_MODEL)
    ].iloc[0]

    checks = {
        "Three evaluation configurations":
            len(metrics) == 3,

        "Unique configuration names":
            metrics["Model"].is_unique,

        "Correct test population":
            len(predictions) == EXPECTED_TEST_ROWS,

        "Unique test customers":
            predictions["Customer ID"].is_unique,

        "Correct actual churn count":
            actual.sum() == EXPECTED_CHURNERS,

        "Correct actual returning count":
            (actual == 0).sum() == EXPECTED_RETURNING,

        "Valid raw probabilities":
            predictions["RawChurnProbability"]
            .between(0, 1).all(),

        "Valid calibrated probabilities":
            predictions["ChurnProbability"]
            .between(0, 1).all(),

        "Valid dummy probabilities":
            predictions["DummyProbability"]
            .between(0, 1).all(),

        "Binary predictions":
            set(predictions["PredictedChurn"])
            .issubset({0, 1}),

        "Locked threshold preserved":
            predictions["ClassificationThreshold"]
            .eq(artifact["Threshold"]).all(),

        "Correct classification decisions":
            np.array_equal(
                predictions["PredictedChurn"],
                (
                    predictions["ChurnProbability"]
                    >= artifact["Threshold"]
                ).astype(int),
            ),

        "Correct dummy ROC-AUC":
            np.isclose(dummy["ROC_AUC"], 0.5),

        "Correct dummy average precision":
            np.isclose(
                dummy["AveragePrecision"],
                actual.mean(),
            ),

        "Valid prediction outcomes":
            set(predictions["PredictionOutcome"])
            .issubset({"TP", "TN", "FP", "FN"}),

        "Five validation-test comparisons":
            len(comparison) == 5,

        "Ten dummy comparisons":
            len(baseline) == 10,

        "Four risk segments":
            len(risk_segments) == 4,

        "Complete risk segment population":
            risk_segments["Customers"].sum()
            == len(actual),

        "Complete risk segment churn count":
            risk_segments["ActualChurners"].sum()
            == actual.sum(),

        "Nine visualization records":
            len(figures) == 9,

        "All visualizations verified":
            figures["Status"].eq("PASSED").all(),

        "Model artifact unchanged":
            calculate_sha256(MODEL_PATH) == model_hash,

        "Selection manifest unchanged":
            calculate_sha256(MANIFEST_PATH)
            == manifest_hash,

        "Test dataset unchanged":
            calculate_sha256(TEST_PATH) == test_hash,

        "Finite evaluation metrics":
            np.isfinite(
                metrics.select_dtypes(
                    include="number"
                ).to_numpy()
            ).all(),
    }

    for row in metrics.itertuples(index=False):

        name = row.Model

        checks[f"{name}: confusion matrix total"] = (
            row.TN + row.FP + row.FN + row.TP
            == len(actual)
        )

        checks[f"{name}: actual positive total"] = (
            row.TP + row.FN == actual.sum()
        )

        checks[f"{name}: actual negative total"] = (
            row.TN + row.FP == (actual == 0).sum()
        )

        checks[f"{name}: predicted positive total"] = (
            row.TP + row.FP
            == row.PredictedChurners
        )

        checks[f"{name}: accuracy reproduced"] = (
            np.isclose(
                row.Accuracy,
                (row.TP + row.TN) / len(actual),
            )
        )

        checks[f"{name}: complete calibration bins"] = (
            reliability.loc[
                reliability["Model"].eq(name),
                "Customers",
            ].sum() == len(actual)
        )

    for outcome in ["TP", "TN", "FP", "FN"]:

        checks[f"Final model: {outcome} reproduced"] = (
            predictions["PredictionOutcome"]
            .eq(outcome).sum()
            == final[outcome]
        )

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
            "Check": name,
            "Status": status,
        })

        if not passed:
            raise AssertionError(name)

    return pd.DataFrame(records)

def main():

    started = perf_counter()

    print("=" * 70)
    print("FINAL RESERVED CUSTOMER CHURN TEST EVALUATION")
    print("=" * 70)

    if EVALUATION_MANIFEST.exists():

        raise FileExistsError(
            "Final test evaluation already recorded. "
            "Do not replace the original evaluation."
        )

    model_hash = calculate_sha256(MODEL_PATH)

    manifest_hash = calculate_sha256(MANIFEST_PATH)

    test_hash = calculate_sha256(TEST_PATH)

    artifact = load_final_model()

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    if manifest["SelectionLocked"] is not True:
        raise ValueError("Model selection is not locked.")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation, test, actual = load_test_inputs(
        artifact
    )

    print("Selected model:", artifact["ModelFamily"])
    print("Calibration:", artifact["CalibrationMethod"])
    print("Locked threshold:", artifact["Threshold"])
    print("Test customers:", len(test))

    (
        metrics,
        predictions,
        probabilities,
        thresholds,
    ) = evaluate_models(
        artifact,
        train,
        test,
        actual,
    )

    comparison = compare_validation_and_test(
        manifest,
        metrics,
    )

    baseline = compare_with_dummy(metrics)

    reliability = create_reliability_report(
        actual,
        probabilities,
    )

    risk_segments = create_risk_segments(
        predictions
    )

    figures = create_visualizations(
        actual,
        metrics,
        probabilities,
        thresholds,
        reliability,
        comparison,
        risk_segments,
    )

    checks = validate_evaluation(
        artifact,
        actual,
        metrics,
        predictions,
        comparison,
        baseline,
        reliability,
        risk_segments,
        figures,
        model_hash,
        manifest_hash,
        test_hash,
    )

    prediction_path = (
        TEST_PATH.parent
        / "final_churn_test_predictions.parquet"
    )

    temporary_path = prediction_path.with_suffix(
        ".parquet.tmp"
    )

    predictions.to_parquet(
        temporary_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    pd.testing.assert_frame_equal(
        predictions.reset_index(drop=True),
        pd.read_parquet(temporary_path),
    )

    temporary_path.replace(prediction_path)

    reports = {
        "final_churn_test_metrics.csv":
            metrics,

        "final_churn_validation_test_comparison.csv":
            comparison,

        "final_churn_dummy_comparison.csv":
            baseline,

        "final_churn_test_reliability.csv":
            reliability,

        "final_churn_test_risk_segments.csv":
            risk_segments,

        "final_churn_test_evaluation_validation.csv":
            checks,

        "final_churn_test_figure_validation.csv":
            figures,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    evaluation_manifest = {
        "ModelFamily": artifact["ModelFamily"],
        "CandidateID": artifact["CandidateID"],
        "CalibrationMethod": artifact["CalibrationMethod"],
        "Threshold": artifact["Threshold"],
        "TestCutoff": artifact["TestCutoff"],
        "TestCustomers": len(test),
        "ActualChurners": int(actual.sum()),
        "ModelSHA256": model_hash,
        "SelectionManifestSHA256": manifest_hash,
        "TestDatasetSHA256": test_hash,
        "PredictionsSHA256": calculate_sha256(
            prediction_path
        ),
        "ModelRetrained": False,
        "ThresholdChanged": False,
        "TestDatasetAccessed": True,
        "EvaluationCompleted": True,
    }

    EVALUATION_MANIFEST.write_text(
        json.dumps(
            evaluation_manifest,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nFINAL TEST PERFORMANCE")

    columns = [
        "Model",
        "ROC_AUC",
        "AveragePrecision",
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "BrierScore",
    ]

    print(
        metrics[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nVALIDATION VERSUS TEST")

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\nFINAL MODEL CONFUSION MATRIX")

    final = metrics.loc[
        metrics["Model"].eq(FINAL_MODEL)
    ].iloc[0]

    print("True negatives:", int(final["TN"]))
    print("False positives:", int(final["FP"]))
    print("False negatives:", int(final["FN"]))
    print("True positives:", int(final["TP"]))

    print("\nRISK SEGMENTS")

    print(
        risk_segments.round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Test customers evaluated:", len(test))
    print("Configurations evaluated:", len(metrics))
    print("Validation checks passed:", len(checks))
    print("CSV reports generated:", len(reports))
    print("Figures verified:", len(figures))
    print("JSON manifests generated: 1")
    print("Prediction Parquet files generated: 1")
    print("Prediction round-trip: PASSED")
    print("Model retrained: NO")
    print("Threshold changed: NO")
    print("Model fingerprint unchanged: YES")

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("FINAL CHURN TEST EVALUATION COMPLETED")

    print("=" * 70)

if __name__ == "__main__":
    main()