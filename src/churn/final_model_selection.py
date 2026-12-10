
"""Select, lock and persist the final customer churn model."""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.churn.hyperparameter_tuning import (
    REPORT_DIR,
    load_datasets,
    prepare_inputs,
    evaluate_probabilities,
)

from src.churn.class_imbalance import (
    fit_weighted_model,
)

from src.churn.feature_ablation import (
    FEATURE_GROUP_PATH,
    validate_feature_groups,
)

from src.churn.probability_calibration import (
    fit_calibrator,
    apply_calibrator,
    cross_fit_calibration,
    calculate_calibration_metrics,
)

from src.churn.threshold_optimization import (
    sweep_thresholds,
    select_operating_thresholds,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "churn"

MODEL_PATH = MODEL_DIR / "final_churn_model.joblib"

MANIFEST_PATH = REPORT_DIR / "final_churn_model_manifest.json"

LEADERS_PATH = (
    REPORT_DIR / "churn_calibration_family_leaders.csv"
)

SHAP_PATH = (
    REPORT_DIR / "churn_shap_model_summary.csv"
)

THRESHOLD_POLICY = "MaximumF1"

TRAIN_CUTOFF = "2010-09-01"

VALIDATION_CUTOFF = "2011-03-01"

TEST_CUTOFF = "2011-09-01"


# ==========================================================
# FILE INTEGRITY
# ==========================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# ==========================================================
# MODEL SELECTION
# ==========================================================

def rank_final_candidates(candidates):

    required = {
        "ModelFamily",
        "CandidateID",
        "Parameters",
        "Strategy",
        "FeatureGroup",
        "CalibrationMethod",
        "Features",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "Validation_LogLoss",
        "OptimizedThreshold",
        "OptimizedF1",
    }

    missing = required - set(candidates.columns)

    if missing:

        raise ValueError(
            f"Missing candidate columns: {missing}"
        )

    if len(candidates) != 5:

        raise ValueError(
            "Expected five classifier family leaders."
        )

    if not candidates["ModelFamily"].is_unique:

        raise ValueError(
            "Duplicate classifier families."
        )

    metrics = [
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "Validation_LogLoss",
        "OptimizedThreshold",
        "OptimizedF1",
    ]

    if not np.isfinite(
        candidates[metrics].to_numpy()
    ).all():

        raise ValueError(
            "Nonfinite candidate metrics."
        )

    ranking = candidates.sort_values(
        [
            "Validation_ROC_AUC",
            "Validation_AveragePrecision",
            "Validation_BrierScore",
            "Validation_LogLoss",
            "Features",
            "ModelFamily",
        ],
        ascending=[
            False,
            False,
            True,
            True,
            True,
            True,
        ],
    ).reset_index(drop=True)

    ranking["FinalRank"] = np.arange(
        1,
        len(ranking) + 1,
    )

    ranking["Selected"] = (
        ranking["FinalRank"].eq(1)
    )

    return ranking


# ==========================================================
# LOAD CONFIGURATIONS
# ==========================================================

def load_final_configuration(features):

    candidates = pd.read_csv(LEADERS_PATH)

    ranking = rank_final_candidates(
        candidates
    )

    groups = json.loads(
        FEATURE_GROUP_PATH.read_text(
            encoding="utf-8"
        )
    )

    validate_feature_groups(
        groups,
        features,
    )

    shap_summary = pd.read_csv(SHAP_PATH)

    if len(shap_summary) != 5:

        raise ValueError(
            "Expected five SHAP model summaries."
        )

    if not shap_summary["ModelFamily"].is_unique:

        raise ValueError(
            "Duplicate SHAP model families."
        )

    if set(shap_summary["ModelFamily"]) != set(
        ranking["ModelFamily"]
    ):

        raise ValueError(
            "SHAP and candidate families differ."
        )

    winner = ranking.iloc[0]

    columns = groups[
        winner["FeatureGroup"]
    ]

    if len(columns) != int(winner["Features"]):

        raise ValueError(
            "Selected feature count mismatch."
        )

    return ranking, winner, columns, shap_summary


# ==========================================================
# FINAL MODEL TRAINING
# ==========================================================

def train_final_model(
    winner,
    columns,
    X_train,
    X_validation,
    y_train,
    y_validation,
):

    family = winner["ModelFamily"]

    parameters = json.loads(
        winner["Parameters"]
    )

    strategy = winner["Strategy"]

    method = winner["CalibrationMethod"]

    print(
        f"Training selected classifier: {family}",
        flush=True,
    )

    model = fit_weighted_model(
        family,
        parameters,
        X_train[columns],
        y_train,
        strategy,
    )

    raw_probability = model.predict_proba(
        X_validation[columns]
    )[:, 1]

    raw_metrics = evaluate_probabilities(
        y_validation,
        raw_probability,
    )

    cross_fitted, folds = cross_fit_calibration(
        method,
        raw_probability,
        y_validation,
    )

    calibration_metrics, _ = (
        calculate_calibration_metrics(
            y_validation,
            cross_fitted,
        )
    )

    policies = select_operating_thresholds(
        sweep_thresholds(
            y_validation,
            cross_fitted,
        )
    )

    policy = policies.loc[
        policies["Policy"].eq(THRESHOLD_POLICY)
    ].iloc[0]

    threshold = float(
        policy["Threshold"]
    )

    # Fit the deployment calibrator using all validation
    # probabilities. The underlying classifier remains
    # trained exclusively on the training snapshot.

    calibrator = fit_calibrator(
        method,
        raw_probability,
        y_validation,
    )

    artifact = {
        "ArtifactVersion": "1.0",
        "ModelFamily": family,
        "CandidateID": winner["CandidateID"],
        "Parameters": parameters,
        "Strategy": strategy,
        "FeatureGroup": winner["FeatureGroup"],
        "FeatureColumns": list(columns),
        "CalibrationMethod": method,
        "ThresholdPolicy": THRESHOLD_POLICY,
        "Threshold": threshold,
        "Model": model,
        "Calibrator": calibrator,
        "TrainingRows": len(y_train),
        "CalibrationRows": (
            0 if method == "Uncalibrated"
            else len(y_validation)
        ),
        "TrainCutoff": TRAIN_CUTOFF,
        "ValidationCutoff": VALIDATION_CUTOFF,
        "TestCutoff": TEST_CUTOFF,
        "PredictionHorizonDays": 90,
        "ObservationWindowDays": 180,
    }

    return (
        artifact,
        raw_metrics,
        calibration_metrics,
        policy,
        folds,
    )


# ==========================================================
# REUSABLE PREDICTION INTERFACE
# ==========================================================

def predict_churn(artifact, data):

    if not isinstance(data, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if data.empty:

        raise ValueError(
            "Prediction input is empty."
        )

    if not data.columns.is_unique:

        raise ValueError(
            "Duplicate input columns."
        )

    columns = artifact["FeatureColumns"]

    missing = set(columns) - set(data.columns)

    if missing:

        raise ValueError(
            f"Missing prediction features: {missing}"
        )

    X = data[columns].astype(
        np.float64
    )

    if not np.isfinite(
        X.to_numpy()
    ).all():

        raise ValueError(
            "Missing or nonfinite feature values."
        )

    raw_probability = artifact[
        "Model"
    ].predict_proba(X)[:, 1]

    calibrated_probability = apply_calibrator(
        artifact["CalibrationMethod"],
        artifact["Calibrator"],
        raw_probability,
    )

    threshold = float(
        artifact["Threshold"]
    )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    predicted_churn = (
        calibrated_probability >= threshold
    ).astype(int)

    return pd.DataFrame({
        "RawChurnProbability": raw_probability,
        "ChurnProbability": calibrated_probability,
        "PredictedChurn": predicted_churn,
        "ClassificationThreshold": threshold,
    }, index=data.index)


# ==========================================================
# REPRODUCTION VALIDATION
# ==========================================================

def validate_reproduction(
    winner,
    raw_metrics,
    calibration_metrics,
    policy,
):

    records = []

    comparisons = []

    for metric in [
        "ROC_AUC",
        "AveragePrecision",
        "BrierScore",
    ]:

        comparisons.append((
            f"Raw_{metric}",
            float(
                winner[f"Raw_Validation_{metric}"]
            ),
            float(raw_metrics[metric]),
        ))

    for metric in [
        "ROC_AUC",
        "AveragePrecision",
        "BrierScore",
        "LogLoss",
        "ExpectedCalibrationError",
    ]:

        comparisons.append((
            f"Calibrated_{metric}",
            float(
                winner[f"Validation_{metric}"]
            ),
            float(calibration_metrics[metric]),
        ))

    comparisons.extend([
        (
            "OptimizedThreshold",
            float(winner["OptimizedThreshold"]),
            float(policy["Threshold"]),
        ),
        (
            "OptimizedF1",
            float(winner["OptimizedF1"]),
            float(policy["F1"]),
        ),
    ])

    for name, expected, reproduced in comparisons:

        passed = np.isclose(
            expected,
            reproduced,
            rtol=1e-6,
            atol=1e-8,
        )

        records.append({
            "Metric": name,
            "Expected": expected,
            "Reproduced": reproduced,
            "AbsoluteDifference": abs(
                expected - reproduced
            ),
            "Status": (
                "PASSED" if passed else "FAILED"
            ),
        })

        if not passed:

            raise AssertionError(
                f"Reproduction failed: {name}"
            )

    return pd.DataFrame(records)


# ==========================================================
# ARTIFACT PERSISTENCE
# ==========================================================

def save_model_artifact(artifact):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = MODEL_PATH.with_suffix(
        ".joblib.tmp"
    )

    joblib.dump(
        artifact,
        temporary_path,
        compress=3,
    )

    temporary_path.replace(
        MODEL_PATH
    )

    return calculate_sha256(
        MODEL_PATH
    )


def load_final_model(
    model_path=MODEL_PATH,
    manifest_path=MANIFEST_PATH,
):

    model_path = Path(model_path)

    manifest_path = Path(manifest_path)

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    actual_hash = calculate_sha256(
        model_path
    )

    if actual_hash != manifest["ModelSHA256"]:

        raise ValueError(
            "Model artifact fingerprint mismatch."
        )

    # Only load trusted locally generated joblib files.

    artifact = joblib.load(
        model_path
    )

    for key in [
        "ModelFamily",
        "CandidateID",
        "FeatureColumns",
        "CalibrationMethod",
        "Threshold",
        "ThresholdPolicy",
    ]:

        if artifact[key] != manifest[key]:

            raise ValueError(
                f"Manifest mismatch: {key}"
            )

    return artifact


# ==========================================================
# MANIFEST
# ==========================================================

def create_manifest(
    artifact,
    winner,
    shap_summary,
    model_hash,
):

    explanation = shap_summary.loc[
        shap_summary["ModelFamily"].eq(
            artifact["ModelFamily"]
        )
    ].iloc[0]

    manifest = {
        "ArtifactVersion": artifact["ArtifactVersion"],

        "ModelFamily": artifact["ModelFamily"],

        "CandidateID": artifact["CandidateID"],

        "Parameters": artifact["Parameters"],

        "Strategy": artifact["Strategy"],

        "FeatureGroup": artifact["FeatureGroup"],

        "FeatureColumns": artifact["FeatureColumns"],

        "FeatureCount": len(
            artifact["FeatureColumns"]
        ),

        "CalibrationMethod": (
            artifact["CalibrationMethod"]
        ),

        "ThresholdPolicy": (
            artifact["ThresholdPolicy"]
        ),

        "Threshold": artifact["Threshold"],

        "TrainingRows": artifact["TrainingRows"],

        "CalibrationRows": artifact["CalibrationRows"],

        "TrainCutoff": TRAIN_CUTOFF,

        "ValidationCutoff": VALIDATION_CUTOFF,

        "TestCutoff": TEST_CUTOFF,

        "ObservationWindowDays": 180,

        "PredictionHorizonDays": 90,

        "SelectionMetrics": {
            "ROC_AUC": float(
                winner["Validation_ROC_AUC"]
            ),

            "AveragePrecision": float(
                winner["Validation_AveragePrecision"]
            ),

            "BrierScore": float(
                winner["Validation_BrierScore"]
            ),

            "LogLoss": float(
                winner["Validation_LogLoss"]
            ),

            "OptimizedF1": float(
                winner["OptimizedF1"]
            ),
        },

        "TopSHAPFeature": str(
            explanation["TopFeature"]
        ),

        "SHAPExplainedOutput": (
            "UncalibratedProbability"
        ),

        "ModelPath": MODEL_PATH.relative_to(
            PROJECT_ROOT
        ).as_posix(),

        "ModelSHA256": model_hash,

        "SelectionSourceSHA256": (
            calculate_sha256(LEADERS_PATH)
        ),

        "FeatureGroupSourceSHA256": (
            calculate_sha256(FEATURE_GROUP_PATH)
        ),

        "SHAPSourceSHA256": (
            calculate_sha256(SHAP_PATH)
        ),

        "PythonVersion": platform.python_version(),

        "ScikitLearnVersion": sklearn.__version__,

        "NumPyVersion": np.__version__,

        "PandasVersion": pd.__version__,

        "JoblibVersion": joblib.__version__,

        "BaseModelTrainingPolicy": (
            "TrainingSnapshotOnly"
        ),

        "CalibrationTrainingPolicy": (
            "None"
            if artifact["CalibrationMethod"]
            == "Uncalibrated"
            else "FullValidationSnapshot"
        ),

        "SelectionEvaluationPolicy": (
            "CrossFittedValidationCalibration"
        ),

        "TestDatasetAccessed": False,

        "SelectionLocked": True,
    }

    return manifest


# ==========================================================
# ARTIFACT VALIDATION
# ==========================================================

def validate_final_artifact(
    artifact,
    restored,
    ranking,
    manifest,
    X_validation,
    reproduction,
):

    sample = X_validation.head(100).copy()

    before = predict_churn(
        artifact,
        sample,
    )

    after = predict_churn(
        restored,
        sample,
    )

    checks = {
        "Five final candidates":
            len(ranking) == 5,

        "Exactly one selected candidate":
            ranking["Selected"].sum() == 1,

        "Selected candidate ranked first":
            bool(ranking.iloc[0]["Selected"]),

        "Selected model has highest candidate ROC-AUC":
            np.isclose(
                ranking.iloc[0]["Validation_ROC_AUC"],
                ranking["Validation_ROC_AUC"].max(),
            ),

        "Valid feature count":
            len(artifact["FeatureColumns"])
            in [7, 13, 20],

        "Unique selected features":
            len(set(artifact["FeatureColumns"]))
            == len(artifact["FeatureColumns"]),

        "Valid calibration method":
            artifact["CalibrationMethod"]
            in ["Uncalibrated", "Sigmoid", "Isotonic"],

        "Valid threshold":
            0 <= artifact["Threshold"] <= 1,

        "Correct threshold policy":
            artifact["ThresholdPolicy"]
            == THRESHOLD_POLICY,

        "Correct training population":
            artifact["TrainingRows"] == 2831,

        "Correct calibration population":
            artifact["CalibrationRows"]
            == (
                0
                if artifact["CalibrationMethod"]
                == "Uncalibrated"
                else 3349
            ),

        "Ten reproduction checks":
            len(reproduction) == 10,

        "All reproduction checks passed":
            reproduction["Status"].eq("PASSED").all(),

        "Artifact exists":
            MODEL_PATH.is_file(),

        "Manifest exists":
            MANIFEST_PATH.is_file(),

        "Artifact fingerprint verified":
            calculate_sha256(MODEL_PATH)
            == manifest["ModelSHA256"],

        "Restored model family matches":
            artifact["ModelFamily"]
            == restored["ModelFamily"],

        "Restored feature order matches":
            artifact["FeatureColumns"]
            == restored["FeatureColumns"],

        "Restored threshold matches":
            artifact["Threshold"]
            == restored["Threshold"],

        "100 prediction rows":
            len(after) == 100,

        "Raw probabilities reproduced":
            np.allclose(
                before["RawChurnProbability"],
                after["RawChurnProbability"],
                rtol=0,
                atol=1e-12,
            ),

        "Calibrated probabilities reproduced":
            np.allclose(
                before["ChurnProbability"],
                after["ChurnProbability"],
                rtol=0,
                atol=1e-12,
            ),

        "Classification decisions reproduced":
            np.array_equal(
                before["PredictedChurn"],
                after["PredictedChurn"],
            ),

        "Valid probability range":
            after["ChurnProbability"]
            .between(0, 1).all(),

        "Finite prediction values":
            np.isfinite(after.to_numpy()).all(),

        "Binary classification decisions":
            set(after["PredictedChurn"])
            .issubset({0, 1}),

        "Correct threshold application":
            np.array_equal(
                after["PredictedChurn"],
                (
                    after["ChurnProbability"]
                    >= artifact["Threshold"]
                ).astype(int),
            ),

        "Prediction index preserved":
            after.index.equals(sample.index),

        "Selection locked":
            manifest["SelectionLocked"] is True,

        "Test access flag disabled":
            manifest["TestDatasetAccessed"] is False,
    }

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


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    started = perf_counter()

    print("=" * 70)

    print("FINAL CUSTOMER CHURN MODEL SELECTION")

    print("=" * 70)

    if MANIFEST_PATH.exists() or MODEL_PATH.exists():

        raise FileExistsError(
            "A final model or manifest already exists. "
            "Inspect the existing artifact before "
            "attempting to replace a locked model."
        )

    train, validation = load_datasets()

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        features,
    ) = prepare_inputs(
        train,
        validation,
    )

    (
        ranking,
        winner,
        columns,
        shap_summary,
    ) = load_final_configuration(
        features
    )

    print("\nFINAL CANDIDATE RANKING")

    display_columns = [
        "FinalRank",
        "ModelFamily",
        "FeatureGroup",
        "CalibrationMethod",
        "Validation_ROC_AUC",
        "Validation_AveragePrecision",
        "Validation_BrierScore",
        "Selected",
    ]

    print(
        ranking[display_columns]
        .round(6)
        .to_string(index=False)
    )

    (
        artifact,
        raw_metrics,
        calibration_metrics,
        policy,
        folds,
    ) = train_final_model(
        winner,
        columns,
        X_train,
        X_validation,
        y_train,
        y_validation,
    )

    reproduction = validate_reproduction(
        winner,
        raw_metrics,
        calibration_metrics,
        policy,
    )

    model_hash = save_model_artifact(
        artifact
    )

    manifest = create_manifest(
        artifact,
        winner,
        shap_summary,
        model_hash,
    )

    write_json(
        MANIFEST_PATH,
        manifest,
    )

    restored = load_final_model()

    checks = validate_final_artifact(
        artifact,
        restored,
        ranking,
        manifest,
        X_validation,
        reproduction,
    )

    reports = {
        "final_churn_candidate_ranking.csv":
            ranking,

        "final_churn_selection_reproduction.csv":
            reproduction,

        "final_churn_model_validation.csv":
            checks,

        "final_churn_calibration_folds.csv":
            folds,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    print("\nSELECTED FINAL MODEL")

    print("Classifier:", artifact["ModelFamily"])

    print("Candidate:", artifact["CandidateID"])

    print("Feature group:", artifact["FeatureGroup"])

    print("Features:", len(columns))

    print("Weighting strategy:", artifact["Strategy"])

    print("Calibration:", artifact["CalibrationMethod"])

    print("Threshold:", artifact["Threshold"])

    print(
        "Validation ROC-AUC:",
        f"{winner['Validation_ROC_AUC']:.6f}",
    )

    print(
        "Validation Brier Score:",
        f"{winner['Validation_BrierScore']:.6f}",
    )

    print(
        "Validation optimized F1:",
        f"{winner['OptimizedF1']:.6f}",
    )

    print("Top SHAP feature:", manifest["TopSHAPFeature"])

    print("\n" + "=" * 70)

    print("Candidates evaluated:", len(ranking))

    print("Final models selected: 1")

    print("Reproduction checks passed:", len(reproduction))

    print("Artifact validation checks passed:", len(checks))

    print("CSV reports generated:", len(reports))

    print("JSON manifests generated: 1")

    print("Model artifacts generated: 1")

    print(
        "Model size:",
        f"{MODEL_PATH.stat().st_size / 1024**2:.4f} MiB",
    )

    print("SHA256:", model_hash)

    print("Selection locked: YES")

    print("Test dataset accessed: NO")

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("FINAL CHURN MODEL SELECTION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
