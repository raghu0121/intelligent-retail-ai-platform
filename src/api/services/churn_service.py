"""Inference service for the locked customer churn model."""

from functools import lru_cache

import numpy as np
import pandas as pd

from src.api.config import (
    CHURN_MODEL_PATH,
    REPORT_DIR,
)

from src.api.schemas.churn import (
    ChurnFeatures,
    ChurnMetadata,
    ChurnPrediction,
)

from src.churn.final_model_selection import (
    load_final_model,
    predict_churn,
)


MANIFEST_PATH = (
    REPORT_DIR
    / "churn"
    / "final_churn_model_manifest.json"
)

MODEL_PATH = CHURN_MODEL_PATH

FEATURE_COLUMNS = list(
    ChurnFeatures.model_fields
)


class ChurnModelError(Exception):
    """Saved churn model unavailable or invalid."""


@lru_cache(maxsize=1)
def get_model():
    """Load and verify the trusted model once per process."""

    try:

        artifact = load_final_model(
            model_path=MODEL_PATH,
            manifest_path=MANIFEST_PATH,
        )

        if artifact["FeatureColumns"] != FEATURE_COLUMNS:
            raise ValueError(
                "Model and API feature contracts disagree"
            )

        if artifact["PredictionHorizonDays"] != 90:
            raise ValueError(
                "Unexpected prediction horizon"
            )

        if artifact["ObservationWindowDays"] != 180:
            raise ValueError(
                "Unexpected observation window"
            )

        threshold = float(
            artifact["Threshold"]
        )

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Invalid model threshold"
            )

        return artifact

    except Exception as exc:

        raise ChurnModelError(
            "Churn model unavailable or invalid"
        ) from exc


def build_metadata(artifact):
    """Expose safe model metadata."""

    metadata = ChurnMetadata(
        ModelFamily=artifact["ModelFamily"],
        CandidateID=artifact["CandidateID"],
        ArtifactVersion=artifact["ArtifactVersion"],
        CalibrationMethod=artifact["CalibrationMethod"],
        ThresholdPolicy=artifact["ThresholdPolicy"],
        Threshold=float(artifact["Threshold"]),
        FeatureCount=len(artifact["FeatureColumns"]),
        FeatureColumns=artifact["FeatureColumns"],
        ObservationWindowDays=int(
            artifact["ObservationWindowDays"]
        ),
        PredictionHorizonDays=int(
            artifact["PredictionHorizonDays"]
        ),
        TrainingRows=int(artifact["TrainingRows"]),
        CalibrationRows=int(
            artifact["CalibrationRows"]
        ),
        TrainCutoff=str(artifact["TrainCutoff"]),
        ValidationCutoff=str(
            artifact["ValidationCutoff"]
        ),
        TestCutoff=str(artifact["TestCutoff"]),
        PredictionDefinition=(
            "No recorded purchase during the "
            "next 90 days"
        ),
        IntendedUse=(
            "Historical customer retention screening "
            "and decision support"
        ),
        CalibrationWarning=(
            "Probability calibration deteriorated "
            "on the reserved temporal test dataset. "
            "Scores should not be interpreted as "
            "precise probabilities of permanent "
            "customer loss."
        ),
        HistoricalModel=True,
    )

    return metadata.model_dump(mode="json")


def get_model_metadata():

    return build_metadata(get_model())


def get_feature_contract():

    artifact = get_model()

    return {
        "feature_count": len(
            artifact["FeatureColumns"]
        ),
        "feature_columns": artifact["FeatureColumns"],
        "input_schema": ChurnFeatures.model_json_schema(),
    }


def run_predictions(customers):
    """Reuse the original locked inference pipeline."""

    artifact = get_model()

    records = [
        customer.model_dump()
        for customer in customers
    ]

    frame = pd.DataFrame(
        records,
        columns=artifact["FeatureColumns"],
    )

    try:

        predictions = predict_churn(
            artifact,
            frame,
        )

        if len(predictions) != len(customers):
            raise ValueError(
                "Prediction row count mismatch"
            )

        probabilities = predictions[
            [
                "RawChurnProbability",
                "ChurnProbability",
            ]
        ].to_numpy(dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Nonfinite prediction probabilities"
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                "Probability outside valid range"
            )

        threshold = float(
            artifact["Threshold"]
        )

        expected_classes = (
            probabilities[:, 1] >= threshold
        ).astype(int)

        actual_classes = predictions[
            "PredictedChurn"
        ].to_numpy()

        if not np.array_equal(
            expected_classes,
            actual_classes,
        ):
            raise ValueError(
                "Classification threshold mismatch"
            )

        if not predictions[
            "ClassificationThreshold"
        ].eq(threshold).all():
            raise ValueError(
                "Prediction threshold mismatch"
            )

        results = []

        for row in predictions.to_dict(
            orient="records"
        ):

            result = ChurnPrediction(
                RawChurnProbability=float(
                    row["RawChurnProbability"]
                ),
                ChurnProbability=float(
                    row["ChurnProbability"]
                ),
                PredictedChurn=int(
                    row["PredictedChurn"]
                ),
                ClassificationThreshold=float(
                    row["ClassificationThreshold"]
                ),
            )

            results.append(
                result.model_dump(mode="json")
            )

        return results, build_metadata(artifact)

    except Exception as exc:

        raise ChurnModelError(
            "Churn prediction failed"
        ) from exc


def predict_single(customer):

    predictions, metadata = run_predictions(
        [customer]
    )

    return {
        "metadata": metadata,
        "prediction": predictions[0],
    }


def predict_batch(customers):

    predictions, metadata = run_predictions(
        customers
    )

    return {
        "metadata": metadata,
        "count": len(predictions),
        "predictions": predictions,
    }