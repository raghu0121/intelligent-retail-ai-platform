
"""Refit and persist locked retail demand forecasting models."""

import gc
import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.demand.demand_features import get_feature_columns

from src.demand.dataset_builder import (
    load_forecasting_partition,
)

from src.forecasting.model_selection import (
    load_locked_selection,
    resolve_model_configuration,
    make_json_safe,
    MANIFEST_PATH,
)

from src.forecasting.ml_utils import (
    extract_ml_inputs,
    clip_predictions,
)

from src.forecasting.forecast_metrics import (
    calculate_training_scales,
)

from src.forecasting.ridge_forecast import (
    build_ridge_model,
)

from src.forecasting.random_forest_forecast import (
    build_random_forest,
)

from src.forecasting.xgboost_forecast import (
    build_xgboost_model,
)

from src.forecasting.lightgbm_forecast import (
    build_lightgbm_model,
    create_named_features,
)

from src.forecasting.exponential_smoothing import (
    create_ses_predictions,
)

from src.forecasting.croston_forecast import (
    create_croston_predictions,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "forecasting"

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

FREQUENCY_NAMES = {
    "D": "daily",
    "W-MON": "weekly",
}

DATE_COLUMNS = {
    "D": "DemandDate",
    "W-MON": "WeekStart",
}

ML_FAMILIES = {
    "Ridge",
    "RandomForest",
    "XGBoost",
    "LightGBM",
}

STATEFUL_FAMILIES = {
    "SES",
    "Croston",
    "SBA",
}

TEST_START = pd.Timestamp("2011-08-01")

VALIDATION_START = pd.Timestamp("2011-04-11")

SCHEMA_VERSION = 1


# ==========================================================
# ARTIFACT UTILITIES
# ==========================================================


def calculate_hash(path):
    """Calculate SHA-256 file fingerprint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_model_path(frequency):
    """Return the local model artifact location."""

    if frequency not in FREQUENCY_NAMES:
        raise ValueError(frequency)

    name = FREQUENCY_NAMES[frequency]

    return MODEL_DIR / f"{name}_model.joblib"


# ==========================================================
# LOAD PRETEST DATA
# ==========================================================


def load_refit_data(frequency):
    """Load training and validation only."""

    date_column = DATE_COLUMNS[frequency]

    train = load_forecasting_partition(
        frequency,
        "train",
    )

    validation = load_forecasting_partition(
        frequency,
        "validation",
    )

    train[date_column] = pd.to_datetime(
        train[date_column]
    )

    validation[date_column] = pd.to_datetime(
        validation[date_column]
    )

    if train.empty or validation.empty:
        raise ValueError("Empty refitting partition.")

    if train[date_column].max() >= VALIDATION_START:
        raise ValueError("Training boundary violation.")

    if validation[date_column].min() < VALIDATION_START:
        raise ValueError("Validation boundary violation.")

    if validation[date_column].max() >= TEST_START:
        raise ValueError("Test boundary violation.")

    training_rows = len(train)

    validation_rows = len(validation)

    combined = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    del train, validation

    gc.collect()

    combined = combined.sort_values(
        ["StockCode", date_column]
    ).reset_index(drop=True)

    if combined.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError("Duplicate product-period keys.")

    if combined[date_column].max() >= TEST_START:
        raise ValueError("Pretest boundary violated.")

    if combined["DemandQuantity"].lt(0).any():
        raise ValueError("Negative demand quantities.")

    if len(combined) != training_rows + validation_rows:
        raise AssertionError("Refit row count mismatch.")

    expected_step = pd.Timedelta(
        days=1 if frequency == "D" else 7
    )

    differences = combined.groupby(
        "StockCode"
    )[date_column].diff().dropna()

    if not differences.eq(expected_step).all():
        raise ValueError("Nonconsecutive product periods.")

    information = {
        "TrainingRows": training_rows,
        "ValidationRows": validation_rows,
        "RefitRows": len(combined),
        "Products": combined["StockCode"].nunique(),
        "StartDate": str(
            combined[date_column].min().date()
        ),
        "EndDate": str(
            combined[date_column].max().date()
        ),
    }

    print(
        f"Training observations: {training_rows:,}"
    )

    print(
        f"Validation observations: {validation_rows:,}"
    )

    print(
        f"Combined observations: {len(combined):,}"
    )

    return combined, information


# ==========================================================
# CONFIGURATION VERIFICATION
# ==========================================================


def verify_locked_configuration(
    selected,
    frequency,
):
    """Reject configuration drift after model selection."""

    current = resolve_model_configuration(
        selected["model"],
        selected["family"],
        frequency,
    )

    current = make_json_safe(current)

    if current != selected["configuration"]:
        raise RuntimeError(
            "Model configuration differs from locked selection."
        )

    return current


# ==========================================================
# MACHINE LEARNING REFITTING
# ==========================================================


def refit_ml_model(data, frequency, selected):
    """Fit the selected ML estimator on pretest observations."""

    family = selected["family"]

    configuration = selected["configuration"]

    X, y, keys, features = extract_ml_inputs(
        data,
        frequency,
    )

    del keys

    scaler = None

    if family == "Ridge":

        estimator = build_ridge_model(
            configuration["alpha"]
        )

        scaler = StandardScaler(copy=False)

        X = scaler.fit_transform(X)

    elif family == "RandomForest":

        estimator = build_random_forest(
            configuration["experiment_configuration"]
        )

    elif family == "XGBoost":

        estimator = build_xgboost_model(
            configuration["experiment_configuration"]
        )

    elif family == "LightGBM":

        estimator = build_lightgbm_model(
            configuration["experiment_configuration"]
        )

        X = create_named_features(
            X,
            features,
        )

    else:

        raise ValueError(family)

    print(f"Refitting {selected['model']}")

    started = perf_counter()

    # No evaluation set or early stopping.
    # The selected hyperparameters remain fixed.

    estimator.fit(X, y)

    training_seconds = perf_counter() - started

    sample_size = min(256, len(X))

    if family == "LightGBM":

        sample = X.iloc[:sample_size]

        raw_predictions = estimator.predict(
            sample,
            validate_features=True,
        )

    else:

        sample = X[:sample_size]

        raw_predictions = estimator.predict(sample)

    predictions = clip_predictions(
        raw_predictions
    )

    if not np.isfinite(predictions).all():
        raise AssertionError(
            "Nonfinite refitted model predictions."
        )

    return {
        "estimator": estimator,
        "scaler": scaler,
        "states": None,
        "features": features,
        "training_seconds": training_seconds,
        "verification_predictions": predictions,
    }


# ==========================================================
# STATEFUL STATISTICAL REFITTING
# ==========================================================


def refit_statistical_model(
    data,
    frequency,
    selected,
):
    """Initialize statistical states using pretest history."""

    family = selected["family"]

    configuration = selected["configuration"]

    alpha = configuration["alpha"]

    started = perf_counter()

    if family == "SES":

        predictions, states = create_ses_predictions(
            data,
            frequency,
            alpha,
        )

    elif family in {"Croston", "SBA"}:

        predictions, states = create_croston_predictions(
            data,
            frequency,
            alpha,
            corrected=configuration["corrected"],
        )

    else:

        raise ValueError(family)

    training_seconds = perf_counter() - started

    if len(states) != data["StockCode"].nunique():
        raise AssertionError(
            "Incomplete statistical model states."
        )

    del predictions

    return {
        "estimator": None,
        "scaler": None,
        "states": states,
        "features": get_feature_columns(frequency),
        "training_seconds": training_seconds,
        "verification_predictions": None,
    }


# ==========================================================
# BASELINE MODEL INITIALIZATION
# ==========================================================


def initialize_baseline(frequency, selected):
    """Prepare a feature-driven baseline model."""

    family = selected["family"]

    configuration = selected["configuration"]

    if family == "Naive":

        required_feature = "Lag_1"

    elif family == "SeasonalNaive":

        required_feature = (
            f"Lag_{configuration['seasonal_lag']}"
        )

    elif family == "MovingAverage":

        required_feature = configuration["feature"]

    else:

        raise ValueError(family)

    features = get_feature_columns(frequency)

    if required_feature not in features:
        raise ValueError(
            f"Unavailable baseline feature: {required_feature}"
        )

    return {
        "estimator": None,
        "scaler": None,
        "states": None,
        "features": features,
        "required_feature": required_feature,
        "training_seconds": 0.0,
        "verification_predictions": None,
    }


# ==========================================================
# BUILD FINAL ARTIFACT
# ==========================================================


def build_model_artifact(
    data,
    frequency,
    selected,
    information,
):
    """Build the final forecasting model bundle."""

    verify_locked_configuration(
        selected,
        frequency,
    )

    family = selected["family"]

    if family in ML_FAMILIES:

        fitted = refit_ml_model(
            data,
            frequency,
            selected,
        )

    elif family in STATEFUL_FAMILIES:

        fitted = refit_statistical_model(
            data,
            frequency,
            selected,
        )

    else:

        fitted = initialize_baseline(
            frequency,
            selected,
        )

    scales = calculate_training_scales(
        data,
        frequency,
    )

    date_column = DATE_COLUMNS[frequency]

    last_dates = (
        data.groupby("StockCode")[date_column]
        .max()
        .to_dict()
    )

    artifact = {
        "schema_version": SCHEMA_VERSION,
        "frequency": frequency,
        "model": selected["model"],
        "family": family,
        "configuration": selected["configuration"],
        "selection_manifest_sha256":
            calculate_hash(MANIFEST_PATH),
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "refit_information": information,
        "training_scales": scales,
        "last_observation_dates": last_dates,
        "test_start": str(TEST_START.date()),
        "forecasting_strategy": "rolling_one_step",
        "test_dataset_accessed": False,
        **fitted,
    }

    return artifact


# ==========================================================
# ARTIFACT VALIDATION
# ==========================================================


def validate_artifact(
    artifact,
    frequency,
    selected,
):
    """Validate model bundle integrity."""

    family = artifact["family"]

    checks = {
        "Correct schema version":
            artifact["schema_version"] == SCHEMA_VERSION,

        "Correct frequency":
            artifact["frequency"] == frequency,

        "Correct selected model":
            artifact["model"] == selected["model"],

        "Correct model family":
            family == selected["family"],

        "Locked configuration preserved":
            artifact["configuration"]
            == selected["configuration"],

        "Selection fingerprint preserved":
            artifact["selection_manifest_sha256"]
            == calculate_hash(MANIFEST_PATH),

        "Correct feature ordering":
            artifact["features"]
            == get_feature_columns(frequency),

        "29 forecasting features":
            len(artifact["features"]) == 29,

        "Unique feature names":
            len(set(artifact["features"])) == 29,

        "Target excluded from predictors":
            "DemandQuantity" not in artifact["features"],

        "Product identifier excluded":
            "StockCode" not in artifact["features"],

        "Positive refit observations":
            artifact["refit_information"]["RefitRows"] > 0,

        "Correct combined observation count":
            artifact["refit_information"]["RefitRows"]
            == (
                artifact["refit_information"]["TrainingRows"]
                + artifact["refit_information"]["ValidationRows"]
            ),

        "Pretest cutoff respected":
            pd.Timestamp(
                artifact["refit_information"]["EndDate"]
            ) < TEST_START,

        "Correct forecasting strategy":
            artifact["forecasting_strategy"]
            == "rolling_one_step",

        "Test dataset not accessed":
            artifact["test_dataset_accessed"] is False,

        "Training scales available":
            len(artifact["training_scales"]) > 0,

        "Product cutoff dates available":
            len(artifact["last_observation_dates"])
            == artifact["refit_information"]["Products"],

        "All product cutoff dates precede test":
            all(
                date < TEST_START
                for date in
                artifact["last_observation_dates"].values()
            ),

        "Valid training duration":
            artifact["training_seconds"] >= 0,
    }

    if family in ML_FAMILIES:

        estimator = artifact["estimator"]

        checks["Fitted estimator available"] = (
            estimator is not None
        )

        checks["Estimator feature count"] = (
            estimator.n_features_in_ == 29
        )

        checks["Finite verification predictions"] = (
            np.isfinite(
                artifact["verification_predictions"]
            ).all()
        )

        checks["Nonnegative verification predictions"] = (
            (
                artifact["verification_predictions"] >= 0
            ).all()
        )

        checks["Correct scaling policy"] = (
            (artifact["scaler"] is not None)
            == (family == "Ridge")
        )

    elif family in STATEFUL_FAMILIES:

        checks["Statistical states available"] = (
            artifact["states"] is not None
        )

        checks["Complete statistical state coverage"] = (
            set(artifact["states"])
            == set(artifact["last_observation_dates"])
        )

    else:

        checks["Baseline feature available"] = (
            artifact["required_feature"]
            in artifact["features"]
        )

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
            "Frequency": frequency,
            "Model": artifact["model"],
            "Check": name,
            "Status": status,
        })

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:

        raise AssertionError(
            f"Artifact validation failed: {failures}"
        )

    return records


# ==========================================================
# MODEL PERSISTENCE
# ==========================================================


def save_model_artifact(artifact):
    """Save a local model artifact atomically."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = get_model_path(
        artifact["frequency"]
    )

    temporary = path.with_suffix(
        ".joblib.tmp"
    )

    joblib.dump(
        artifact,
        temporary,
        compress=3,
    )

    temporary.replace(path)

    return path


def load_model_artifact(frequency, expected_hash=None):
    """Load a trusted local forecasting artifact.

    Verify the model fingerprint before deserialization.
    Fresh refits supply their newly calculated fingerprint;
    existing models use the recorded refit summary.
    """

    path = get_model_path(frequency)

    if not path.is_file():
        raise FileNotFoundError(
            f"Forecasting model artifact unavailable: {path.name}"
        )

    if expected_hash is None:
        summary = pd.read_csv(
            REPORT_DIR / "final_model_refit_summary.csv",
            dtype=str,
        )

        required_columns = {
            "Frequency", "ArtifactSHA256", "Status",
        }

        if not required_columns.issubset(summary.columns):
            raise ValueError("Invalid model refit summary.")

        matches = summary.loc[summary["Frequency"].eq(frequency)]

        if len(matches) != 1:
            raise ValueError("Expected exactly one model fingerprint.")

        record = matches.iloc[0]

        if record["Status"] != "PASSED":
            raise ValueError("Model refit validation unsuccessful.")

        expected_hash = record["ArtifactSHA256"]

    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(c not in "0123456789abcdef" for c in expected_hash)
    ):
        raise ValueError("Invalid model artifact fingerprint.")

    if calculate_hash(path) != expected_hash:
        raise ValueError("Model artifact fingerprint mismatch.")

    # Only deserialize trusted locally generated artifacts.
    artifact = joblib.load(path)

    if artifact["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            "Unsupported model artifact schema."
        )

    if artifact["frequency"] != frequency:
        raise ValueError(
            "Model frequency mismatch."
        )

    if (
        artifact["selection_manifest_sha256"]
        != calculate_hash(MANIFEST_PATH)
    ):
        raise ValueError(
            "Model artifact selection fingerprint mismatch."
        )

    return artifact


# ==========================================================
# PERSISTENCE VERIFICATION
# ==========================================================


def verify_roundtrip(
    original,
    restored,
    data,
):
    """Verify artifact metadata and prediction consistency."""

    assert original["model"] == restored["model"]

    assert original["family"] == restored["family"]

    assert original["features"] == restored["features"]

    assert (
        original["configuration"]
        == restored["configuration"]
    )

    assert (
        original["last_observation_dates"]
        == restored["last_observation_dates"]
    )

    pd.testing.assert_frame_equal(
        original["training_scales"],
        restored["training_scales"],
    )

    if original["family"] in ML_FAMILIES:

        features = restored["features"]

        sample = data[features].head(256)

        X = sample.to_numpy(
            dtype=np.float32,
            copy=True,
        )

        if restored["scaler"] is not None:

            X = restored["scaler"].transform(X)

        if restored["family"] == "LightGBM":

            X = create_named_features(
                X,
                features,
            )

            predictions = restored["estimator"].predict(
                X,
                validate_features=True,
            )

        else:

            predictions = restored["estimator"].predict(X)

        predictions = clip_predictions(
            predictions
        )

        np.testing.assert_allclose(
            original["verification_predictions"],
            predictions,
            rtol=1e-5,
            atol=1e-5,
        )

    elif original["family"] in STATEFUL_FAMILIES:

        assert (
            original["states"]
            == restored["states"]
        )

    else:

        assert (
            original["required_feature"]
            == restored["required_feature"]
        )

    print("Model persistence round-trip PASSED")


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("FINAL FORECASTING MODEL REFITTING")

    print("=" * 70)

    manifest = load_locked_selection()

    records = []

    validation_records = []

    for frequency in FREQUENCY_NAMES:

        print("\n" + "=" * 70)

        print(
            f"FINAL REFITTING: {frequency}"
        )

        print("=" * 70)

        selected = manifest["selected_models"][frequency]

        data, information = load_refit_data(
            frequency
        )

        artifact = build_model_artifact(
            data,
            frequency,
            selected,
            information,
        )

        validation_records.extend(
            validate_artifact(
                artifact,
                frequency,
                selected,
            )
        )

        path = save_model_artifact(
            artifact
        )

        model_hash = calculate_hash(path)

        restored = load_model_artifact(
            frequency,
            expected_hash=model_hash,
        )

        verify_roundtrip(
            artifact,
            restored,
            data,
        )

        validation_records.append({
            "Frequency": frequency,
            "Model": artifact["model"],
            "Check": "Persistence round-trip",
            "Status": "PASSED",
        })

        records.append({
            "Frequency": frequency,
            "Model": artifact["model"],
            "ModelFamily": artifact["family"],
            **information,
            "TrainingSeconds":
                artifact["training_seconds"],
            "ArtifactPath":
                path.relative_to(PROJECT_ROOT).as_posix(),
            "ArtifactSizeMiB":
                path.stat().st_size / (1024 ** 2),
            "ArtifactSHA256":
                model_hash,
            "SelectionManifestSHA256":
                artifact["selection_manifest_sha256"],
            "Status": "PASSED",
        })

        print(f"Saved model: {path}")

        del data, artifact, restored

        gc.collect()

    summary = pd.DataFrame(records)

    validation = pd.DataFrame(
        validation_records
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        REPORT_DIR / "final_model_refit_summary.csv",
        index=False,
    )

    validation.to_csv(
        REPORT_DIR / "final_model_refit_validation.csv",
        index=False,
    )

    print("\nFINAL MODEL REFITTING SUMMARY")

    print(
        summary[[
            "Frequency",
            "Model",
            "RefitRows",
            "Products",
            "TrainingSeconds",
            "ArtifactSizeMiB",
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(f"Models persisted: {len(summary)}")

    print(
        f"Validation checks passed: {len(validation)}"
    )

    print("CSV reports generated: 2")

    print("Test dataset accessed: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("FINAL MODEL REFITTING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
