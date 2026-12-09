
"""Lock forecasting model selection before final test evaluation."""

import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

RANKING_PATH = (
    REPORT_DIR / "all_forecast_validation_ranking.csv"
)

LEADERS_PATH = (
    REPORT_DIR / "all_forecast_leaders.csv"
)

MANIFEST_PATH = (
    REPORT_DIR / "locked_model_selection.json"
)

SELECTION_REPORT_PATH = (
    REPORT_DIR / "final_model_selection.csv"
)

VALIDATION_REPORT_PATH = (
    REPORT_DIR / "model_selection_validation.csv"
)

EXPECTED_CONFIGURATIONS = {
    "D": 30,
    "W-MON": 29,
}

PRIMARY_METRIC = "MAE"

SECONDARY_METRIC = "RMSE"

TRAIN_VALIDATION_BOUNDARY = "2011-04-11"

VALIDATION_TEST_BOUNDARY = "2011-08-01"

REQUIRED_COLUMNS = [
    "Frequency",
    "Dataset",
    "Model",
    "ModelFamily",
    "Source",
    "PrimaryRank",
    "MAE",
    "RMSE",
    "WAPE",
    "MASE",
    "MASECoveragePct",
    "BiasPct",
    "Observations",
    "Products",
    "MAEImprovementVsNaivePct",
]


# ==========================================================
# FILE FINGERPRINTING
# ==========================================================


def calculate_file_hash(path):
    """Calculate a SHA-256 fingerprint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ==========================================================
# LOAD VALIDATION RESULTS
# ==========================================================


def load_validation_ranking(path=RANKING_PATH):
    """Load and verify the existing validation ranking."""

    data = pd.read_csv(path)

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if len(data) != 59:
        raise ValueError(
            "Expected 59 validation configurations."
        )

    if not data["Dataset"].eq("Validation").all():
        raise ValueError(
            "Only validation results are permitted."
        )

    if set(data["Frequency"]) != set(
        EXPECTED_CONFIGURATIONS
    ):
        raise ValueError(
            "Unexpected forecasting frequencies."
        )

    if data.duplicated(
        ["Frequency", "Model"]
    ).any():
        raise ValueError(
            "Duplicate model configurations."
        )

    if not np.isfinite(
        data[["MAE", "RMSE"]].to_numpy()
    ).all():
        raise ValueError(
            "Nonfinite selection metrics."
        )

    if data[["MAE", "RMSE"]].lt(0).any().any():
        raise ValueError(
            "Negative selection metrics."
        )

    for frequency, expected in (
        EXPECTED_CONFIGURATIONS.items()
    ):

        group = data.loc[
            data["Frequency"].eq(frequency)
        ]

        if len(group) != expected:
            raise ValueError(
                f"Unexpected configuration count: {frequency}"
            )

    return data


# ==========================================================
# MODEL SELECTION
# ==========================================================


def select_final_models(ranking):
    """Select the best model independently per frequency."""

    records = []

    for frequency in EXPECTED_CONFIGURATIONS:

        candidates = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ].sort_values(
            ["MAE", "RMSE", "Model"]
        ).reset_index(drop=True)

        winner = candidates.iloc[0]

        runner_up = candidates.iloc[1]

        absolute_gap = float(
            runner_up["MAE"] - winner["MAE"]
        )

        relative_gap = (
            absolute_gap / float(runner_up["MAE"]) * 100
            if runner_up["MAE"] > 0
            else np.nan
        )

        records.append({
            "Frequency": frequency,
            "SelectedModel": winner["Model"],
            "ModelFamily": winner["ModelFamily"],
            "Source": winner["Source"],
            "ValidationMAE": float(winner["MAE"]),
            "ValidationRMSE": float(winner["RMSE"]),
            "ValidationWAPE": float(winner["WAPE"]),
            "ValidationMASE": float(winner["MASE"]),
            "MASECoveragePct": float(
                winner["MASECoveragePct"]
            ),
            "ValidationBiasPct": float(
                winner["BiasPct"]
            ),
            "ImprovementVsNaivePct": float(
                winner["MAEImprovementVsNaivePct"]
            ),
            "ValidationObservations": int(
                winner["Observations"]
            ),
            "ValidationProducts": int(
                winner["Products"]
            ),
            "CandidateConfigurations": len(candidates),
            "RunnerUp": runner_up["Model"],
            "RunnerUpMAE": float(runner_up["MAE"]),
            "AbsoluteMAEGap": absolute_gap,
            "RelativeMAEGapPct": relative_gap,
            "SelectionMetric": PRIMARY_METRIC,
            "SelectionStatus": "LOCKED",
        })

    return pd.DataFrame(records)


# ==========================================================
# CONFIGURATION RESOLUTION
# ==========================================================


def resolve_model_configuration(model, family, frequency):
    """Resolve selected model settings from existing definitions."""

    if frequency not in EXPECTED_CONFIGURATIONS:
        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    if family == "Naive":

        if model != "Naive":
            raise ValueError(model)

        return {"lag": 1}

    if family == "SeasonalNaive":

        if frequency != "D" or model != "SeasonalNaive":
            raise ValueError(
                "Unsupported seasonal naive configuration."
            )

        return {"seasonal_lag": 7}

    if family == "MovingAverage":

        from src.forecasting.moving_average_forecast import (
            get_moving_average_feature,
        )

        window = int(model.rsplit("_", 1)[1])

        allowed = (
            [7, 14, 28]
            if frequency == "D"
            else [4, 8, 13]
        )

        if window not in allowed:
            raise ValueError(
                f"Invalid moving average window: {window}"
            )

        return {
            "window": window,
            "feature": get_moving_average_feature(window),
        }

    if family == "SES":

        from src.forecasting.exponential_smoothing import (
            ALPHA_VALUES,
        )

        alpha = float(model.rsplit("_", 1)[1])

        if alpha not in ALPHA_VALUES:
            raise ValueError(
                f"Unknown SES alpha: {alpha}"
            )

        return {"alpha": alpha}

    if family in {"Croston", "SBA"}:

        from src.forecasting.croston_forecast import (
            CROSTON_ALPHA_VALUES,
        )

        alpha = float(model.rsplit("_", 1)[1])

        if alpha not in CROSTON_ALPHA_VALUES:
            raise ValueError(
                f"Unknown Croston alpha: {alpha}"
            )

        return {
            "alpha": alpha,
            "corrected": family == "SBA",
        }

    if family == "Ridge":

        from src.forecasting.ridge_forecast import (
            RIDGE_ALPHA_VALUES,
            build_ridge_model,
        )

        alpha = float(model.rsplit("_", 1)[1])

        if alpha not in RIDGE_ALPHA_VALUES:
            raise ValueError(
                f"Unknown Ridge alpha: {alpha}"
            )

        estimator = build_ridge_model(alpha)

        return {
            "alpha": alpha,
            "scaling": "StandardScaler",
            "estimator_parameters": estimator.get_params(),
        }

    if family == "RandomForest":

        from src.forecasting.random_forest_forecast import (
            RF_CONFIGURATIONS,
            build_random_forest,
        )

        configurations = RF_CONFIGURATIONS

        builder = build_random_forest

    elif family == "XGBoost":

        from src.forecasting.xgboost_forecast import (
            XGB_CONFIGURATIONS,
            build_xgboost_model,
        )

        configurations = XGB_CONFIGURATIONS

        builder = build_xgboost_model

    elif family == "LightGBM":

        from src.forecasting.lightgbm_forecast import (
            LGBM_CONFIGURATIONS,
            build_lightgbm_model,
        )

        configurations = LGBM_CONFIGURATIONS

        builder = build_lightgbm_model

    else:

        raise ValueError(
            f"Unsupported model family: {family}"
        )

    matches = [
        configuration
        for configuration in configurations
        if configuration["Model"] == model
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Unable to resolve configuration: {model}"
        )

    configuration = matches[0].copy()

    estimator = builder(configuration)

    return {
        "experiment_configuration": configuration,
        "estimator_parameters": estimator.get_params(),
    }


# ==========================================================
# JSON SERIALIZATION
# ==========================================================


def make_json_safe(value):
    """Convert numerical values to strict JSON-compatible types."""

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    if value is None or isinstance(
        value,
        (str, int, bool),
    ):
        return value

    raise TypeError(
        f"Unsupported manifest value: {type(value)}"
    )


# ==========================================================
# BUILD SELECTION MANIFEST
# ==========================================================


def build_selection_manifest(selection):
    """Create the reproducible model selection record."""

    models = {}

    for record in selection.to_dict("records"):

        frequency = record["Frequency"]

        configuration = resolve_model_configuration(
            record["SelectedModel"],
            record["ModelFamily"],
            frequency,
        )

        models[frequency] = {
            "model": record["SelectedModel"],
            "family": record["ModelFamily"],
            "configuration": configuration,
            "validation_results": record,
        }

    manifest = {
        "schema_version": 1,
        "status": "LOCKED",
        "locked_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "selection_rule": [
            "MAE",
            "RMSE",
            "Model",
        ],
        "selection_dataset": "Validation",
        "candidate_configurations": 59,
        "training_validation_boundary":
            TRAIN_VALIDATION_BOUNDARY,
        "validation_test_boundary":
            VALIDATION_TEST_BOUNDARY,
        "test_dataset_accessed_by_selection": False,
        "forecasting_strategy": "rolling_one_step",
        "refit_policy": "train_plus_validation",
        "ranking_source": RANKING_PATH.name,
        "ranking_sha256": calculate_file_hash(
            RANKING_PATH
        ),
        "selected_models": models,
    }

    return make_json_safe(manifest)


# ==========================================================
# SELECTION VALIDATION
# ==========================================================


def validate_selection(ranking, selection, manifest):
    """Verify the integrity of the model selection."""

    leaders = pd.read_csv(LEADERS_PATH)

    checks = {
        "59 validation candidates":
            len(ranking) == 59,

        "Validation-only selection":
            ranking["Dataset"].eq("Validation").all(),

        "Two selected models":
            len(selection) == 2,

        "One model per frequency":
            selection["Frequency"].nunique() == 2,

        "Correct frequencies":
            set(selection["Frequency"])
            == {"D", "W-MON"},

        "Selection status locked":
            selection["SelectionStatus"].eq("LOCKED").all(),

        "Primary metric MAE":
            selection["SelectionMetric"].eq("MAE").all(),

        "Nonnegative winner gaps":
            selection["AbsoluteMAEGap"].ge(0).all(),

        "Finite selected MAE":
            np.isfinite(
                selection["ValidationMAE"]
            ).all(),

        "Finite selected RMSE":
            np.isfinite(
                selection["ValidationRMSE"]
            ).all(),

        "Manifest status locked":
            manifest["status"] == "LOCKED",

        "Manifest has two configurations":
            len(manifest["selected_models"]) == 2,

        "Manifest uses validation":
            manifest["selection_dataset"] == "Validation",

        "No test access during selection":
            manifest["test_dataset_accessed_by_selection"]
            is False,

        "Ranking fingerprint verified":
            manifest["ranking_sha256"]
            == calculate_file_hash(RANKING_PATH),

        "Correct selection rule":
            manifest["selection_rule"]
            == ["MAE", "RMSE", "Model"],

        "Correct refit policy":
            manifest["refit_policy"]
            == "train_plus_validation",

        "Correct test boundary":
            manifest["validation_test_boundary"]
            == VALIDATION_TEST_BOUNDARY,
    }

    for frequency, expected in (
        EXPECTED_CONFIGURATIONS.items()
    ):

        candidates = ranking.loc[
            ranking["Frequency"].eq(frequency)
        ].sort_values(
            ["MAE", "RMSE", "Model"]
        )

        selected = selection.loc[
            selection["Frequency"].eq(frequency)
        ].iloc[0]

        leader = leaders.loc[
            leaders["Frequency"].eq(frequency)
        ].iloc[0]

        best = candidates.iloc[0]

        locked = manifest["selected_models"][frequency]

        checks[f"{frequency}: candidate count"] = (
            len(candidates) == expected
        )

        checks[f"{frequency}: minimum MAE"] = (
            np.isclose(
                selected["ValidationMAE"],
                candidates["MAE"].min(),
            )
        )

        checks[f"{frequency}: correct tie-breaking"] = (
            selected["SelectedModel"] == best["Model"]
        )

        checks[f"{frequency}: existing leader agreement"] = (
            selected["SelectedModel"] == leader["Model"]
        )

        checks[f"{frequency}: leader MAE agreement"] = (
            np.isclose(
                selected["ValidationMAE"],
                leader["MAE"],
            )
        )

        checks[f"{frequency}: manifest model agreement"] = (
            locked["model"] == selected["SelectedModel"]
        )

        checks[f"{frequency}: configuration resolved"] = (
            bool(locked["configuration"])
        )

        checks[f"{frequency}: validation cohort agreement"] = (
            selected["ValidationObservations"]
            == best["Observations"]
        )

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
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
            f"Selection validation failed: {failures}"
        )

    return pd.DataFrame(records)


# ==========================================================
# PROTECT EXISTING SELECTION
# ==========================================================


def save_locked_manifest(manifest):
    """Prevent accidental changes to an existing selection."""

    if MANIFEST_PATH.exists():

        existing = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        old = existing.copy()

        new = manifest.copy()

        old.pop("locked_at_utc", None)

        new.pop("locked_at_utc", None)

        if old != new:
            raise RuntimeError(
                "Existing locked selection differs. "
                "Do not overwrite it automatically."
            )

        print("Existing locked manifest verified.")

        return existing

    temporary_path = MANIFEST_PATH.with_suffix(
        ".json.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(MANIFEST_PATH)

    print("New model selection manifest locked.")

    return manifest


def load_locked_selection():
    """Load and verify the locked selection for future modules."""

    manifest = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if manifest["status"] != "LOCKED":
        raise ValueError(
            "Model selection is not locked."
        )

    if manifest["ranking_sha256"] != calculate_file_hash(
        RANKING_PATH
    ):
        raise ValueError(
            "Validation ranking changed after model selection."
        )

    return manifest


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    print("=" * 70)

    print("FINAL FORECASTING MODEL SELECTION")

    print("=" * 70)

    ranking = load_validation_ranking()

    selection = select_final_models(ranking)

    manifest = build_selection_manifest(selection)

    validation = validate_selection(
        ranking,
        selection,
        manifest,
    )

    save_locked_manifest(manifest)

    selection.to_csv(
        SELECTION_REPORT_PATH,
        index=False,
    )

    validation.to_csv(
        VALIDATION_REPORT_PATH,
        index=False,
    )

    restored = load_locked_selection()

    assert len(restored["selected_models"]) == 2

    print("\nSELECTED FORECASTING MODELS")

    columns = [
        "Frequency",
        "SelectedModel",
        "ValidationMAE",
        "ValidationRMSE",
        "ValidationWAPE",
        "ValidationMASE",
        "ValidationBiasPct",
        "ImprovementVsNaivePct",
    ]

    print(
        selection[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nSELECTION MARGINS")

    print(
        selection[[
            "Frequency",
            "SelectedModel",
            "RunnerUp",
            "AbsoluteMAEGap",
            "RelativeMAEGapPct",
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Candidate configurations: 59")

    print("Selected models: 2")

    print(
        f"Selection checks passed: {len(validation)}"
    )

    print("Configuration status: LOCKED")

    print("CSV reports generated: 2")

    print("JSON manifests generated: 1")

    print("Models retrained: NO")

    print("Test dataset accessed: NO")

    print("FINAL MODEL SELECTION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
