
"""Evaluate locked forecasting models on reserved temporal test data."""

import gc
import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.demand.dataset_builder import (
    load_forecasting_partition,
)

from src.forecasting.model_selection import (
    load_locked_selection,
    MANIFEST_PATH,
)

from src.forecasting.final_model_refit import (
    load_model_artifact,
    get_model_path,
    calculate_hash,
    ML_FAMILIES,
    STATEFUL_FAMILIES,
    DATE_COLUMNS,
)

from src.forecasting.ml_utils import (
    clip_predictions,
)

from src.forecasting.lightgbm_forecast import (
    create_named_features,
)

from src.forecasting.exponential_smoothing import (
    create_ses_predictions,
)

from src.forecasting.croston_forecast import (
    create_croston_predictions,
)

from src.forecasting.forecast_metrics import (
    evaluate_forecast,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

PREDICTION_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "test_predictions"
)

FREQUENCY_NAMES = {
    "D": "daily",
    "W-MON": "weekly",
}

TEST_START = pd.Timestamp("2011-08-01")

TEST_END = {
    "D": pd.Timestamp("2011-12-08"),
    "W-MON": pd.Timestamp("2011-11-28"),
}

TARGET_COLUMN = "DemandQuantity"

PREDICTION_COLUMN = "PredictedDemand"


# ==========================================================
# VERIFY LOCKED ARTIFACTS
# ==========================================================


def verify_refit_fingerprint(frequency):
    """Verify the saved artifact before loading it."""

    summary = pd.read_csv(
        REPORT_DIR / "final_model_refit_summary.csv"
    )

    rows = summary.loc[
        summary["Frequency"].eq(frequency)
    ]

    if len(rows) != 1:
        raise ValueError(
            "Missing or duplicate refit summary."
        )

    record = rows.iloc[0]

    actual_hash = calculate_hash(
        get_model_path(frequency)
    )

    if actual_hash != record["ArtifactSHA256"]:
        raise RuntimeError(
            "Model artifact fingerprint mismatch."
        )

    return actual_hash


# ==========================================================
# LOAD RESERVED TEST DATA
# ==========================================================


def load_test_data(frequency, artifact):
    """Load and validate the reserved test partition."""

    date_column = DATE_COLUMNS[frequency]

    data = load_forecasting_partition(
        frequency,
        "test",
    )

    data[date_column] = pd.to_datetime(
        data[date_column]
    )

    data = data.sort_values(
        ["StockCode", date_column]
    ).reset_index(drop=True)

    if data.empty:
        raise ValueError("Empty test partition.")

    required = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        *artifact["features"],
    ]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing test columns: {missing}"
        )

    if data[required].isna().any().any():
        raise ValueError("Missing test values.")

    if data.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError("Duplicate test keys.")

    if data[date_column].min() < TEST_START:
        raise ValueError("Invalid test start.")

    if data[date_column].max() > TEST_END[frequency]:
        raise ValueError("Invalid test end.")

    actual = data[TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite actual demand.")

    if (actual < 0).any():
        raise ValueError("Negative actual demand.")

    step = pd.Timedelta(
        days=1 if frequency == "D" else 7
    )

    differences = data.groupby(
        "StockCode"
    )[date_column].diff().dropna()

    if not differences.eq(step).all():
        raise ValueError(
            "Nonconsecutive test observations."
        )

    first_dates = (
        data.groupby("StockCode")[date_column]
        .min()
    )

    historical_dates = artifact[
        "last_observation_dates"
    ]

    if not set(first_dates.index).issubset(
        historical_dates
    ):
        raise ValueError(
            "Unexpected cold-start products."
        )

    for stock_code, first_date in first_dates.items():

        previous_date = pd.Timestamp(
            historical_dates[stock_code]
        )

        if first_date != previous_date + step:
            raise ValueError(
                f"History gap for {stock_code}"
            )

    print(f"Test observations: {len(data):,}")

    print(
        f"Test products: "
        f"{data['StockCode'].nunique():,}"
    )

    print(
        f"Test dates: "
        f"{data[date_column].min().date()} to "
        f"{data[date_column].max().date()}"
    )

    return data


# ==========================================================
# MACHINE LEARNING PREDICTIONS
# ==========================================================


def predict_ml(data, artifact):
    """Generate predictions without updating ML parameters."""

    features = artifact["features"]

    X = data[features].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Nonfinite forecasting features."
        )

    if artifact["scaler"] is not None:

        X = artifact["scaler"].transform(X)

    estimator = artifact["estimator"]

    if artifact["family"] == "LightGBM":

        X = create_named_features(
            X,
            features,
        )

        predictions = estimator.predict(
            X,
            validate_features=True,
        )

    else:

        predictions = estimator.predict(X)

    return clip_predictions(predictions)


# ==========================================================
# STATISTICAL PREDICTIONS
# ==========================================================


def predict_statistical(data, frequency, artifact):
    """Generate sequential forecasts from saved model states."""

    import copy

    family = artifact["family"]

    configuration = artifact["configuration"]

    alpha = configuration["alpha"]

    initial_states = copy.deepcopy(
        artifact["states"]
    )

    if family == "SES":

        predictions, _ = create_ses_predictions(
            data,
            frequency,
            alpha,
            initial_states=initial_states,
        )

    elif family in {"Croston", "SBA"}:

        predictions, _ = create_croston_predictions(
            data,
            frequency,
            alpha,
            initial_states=initial_states,
            corrected=configuration["corrected"],
        )

    else:

        raise ValueError(family)

    date_column = DATE_COLUMNS[frequency]

    keys = ["StockCode", date_column]

    aligned = data[keys].merge(
        predictions[
            keys + [PREDICTION_COLUMN]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    return clip_predictions(
        aligned[PREDICTION_COLUMN].to_numpy()
    )


# ==========================================================
# UNIFIED MODEL PREDICTION
# ==========================================================


def predict_selected_model(data, frequency, artifact):
    """Dispatch predictions to the selected forecasting family."""

    if artifact["frequency"] != frequency:
        raise ValueError("Frequency mismatch.")

    family = artifact["family"]

    if family in ML_FAMILIES:

        predictions = predict_ml(
            data,
            artifact,
        )

    elif family in STATEFUL_FAMILIES:

        predictions = predict_statistical(
            data,
            frequency,
            artifact,
        )

    else:

        feature = artifact["required_feature"]

        predictions = clip_predictions(
            data[feature].to_numpy()
        )

    if len(predictions) != len(data):
        raise AssertionError(
            "Prediction count mismatch."
        )

    return predictions


# ==========================================================
# PREDICTION REPORT
# ==========================================================


def create_prediction_report(
    data,
    frequency,
    artifact,
):
    """Create aligned selected and naive test predictions."""

    date_column = DATE_COLUMNS[frequency]

    started = perf_counter()

    selected_predictions = predict_selected_model(
        data,
        frequency,
        artifact,
    )

    prediction_seconds = perf_counter() - started

    naive_predictions = clip_predictions(
        data["Lag_1"].to_numpy()
    )

    report = data[[
        "StockCode",
        date_column,
        TARGET_COLUMN,
    ]].copy()

    report[PREDICTION_COLUMN] = (
        selected_predictions
    )

    report["NaivePrediction"] = naive_predictions

    report["Error"] = (
        report[PREDICTION_COLUMN]
        - report[TARGET_COLUMN]
    )

    report["AbsoluteError"] = (
        report["Error"].abs()
    )

    report["SquaredError"] = (
        report["Error"] ** 2
    )

    report["NaiveError"] = (
        report["NaivePrediction"]
        - report[TARGET_COLUMN]
    )

    report["NaiveAbsoluteError"] = (
        report["NaiveError"].abs()
    )

    report["Model"] = artifact["model"]

    report["Frequency"] = frequency

    return report, prediction_seconds


# ==========================================================
# TEST METRICS
# ==========================================================


def evaluate_test_predictions(
    predictions,
    frequency,
    artifact,
    prediction_seconds,
):
    """Evaluate selected model and naive benchmark."""

    actual = predictions[TARGET_COLUMN].to_numpy()

    stock_codes = predictions["StockCode"].to_numpy()

    scales = artifact["training_scales"]

    records = []

    for role, model, column in [

        (
            "Selected",
            artifact["model"],
            PREDICTION_COLUMN,
        ),

        (
            "Benchmark",
            "Naive",
            "NaivePrediction",
        ),

    ]:

        metrics = evaluate_forecast(
            actual,
            predictions[column].to_numpy(),
            stock_codes=stock_codes,
            training_scales=scales,
        )

        records.append({
            "Frequency": frequency,
            "Dataset": "Test",
            "Role": role,
            "Model": model,
            "Products":
                predictions["StockCode"].nunique(),
            "PredictionSeconds":
                prediction_seconds
                if role == "Selected"
                else np.nan,
            **metrics,
        })

    return pd.DataFrame(records)


# ==========================================================
# COMPARE VALIDATION AND TEST
# ==========================================================


def compare_validation_test(metrics, manifest):
    """Compare selected validation and test performance."""

    records = []

    for frequency in FREQUENCY_NAMES:

        group = metrics.loc[
            metrics["Frequency"].eq(frequency)
        ]

        selected = group.loc[
            group["Role"].eq("Selected")
        ].iloc[0]

        benchmark = group.loc[
            group["Role"].eq("Benchmark")
        ].iloc[0]

        validation = manifest[
            "selected_models"
        ][frequency]["validation_results"]

        validation_mae = validation["ValidationMAE"]

        naive_mae = benchmark["MAE"]

        improvement = (
            (naive_mae - selected["MAE"])
            / naive_mae * 100
            if naive_mae > 0
            else np.nan
        )

        mae_change = (
            (selected["MAE"] - validation_mae)
            / validation_mae * 100
            if validation_mae > 0
            else np.nan
        )

        records.append({
            "Frequency": frequency,
            "Model": selected["Model"],
            "ValidationMAE": validation_mae,
            "TestMAE": selected["MAE"],
            "MAEChangePct": mae_change,
            "ValidationRMSE":
                validation["ValidationRMSE"],
            "TestRMSE": selected["RMSE"],
            "ValidationWAPE":
                validation["ValidationWAPE"],
            "TestWAPE": selected["WAPE"],
            "ValidationMASE":
                validation["ValidationMASE"],
            "TestMASE": selected["MASE"],
            "ValidationBiasPct":
                validation["ValidationBiasPct"],
            "TestBiasPct": selected["BiasPct"],
            "TestNaiveMAE": naive_mae,
            "TestImprovementVsNaivePct":
                improvement,
            "TestObservations":
                selected["Observations"],
            "TestProducts":
                selected["Products"],
            "SelectionStatus": "LOCKED",
        })

    return pd.DataFrame(records)


# ==========================================================
# PERIOD-LEVEL FORECAST TOTALS
# ==========================================================


def calculate_period_totals(predictions, frequency):
    """Calculate aggregate actual and predicted demand."""

    date_column = DATE_COLUMNS[frequency]

    totals = (
        predictions.groupby(
            date_column,
            as_index=False,
        )
        .agg(
            ActualQuantity=(
                TARGET_COLUMN,
                "sum",
            ),
            PredictedQuantity=(
                PREDICTION_COLUMN,
                "sum",
            ),
            NaiveQuantity=(
                "NaivePrediction",
                "sum",
            ),
            Products=(
                "StockCode",
                "nunique",
            ),
        )
        .rename(
            columns={date_column: "Period"}
        )
    )

    totals["Error"] = (
        totals["PredictedQuantity"]
        - totals["ActualQuantity"]
    )

    totals["Frequency"] = frequency

    totals["Model"] = predictions["Model"].iloc[0]

    return totals


# ==========================================================
# TEST VALIDATION
# ==========================================================


def validate_test_evaluation(
    data,
    predictions,
    metrics,
    artifact,
    frequency,
    original_hash,
):
    """Verify prediction integrity and evaluation consistency."""

    date_column = DATE_COLUMNS[frequency]

    selected = metrics.loc[
        metrics["Role"].eq("Selected")
    ].iloc[0]

    benchmark = metrics.loc[
        metrics["Role"].eq("Benchmark")
    ].iloc[0]

    actual = predictions[TARGET_COLUMN].to_numpy()

    predicted = predictions[
        PREDICTION_COLUMN
    ].to_numpy()

    naive = predictions[
        "NaivePrediction"
    ].to_numpy()

    checks = {
        "Test observations available":
            len(data) > 0,

        "Correct prediction count":
            len(predictions) == len(data),

        "Unique product-period keys":
            not predictions.duplicated(
                ["StockCode", date_column]
            ).any(),

        "Product keys preserved":
            predictions["StockCode"].equals(
                data["StockCode"]
            ),

        "Period keys preserved":
            predictions[date_column].equals(
                data[date_column]
            ),

        "Actual demand preserved":
            np.array_equal(
                actual,
                data[TARGET_COLUMN].to_numpy(),
            ),

        "Test start respected":
            predictions[date_column].min()
            >= TEST_START,

        "Test end respected":
            predictions[date_column].max()
            <= TEST_END[frequency],

        "Finite actual quantities":
            np.isfinite(actual).all(),

        "Nonnegative actual quantities":
            (actual >= 0).all(),

        "Finite selected predictions":
            np.isfinite(predicted).all(),

        "Nonnegative selected predictions":
            (predicted >= 0).all(),

        "Finite naive predictions":
            np.isfinite(naive).all(),

        "Nonnegative naive predictions":
            (naive >= 0).all(),

        "Naive lag correctly preserved":
            np.array_equal(
                naive,
                data["Lag_1"].to_numpy(),
            ),

        "Correct selected model":
            selected["Model"] == artifact["model"],

        "Correct benchmark":
            benchmark["Model"] == "Naive",

        "Two evaluation roles":
            len(metrics) == 2,

        "Test-only evaluation":
            metrics["Dataset"].eq("Test").all(),

        "Identical evaluation cohorts":
            selected["Observations"]
            == benchmark["Observations"]
            == len(data),

        "Selected MAE verified":
            np.isclose(
                selected["MAE"],
                np.mean(np.abs(predicted - actual)),
            ),

        "Selected RMSE verified":
            np.isclose(
                selected["RMSE"],
                np.sqrt(
                    np.mean((predicted - actual) ** 2)
                ),
            ),

        "Selected bias verified":
            np.isclose(
                selected["Bias"],
                np.mean(predicted - actual),
            ),

        "Naive MAE verified":
            np.isclose(
                benchmark["MAE"],
                np.mean(np.abs(naive - actual)),
            ),

        "Valid MASE coverage":
            metrics["MASECoveragePct"]
            .between(0, 100).all(),

        "Saved artifact unchanged":
            calculate_hash(
                get_model_path(frequency)
            ) == original_hash,

        "Selection manifest unchanged":
            artifact["selection_manifest_sha256"]
            == calculate_hash(MANIFEST_PATH),
    }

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
            f"Test evaluation failed: {failures}"
        )

    return records


# ==========================================================
# PREDICTION PERSISTENCE
# ==========================================================


def save_test_predictions(predictions, frequency):
    """Save detailed test predictions as local Parquet."""

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    name = FREQUENCY_NAMES[frequency]

    path = (
        PREDICTION_DIR
        / f"{name}_test_predictions.parquet"
    )

    temporary = path.with_suffix(
        ".parquet.tmp"
    )

    predictions.to_parquet(
        temporary,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    temporary.replace(path)

    restored = pd.read_parquet(path)

    pd.testing.assert_frame_equal(
        predictions,
        restored,
    )

    del restored

    print(f"Saved and verified: {path}")

    return path


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("RESERVED TEMPORAL TEST EVALUATION")

    print("=" * 70)

    manifest = load_locked_selection()

    manifest_hash = calculate_hash(MANIFEST_PATH)

    all_metrics = []

    all_totals = []

    validation_records = []

    prediction_records = []

    for frequency in FREQUENCY_NAMES:

        print("\n" + "=" * 70)

        print(f"TEST EVALUATION: {frequency}")

        print("=" * 70)

        original_hash = verify_refit_fingerprint(
            frequency
        )

        artifact = load_model_artifact(
            frequency
        )

        selected = manifest[
            "selected_models"
        ][frequency]

        if artifact["model"] != selected["model"]:
            raise ValueError(
                "Locked model mismatch."
            )

        if (
            artifact["configuration"]
            != selected["configuration"]
        ):
            raise ValueError(
                "Locked configuration mismatch."
            )

        data = load_test_data(
            frequency,
            artifact,
        )

        predictions, duration = (
            create_prediction_report(
                data,
                frequency,
                artifact,
            )
        )

        metrics = evaluate_test_predictions(
            predictions,
            frequency,
            artifact,
            duration,
        )

        validation_records.extend(
            validate_test_evaluation(
                data,
                predictions,
                metrics,
                artifact,
                frequency,
                original_hash,
            )
        )

        path = save_test_predictions(
            predictions,
            frequency,
        )

        validation_records.append({
            "Frequency": frequency,
            "Model": artifact["model"],
            "Check": "Prediction persistence round-trip",
            "Status": "PASSED",
        })

        prediction_records.append({
            "Frequency": frequency,
            "Model": artifact["model"],
            "Rows": len(predictions),
            "Path":
                path.relative_to(PROJECT_ROOT).as_posix(),
            "SizeMiB":
                path.stat().st_size / (1024 ** 2),
            "SHA256": calculate_hash(path),
            "ModelArtifactSHA256": original_hash,
        })

        all_metrics.append(metrics)

        all_totals.append(
            calculate_period_totals(
                predictions,
                frequency,
            )
        )

        del data, predictions, artifact

        gc.collect()

    metrics = pd.concat(
        all_metrics,
        ignore_index=True,
    )

    totals = pd.concat(
        all_totals,
        ignore_index=True,
    )

    comparison = compare_validation_test(
        metrics,
        manifest,
    )

    validation = pd.DataFrame(
        validation_records
    )

    prediction_manifest = pd.DataFrame(
        prediction_records
    )

    assert len(metrics) == 4

    assert len(comparison) == 2

    assert len(validation) == 56

    assert validation["Status"].eq("PASSED").all()

    assert calculate_hash(MANIFEST_PATH) == manifest_hash

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = {
        "final_test_metrics.csv": metrics,
        "validation_test_comparison.csv": comparison,
        "final_test_period_totals.csv": totals,
        "final_test_validation.csv": validation,
        "final_test_prediction_manifest.csv":
            prediction_manifest,
    }

    for name, report in reports.items():

        report.to_csv(
            REPORT_DIR / name,
            index=False,
        )

    print("\nFINAL TEST METRICS")

    print(
        metrics[[
            "Frequency",
            "Role",
            "Model",
            "MAE",
            "RMSE",
            "WAPE",
            "MASE",
            "BiasPct",
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\nVALIDATION AND TEST COMPARISON")

    print(
        comparison[[
            "Frequency",
            "Model",
            "ValidationMAE",
            "TestMAE",
            "MAEChangePct",
            "TestImprovementVsNaivePct",
        ]]
        .round(6)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Selected models evaluated: 2")

    print("Naive benchmark evaluations: 2")

    print("Evaluation records: 4")

    print(
        f"Validation checks passed: {len(validation)}"
    )

    print("CSV reports generated: 5")

    print("Prediction Parquet files generated: 2")

    print("Model configurations changed: NO")

    print("Models retrained: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("FINAL TEMPORAL TEST EVALUATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
