
"""Estimate empirical demand forecast prediction intervals."""

import gc
import json

from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

from src.demand.dataset_builder import (
    load_forecasting_partition,
)

from src.forecasting.model_selection import (
    load_locked_selection,
    MANIFEST_PATH,
)

from src.forecasting.final_model_refit import (
    calculate_hash,
    refit_ml_model,
    refit_statistical_model,
    initialize_baseline,
    ML_FAMILIES,
    STATEFUL_FAMILIES,
)

from src.forecasting.final_test_evaluation import (
    predict_selected_model,
    verify_refit_fingerprint,
    PREDICTION_DIR,
)

from src.forecasting.product_diagnostics import (
    load_verified_predictions,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

FIGURE_DIR = REPORT_DIR / "figures"

INTERVAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "prediction_intervals"
)

FREQUENCY_NAMES = {
    "D": "daily",
    "W-MON": "weekly",
}

DATE_COLUMNS = {
    "D": "DemandDate",
    "W-MON": "WeekStart",
}

COVERAGE_LEVELS = [
    0.80,
    0.90,
    0.95,
]

VALIDATION_START = pd.Timestamp("2011-04-11")

TEST_START = pd.Timestamp("2011-08-01")

TARGET_COLUMN = "DemandQuantity"

PREDICTION_COLUMN = "PredictedDemand"


# ==========================================================
# CALIBRATION QUANTILES
# ==========================================================


def calculate_residual_quantile(
    residuals,
    coverage,
):
    """Calculate a finite-sample adjusted empirical quantile."""

    residuals = np.asarray(
        residuals,
        dtype=np.float64,
    )

    if residuals.ndim != 1:
        raise ValueError(
            "Residuals must be one-dimensional."
        )

    if len(residuals) == 0:
        raise ValueError("Empty calibration residuals.")

    if not np.isfinite(residuals).all():
        raise ValueError("Nonfinite residuals.")

    if (residuals < 0).any():
        raise ValueError(
            "Absolute residuals must be nonnegative."
        )

    if not 0 < coverage < 1:
        raise ValueError("Invalid coverage level.")

    n = len(residuals)

    rank = int(
        np.ceil((n + 1) * coverage)
    )

    if rank > n:
        raise ValueError(
            "Insufficient calibration observations."
        )

    quantile = np.partition(
        residuals,
        rank - 1,
    )[rank - 1]

    return float(quantile)


# ==========================================================
# PREDICTION INTERVAL CONSTRUCTION
# ==========================================================


def create_prediction_interval(
    predictions,
    quantile,
):
    """Construct nonnegative symmetric-error intervals."""

    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    )

    if predictions.ndim != 1:
        raise ValueError(
            "Predictions must be one-dimensional."
        )

    if len(predictions) == 0:
        raise ValueError("Empty predictions.")

    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite predictions.")

    if (predictions < 0).any():
        raise ValueError("Negative point forecasts.")

    if not np.isfinite(quantile) or quantile < 0:
        raise ValueError("Invalid residual quantile.")

    lower = np.maximum(
        0.0,
        predictions - quantile,
    )

    upper = predictions + quantile

    return lower, upper


# ==========================================================
# INTERVAL METRICS
# ==========================================================


def evaluate_prediction_interval(
    actual,
    lower,
    upper,
    coverage,
):
    """Calculate empirical coverage and interval quality."""

    actual = np.asarray(
        actual,
        dtype=np.float64,
    )

    lower = np.asarray(
        lower,
        dtype=np.float64,
    )

    upper = np.asarray(
        upper,
        dtype=np.float64,
    )

    if not (
        actual.ndim == lower.ndim == upper.ndim == 1
        and actual.shape == lower.shape == upper.shape
    ):
        raise ValueError("Interval shape mismatch.")

    if len(actual) == 0:
        raise ValueError("Empty interval evaluation.")

    if not all(
        np.isfinite(x).all()
        for x in [actual, lower, upper]
    ):
        raise ValueError("Nonfinite interval values.")

    if (actual < 0).any() or (lower < 0).any():
        raise ValueError("Negative demand or bounds.")

    if (upper < lower).any():
        raise ValueError("Reversed interval bounds.")

    if not 0 < coverage < 1:
        raise ValueError("Invalid coverage level.")

    covered = (
        (actual >= lower)
        & (actual <= upper)
    )

    below = actual < lower

    above = actual > upper

    width = upper - lower

    alpha = 1 - coverage

    interval_score = (
        width
        + (2 / alpha)
        * np.maximum(lower - actual, 0)
        + (2 / alpha)
        * np.maximum(actual - upper, 0)
    )

    empirical_coverage = (
        100 * covered.mean()
    )

    return {
        "Observations": len(actual),

        "NominalCoveragePct":
            100 * coverage,

        "EmpiricalCoveragePct":
            empirical_coverage,

        "CoverageGapPctPoints":
            empirical_coverage - 100 * coverage,

        "BelowLowerPct":
            100 * below.mean(),

        "AboveUpperPct":
            100 * above.mean(),

        "MeanIntervalWidth":
            width.mean(),

        "MedianIntervalWidth":
            np.median(width),

        "MeanIntervalScore":
            interval_score.mean(),
    }


# ==========================================================
# SYNTHETIC ALGORITHM VALIDATION
# ==========================================================


def validate_uncertainty_algorithm():
    """Verify quantile and interval calculations."""

    residuals = np.arange(
        1,
        101,
        dtype=np.float64,
    )

    q80 = calculate_residual_quantile(
        residuals,
        0.80,
    )

    q90 = calculate_residual_quantile(
        residuals,
        0.90,
    )

    q95 = calculate_residual_quantile(
        residuals,
        0.95,
    )

    lower, upper = create_prediction_interval(
        [0, 5, 20],
        10,
    )

    metrics = evaluate_prediction_interval(
        [0, 10, 40],
        lower,
        upper,
        0.80,
    )

    checks = {
        "80 percent quantile":
            q80 == 81,

        "90 percent quantile":
            q90 == 91,

        "95 percent quantile":
            q95 == 96,

        "Quantiles monotonic":
            q80 <= q90 <= q95,

        "Lower bounds clipped":
            np.array_equal(
                lower,
                [0, 0, 10],
            ),

        "Upper bounds correct":
            np.array_equal(
                upper,
                [10, 15, 30],
            ),

        "Coverage calculation correct":
            np.isclose(
                metrics["EmpiricalCoveragePct"],
                200 / 3,
            ),

        "Upper exceedance correct":
            np.isclose(
                metrics["AboveUpperPct"],
                100 / 3,
            ),

        "Lower exceedance correct":
            metrics["BelowLowerPct"] == 0,

        "Mean width correct":
            metrics["MeanIntervalWidth"] == 15,

        "Interval score correct":
            np.isclose(
                metrics["MeanIntervalScore"],
                145 / 3,
            ),

        "Coverage components reconcile":
            np.isclose(
                metrics["EmpiricalCoveragePct"]
                + metrics["BelowLowerPct"]
                + metrics["AboveUpperPct"],
                100,
            ),
    }

    for name, passed in checks.items():

        print(
            f"{'PASSED' if passed else 'FAILED'}"
            f" | {name}"
        )

        if not passed:
            raise AssertionError(name)

    return len(checks)


# ==========================================================
# PRETEST CALIBRATION DATA
# ==========================================================


def load_calibration_data(frequency):
    """Load training and validation without reading test data."""

    date_column = DATE_COLUMNS[frequency]

    train = load_forecasting_partition(
        frequency,
        "train",
    )

    validation = load_forecasting_partition(
        frequency,
        "validation",
    )

    train[date_column] = pd.to_datetime(train[date_column])

    validation[date_column] = pd.to_datetime(validation[date_column])

    train = train.sort_values(["StockCode", date_column]).reset_index(drop=True)

    validation = validation.sort_values(["StockCode", date_column]).reset_index(drop=True)

    for data in [train, validation]:

        if data.empty:
            raise ValueError("Empty calibration partition.")

        if data.duplicated(
            ["StockCode", date_column]
        ).any():
            raise ValueError(
                "Duplicate calibration keys."
            )

    if train[date_column].max() >= VALIDATION_START:
        raise ValueError("Training boundary violated.")

    if (
        validation[date_column].min()
        < VALIDATION_START
    ):
        raise ValueError("Validation boundary violated.")

    if validation[date_column].max() >= TEST_START:
        raise ValueError("Test leakage into calibration.")

    if not set(
        validation["StockCode"]
    ).issubset(
        train["StockCode"]
    ):
        raise ValueError("Unexpected cold-start products.")

    step = pd.Timedelta(
        days=1 if frequency == "D" else 7
    )

    for data in [train, validation]:

        differences = data.groupby(
            "StockCode"
        )[date_column].diff().dropna()

        if not differences.eq(step).all():
            raise ValueError(
                "Nonconsecutive calibration history."
            )

    last_train = train.groupby(
        "StockCode"
    )[date_column].max()

    first_validation = validation.groupby(
        "StockCode"
    )[date_column].min()

    previous = last_train.reindex(
        first_validation.index
    )

    if not first_validation.eq(
        previous + step
    ).all():
        raise ValueError(
            "Training-validation history gap."
        )

    return train, validation


# ==========================================================
# TEMPORARY TRAINING-ONLY MODEL
# ==========================================================


def fit_calibration_model(
    train,
    frequency,
    selected,
):
    """Reconstruct the selected model using training data only."""

    family = selected["family"]

    if family in ML_FAMILIES:

        fitted = refit_ml_model(
            train,
            frequency,
            selected,
        )

    elif family in STATEFUL_FAMILIES:

        fitted = refit_statistical_model(
            train,
            frequency,
            selected,
        )

    else:

        fitted = initialize_baseline(
            train,
            frequency,
            selected,
        )

    artifact = {
        **fitted,

        "frequency": frequency,

        "model": selected["model"],

        "family": family,

        "configuration":
            selected["configuration"],
    }

    return artifact


# ==========================================================
# CALIBRATION RESIDUALS
# ==========================================================


def calibrate_frequency(
    frequency,
    selected,
):
    """Generate pretest residuals and freeze interval quantiles."""

    date_column = DATE_COLUMNS[frequency]

    train, validation = load_calibration_data(
        frequency
    )

    print(
        f"Training observations: {len(train):,}"
    )

    print(
        f"Calibration observations: {len(validation):,}"
    )

    artifact = fit_calibration_model(
        train,
        frequency,
        selected,
    )

    predictions = predict_selected_model(
        validation,
        frequency,
        artifact,
    )

    actual = validation[TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    residuals = np.abs(
        actual - predictions
    )

    if len(residuals) != len(validation):
        raise ValueError(
            "Calibration prediction count mismatch."
        )

    if not np.isfinite(residuals).all():
        raise ValueError("Nonfinite calibration residuals.")

    calibration_mae = residuals.mean()

    records = []

    for coverage in COVERAGE_LEVELS:

        quantile = calculate_residual_quantile(
            residuals,
            coverage,
        )

        lower, upper = create_prediction_interval(
            predictions,
            quantile,
        )

        metrics = evaluate_prediction_interval(
            actual,
            lower,
            upper,
            coverage,
        )

        records.append({
            "Frequency": frequency,

            "Model": selected["model"],

            "CalibrationDataset": "Validation",

            "TrainingObservations": len(train),

            "CalibrationObservations":
                len(validation),

            "CalibrationProducts":
                validation["StockCode"].nunique(),

            "CalibrationStart":
                validation[date_column].min(),

            "CalibrationEnd":
                validation[date_column].max(),

            "CalibrationMAE":
                calibration_mae,

            "NominalCoveragePct":
                coverage * 100,

            "ResidualQuantile":
                quantile,

            "CalibrationCoveragePct":
                metrics["EmpiricalCoveragePct"],
        })

    del train, validation, artifact

    gc.collect()

    return pd.DataFrame(records)


# ==========================================================
# FREEZE CALIBRATION PARAMETERS
# ==========================================================


def save_calibration_parameters(calibration):
    """Persist interval parameters before reading test predictions."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        REPORT_DIR
        / "forecast_interval_calibration.csv"
    )

    temporary = path.with_suffix(".csv.tmp")

    calibration.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)

    manifest = {
        "schema_version": 1,

        "method":
            "Empirical absolute residual quantiles",

        "calibration_dataset": "Validation",

        "coverage_levels": COVERAGE_LEVELS,

        "forecasting_strategy": "rolling_one_step",

        "calibration_grouping":
            "Pooled observations within frequency",

        "selection_manifest_sha256":
            calculate_hash(MANIFEST_PATH),

        "calibration_report_sha256":
            calculate_hash(path),

        "test_used_for_calibration": False,

        "strict_conformal_guarantee": False,

        "parameters": [],
    }

    for row in calibration.itertuples():

        manifest["parameters"].append({
            "frequency": row.Frequency,

            "model": row.Model,

            "coverage":
                row.NominalCoveragePct / 100,

            "quantile":
                row.ResidualQuantile,

            "calibration_observations":
                int(row.CalibrationObservations),
        })

    manifest_path = (
        REPORT_DIR
        / "forecast_interval_parameters.json"
    )

    temporary = manifest_path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(manifest_path)

    print(
        "Calibration parameters frozen "
        "before test evaluation."
    )

    return manifest_path


# ==========================================================
# TEST INTERVAL EVALUATION
# ==========================================================


def evaluate_test_intervals(
    frequency,
    calibration,
):
    """Apply frozen calibration quantiles to test predictions."""

    data = load_verified_predictions(
        frequency
    )

    date_column = DATE_COLUMNS[frequency]

    parameters = calibration.loc[
        calibration["Frequency"].eq(frequency)
    ].sort_values(
        "NominalCoveragePct"
    )

    actual = data[TARGET_COLUMN].to_numpy(
        dtype=np.float64
    )

    predicted = data[PREDICTION_COLUMN].to_numpy(
        dtype=np.float64
    )

    report = data[[
        "StockCode",
        date_column,
        TARGET_COLUMN,
        PREDICTION_COLUMN,
        "Model",
        "Frequency",
    ]].copy()

    records = []

    group_records = []

    for row in parameters.itertuples():

        coverage = row.NominalCoveragePct / 100

        level = int(
            round(row.NominalCoveragePct)
        )

        lower, upper = create_prediction_interval(
            predicted,
            row.ResidualQuantile,
        )

        report[f"Lower{level}"] = lower

        report[f"Upper{level}"] = upper

        report[f"Covered{level}"] = (
            (actual >= lower)
            & (actual <= upper)
        )

        metrics = evaluate_prediction_interval(
            actual,
            lower,
            upper,
            coverage,
        )

        records.append({
            "Frequency": frequency,

            "Model": row.Model,

            "Dataset": "Test",

            "ResidualQuantile":
                row.ResidualQuantile,

            **metrics,
        })

        for name, mask in [

            ("ZeroDemand", actual == 0),

            ("PositiveDemand", actual > 0),

        ]:

            if not mask.any():
                continue

            group_metrics = (
                evaluate_prediction_interval(
                    actual[mask],
                    lower[mask],
                    upper[mask],
                    coverage,
                )
            )

            group_records.append({
                "Frequency": frequency,

                "Model": row.Model,

                "DemandGroup": name,

                **group_metrics,
            })

    return (
        report,
        pd.DataFrame(records),
        pd.DataFrame(group_records),
    )


# ==========================================================
# VALIDATION
# ==========================================================


def validate_interval_results(
    report,
    metrics,
    calibration,
    frequency,
):
    """Validate interval integrity and coverage arithmetic."""

    date_column = DATE_COLUMNS[frequency]

    calibration = calibration.loc[
        calibration["Frequency"].eq(frequency)
    ].sort_values(
        "NominalCoveragePct"
    )

    actual = report[TARGET_COLUMN].to_numpy()

    predicted = report[
        PREDICTION_COLUMN
    ].to_numpy()

    checks = {
        "Three coverage levels":
            len(metrics) == 3,

        "Three calibration quantiles":
            len(calibration) == 3,

        "Calibration precedes test":
            pd.to_datetime(
                calibration["CalibrationEnd"]
            ).lt(TEST_START).all(),

        "Reserved test boundary respected":
            report[date_column].min() >= TEST_START,

        "Unique product-period records":
            not report.duplicated(
                ["StockCode", date_column]
            ).any(),

        "Finite actual demand":
            np.isfinite(actual).all(),

        "Finite point forecasts":
            np.isfinite(predicted).all(),

        "Nonnegative point forecasts":
            (predicted >= 0).all(),

        "Nonnegative calibration quantiles":
            calibration["ResidualQuantile"]
            .ge(0).all(),

        "Monotonic calibration quantiles":
            calibration["ResidualQuantile"]
            .is_monotonic_increasing,

        "Coverage within valid range":
            metrics["EmpiricalCoveragePct"]
            .between(0, 100).all(),

        "Coverage components reconcile":
            np.allclose(
                metrics["EmpiricalCoveragePct"]
                + metrics["BelowLowerPct"]
                + metrics["AboveUpperPct"],
                100,
            ),

        "Nonnegative interval scores":
            metrics["MeanIntervalScore"]
            .ge(0).all(),

        "Evaluation observation counts correct":
            metrics["Observations"]
            .eq(len(report)).all(),

        "80 percent interval nested in 90":
            (
                report["Lower90"].le(
                    report["Lower80"]
                )
                & report["Upper90"].ge(
                    report["Upper80"]
                )
            ).all(),

        "90 percent interval nested in 95":
            (
                report["Lower95"].le(
                    report["Lower90"]
                )
                & report["Upper95"].ge(
                    report["Upper90"]
                )
            ).all(),

        "Coverage increases with interval level":
            metrics.sort_values(
                "NominalCoveragePct"
            )["EmpiricalCoveragePct"]
            .is_monotonic_increasing,

        "Width increases with interval level":
            metrics.sort_values(
                "NominalCoveragePct"
            )["MeanIntervalWidth"]
            .is_monotonic_increasing,
    }

    for level in [80, 90, 95]:

        lower = report[
            f"Lower{level}"
        ].to_numpy()

        upper = report[
            f"Upper{level}"
        ].to_numpy()

        covered = report[
            f"Covered{level}"
        ].to_numpy()

        row = metrics.loc[
            metrics["NominalCoveragePct"].eq(level)
        ].iloc[0]

        checks.update({

            f"{level}: finite bounds":
                np.isfinite(lower).all()
                and np.isfinite(upper).all(),

            f"{level}: nonnegative lower bounds":
                (lower >= 0).all(),

            f"{level}: point forecast inside bounds":
                (
                    (lower <= predicted)
                    & (predicted <= upper)
                ).all(),

            f"{level}: correct coverage flags":
                np.array_equal(
                    covered,
                    (actual >= lower)
                    & (actual <= upper),
                ),

            f"{level}: coverage reconciled":
                np.isclose(
                    row["EmpiricalCoveragePct"],
                    100 * covered.mean(),
                ),

            f"{level}: interval width reconciled":
                np.isclose(
                    row["MeanIntervalWidth"],
                    (upper - lower).mean(),
                ),
        })

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
            "Frequency": frequency,

            "Check": name,

            "Status": status,
        })

        if not passed:
            raise AssertionError(name)

    return records


# ==========================================================
# SAVE INTERVAL DATA
# ==========================================================


def save_interval_predictions(
    report,
    frequency,
):
    """Persist detailed prediction intervals locally."""

    INTERVAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        INTERVAL_DIR
        / (
            FREQUENCY_NAMES[frequency]
            + "_prediction_intervals.parquet"
        )
    )

    temporary = path.with_suffix(
        ".parquet.tmp"
    )

    report.to_parquet(
        temporary,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    temporary.replace(path)

    restored = pd.read_parquet(path)

    pd.testing.assert_frame_equal(
        report,
        restored,
    )

    return {
        "Frequency": frequency,

        "Path":
            path.relative_to(
                PROJECT_ROOT
            ).as_posix(),

        "Rows": len(report),

        "SHA256": calculate_hash(path),

        "SizeMiB":
            path.stat().st_size / (1024 ** 2),
    }


# ==========================================================
# VISUALIZATIONS
# ==========================================================


def save_figure(fig, name):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / name

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    with Image.open(path) as image:

        image.verify()

    with Image.open(path) as image:

        image.load()

        width, height = image.size

    return {
        "Figure": name,

        "Width": width,

        "Height": height,

        "Status": "PASSED",
    }


def create_visualizations(
    metrics,
    groups,
    frequency,
):
    """Visualize empirical coverage and interval sharpness."""

    name = FREQUENCY_NAMES[frequency]

    label = name.capitalize()

    metrics = metrics.sort_values(
        "NominalCoveragePct"
    )

    records = []

    # 1. Nominal versus empirical coverage

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="gray",
        label="Ideal calibration",
    )

    ax.plot(
        metrics["NominalCoveragePct"],
        metrics["EmpiricalCoveragePct"],
        marker="o",
        linewidth=2,
        label="Observed test coverage",
    )

    ax.set_xlim(0, 100)

    ax.set_ylim(0, 102)

    ax.set_title(
        f"{label}: Prediction Interval Calibration"
    )

    ax.set_xlabel("Nominal coverage (%)")

    ax.set_ylabel("Empirical coverage (%)")

    ax.legend()

    records.append(
        save_figure(
            fig,
            f"{name}_interval_calibration.png",
        )
    )

    # 2. Interval width

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        metrics["NominalCoveragePct"]
        .astype(int).astype(str) + "%",
        metrics["MeanIntervalWidth"],
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    ax.margins(y=0.15)

    ax.set_title(
        f"{label}: Prediction Interval Width"
    )

    ax.set_xlabel("Nominal coverage")

    ax.set_ylabel("Mean width (units)")

    records.append(
        save_figure(
            fig,
            f"{name}_interval_width.png",
        )
    )

    # 3. Coverage by demand group

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for group, subset in groups.groupby(
        "DemandGroup"
    ):

        subset = subset.sort_values(
            "NominalCoveragePct"
        )

        ax.plot(
            subset["NominalCoveragePct"],
            subset["EmpiricalCoveragePct"],
            marker="o",
            label=group,
        )

    ax.plot(
        [80, 95],
        [80, 95],
        linestyle="--",
        color="gray",
        label="Nominal coverage",
    )

    ax.set_ylim(0, 102)

    ax.set_title(
        f"{label}: Coverage by Demand Group"
    )

    ax.set_xlabel("Nominal coverage (%)")

    ax.set_ylabel("Empirical coverage (%)")

    ax.legend()

    records.append(
        save_figure(
            fig,
            f"{name}_interval_demand_groups.png",
        )
    )

    return records


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("FORECAST UNCERTAINTY ESTIMATION")

    print("=" * 70)

    synthetic_checks = (
        validate_uncertainty_algorithm()
    )

    manifest = load_locked_selection()

    original_manifest_hash = calculate_hash(
        MANIFEST_PATH
    )

    original_model_hashes = {
        frequency:
            verify_refit_fingerprint(frequency)
        for frequency in FREQUENCY_NAMES
    }

    calibration_records = []

    # Phase 1: Pretest calibration only

    for frequency in FREQUENCY_NAMES:

        print("\n" + "=" * 70)

        print(f"PRETEST CALIBRATION: {frequency}")

        print("=" * 70)

        selected = manifest[
            "selected_models"
        ][frequency]

        calibration_records.append(
            calibrate_frequency(
                frequency,
                selected,
            )
        )

    calibration = pd.concat(
        calibration_records,
        ignore_index=True,
    )

    assert len(calibration) == 6

    parameter_path = save_calibration_parameters(
        calibration
    )

    parameter_hash = calculate_hash(
        parameter_path
    )

    # Reload frozen parameters from disk.

    calibration = pd.read_csv(
        REPORT_DIR
        / "forecast_interval_calibration.csv"
    )

    # Phase 2: Test evaluation without recalibration

    all_metrics = []

    all_groups = []

    all_checks = []

    all_figures = []

    all_predictions = []

    for frequency in FREQUENCY_NAMES:

        print("\n" + "=" * 70)

        print(f"TEST INTERVAL EVALUATION: {frequency}")

        print("=" * 70)

        report, metrics, groups = (
            evaluate_test_intervals(
                frequency,
                calibration,
            )
        )

        all_checks.extend(
            validate_interval_results(
                report,
                metrics,
                calibration,
                frequency,
            )
        )

        all_predictions.append(
            save_interval_predictions(
                report,
                frequency,
            )
        )

        all_checks.append({
            "Frequency": frequency,

            "Check":
                "Interval persistence round-trip",

            "Status": "PASSED",
        })

        all_figures.extend(
            create_visualizations(
                metrics,
                groups,
                frequency,
            )
        )

        all_metrics.append(metrics)

        all_groups.append(groups)

        del report

        gc.collect()

    metrics = pd.concat(
        all_metrics,
        ignore_index=True,
    )

    groups = pd.concat(
        all_groups,
        ignore_index=True,
    )

    validation = pd.DataFrame(
        all_checks
    )

    figures = pd.DataFrame(
        all_figures
    )

    prediction_manifest = pd.DataFrame(
        all_predictions
    )

    assert len(metrics) == 6

    assert len(validation) == 74

    assert len(figures) == 6

    assert validation["Status"].eq(
        "PASSED"
    ).all()

    assert calculate_hash(
        parameter_path
    ) == parameter_hash

    assert calculate_hash(
        MANIFEST_PATH
    ) == original_manifest_hash

    for frequency, original_hash in (
        original_model_hashes.items()
    ):

        assert verify_refit_fingerprint(
            frequency
        ) == original_hash

    reports = {
        "forecast_interval_test_metrics.csv":
            metrics,

        "forecast_interval_group_metrics.csv":
            groups,

        "forecast_interval_validation.csv":
            validation,

        "forecast_interval_figure_validation.csv":
            figures,

        "forecast_interval_prediction_manifest.csv":
            prediction_manifest,
    }

    for name, report in reports.items():

        report.to_csv(
            REPORT_DIR / name,
            index=False,
        )

    print("\nCALIBRATION PARAMETERS")

    print(
        calibration[[
            "Frequency",
            "Model",
            "CalibrationObservations",
            "NominalCoveragePct",
            "ResidualQuantile",
            "CalibrationCoveragePct",
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nTEST INTERVAL PERFORMANCE")

    print(
        metrics[[
            "Frequency",
            "Model",
            "NominalCoveragePct",
            "EmpiricalCoveragePct",
            "CoverageGapPctPoints",
            "MeanIntervalWidth",
            "MeanIntervalScore",
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)

    print(
        f"Synthetic checks passed: {synthetic_checks}"
    )

    print(
        f"Interval validation checks: {len(validation)}"
    )

    print(
        f"Total checks: "
        f"{synthetic_checks + len(validation)}"
    )

    print("Calibration configurations: 6")

    print("Test interval evaluations: 6")

    print("CSV reports generated: 6")

    print("JSON parameter manifests generated: 1")

    print("Figures verified: 6")

    print("Interval Parquet files generated: 2")

    print("Test used for calibration: NO")

    print("Final model artifacts changed: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("FORECAST UNCERTAINTY ESTIMATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
