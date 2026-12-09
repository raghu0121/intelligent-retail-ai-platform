
"""Reusable one-step demand forecasting inference interface."""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.final_model_refit import (
    calculate_hash,
    load_model_artifact,
    ML_FAMILIES,
)

from src.forecasting.model_selection import (
    MANIFEST_PATH,
    load_locked_selection,
)

from src.forecasting.final_test_evaluation import (
    predict_ml,
    verify_refit_fingerprint,
)

from src.forecasting.forecast_uncertainty import (
    create_prediction_interval,
)

from src.demand.dataset_builder import (
    load_forecasting_partition,
)

from src.forecasting.product_diagnostics import (
    load_verified_predictions,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

PARAMETER_PATH = (
    REPORT_DIR / "forecast_interval_parameters.json"
)

CALIBRATION_PATH = (
    REPORT_DIR / "forecast_interval_calibration.csv"
)

DATE_COLUMNS = {
    "D": "DemandDate",
    "W-MON": "WeekStart",
}

COVERAGE_LEVELS = (80, 90, 95)

TARGET_COLUMN = "DemandQuantity"

PREDICTION_COLUMN = "PredictedDemand"


# ==========================================================
# LOAD UNCERTAINTY PARAMETERS
# ==========================================================


def load_interval_parameters(frequency, model_name):
    """Load and verify pretest calibration parameters."""

    if frequency not in DATE_COLUMNS:
        raise ValueError("Unsupported frequency.")

    manifest = json.loads(
        PARAMETER_PATH.read_text(encoding="utf-8")
    )

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported interval schema.")

    if manifest["test_used_for_calibration"] is not False:
        raise ValueError("Invalid calibration provenance.")

    if (
        manifest["selection_manifest_sha256"]
        != calculate_hash(MANIFEST_PATH)
    ):
        raise RuntimeError(
            "Selection manifest fingerprint mismatch."
        )

    if (
        manifest["calibration_report_sha256"]
        != calculate_hash(CALIBRATION_PATH)
    ):
        raise RuntimeError(
            "Calibration report fingerprint mismatch."
        )

    parameters = {}

    for record in manifest["parameters"]:

        if record["frequency"] != frequency:
            continue

        if record["model"] != model_name:
            raise ValueError("Calibration model mismatch.")

        level = int(
            round(record["coverage"] * 100)
        )

        quantile = float(record["quantile"])

        if level in parameters:
            raise ValueError("Duplicate coverage level.")

        if not np.isfinite(quantile) or quantile < 0:
            raise ValueError("Invalid interval quantile.")

        parameters[level] = quantile

    if set(parameters) != set(COVERAGE_LEVELS):
        raise ValueError("Missing interval coverage levels.")

    quantiles = [
        parameters[level]
        for level in COVERAGE_LEVELS
    ]

    if not np.all(np.diff(quantiles) >= 0):
        raise ValueError("Nonmonotonic interval quantiles.")

    calibration = pd.read_csv(CALIBRATION_PATH)

    calibration = calibration.loc[
        calibration["Frequency"].eq(frequency)
        & calibration["Model"].eq(model_name)
    ]

    if len(calibration) != 3:
        raise ValueError("Invalid calibration records.")

    for level, quantile in parameters.items():

        rows = calibration.loc[
            calibration["NominalCoveragePct"].eq(level)
        ]

        if len(rows) != 1:
            raise ValueError("Invalid calibration level.")

        if not np.isclose(
            rows["ResidualQuantile"].iloc[0],
            quantile,
        ):
            raise RuntimeError(
                "Calibration quantile mismatch."
            )

    return parameters


# ==========================================================
# INFERENCE ENGINE
# ==========================================================


class DemandForecastEngine:
    """Generate one-step forecasts from a saved model snapshot."""

    def __init__(self, frequency):

        if frequency not in DATE_COLUMNS:
            raise ValueError(
                f"Unsupported frequency: {frequency}"
            )

        self.frequency = frequency

        self.date_column = DATE_COLUMNS[frequency]

        self.step = pd.Timedelta(
            days=1 if frequency == "D" else 7
        )

        self.model_hash = verify_refit_fingerprint(
            frequency
        )

        self.artifact = load_model_artifact(
            frequency
        )

        self.model_name = self.artifact["model"]

        self.family = self.artifact["family"]

        selection = load_locked_selection()

        selected = selection["selected_models"][
            frequency
        ]

        if self.model_name != selected["model"]:
            raise ValueError("Locked model mismatch.")

        if self.family != selected["family"]:
            raise ValueError("Locked family mismatch.")

        if (
            self.family not in ML_FAMILIES
            and self.family != "SES"
        ):
            raise NotImplementedError(
                f"Unsupported inference family: {self.family}"
            )

        self.parameters = load_interval_parameters(
            frequency,
            self.model_name,
        )

        self.last_dates = self.artifact[
            "last_observation_dates"
        ]

        self.known_products = set(
            self.last_dates
        )

    def get_required_columns(self):
        """Return required inference input columns."""

        columns = [
            "StockCode",
            self.date_column,
        ]

        if self.family in ML_FAMILIES:

            columns.extend(
                self.artifact["features"]
            )

        return columns

    def validate_input(self, data):
        """Validate one-step requests against saved history."""

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a DataFrame.")

        if data.empty:
            raise ValueError("Empty inference input.")

        if not data.columns.is_unique:
            raise ValueError("Duplicate input columns.")

        required = self.get_required_columns()

        missing = [
            column
            for column in required
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing inference columns: {missing}"
            )

        # Explicitly exclude actual future demand.

        frame = data[required].copy()

        if frame.isna().any().any():
            raise ValueError("Missing inference values.")

        frame["StockCode"] = (
            frame["StockCode"].astype(str)
        )

        frame[self.date_column] = pd.to_datetime(
            frame[self.date_column],
            errors="raise",
        )

        if frame["StockCode"].duplicated().any():
            raise ValueError(
                "Only one forecast per product is allowed."
            )

        unknown = (
            set(frame["StockCode"])
            - self.known_products
        )

        if unknown:
            raise ValueError(
                f"Unknown products: {sorted(unknown)[:10]}"
            )

        previous = pd.to_datetime(
            frame["StockCode"].map(self.last_dates)
        )

        expected = previous + self.step

        if not frame[self.date_column].eq(
            expected
        ).all():
            raise ValueError(
                "Forecast dates must be exactly one period "
                "after the saved historical observation."
            )

        if self.frequency == "W-MON":

            if not frame[self.date_column].dt.day_of_week.eq(
                0
            ).all():
                raise ValueError(
                    "Weekly forecast dates must be Mondays."
                )

        if self.family in ML_FAMILIES:

            features = self.artifact["features"]

            values = frame[features].to_numpy(
                dtype=np.float64
            )

            if not np.isfinite(values).all():
                raise ValueError(
                    "Nonfinite inference features."
                )

        return frame.reset_index(drop=True)

    def predict_ses(self, frame):
        """Forecast the next period from saved SES levels."""

        states = self.artifact["states"]

        predictions = []

        for code, date in frame[[
            "StockCode",
            self.date_column,
        ]].itertuples(index=False, name=None):

            if code not in states:
                raise ValueError(
                    f"Missing SES state for {code}"
                )

            level, last_date = states[code]

            if pd.Timestamp(last_date) + self.step != date:
                raise ValueError(
                    f"SES state date mismatch for {code}"
                )

            level = float(level)

            if not np.isfinite(level) or level < 0:
                raise ValueError(
                    f"Invalid SES level for {code}"
                )

            predictions.append(level)

        return np.asarray(
            predictions,
            dtype=np.float64,
        )

    def predict(self, data):
        """Generate point forecasts and calibrated intervals."""

        frame = self.validate_input(data)

        if self.family in ML_FAMILIES:

            predicted = predict_ml(
                frame,
                self.artifact,
            )

        elif self.family == "SES":

            predicted = self.predict_ses(frame)

        else:

            raise NotImplementedError(
                self.family
            )

        predicted = np.asarray(
            predicted,
            dtype=np.float64,
        )

        if predicted.shape != (len(frame),):
            raise ValueError("Prediction shape mismatch.")

        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite predictions.")

        if (predicted < 0).any():
            raise ValueError("Negative predictions.")

        result = frame[[
            "StockCode",
            self.date_column,
        ]].copy()

        result["Frequency"] = self.frequency

        result["Model"] = self.model_name

        result[PREDICTION_COLUMN] = predicted

        for level in COVERAGE_LEVELS:

            lower, upper = create_prediction_interval(
                predicted,
                self.parameters[level],
            )

            result[f"Lower{level}"] = lower

            result[f"Upper{level}"] = upper

        return result

    def get_metadata(self):
        """Return model information for future API integration."""

        return {
            "frequency": self.frequency,

            "model": self.model_name,

            "family": self.family,

            "known_products": len(
                self.known_products
            ),

            "required_columns":
                self.get_required_columns(),

            "coverage_levels":
                list(COVERAGE_LEVELS),

            "forecast_horizon_periods": 1,

            "model_sha256": self.model_hash,

            "state_policy": "frozen_snapshot",

            "strict_conformal_guarantee": False,
        }


# ==========================================================
# HISTORICAL INFERENCE DEMONSTRATION
# ==========================================================


def create_demo_input(engine):
    """Extract the first test period for each eligible product."""

    data = load_forecasting_partition(
        engine.frequency,
        "test",
    )

    date_column = engine.date_column

    first_period = (
        data.sort_values(
            ["StockCode", date_column]
        )
        .drop_duplicates(
            "StockCode",
            keep="first",
        )
    )

    required = engine.get_required_columns()

    demo = first_period[required].copy()

    if TARGET_COLUMN in demo.columns:
        raise AssertionError(
            "Future actual demand entered inference input."
        )

    return demo.reset_index(drop=True)


# ==========================================================
# VALIDATE INFERENCE OUTPUT
# ==========================================================


def validate_inference(
    engine,
    inputs,
    predictions,
    repeated,
    reference,
):
    """Reconcile inference against saved first-period predictions."""

    date_column = engine.date_column

    keys = [
        "StockCode",
        date_column,
    ]

    comparison = predictions.merge(
        reference[
            keys + [PREDICTION_COLUMN]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
        suffixes=("", "_Reference"),
    )

    point = predictions[PREDICTION_COLUMN]

    checks = {
        "Correct prediction count":
            len(predictions) == len(inputs),

        "Unique forecast keys":
            not predictions.duplicated(keys).any(),

        "Product order preserved":
            predictions["StockCode"].tolist()
            == inputs["StockCode"].astype(str).tolist(),

        "Forecast dates preserved":
            predictions[date_column].equals(
                pd.to_datetime(inputs[date_column])
            ),

        "Correct model":
            predictions["Model"].eq(
                engine.model_name
            ).all(),

        "Correct frequency":
            predictions["Frequency"].eq(
                engine.frequency
            ).all(),

        "Finite point forecasts":
            np.isfinite(point).all(),

        "Nonnegative point forecasts":
            point.ge(0).all(),

        "Actual demand excluded from input":
            TARGET_COLUMN not in inputs.columns,

        "Actual demand excluded from output":
            TARGET_COLUMN not in predictions.columns,

        "All reference predictions matched":
            comparison[
                PREDICTION_COLUMN + "_Reference"
            ].notna().all(),

        "Original test predictions reproduced":
            np.allclose(
                comparison[PREDICTION_COLUMN],
                comparison[
                    PREDICTION_COLUMN + "_Reference"
                ],
                rtol=1e-5,
                atol=1e-5,
            ),

        "Repeated inference deterministic":
            predictions.equals(repeated),

        "80 percent interval nested in 90":
            (
                predictions["Lower90"].le(
                    predictions["Lower80"]
                )
                & predictions["Upper90"].ge(
                    predictions["Upper80"]
                )
            ).all(),

        "90 percent interval nested in 95":
            (
                predictions["Lower95"].le(
                    predictions["Lower90"]
                )
                & predictions["Upper95"].ge(
                    predictions["Upper90"]
                )
            ).all(),

        "Saved model artifact unchanged":
            verify_refit_fingerprint(
                engine.frequency
            ) == engine.model_hash,
    }

    for level in COVERAGE_LEVELS:

        lower = predictions[f"Lower{level}"]

        upper = predictions[f"Upper{level}"]

        expected_lower, expected_upper = (
            create_prediction_interval(
                point.to_numpy(),
                engine.parameters[level],
            )
        )

        checks.update({

            f"{level}: finite bounds":
                np.isfinite(lower).all()
                and np.isfinite(upper).all(),

            f"{level}: nonnegative lower bound":
                lower.ge(0).all(),

            f"{level}: point inside interval":
                (
                    lower.le(point)
                    & upper.ge(point)
                ).all(),

            f"{level}: lower bound correct":
                np.allclose(
                    lower,
                    expected_lower,
                ),

            f"{level}: upper bound correct":
                np.allclose(
                    upper,
                    expected_upper,
                ),
        })

    records = []

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{status} | {name}")

        records.append({
            "Frequency": engine.frequency,

            "Model": engine.model_name,

            "Check": name,

            "Status": status,
        })

        if not passed:
            raise AssertionError(name)

    return records


# ==========================================================
# INVALID INPUT TESTS
# ==========================================================


def validate_input_rejections(engine, inputs):
    """Verify that invalid requests are rejected."""

    sample = inputs.head(2).copy()

    unknown = sample.copy()

    unknown["StockCode"] = "__UNKNOWN_PRODUCT__"

    invalid_date = sample.copy()

    invalid_date[engine.date_column] = (
        invalid_date[engine.date_column]
        + engine.step
    )

    duplicate = pd.concat(
        [sample, sample],
        ignore_index=True,
    )

    missing = sample.drop(
        columns=["StockCode"]
    )

    null_input = sample.copy()

    null_input[engine.date_column] = pd.NaT

    cases = {
        "Empty request rejected":
            sample.iloc[:0],

        "Unknown product rejected":
            unknown,

        "Incorrect horizon rejected":
            invalid_date,

        "Duplicate product rejected":
            duplicate,

        "Missing required column rejected":
            missing,

        "Missing input value rejected":
            null_input,
    }

    if engine.family in ML_FAMILIES:

        invalid_features = sample.copy()

        feature = engine.artifact["features"][0]

        invalid_features[feature] = np.inf

        cases["Nonfinite feature rejected"] = (
            invalid_features
        )

    records = []

    for name, invalid in cases.items():

        try:

            engine.predict(invalid)

        except ValueError:

            print(f"PASSED | {name}")

            records.append({
                "Frequency": engine.frequency,

                "Model": engine.model_name,

                "Check": name,

                "Status": "PASSED",
            })

        else:

            raise AssertionError(
                f"Invalid input accepted: {name}"
            )

    return records


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    print("=" * 70)

    print("DEMAND FORECASTING INFERENCE PIPELINE")

    print("=" * 70)

    manifest_hash = calculate_hash(
        MANIFEST_PATH
    )

    parameter_hash = calculate_hash(
        PARAMETER_PATH
    )

    all_examples = []

    all_checks = []

    all_summaries = []

    all_metadata = []

    for frequency in DATE_COLUMNS:

        print("\n" + "=" * 70)

        print(f"INFERENCE: {frequency}")

        print("=" * 70)

        engine = DemandForecastEngine(
            frequency
        )

        inputs = create_demo_input(
            engine
        )

        reference = load_verified_predictions(
            frequency
        )

        prediction_started = perf_counter()

        predictions = engine.predict(
            inputs
        )

        elapsed = (
            perf_counter() - prediction_started
        )

        repeated = engine.predict(
            inputs
        )

        all_checks.extend(
            validate_inference(
                engine,
                inputs,
                predictions,
                repeated,
                reference,
            )
        )

        all_checks.extend(
            validate_input_rejections(
                engine,
                inputs,
            )
        )

        example = predictions.head(10).copy()

        example = example.rename(
            columns={
                engine.date_column: "ForecastDate"
            }
        )

        all_examples.append(example)

        all_metadata.append(
            engine.get_metadata()
        )

        all_summaries.append({
            "Frequency": frequency,

            "Model": engine.model_name,

            "ProductsForecasted":
                len(predictions),

            "ForecastStart":
                predictions[
                    engine.date_column
                ].min(),

            "ForecastEnd":
                predictions[
                    engine.date_column
                ].max(),

            "InferenceSeconds": elapsed,

            "PredictionsPerSecond":
                len(predictions) / elapsed,

            "ForecastHorizonPeriods": 1,

            "Status": "PASSED",
        })

        print(
            f"Products forecasted: "
            f"{len(predictions):,}"
        )

        print(
            f"Inference time: {elapsed:.6f} seconds"
        )

        print(
            predictions.head(5)
            .to_string(index=False)
        )

        del engine, inputs, reference

    examples = pd.concat(
        all_examples,
        ignore_index=True,
    )

    validation = pd.DataFrame(
        all_checks
    )

    summary = pd.DataFrame(
        all_summaries
    )

    assert len(summary) == 2

    assert len(examples) == 20

    assert len(validation) == 75

    assert validation["Status"].eq(
        "PASSED"
    ).all()

    assert calculate_hash(
        MANIFEST_PATH
    ) == manifest_hash

    assert calculate_hash(
        PARAMETER_PATH
    ) == parameter_hash

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = {
        "forecast_inference_examples.csv":
            examples,

        "forecast_inference_summary.csv":
            summary,

        "forecast_inference_validation.csv":
            validation,
    }

    for name, report in reports.items():

        report.to_csv(
            REPORT_DIR / name,
            index=False,
        )

    metadata_path = (
        REPORT_DIR
        / "forecast_inference_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,

                "models": all_metadata,

                "selection_manifest_sha256":
                    manifest_hash,

                "interval_parameters_sha256":
                    parameter_hash,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nINFERENCE SUMMARY")

    print(
        summary.to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Inference models verified: 2")

    print(
        f"Product-frequency forecasts: "
        f"{summary['ProductsForecasted'].sum():,}"
    )

    print(
        f"Validation checks passed: {len(validation)}"
    )

    print("CSV reports generated: 3")

    print("JSON metadata files generated: 1")

    print("Models retrained: NO")

    print("Final model artifacts changed: NO")

    print("Future actual demand required: NO")

    print(
        f"Total execution time: "
        f"{perf_counter() - started:.4f} seconds"
    )

    print("FORECAST INFERENCE PIPELINE COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
