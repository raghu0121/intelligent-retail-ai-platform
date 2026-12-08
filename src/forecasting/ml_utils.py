
"""Reusable utilities for machine learning demand forecasting."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
    get_feature_columns,
)

from src.demand.dataset_builder import (
    get_dataset_path,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
)

from src.forecasting.forecast_metrics import (
    calculate_training_scales,
    evaluate_forecast,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

SUPPORTED_FREQUENCIES = [
    "D",
    "W-MON",
]

ALLOWED_PARTITIONS = [
    "train",
    "validation",
]

PREDICTION_COLUMN = "PredictedDemand"

FEATURE_DTYPE = np.float32


# ==========================================================
# DATASET LOADING
# ==========================================================


def load_ml_partition(frequency, partition):
    """Load only the required forecasting columns."""

    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    if partition not in ALLOWED_PARTITIONS:
        raise ValueError(
            "Only train and validation are permitted."
        )

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    features = get_feature_columns(
        frequency
    )

    columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        *features,
    ]

    path = get_dataset_path(
        frequency,
        partition,
    )

    if not path.exists():
        raise FileNotFoundError(path)

    started = perf_counter()

    data = pd.read_parquet(
        path,
        columns=columns,
        engine="pyarrow",
    )

    if data.empty:
        raise ValueError(
            f"Empty dataset: {path}"
        )

    if data.isna().any().any():
        raise ValueError(
            f"Missing values in {partition}"
        )

    if data.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError(
            "Duplicate product-period observations."
        )

    if partition == "train":

        if not data[date_column].lt(
            VALIDATION_START
        ).all():
            raise ValueError(
                "Training boundary violation."
            )

    else:

        if not (
            data[date_column].ge(VALIDATION_START)
            & data[date_column].lt(TEST_START)
        ).all():
            raise ValueError(
                "Validation boundary violation."
            )

    print(
        f"Loaded {frequency} {partition}: "
        f"{len(data):,} observations | "
        f"{perf_counter() - started:.4f} seconds"
    )

    return data


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================


def extract_ml_inputs(data, frequency):
    """Extract numerical features, target and product keys."""

    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(
            f"Unsupported frequency: {frequency}"
        )

    features = get_feature_columns(
        frequency
    )

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    required = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        *features,
    ]

    missing = set(required).difference(
        data.columns
    )

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if data.empty:
        raise ValueError(
            "Cannot extract an empty dataset."
        )

    if len(features) != 29:
        raise ValueError(
            "Expected exactly 29 features."
        )

    if len(set(features)) != len(features):
        raise ValueError(
            "Duplicate input features."
        )

    if TARGET_COLUMN in features:
        raise ValueError(
            "Target leakage detected."
        )

    if "StockCode" in features:
        raise ValueError(
            "Raw product identifier in features."
        )

    X = data[features].to_numpy(
        dtype=FEATURE_DTYPE,
        copy=True,
    )

    y = data[TARGET_COLUMN].to_numpy(
        dtype=np.float64,
        copy=True,
    )

    keys = data[
        ["StockCode", date_column]
    ].reset_index(drop=True)

    if not np.isfinite(X).all():
        raise ValueError(
            "Nonfinite input features."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "Nonfinite demand target."
        )

    if (y < 0).any():
        raise ValueError(
            "Negative demand target."
        )

    if keys.isna().any().any():
        raise ValueError(
            "Missing product-period keys."
        )

    if keys.duplicated().any():
        raise ValueError(
            "Duplicate product-period keys."
        )

    return X, y, keys, features


# ==========================================================
# TEMPORAL VALIDATION
# ==========================================================


def validate_ml_partitions(
    train,
    validation,
    frequency,
):
    """Verify chronological and product-cohort integrity."""

    date_column = FEATURE_CONFIG[
        frequency
    ]["DateColumn"]

    features = get_feature_columns(
        frequency
    )

    train_products = set(
        train["StockCode"]
    )

    validation_products = set(
        validation["StockCode"]
    )

    train_dates = train[date_column]

    validation_dates = validation[
        date_column
    ]

    checks = {
        "Training dataset nonempty":
            not train.empty,

        "Validation dataset nonempty":
            not validation.empty,

        "Training before validation":
            train_dates.max()
            < validation_dates.min(),

        "Training boundary correct":
            train_dates.lt(
                VALIDATION_START
            ).all(),

        "Validation start correct":
            validation_dates.ge(
                VALIDATION_START
            ).all(),

        "Validation before test":
            validation_dates.lt(
                TEST_START
            ).all(),

        "Validation products known":
            validation_products.issubset(
                train_products
            ),

        "Training keys unique":
            not train.duplicated(
                ["StockCode", date_column]
            ).any(),

        "Validation keys unique":
            not validation.duplicated(
                ["StockCode", date_column]
            ).any(),

        "Training features available":
            set(features).issubset(
                train.columns
            ),

        "Validation features available":
            set(features).issubset(
                validation.columns
            ),

        "Correct feature count":
            len(features) == 29,

        "Unique feature names":
            len(set(features)) == 29,

        "Target excluded":
            TARGET_COLUMN not in features,

        "Product identifier excluded":
            "StockCode" not in features,

        "Date identifier excluded":
            date_column not in features,

        "Training demand nonnegative":
            train[TARGET_COLUMN].ge(0).all(),

        "Validation demand nonnegative":
            validation[TARGET_COLUMN].ge(0).all(),
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"ML partition validation failed: {failures}"
        )

    print(
        f"ML partition checks passed: "
        f"{len(checks)}/{len(checks)}"
    )

    return len(checks)


# ==========================================================
# PREDICTION POSTPROCESSING
# ==========================================================


def clip_predictions(predictions):
    """Convert negative demand forecasts to zero."""

    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    )

    if predictions.ndim != 1:
        raise ValueError(
            "Predictions must be one-dimensional."
        )

    if predictions.size == 0:
        raise ValueError(
            "Empty predictions."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Nonfinite predictions."
        )

    return np.maximum(
        predictions,
        0.0,
    )


def create_ml_predictions(
    keys,
    actual,
    predicted,
):
    """Create consistent product-level prediction records."""

    actual = np.asarray(
        actual,
        dtype=np.float64,
    )

    predicted = clip_predictions(
        predicted
    )

    if actual.ndim != 1:
        raise ValueError(
            "Actual demand must be one-dimensional."
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            "Nonfinite actual demand."
        )

    if (actual < 0).any():
        raise ValueError(
            "Negative actual demand."
        )

    if not (
        len(keys)
        == len(actual)
        == len(predicted)
    ):
        raise ValueError(
            "Prediction length mismatch."
        )

    result = keys.reset_index(
        drop=True
    ).copy()

    result[TARGET_COLUMN] = actual

    result[PREDICTION_COLUMN] = predicted

    result["Error"] = (
        predicted - actual
    )

    result["AbsoluteError"] = (
        result["Error"].abs()
    )

    result["SquaredError"] = (
        result["Error"] ** 2
    )

    return result


# ==========================================================
# PREDICTION VALIDATION
# ==========================================================


def validate_ml_predictions(
    keys,
    actual,
    predictions,
):
    """Verify prediction integrity and alignment."""

    key_columns = list(
        keys.columns
    )

    predicted = predictions[
        PREDICTION_COLUMN
    ].to_numpy()

    errors = predicted - actual

    checks = {
        "Correct prediction count":
            len(predictions) == len(actual),

        "Correct key count":
            len(predictions) == len(keys),

        "Product-period alignment":
            predictions[key_columns].equals(
                keys.reset_index(drop=True)
            ),

        "Actual target preserved":
            np.array_equal(
                predictions[TARGET_COLUMN],
                actual,
            ),

        "Unique prediction keys":
            not predictions.duplicated(
                key_columns
            ).any(),

        "Finite predictions":
            np.isfinite(predicted).all(),

        "Nonnegative predictions":
            (predicted >= 0).all(),

        "No missing predictions":
            predictions[PREDICTION_COLUMN]
            .notna().all(),

        "Signed errors correct":
            np.allclose(
                predictions["Error"],
                errors,
            ),

        "Absolute errors correct":
            np.allclose(
                predictions["AbsoluteError"],
                np.abs(errors),
            ),

        "Squared errors correct":
            np.allclose(
                predictions["SquaredError"],
                errors ** 2,
            ),

        "Finite squared errors":
            np.isfinite(
                predictions["SquaredError"]
            ).all(),
    }

    failures = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failures:
        raise AssertionError(
            f"Prediction validation failed: {failures}"
        )

    return len(checks)


# ==========================================================
# SHARED MODEL EVALUATION
# ==========================================================


def evaluate_ml_model(
    predictions,
    training_scales,
    frequency,
    model_name,
    dataset_name,
):
    """Evaluate ML forecasts using existing shared metrics."""

    metrics = evaluate_forecast(
        actual=predictions[TARGET_COLUMN],
        predicted=predictions[PREDICTION_COLUMN],
        stock_codes=predictions["StockCode"],
        training_scales=training_scales,
    )

    return {
        "Model": model_name,

        "Frequency": frequency,

        "Dataset": dataset_name.capitalize(),

        "Products": predictions[
            "StockCode"
        ].nunique(),

        **metrics,
    }


def get_ml_training_scales(
    train,
    frequency,
):
    """Calculate MASE scales from training observations."""

    return calculate_training_scales(
        train,
        frequency,
    )
