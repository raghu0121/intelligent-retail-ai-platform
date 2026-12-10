
"""Generate the reserved temporal customer churn test dataset."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.churn.dataset_builder import build_ml_dataset

from src.churn.final_model_selection import load_final_model

from src.churn.hyperparameter_tuning import (
    identify_target,
    identify_metadata,
    load_datasets,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "churn"
    / "test_dataset.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "churn"

TEST_CUTOFF = pd.Timestamp("2011-09-01")

OBSERVATION_DAYS = 180

PREDICTION_DAYS = 90


def validate_test_dataset(
    dataset,
    train,
    validation,
    artifact,
    transactions,
):

    target = identify_target(dataset.columns)

    metadata = identify_metadata(dataset.columns)

    features = [
        column
        for column in dataset.columns
        if column != target
        and column not in metadata
    ]

    observation_start = (
        TEST_CUTOFF
        - pd.Timedelta(days=OBSERVATION_DAYS)
    )

    prediction_end = (
        TEST_CUTOFF
        + pd.Timedelta(days=PREDICTION_DAYS)
    )

    dates = pd.to_datetime(
        transactions["InvoiceDate"]
    )

    observation = transactions.loc[
        dates.ge(observation_start)
        & dates.lt(TEST_CUTOFF)
        & transactions["Customer ID"].notna()
    ]

    future = transactions.loc[
        dates.ge(TEST_CUTOFF)
        & dates.lt(prediction_end)
        & transactions["Customer ID"].notna()
    ]

    expected_customers = set(
        observation["Customer ID"].astype(int)
    )

    returning_customers = set(
        future["Customer ID"].astype(int)
    )

    customer_column = next(
        column
        for column in dataset.columns
        if column.lower().replace(" ", "").replace("_", "")
        == "customerid"
    )

    actual_customers = set(
        dataset[customer_column].astype(int)
    )

    expected_labels = (
        ~dataset[customer_column]
        .astype(int)
        .isin(returning_customers)
    ).astype(int)

    date_columns = [
        column
        for column in metadata
        if column != customer_column
        and pd.api.types.is_datetime64_any_dtype(
            dataset[column]
        )
    ]

    checks = {
        "Test dataset not empty":
            not dataset.empty,

        "Unique column names":
            dataset.columns.is_unique,

        "Training schema reproduced":
            list(dataset.columns) == list(train.columns),

        "Validation schema reproduced":
            list(dataset.columns) == list(validation.columns),

        "Exactly 20 features":
            len(features) == 20,

        "Unique customers":
            dataset[customer_column].is_unique,

        "Correct eligible customer population":
            actual_customers == expected_customers,

        "Correct customer count":
            len(dataset) == len(expected_customers),

        "No missing customer IDs":
            dataset[customer_column].notna().all(),

        "No missing feature values":
            dataset[features].notna().all().all(),

        "Finite feature values":
            np.isfinite(
                dataset[features].to_numpy(dtype=float)
            ).all(),

        "Binary target":
            set(dataset[target].unique()) == {0, 1},

        "No missing target values":
            dataset[target].notna().all(),

        "Independently reproduced churn labels":
            np.array_equal(
                dataset[target].to_numpy(),
                expected_labels.to_numpy(),
            ),

        "Complete observation horizon":
            dates.min() <= observation_start,

        "Complete prediction horizon":
            dates.max() >= prediction_end,

        "Selected model features available":
            set(artifact["FeatureColumns"])
            .issubset(features),

        "Correct locked test cutoff":
            pd.Timestamp(artifact["TestCutoff"])
            == TEST_CUTOFF,

        "Training precedes test":
            pd.Timestamp(artifact["TrainCutoff"])
            < TEST_CUTOFF,

        "Validation precedes test":
            pd.Timestamp(artifact["ValidationCutoff"])
            < TEST_CUTOFF,

        "Correct observation window":
            artifact["ObservationWindowDays"]
            == OBSERVATION_DAYS,

        "Correct prediction horizon":
            artifact["PredictionHorizonDays"]
            == PREDICTION_DAYS,
    }

    for column in date_columns:

        checks[f"Correct snapshot date: {column}"] = (
            dataset[column].eq(TEST_CUTOFF).all()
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
    print("RESERVED CUSTOMER CHURN TEST DATASET")
    print("=" * 70)

    if TEST_PATH.exists():

        raise FileExistsError(
            "Reserved test dataset already exists. "
            "Inspect the existing dataset before replacing it."
        )

    artifact = load_final_model()

    print("Locked model:", artifact["ModelFamily"])

    train, validation = load_datasets()

    transactions = load_processed_data()

    print("Transactions loaded:", len(transactions))

    print("Test cutoff:", TEST_CUTOFF.date())

    dataset = build_ml_dataset(
        transactions,
        TEST_CUTOFF,
    )

    if not isinstance(dataset, pd.DataFrame):

        raise TypeError(
            "Expected build_ml_dataset to return a DataFrame."
        )

    checks = validate_test_dataset(
        dataset,
        train,
        validation,
        artifact,
        transactions,
    )

    target = identify_target(dataset.columns)

    TEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = TEST_PATH.with_suffix(
        ".parquet.tmp"
    )

    dataset.to_parquet(
        temporary_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    restored = pd.read_parquet(
        temporary_path
    )

    pd.testing.assert_frame_equal(
        dataset.reset_index(drop=True),
        restored,
    )

    temporary_path.replace(TEST_PATH)

    summary = pd.DataFrame([{
        "Dataset": "ReservedTest",
        "CutoffDate": TEST_CUTOFF.date().isoformat(),
        "ObservationDays": OBSERVATION_DAYS,
        "PredictionDays": PREDICTION_DAYS,
        "Customers": len(dataset),
        "Features": 20,
        "ChurnedCustomers": int(dataset[target].sum()),
        "ReturningCustomers": int(
            dataset[target].eq(0).sum()
        ),
        "ChurnRatePct": float(
            dataset[target].mean() * 100
        ),
    }])

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        REPORT_DIR / "final_churn_test_dataset_summary.csv",
        index=False,
    )

    checks.to_csv(
        REPORT_DIR / "final_churn_test_dataset_validation.csv",
        index=False,
    )

    print("\nTEST DATASET SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Dataset shape:", dataset.shape)

    print("Validation checks passed:", len(checks))

    print("Parquet round-trip: PASSED")

    print("CSV reports generated: 2")

    print("Model retrained: NO")

    print("Model predictions generated: NO")

    print("Saved dataset:", TEST_PATH)

    print(
        f"Execution time: "
        f"{perf_counter() - started:.2f}s"
    )

    print("RESERVED TEST DATASET COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
