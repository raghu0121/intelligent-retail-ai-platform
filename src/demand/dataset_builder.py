
"""Build reproducible forecast-ready retail demand datasets."""

import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.demand.demand_preparation import (
    prepare_demand_data,
)

from src.demand.demand_aggregation import (
    aggregate_daily_demand,
    aggregate_weekly_demand,
)

from src.demand.demand_patterns import (
    regularize_demand,
    mark_complete_periods,
)

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
    create_demand_features,
    get_model_ready_features,
    get_feature_columns,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
    build_temporal_splits,
    get_forecasting_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FORECAST_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
)

PARTITION_NAMES = [
    "train",
    "validation",
    "test",
]

FREQUENCY_NAMES = {
    "D": "daily",
    "W-MON": "weekly",
}

AGGREGATION_FUNCTIONS = {
    "D": aggregate_daily_demand,
    "W-MON": aggregate_weekly_demand,
}


def get_dataset_path(frequency, partition):
    """Return the location of a forecasting partition."""

    if frequency not in FREQUENCY_NAMES:
        raise ValueError("Unsupported forecasting frequency")

    if partition not in PARTITION_NAMES:
        raise ValueError("Unsupported dataset partition")

    return (
        FORECAST_DATA_DIR
        / FREQUENCY_NAMES[frequency]
        / f"{partition}.parquet"
    )


def build_feature_dataset(
    demand,
    frequency,
    dataset_start,
    dataset_end,
    observation_end,
):
    """Integrate aggregation, regularization and feature creation."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    aggregate = AGGREGATION_FUNCTIONS[frequency]

    aggregated = aggregate(demand)

    print(f"Aggregated shape: {aggregated.shape}")

    regular = regularize_demand(
        aggregated,
        date_column,
        frequency,
        observation_end,
    )

    del aggregated

    regular = mark_complete_periods(
        regular,
        date_column,
        frequency,
        dataset_start,
        dataset_end,
    )

    print(f"Regularized shape: {regular.shape}")

    features = create_demand_features(
        regular,
        frequency,
    )

    del regular

    print(f"Feature dataset shape: {features.shape}")

    ready = get_model_ready_features(
        features,
        frequency,
    )

    removed = len(features) - len(ready)

    del features

    gc.collect()

    print(f"Warm-up rows removed: {removed:,}")
    print(f"Model-ready shape: {ready.shape}")

    return ready


def save_forecasting_partition(
    data,
    frequency,
    partition,
):
    """Save a forecasting partition in compressed Parquet."""

    path = get_dataset_path(
        frequency,
        partition,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".parquet.tmp"
    )

    data.to_parquet(
        temporary_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    temporary_path.replace(path)

    size_mib = path.stat().st_size / 1024**2

    print(
        f"Saved {partition}: "
        f"{len(data):,} rows | "
        f"{size_mib:.2f} MiB"
    )

    return path


def load_forecasting_partition(
    frequency,
    partition,
):
    """Load an existing forecast-ready dataset."""

    path = get_dataset_path(
        frequency,
        partition,
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Forecasting dataset not found: {path}"
        )

    return pd.read_parquet(
        path,
        engine="pyarrow",
    )


def validate_saved_partition(
    original,
    frequency,
    partition,
):
    """Verify the saved dataset against its source."""

    path = get_dataset_path(
        frequency,
        partition,
    )

    restored = load_forecasting_partition(
        frequency,
        partition,
    )

    X, y, keys = get_forecasting_inputs(
        restored,
        frequency,
    )

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    expected_columns = [
        "StockCode",
        date_column,
        TARGET_COLUMN,
        *get_feature_columns(frequency),
    ]

    try:
        pd.testing.assert_frame_equal(
            original.reset_index(drop=True),
            restored,
            check_exact=True,
        )

        values_preserved = True

    except AssertionError as error:

        print(error)

        values_preserved = False

    checks = {
        "Parquet file exists":
            path.is_file(),

        "Parquet file not empty":
            path.stat().st_size > 0,

        "Dataset shape preserved":
            restored.shape == original.shape,

        "Expected column structure":
            list(restored.columns) == expected_columns,

        "Original values preserved exactly":
            values_preserved,

        "No duplicate observation keys":
            not keys.duplicated().any(),

        "No missing input features":
            not X.isna().any().any(),

        "Finite input features":
            np.isfinite(
                X.to_numpy(dtype="float64")
            ).all(),

        "Nonnegative target":
            y.notna().all()
            and y.ge(0).all(),

        "Input-target alignment":
            X.index.equals(y.index)
            and X.index.equals(keys.index),

        "Chronological ordering":
            keys[date_column].is_monotonic_increasing,
    }

    if partition == "train":

        boundary_valid = (
            restored[date_column]
            .lt(VALIDATION_START)
            .all()
        )

    elif partition == "validation":

        boundary_valid = (
            restored[date_column].ge(VALIDATION_START)
            & restored[date_column].lt(TEST_START)
        ).all()

    else:

        boundary_valid = (
            restored[date_column]
            .ge(TEST_START)
            .all()
        )

    checks["Correct chronological boundaries"] = (
        boundary_valid
    )

    results = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    passed = results["Status"].eq("PASSED").sum()

    print(f"\n{partition.upper()} STORAGE VALIDATION")

    print(results.to_string(index=False))

    print(
        f"Validation checks passed: "
        f"{passed}/{len(results)}"
    )

    if passed != len(results):
        raise AssertionError(
            f"Storage validation failed: "
            f"{frequency}/{partition}"
        )

    return len(results)


def build_forecasting_datasets(
    demand,
    frequency,
    dataset_start,
    dataset_end,
    observation_end,
):
    """Build and persist one forecasting frequency."""

    frequency_name = FREQUENCY_NAMES[frequency]

    print(f"\n{frequency_name.upper()} DATASET CONSTRUCTION")
    print("=" * 70)

    ready = build_feature_dataset(
        demand,
        frequency,
        dataset_start,
        dataset_end,
        observation_end,
    )

    partitions, eligibility, split_checks = (
        build_temporal_splits(
            ready,
            frequency,
        )
    )

    total_checks = len(split_checks)

    del ready

    gc.collect()

    records = []

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    for name, partition in zip(
        PARTITION_NAMES,
        partitions,
    ):

        path = save_forecasting_partition(
            partition,
            frequency,
            name,
        )

        total_checks += validate_saved_partition(
            partition,
            frequency,
            name,
        )

        records.append({
            "Frequency": frequency_name,
            "Partition": name,
            "Observations": len(partition),
            "Products":
                partition["StockCode"].nunique(),
            "Features":
                len(get_feature_columns(frequency)),
            "StartDate":
                partition[date_column].min(),
            "EndDate":
                partition[date_column].max(),
            "StorageMiB":
                path.stat().st_size / 1024**2,
        })

    print(
        f"\nTraining-derived eligible products: "
        f"{eligibility['Eligible'].sum():,}"
    )

    print(
        f"{frequency_name.upper()} validation checks: "
        f"{total_checks}"
    )

    return records, total_checks


def main():
    """Build daily and weekly forecast-ready datasets."""

    start_time = perf_counter()

    print("FORECAST-READY DATASET PIPELINE")
    print("=" * 70)

    df = load_processed_data()

    observation_end = (
        df["InvoiceDate"].max().normalize()
    )

    dataset_start = (
        df["InvoiceDate"].min().normalize()
        + pd.Timedelta(days=1)
    )

    dataset_end = (
        observation_end - pd.Timedelta(days=1)
    )

    demand = prepare_demand_data(df)

    del df

    gc.collect()

    print(f"\nMerchandise transactions: {len(demand):,}")

    print(f"Complete observation start: {dataset_start}")
    print(f"Complete observation end: {dataset_end}")

    all_records = []

    total_checks = 0

    for frequency in ["D", "W-MON"]:

        records, checks = build_forecasting_datasets(
            demand,
            frequency,
            dataset_start,
            dataset_end,
            observation_end,
        )

        all_records.extend(records)

        total_checks += checks

        gc.collect()

    summary = pd.DataFrame(all_records)

    print("\nFINAL FORECASTING DATASET SUMMARY")
    print("=" * 70)

    print(
        summary.round({
            "StorageMiB": 2,
        }).to_string(index=False)
    )

    total_observations = (
        summary["Observations"].sum()
    )

    total_storage = (
        summary["StorageMiB"].sum()
    )

    print(
        f"\nTotal saved datasets: "
        f"{len(summary)}"
    )

    print(
        f"Total saved observations across frequencies: "
        f"{total_observations:,}"
    )

    print(
        f"Total dataset storage: "
        f"{total_storage:.2f} MiB"
    )

    print(
        f"Total validation checks: "
        f"{total_checks}"
    )

    elapsed = perf_counter() - start_time

    print(
        f"Execution time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nFORECAST-READY DATASET CONSTRUCTION COMPLETED")


if __name__ == "__main__":
    main()
