
"""Audit temporal integrity of the forecasting dataset pipeline."""

import gc
from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.demand.demand_preparation import (
    prepare_demand_data,
)

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
    get_feature_columns,
)

from src.demand.temporal_split import (
    VALIDATION_START,
    TEST_START,
    determine_training_eligibility,
    get_forecasting_inputs,
)

from src.demand.dataset_builder import (
    build_feature_dataset,
    load_forecasting_partition,
)


def run_checks(checks, title):
    """Print validation results and reject failed checks."""

    results = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print(f"\n{title}")
    print("-" * 70)

    print(results.to_string(index=False))

    passed = results["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(results)}"
    )

    if passed != len(results):

        raise AssertionError(
            f"{title} failed"
        )

    return len(results)


def reconstruct_training_dataset(
    historical_demand,
    frequency,
    dataset_start,
):
    """Rebuild training using only pre-validation transactions."""

    training_end = (
        VALIDATION_START - pd.Timedelta(days=1)
    )

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    if not historical_demand["DemandDate"].lt(
        VALIDATION_START
    ).all():

        raise ValueError(
            "Future transactions entered training reconstruction"
        )

    ready = build_feature_dataset(
        historical_demand,
        frequency,
        dataset_start,
        training_end,
        training_end,
    )

    eligibility = determine_training_eligibility(
        ready,
        frequency,
    )

    eligible_codes = eligibility.loc[
        eligibility["Eligible"],
        "StockCode",
    ]

    reconstructed = (
        ready.loc[
            ready["StockCode"].isin(eligible_codes)
        ]
        .sort_values([date_column, "StockCode"])
        .reset_index(drop=True)
    )

    del ready

    gc.collect()

    return reconstructed


def validate_training_reconstruction(
    historical_demand,
    frequency,
    dataset_start,
):
    """Compare saved training data with historical reconstruction."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    feature_columns = get_feature_columns(frequency)

    print("\nRECONSTRUCTING TRAINING HISTORY")
    print("=" * 70)

    reconstructed = reconstruct_training_dataset(
        historical_demand,
        frequency,
        dataset_start,
    )

    saved = load_forecasting_partition(
        frequency,
        "train",
    )

    saved = (
        saved.sort_values(
            [date_column, "StockCode"]
        )
        .reset_index(drop=True)
    )

    key_columns = ["StockCode", date_column]

    keys_match = saved[key_columns].equals(
        reconstructed[key_columns]
    )

    targets_match = saved[TARGET_COLUMN].equals(
        reconstructed[TARGET_COLUMN]
    )

    columns_match = (
        list(saved.columns)
        == list(reconstructed.columns)
    )

    feature_checks = {}

    # Compare one feature at a time to reduce peak memory.
    for feature in feature_columns:

        if len(saved) != len(reconstructed):

            feature_checks[feature] = False

        else:

            feature_checks[feature] = np.allclose(
                saved[feature].to_numpy(),
                reconstructed[feature].to_numpy(),
                rtol=1e-10,
                atol=1e-8,
                equal_nan=False,
            )

    checks = {
        "Historical transactions precede validation":
            historical_demand["DemandDate"]
            .lt(VALIDATION_START).all(),

        "Reconstructed training not empty":
            not reconstructed.empty,

        "Saved training not empty":
            not saved.empty,

        "Training shapes match":
            saved.shape == reconstructed.shape,

        "Column structures match":
            columns_match,

        "Training observation keys match":
            keys_match,

        "Training targets match exactly":
            targets_match,

        "Training product cohorts match":
            set(saved["StockCode"])
            == set(reconstructed["StockCode"]),

        "Reconstructed dates precede validation":
            reconstructed[date_column]
            .lt(VALIDATION_START).all(),

        "No duplicate reconstructed keys":
            not reconstructed.duplicated(
                key_columns
            ).any(),
    }

    for feature, passed in feature_checks.items():

        checks[
            f"Historical reconstruction: {feature}"
        ] = passed

    total_checks = run_checks(
        checks,
        "HISTORICAL RECONSTRUCTION VALIDATION",
    )

    print(
        f"\nTraining observations compared: "
        f"{len(saved):,}"
    )

    print(
        f"Training feature values compared: "
        f"{len(saved) * len(feature_columns):,}"
    )

    training_codes = set(saved["StockCode"])

    training_end = saved[date_column].max()

    del saved, reconstructed

    gc.collect()

    return (
        total_checks,
        training_codes,
        training_end,
    )


def validate_saved_partitions(
    frequency,
    training_codes,
    training_end,
    dataset_end,
):
    """Audit persisted validation and test partitions."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    feature_columns = get_feature_columns(frequency)

    total_checks = 0

    previous_end = training_end

    for name in ["validation", "test"]:

        data = load_forecasting_partition(
            frequency,
            name,
        )

        X, y, keys = get_forecasting_inputs(
            data,
            frequency,
        )

        if name == "validation":

            boundary_valid = (
                data[date_column].ge(VALIDATION_START)
                & data[date_column].lt(TEST_START)
            ).all()

        else:

            boundary_valid = (
                data[date_column].ge(TEST_START)
            ).all()

        if frequency == "W-MON":

            period_end = (
                data[date_column]
                + pd.Timedelta(days=6)
            )

            alignment_valid = (
                data[date_column]
                .dt.day_of_week.eq(0).all()
            )

        else:

            period_end = data[date_column]

            alignment_valid = (
                data[date_column].eq(
                    data[date_column].dt.normalize()
                ).all()
            )

        checks = {
            "Partition not empty":
                not data.empty,

            "Correct chronological boundaries":
                boundary_valid,

            "Strict separation from previous partition":
                data[date_column].min() > previous_end,

            "Products belong to training cohort":
                set(data["StockCode"])
                .issubset(training_codes),

            "No duplicate observation keys":
                not keys.duplicated().any(),

            "Chronological ordering":
                keys[date_column]
                .is_monotonic_increasing,

            "Correct period alignment":
                alignment_valid,

            "No incomplete final periods":
                period_end.le(dataset_end).all(),

            "Expected feature count":
                X.shape[1] == 29,

            "Expected input feature names":
                list(X.columns) == feature_columns,

            "Current target excluded from inputs":
                TARGET_COLUMN not in X.columns,

            "No missing inputs":
                not X.isna().any().any(),

            "All inputs finite":
                all(
                    np.isfinite(
                        X[column].to_numpy()
                    ).all()
                    for column in feature_columns
                ),

            "Input-target alignment":
                X.index.equals(y.index)
                and X.index.equals(keys.index),
        }

        total_checks += run_checks(
            checks,
            f"{name.upper()} TEMPORAL AUDIT",
        )

        previous_end = period_end.max()

        del data, X, y, keys, period_end

        gc.collect()

    return total_checks


def main():
    """Run historical reconstruction and partition integrity audits."""

    start_time = perf_counter()

    print("END-TO-END TEMPORAL LEAKAGE AUDIT")
    print("=" * 70)

    df = load_processed_data()

    dataset_start = (
        df["InvoiceDate"].min().normalize()
        + pd.Timedelta(days=1)
    )

    dataset_end = (
        df["InvoiceDate"].max().normalize()
        - pd.Timedelta(days=1)
    )

    # Remove future transactions before demand preparation.
    historical_transactions = df.loc[
        df["InvoiceDate"].lt(VALIDATION_START)
    ].copy()

    del df

    historical_demand = prepare_demand_data(
        historical_transactions
    )

    del historical_transactions

    gc.collect()

    print(
        f"\nHistorical merchandise transactions: "
        f"{len(historical_demand):,}"
    )

    print(
        f"Latest historical demand date: "
        f"{historical_demand['DemandDate'].max()}"
    )

    total_checks = 0

    for frequency in ["D", "W-MON"]:

        name = (
            "DAILY" if frequency == "D"
            else "WEEKLY"
        )

        print(f"\n{name} TEMPORAL AUDIT")
        print("=" * 70)

        (
            reconstruction_checks,
            training_codes,
            training_end,
        ) = validate_training_reconstruction(
            historical_demand,
            frequency,
            dataset_start,
        )

        # Weekly training targets cover seven days.
        if frequency == "W-MON":

            training_end += pd.Timedelta(days=6)

        partition_checks = validate_saved_partitions(
            frequency,
            training_codes,
            training_end,
            dataset_end,
        )

        total_checks += (
            reconstruction_checks
            + partition_checks
        )

        gc.collect()

    elapsed = perf_counter() - start_time

    print(f"\nTotal validation checks: {total_checks}")

    print(f"Execution time: {elapsed:.4f} seconds")

    print("\nEND-TO-END TEMPORAL VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
