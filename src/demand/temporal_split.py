
"""Chronological splitting for retail demand forecasting."""

import numpy as np
import pandas as pd

from src.demand.demand_features import (
    FEATURE_CONFIG,
    TARGET_COLUMN,
    get_feature_columns,
)


# Fixed chronological boundaries.
VALIDATION_START = pd.Timestamp("2011-04-11")
TEST_START = pd.Timestamp("2011-08-01")

# Initial training-only product eligibility policy.
MINIMUM_TRAINING_PERIODS = {
    "D": 28,
    "W-MON": 13,
}

MINIMUM_NONZERO_TRAINING_PERIODS = 2


def validate_split_configuration():
    """Validate chronological boundary configuration."""

    if VALIDATION_START >= TEST_START:
        raise ValueError(
            "Validation must begin before testing"
        )

    if VALIDATION_START.day_of_week != 0:
        raise ValueError(
            "Validation must begin on Monday"
        )

    if TEST_START.day_of_week != 0:
        raise ValueError(
            "Testing must begin on Monday"
        )


def split_by_date(data, frequency):
    """Split observations using fixed chronological dates."""

    validate_split_configuration()

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    if data.empty:
        raise ValueError("Cannot split an empty dataset")

    if data[date_column].isna().any():
        raise ValueError("Missing observation dates")

    if data.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError("Duplicate product-period keys")

    ordered = data.sort_values(
        [date_column, "StockCode"]
    )

    train = ordered.loc[
        ordered[date_column].lt(VALIDATION_START)
    ].reset_index(drop=True)

    validation = ordered.loc[
        ordered[date_column].ge(VALIDATION_START)
        & ordered[date_column].lt(TEST_START)
    ].reset_index(drop=True)

    test = ordered.loc[
        ordered[date_column].ge(TEST_START)
    ].reset_index(drop=True)

    if any(
        partition.empty
        for partition in [train, validation, test]
    ):
        raise ValueError(
            "At least one chronological partition is empty"
        )

    return train, validation, test


def determine_training_eligibility(train, frequency):
    """Determine product eligibility using training data only."""

    summary = (
        train.groupby("StockCode")[TARGET_COLUMN]
        .agg(
            TrainingPeriods="size",
            NonzeroTrainingPeriods=lambda x: x.gt(0).sum(),
            TrainingQuantity="sum",
        )
        .reset_index()
    )

    summary["Eligible"] = (
        summary["TrainingPeriods"].ge(
            MINIMUM_TRAINING_PERIODS[frequency]
        )
        & summary["NonzeroTrainingPeriods"].ge(
            MINIMUM_NONZERO_TRAINING_PERIODS
        )
    )

    return summary


def filter_eligible_products(
    train,
    validation,
    test,
    eligibility,
):
    """Apply the same training-derived product policy."""

    eligible_codes = eligibility.loc[
        eligibility["Eligible"],
        "StockCode",
    ]

    if eligible_codes.empty:
        raise ValueError(
            "No products meet training eligibility requirements"
        )

    partitions = []

    for partition in [train, validation, test]:

        filtered = partition.loc[
            partition["StockCode"].isin(eligible_codes)
        ].reset_index(drop=True)

        if filtered.empty:
            raise ValueError(
                "Eligibility filtering produced an empty partition"
            )

        partitions.append(filtered)

    return tuple(partitions)


def get_forecasting_inputs(data, frequency):
    """Separate model inputs, target and observation identifiers."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    feature_columns = get_feature_columns(frequency)

    X = data[feature_columns]

    y = data[TARGET_COLUMN]

    keys = data[["StockCode", date_column]]

    return X, y, keys


def summarize_partitions(partitions, frequency):
    """Create a summary of chronological partitions."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    total_rows = sum(
        len(partition)
        for partition in partitions
    )

    records = []

    for name, partition in zip(
        ["Training", "Validation", "Test"],
        partitions,
    ):

        records.append({
            "Dataset": name,
            "Observations": len(partition),
            "ObservationSharePct":
                100 * len(partition) / total_rows,
            "Products":
                partition["StockCode"].nunique(),
            "StartDate":
                partition[date_column].min(),
            "EndDate":
                partition[date_column].max(),
        })

    return pd.DataFrame(records)


def validate_temporal_splits(
    original,
    raw_partitions,
    eligible_partitions,
    eligibility,
    frequency,
):
    """Validate partition integrity and temporal isolation."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    feature_columns = get_feature_columns(frequency)

    raw_train, raw_validation, raw_test = raw_partitions

    train, validation, test = eligible_partitions

    eligible_codes = set(
        eligibility.loc[
            eligibility["Eligible"],
            "StockCode",
        ]
    )

    train_codes = set(train["StockCode"])
    validation_codes = set(validation["StockCode"])
    test_codes = set(test["StockCode"])

    expected_eligible_rows = original[
        "StockCode"
    ].isin(eligible_codes).sum()

    key_columns = ["StockCode", date_column]

    original_keys = pd.MultiIndex.from_frame(
        original[key_columns]
    )

    partition_keys = pd.MultiIndex.from_frame(
        pd.concat(
            [
                raw_train[key_columns],
                raw_validation[key_columns],
                raw_test[key_columns],
            ],
            ignore_index=True,
        )
    )

    checks = {
        "Validation boundary precedes test boundary":
            VALIDATION_START < TEST_START,

        "Validation boundary is Monday":
            VALIDATION_START.day_of_week == 0,

        "Test boundary is Monday":
            TEST_START.day_of_week == 0,

        "Raw training partition not empty":
            not raw_train.empty,

        "Raw validation partition not empty":
            not raw_validation.empty,

        "Raw test partition not empty":
            not raw_test.empty,

        "Training partition not empty":
            not train.empty,

        "Validation partition not empty":
            not validation.empty,

        "Test partition not empty":
            not test.empty,

        "Training strictly precedes validation":
            raw_train[date_column].max()
            < raw_validation[date_column].min(),

        "Validation strictly precedes test":
            raw_validation[date_column].max()
            < raw_test[date_column].min(),

        "Training respects date boundary":
            raw_train[date_column]
            .lt(VALIDATION_START).all(),

        "Validation respects date boundaries":
            (
                raw_validation[date_column]
                .ge(VALIDATION_START)
                & raw_validation[date_column]
                .lt(TEST_START)
            ).all(),

        "Test respects date boundary":
            raw_test[date_column]
            .ge(TEST_START).all(),

        "Raw observation counts reconcile":
            sum(map(len, raw_partitions))
            == len(original),

        "No duplicated keys across raw partitions":
            partition_keys.is_unique,

        "All original observation keys preserved":
            original_keys.difference(
                partition_keys
            ).empty
            and partition_keys.difference(
                original_keys
            ).empty,

        "Eligible observation counts reconcile":
            sum(map(len, eligible_partitions))
            == expected_eligible_rows,

        "Training products match eligibility":
            train_codes == eligible_codes,

        "Validation products observed in training":
            validation_codes.issubset(train_codes),

        "Test products observed in training":
            test_codes.issubset(train_codes),

        "Eligible products have sufficient history":
            eligibility.loc[
                eligibility["Eligible"],
                "TrainingPeriods",
            ].ge(
                MINIMUM_TRAINING_PERIODS[frequency]
            ).all(),

        "Eligible products have nonzero history":
            eligibility.loc[
                eligibility["Eligible"],
                "NonzeroTrainingPeriods",
            ].ge(
                MINIMUM_NONZERO_TRAINING_PERIODS
            ).all(),

        "Target excluded from model inputs":
            TARGET_COLUMN not in feature_columns,

        "Expected feature count":
            len(feature_columns) == 29,
    }

    # Check each partition separately.
    for name, partition in zip(
        ["Training", "Validation", "Test"],
        eligible_partitions,
    ):

        X, y, keys = get_forecasting_inputs(
            partition,
            frequency,
        )

        checks[f"{name}: input-target alignment"] = (
            X.index.equals(y.index)
            and X.index.equals(keys.index)
        )

        checks[f"{name}: no missing inputs"] = (
            not X.isna().any().any()
        )

        checks[f"{name}: finite inputs"] = (
            np.isfinite(
                X.to_numpy(dtype="float64")
            ).all()
        )

        checks[f"{name}: valid target"] = (
            y.notna().all()
            and y.ge(0).all()
        )

        checks[f"{name}: unique observation keys"] = (
            not keys.duplicated().any()
        )

        checks[f"{name}: chronological ordering"] = (
            keys[date_column].is_monotonic_increasing
        )

        # Verify filtering did not alter observation values.
        raw_partition = {
            "Training": raw_train,
            "Validation": raw_validation,
            "Test": raw_test,
        }[name]

        expected = raw_partition.loc[
            raw_partition["StockCode"].isin(
                eligible_codes
            )
        ].reset_index(drop=True)

        try:
            pd.testing.assert_frame_equal(
                partition,
                expected,
                check_exact=True,
            )
            preserved = True

        except AssertionError:
            preserved = False

        checks[
            f"{name}: observation values preserved"
        ] = preserved

    results = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nTEMPORAL SPLIT VALIDATION")
    print("-" * 70)
    print(results.to_string(index=False))

    passed = results["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(results)}"
    )

    if passed != len(results):
        raise AssertionError(
            "Temporal split validation failed"
        )

    return results


def build_temporal_splits(data, frequency):
    """Construct validated forecasting partitions."""

    raw_partitions = split_by_date(
        data,
        frequency,
    )

    eligibility = determine_training_eligibility(
        raw_partitions[0],
        frequency,
    )

    eligible_partitions = filter_eligible_products(
        *raw_partitions,
        eligibility,
    )

    validation_results = validate_temporal_splits(
        data,
        raw_partitions,
        eligible_partitions,
        eligibility,
        frequency,
    )

    print("\nPRODUCT ELIGIBILITY")
    print("-" * 70)

    print(
        f"Training products: "
        f"{len(eligibility):,}"
    )

    print(
        f"Eligible products: "
        f"{eligibility['Eligible'].sum():,}"
    )

    print(
        f"Ineligible training products: "
        f"{(~eligibility['Eligible']).sum():,}"
    )

    print("\nCHRONOLOGICAL DATASET SUMMARY")
    print("-" * 70)

    summary = summarize_partitions(
        eligible_partitions,
        frequency,
    )

    print(
        summary.round({
            "ObservationSharePct": 2,
        }).to_string(index=False)
    )

    return (
        eligible_partitions,
        eligibility,
        validation_results,
    )


def main():
    """Verify chronological splitting with synthetic observations."""

    print("TEMPORAL SPLITTING CONFIGURATION")
    print("=" * 70)

    validate_split_configuration()

    print(f"Validation starts: {VALIDATION_START.date()}")
    print(f"Testing starts: {TEST_START.date()}")

    total_checks = 0

    for frequency in ["D", "W-MON"]:

        date_column = FEATURE_CONFIG[frequency]["DateColumn"]

        dates = pd.date_range(
            start="2010-01-04",
            end="2011-12-04",
            freq=frequency,
        )

        frames = []

        for code in ["PRODUCT_A", "PRODUCT_B"]:

            frame = pd.DataFrame({
                "StockCode": code,
                date_column: dates,
                TARGET_COLUMN: np.arange(len(dates)) % 10,
            })

            # Synthetic feature placeholders for testing
            # the splitting module only.
            for feature in get_feature_columns(frequency):
                frame[feature] = 1.0

            frames.append(frame)

        # Product with insufficient nonzero training history.
        inactive = frames[0].copy()

        inactive["StockCode"] = "INACTIVE_PRODUCT"
        inactive[TARGET_COLUMN] = 0

        frames.append(inactive)

        # Product appearing only after training.
        new_product = frames[0].loc[
            frames[0][date_column].ge(TEST_START)
        ].copy()

        new_product["StockCode"] = "NEW_PRODUCT"

        frames.append(new_product)

        data = pd.concat(
            frames,
            ignore_index=True,
        )

        print(f"\nFREQUENCY: {frequency}")
        print("=" * 70)

        partitions, eligibility, checks = (
            build_temporal_splits(
                data,
                frequency,
            )
        )

        total_checks += len(checks)

        # Verify that future-only and inactive products
        # cannot enter the eligible evaluation cohort.
        for partition in partitions:

            assert set(partition["StockCode"]) == {
                "PRODUCT_A",
                "PRODUCT_B",
            }

        print("Training-only eligibility test: PASSED")

        total_checks += 1

    print(f"\nTotal validation checks: {total_checks}")

    print("\nTEMPORAL SPLITTING COMPLETED")


if __name__ == "__main__":
    main()
