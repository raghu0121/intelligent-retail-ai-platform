
"""Create leakage-aware features for retail demand forecasting."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data
from src.demand.demand_preparation import prepare_demand_data
from src.demand.demand_aggregation import (
    aggregate_daily_demand,
    aggregate_weekly_demand,
)
from src.demand.demand_patterns import (
    regularize_demand,
    mark_complete_periods,
)


TARGET_COLUMN = "DemandQuantity"

FEATURE_CONFIG = {
    "D": {
        "DateColumn": "DemandDate",
        "Lags": [1, 2, 7, 14, 28],
        "Windows": [7, 14, 28],
    },
    "W-MON": {
        "DateColumn": "WeekStart",
        "Lags": [1, 2, 4, 8, 13],
        "Windows": [4, 8, 13],
    },
}

CALENDAR_FEATURES = [
    "Month",
    "Quarter",
    "WeekOfYear",
    "MonthSin",
    "MonthCos",
    "CalendarPosition",
]

HISTORICAL_FEATURES = [
    "HistoryPeriods",
    "HistoricalMeanDemand",
    "HistoricalNonzeroRate",
]


def get_feature_columns(frequency):
    """Return the ordered forecasting feature names."""

    config = FEATURE_CONFIG[frequency]

    lag_features = [
        f"Lag_{lag}"
        for lag in config["Lags"]
    ]

    rolling_features = []

    for window in config["Windows"]:

        rolling_features.extend([
            f"RollingMean_{window}",
            f"RollingStd_{window}",
            f"RollingMin_{window}",
            f"RollingMax_{window}",
            f"NonzeroRate_{window}",
        ])

    return [
        *lag_features,
        *rolling_features,
        *CALENDAR_FEATURES,
        *HISTORICAL_FEATURES,
    ]


def create_demand_features(data, frequency):
    """Create features using strictly earlier demand observations."""

    config = FEATURE_CONFIG[frequency]

    date_column = config["DateColumn"]

    # Remove incomplete boundary periods before feature creation.
    result = (
        data.loc[
            data["IsCompletePeriod"],
            ["StockCode", date_column, TARGET_COLUMN],
        ]
        .sort_values(["StockCode", date_column])
        .reset_index(drop=True)
        .copy()
    )

    if result.empty:
        raise ValueError("No complete demand observations")

    if result.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError("Duplicate product-period keys")

    expected_interval = pd.Timedelta(
        days=1 if frequency == "D" else 7
    )

    intervals = (
        result.groupby("StockCode")[date_column]
        .diff()
        .dropna()
    )

    if not intervals.eq(expected_interval).all():
        raise ValueError("Demand periods are not consecutive")

    grouped = result.groupby(
        "StockCode",
        sort=False,
    )[TARGET_COLUMN]

    # Lag features.
    for lag in config["Lags"]:

        result[f"Lag_{lag}"] = grouped.shift(lag)

    # Shift before rolling to exclude the current target.
    previous = grouped.shift(1)

    historical = previous.groupby(
        result["StockCode"],
        sort=False,
    )

    previous_nonzero = (
        previous.gt(0)
        .astype("float64")
        .where(previous.notna())
    )

    nonzero_grouped = previous_nonzero.groupby(
        result["StockCode"],
        sort=False,
    )

    # Rolling historical statistics.
    for window in config["Windows"]:

        rolling = historical.rolling(
            window=window,
            min_periods=window,
        )

        result[f"RollingMean_{window}"] = (
            rolling.mean()
            .reset_index(level=0, drop=True)
        )

        result[f"RollingStd_{window}"] = (
            rolling.std(ddof=0)
            .reset_index(level=0, drop=True)
        )

        result[f"RollingMin_{window}"] = (
            rolling.min()
            .reset_index(level=0, drop=True)
        )

        result[f"RollingMax_{window}"] = (
            rolling.max()
            .reset_index(level=0, drop=True)
        )

        result[f"NonzeroRate_{window}"] = (
            nonzero_grouped.rolling(
                window=window,
                min_periods=window,
            )
            .mean()
            .reset_index(level=0, drop=True)
        )

    # Calendar information is known before prediction.
    dates = result[date_column]

    result["Month"] = dates.dt.month
    result["Quarter"] = dates.dt.quarter

    result["WeekOfYear"] = (
        dates.dt.isocalendar().week.astype("int64")
    )

    month_angle = (
        2 * np.pi * (result["Month"] - 1) / 12
    )

    result["MonthSin"] = np.sin(month_angle)
    result["MonthCos"] = np.cos(month_angle)

    if frequency == "D":

        result["CalendarPosition"] = (
            dates.dt.day_of_week
        )

    else:

        result["CalendarPosition"] = (
            (dates.dt.day - 1) // 7 + 1
        )

    # Number of earlier complete observations.
    result["HistoryPeriods"] = (
        result.groupby("StockCode").cumcount()
    )

    # Cumulative mean excluding the current observation.
    result["HistoricalMeanDemand"] = (
        historical.expanding(min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Historical proportion of periods with recorded sales.
    result["HistoricalNonzeroRate"] = (
        nonzero_grouped.expanding(min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    feature_columns = get_feature_columns(frequency)

    result = result[
        [
            "StockCode",
            date_column,
            TARGET_COLUMN,
            *feature_columns,
        ]
    ]

    return result


def get_model_ready_features(data, frequency):
    """Remove observations without sufficient historical features."""

    feature_columns = get_feature_columns(frequency)

    ready = (
        data.dropna(
            subset=feature_columns + [TARGET_COLUMN]
        )
        .reset_index(drop=True)
    )

    return ready


def validate_features(features, ready, frequency):
    """Validate feature structure and historical calculations."""

    config = FEATURE_CONFIG[frequency]

    date_column = config["DateColumn"]

    feature_columns = get_feature_columns(frequency)

    grouped = features.groupby(
        "StockCode"
    )[TARGET_COLUMN]

    first_rows = (
        features.groupby("StockCode").head(1)
    )

    minimum_history = max(
        max(config["Lags"]),
        max(config["Windows"]),
    )

    checks = {
        "Feature dataset not empty":
            not features.empty,

        "Model-ready dataset not empty":
            not ready.empty,

        "Expected feature count":
            len(feature_columns) == 29,

        "Expected column structure":
            list(features.columns) == [
                "StockCode",
                date_column,
                TARGET_COLUMN,
                *feature_columns,
            ],

        "No duplicate product-period keys":
            not features.duplicated(
                ["StockCode", date_column]
            ).any(),

        "Target contains no missing values":
            features[TARGET_COLUMN].notna().all(),

        "Target is nonnegative":
            features[TARGET_COLUMN].ge(0).all(),

        "Target excluded from input features":
            TARGET_COLUMN not in feature_columns,

        "No missing model-ready features":
            not ready[feature_columns].isna().any().any(),

        "All model-ready features are finite":
            np.isfinite(
                ready[feature_columns].to_numpy(
                    dtype="float64"
                )
            ).all(),

        "Sufficient historical observations":
            ready["HistoryPeriods"].ge(
                minimum_history
            ).all(),

        "First observation has zero history":
            first_rows["HistoryPeriods"].eq(0).all(),

        "First observation has no lag history":
            first_rows[
                [f"Lag_{lag}" for lag in config["Lags"]]
            ].isna().all().all(),

        "Historical nonzero rates are valid":
            ready["HistoricalNonzeroRate"]
            .between(0, 1).all(),

        "Historical mean is nonnegative":
            ready["HistoricalMeanDemand"].ge(0).all(),

        "Calendar months are valid":
            ready["Month"].between(1, 12).all(),

        "Calendar quarters are valid":
            ready["Quarter"].between(1, 4).all(),

        "Calendar weeks are valid":
            ready["WeekOfYear"].between(1, 53).all(),

        "Cyclical month features are valid":
            np.allclose(
                ready["MonthSin"] ** 2
                + ready["MonthCos"] ** 2,
                1,
                atol=1e-10,
            ),
    }

    # Verify all lag features against original history.
    for lag in config["Lags"]:

        expected = grouped.shift(lag)

        checks[f"Lag {lag} is historically correct"] = (
            np.allclose(
                features[f"Lag_{lag}"],
                expected,
                rtol=0,
                atol=0,
                equal_nan=True,
            )
        )

    # Independently verify rolling calculations
    # on a deterministic sample of product histories.
    sample_codes = (
        ready["StockCode"]
        .drop_duplicates()
        .head(20)
        .tolist()
    )

    sample = features.loc[
        features["StockCode"].isin(sample_codes)
    ]

    for window in config["Windows"]:

        rolling_correct = True

        for _, product in sample.groupby("StockCode"):

            history = (
                product[TARGET_COLUMN]
                .shift(1)
                .rolling(
                    window,
                    min_periods=window,
                )
            )

            expected_statistics = {
                f"RollingMean_{window}":
                    history.mean(),

                f"RollingStd_{window}":
                    history.std(ddof=0),

                f"RollingMin_{window}":
                    history.min(),

                f"RollingMax_{window}":
                    history.max(),

                f"NonzeroRate_{window}":
                    product[TARGET_COLUMN]
                    .gt(0)
                    .astype("float64")
                    .shift(1)
                    .rolling(
                        window,
                        min_periods=window,
                    )
                    .mean(),
            }

            for name, expected in expected_statistics.items():

                if not np.allclose(
                    product[name],
                    expected,
                    rtol=1e-10,
                    atol=1e-8,
                    equal_nan=True,
                ):
                    rolling_correct = False

        checks[
            f"Rolling window {window} is historically correct"
        ] = rolling_correct

        checks[f"Nonzero rate {window} is valid"] = (
            ready[f"NonzeroRate_{window}"]
            .between(0, 1)
            .all()
        )

        checks[f"Rolling bounds {window} are valid"] = (
            (
                ready[f"RollingMin_{window}"]
                <= ready[f"RollingMean_{window}"] + 1e-8
            )
            & (
                ready[f"RollingMean_{window}"]
                <= ready[f"RollingMax_{window}"] + 1e-8
            )
        ).all()

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nFEATURE VALIDATION")
    print("-" * 70)
    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):

        raise AssertionError(
            "Demand feature validation failed"
        )

    return validation


def validate_temporal_leakage(data, frequency):
    """Verify features are unchanged by current and future targets."""

    date_column = FEATURE_CONFIG[frequency]["DateColumn"]

    feature_columns = get_feature_columns(frequency)

    complete = data.loc[
        data["IsCompletePeriod"]
    ]

    sample_codes = (
        complete["StockCode"]
        .value_counts()
        .head(20)
        .index
    )

    sample = data.loc[
        data["StockCode"].isin(sample_codes)
    ].copy()

    cutoff = pd.Timestamp("2011-06-01")

    original = create_demand_features(
        sample,
        frequency,
    )

    # Deliberately change targets at and after the cutoff.
    modified = sample.copy()

    future_mask = modified[date_column].ge(cutoff)

    if not future_mask.any():
        raise AssertionError("No future rows available for test")

    modified.loc[
        future_mask,
        TARGET_COLUMN,
    ] += 1000

    changed = create_demand_features(
        modified,
        frequency,
    )

    # Features before the cutoff and at each product's
    # first affected period must remain identical.
    first_affected = (
        modified.loc[future_mask]
        .groupby("StockCode")[date_column]
        .min()
    )

    comparison_end = (
        original["StockCode"].map(first_affected)
    )

    comparison_mask = (
        comparison_end.isna()
        | original[date_column].le(comparison_end)
    )

    if not comparison_mask.any():
        raise AssertionError("Empty leakage comparison")

    pd.testing.assert_frame_equal(
        original.loc[
            comparison_mask,
            feature_columns,
        ],
        changed.loc[
            comparison_mask,
            feature_columns,
        ],
        check_exact=True,
    )

    print("\nTEMPORAL LEAKAGE CHECK: PASSED")

    print(
        f"Feature rows compared: "
        f"{comparison_mask.sum():,}"
    )

    print(
        f"Feature values compared: "
        f"{comparison_mask.sum() * len(feature_columns):,}"
    )

    return True


def main():
    """Generate and validate daily and weekly demand features."""

    start_time = perf_counter()

    df = load_processed_data()

    demand = prepare_demand_data(df)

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

    del df

    configurations = [
        ("D", aggregate_daily_demand),
        ("W-MON", aggregate_weekly_demand),
    ]

    total_checks = 0

    for frequency, aggregation_function in configurations:

        frequency_name = (
            "DAILY" if frequency == "D" else "WEEKLY"
        )

        date_column = (
            FEATURE_CONFIG[frequency]["DateColumn"]
        )

        print(f"\n{frequency_name} FEATURE ENGINEERING")
        print("=" * 70)

        aggregated = aggregation_function(demand)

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

        features = create_demand_features(
            regular,
            frequency,
        )

        ready = get_model_ready_features(
            features,
            frequency,
        )

        print(f"Regularized shape: {regular.shape}")
        print(f"Feature dataset shape: {features.shape}")
        print(f"Model-ready shape: {ready.shape}")

        print(
            f"Input features: "
            f"{len(get_feature_columns(frequency))}"
        )

        print(
            f"Model-ready products: "
            f"{ready['StockCode'].nunique():,}"
        )

        print(
            f"Warm-up observations removed: "
            f"{len(features) - len(ready):,}"
        )

        print(
            f"Model-ready memory usage: "
            f"{ready.memory_usage(deep=True).sum() / 1024**2:.2f} MiB"
        )

        print("\nMODEL-READY DATE RANGE")

        print(f"Start: {ready[date_column].min()}")
        print(f"End: {ready[date_column].max()}")

        validation = validate_features(
            features,
            ready,
            frequency,
        )

        total_checks += len(validation)

        validate_temporal_leakage(
            regular,
            frequency,
        )

        total_checks += 1

        print("\nEXAMPLE PRODUCT FEATURES: 22423")

        print(
            ready.loc[
                ready["StockCode"].eq("22423"),
                [
                    "StockCode",
                    date_column,
                    TARGET_COLUMN,
                    "Lag_1",
                    "Lag_2",
                    "HistoricalMeanDemand",
                    "HistoricalNonzeroRate",
                ],
            ]
            .head(5)
            .round(dict.fromkeys(['DemandQuantity', 'Lag_1', 'Lag_2', 'HistoricalMeanDemand', 'HistoricalNonzeroRate'], 4))
            .to_string(index=False)
        )

        del regular, features, ready, validation

    elapsed = perf_counter() - start_time

    print(f"\nTotal validation checks: {total_checks}")

    print(f"Execution time: {elapsed:.4f} seconds")

    print("\nDEMAND FEATURE ENGINEERING COMPLETED")


if __name__ == "__main__":
    main()
