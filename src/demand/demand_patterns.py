
"""Regularize demand time series and analyze demand patterns."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data
from src.demand.demand_preparation import prepare_demand_data
from src.demand.demand_aggregation import (
    aggregate_daily_demand,
    aggregate_weekly_demand,
)


ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49

MINIMUM_NONZERO_PERIODS = 2

VALUE_COLUMNS = [
    "DemandQuantity",
    "Revenue",
    "TransactionCount",
    "OrderCount",
]

INTEGER_COLUMNS = [
    "DemandQuantity",
    "TransactionCount",
    "OrderCount",
]


def regularize_demand(
    data,
    date_column,
    frequency,
    observation_end,
):
    """Fill missing periods from first sale to observation cutoff."""

    if frequency not in {"D", "W-MON"}:
        raise ValueError("Unsupported demand frequency")

    observation_end = pd.Timestamp(
        observation_end
    ).normalize()

    if frequency == "W-MON":
        observation_end -= pd.Timedelta(
            days=observation_end.day_of_week
        )

    # Only use periods available at the selected cutoff.
    observed = data.loc[
        data[date_column].le(observation_end)
    ].copy()

    if observed.empty:
        raise ValueError("No demand observations available")

    if observed.duplicated(
        ["StockCode", date_column]
    ).any():
        raise ValueError("Duplicate product-period keys")

    frames = []

    for stock_code, group in observed.groupby(
        "StockCode",
        sort=False,
    ):

        first_period = group[date_column].min()

        calendar = pd.date_range(
            start=first_period,
            end=observation_end,
            freq=frequency,
            name=date_column,
        )

        regular = (
            group.set_index(date_column)[VALUE_COLUMNS]
            .reindex(calendar)
        )

        # Capture original observations before filling.
        regular["HasRecordedSales"] = (
            regular["DemandQuantity"].notna()
        )

        regular[VALUE_COLUMNS] = (
            regular[VALUE_COLUMNS].fillna(0)
        )

        regular[INTEGER_COLUMNS] = (
            regular[INTEGER_COLUMNS].astype("int64")
        )

        regular["StockCode"] = stock_code

        frames.append(regular.reset_index())

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    columns = [
        "StockCode",
        date_column,
        *VALUE_COLUMNS,
        "HasRecordedSales",
    ]

    result = (
        result[columns]
        .sort_values(["StockCode", date_column])
        .reset_index(drop=True)
    )

    return result


def mark_complete_periods(
    data,
    date_column,
    frequency,
    dataset_start,
    dataset_end,
):
    """Identify periods inside the dataset's calendar boundaries."""

    result = data.copy()

    dataset_start = pd.Timestamp(
        dataset_start
    ).normalize()

    dataset_end = pd.Timestamp(
        dataset_end
    ).normalize()

    if frequency == "W-MON":

        period_end = (
            result[date_column]
            + pd.Timedelta(days=6)
        )

    elif frequency == "D":

        period_end = result[date_column]

    else:

        raise ValueError("Unsupported frequency")

    result["IsCompletePeriod"] = (
        result[date_column].ge(dataset_start)
        & period_end.le(dataset_end)
    )

    return result


def classify_demand_pattern(adi, cv2, nonzero_periods):
    """Assign a demand pattern using ADI and CV squared."""

    if (
        nonzero_periods < MINIMUM_NONZERO_PERIODS
        or not np.isfinite(adi)
        or not np.isfinite(cv2)
    ):
        return "InsufficientHistory"

    if adi < ADI_THRESHOLD:

        if cv2 < CV2_THRESHOLD:
            return "Smooth"

        return "Erratic"

    if cv2 < CV2_THRESHOLD:
        return "Intermittent"

    return "Lumpy"


def analyze_demand_patterns(data):
    """Calculate product-level demand characteristics."""

    # Exclude incomplete calendar boundary periods.
    complete = data.loc[
        data["IsCompletePeriod"]
    ].copy()

    if complete.empty:
        raise ValueError("No complete observation periods")

    summary = (
        complete.groupby("StockCode")
        .agg(
            TotalPeriods=("DemandQuantity", "size"),
            TotalQuantity=("DemandQuantity", "sum"),
        )
    )

    positive = complete.loc[
        complete["DemandQuantity"].gt(0)
    ]

    positive_stats = (
        positive.groupby("StockCode")
        .agg(
            NonzeroPeriods=("DemandQuantity", "size"),
            MeanNonzeroDemand=("DemandQuantity", "mean"),
            StdNonzeroDemand=(
                "DemandQuantity",
                lambda values: values.std(ddof=0),
            ),
        )
    )

    summary = summary.join(positive_stats)

    summary["NonzeroPeriods"] = (
        summary["NonzeroPeriods"]
        .fillna(0)
        .astype("int64")
    )

    summary["ZeroPeriods"] = (
        summary["TotalPeriods"]
        - summary["NonzeroPeriods"]
    )

    summary["ZeroDemandPct"] = (
        summary["ZeroPeriods"]
        / summary["TotalPeriods"]
        * 100
    )

    summary["ADI"] = (
        summary["TotalPeriods"]
        / summary["NonzeroPeriods"].replace(0, np.nan)
    )

    summary["CV2"] = (
        summary["StdNonzeroDemand"]
        / summary["MeanNonzeroDemand"]
    ) ** 2

    summary["DemandPattern"] = [
        classify_demand_pattern(adi, cv2, count)
        for adi, cv2, count in zip(
            summary["ADI"],
            summary["CV2"],
            summary["NonzeroPeriods"],
        )
    ]

    return summary.reset_index()


def validate_regularization(
    original,
    regular,
    patterns,
    date_column,
    frequency,
):
    """Validate regular time series and demand statistics."""

    recorded = regular.loc[
        regular["HasRecordedSales"]
    ]

    inserted = regular.loc[
        ~regular["HasRecordedSales"]
    ]

    expected_interval = (
        pd.Timedelta(days=1)
        if frequency == "D"
        else pd.Timedelta(days=7)
    )

    intervals = (
        regular.groupby("StockCode")[date_column]
        .diff()
        .dropna()
    )

    original_values = (
        original.set_index(["StockCode", date_column])[
            VALUE_COLUMNS
        ]
        .sort_index()
    )

    recorded_values = (
        recorded.set_index(["StockCode", date_column])[
            VALUE_COLUMNS
        ]
        .sort_index()
    )

    try:
        pd.testing.assert_frame_equal(
            original_values,
            recorded_values,
            check_dtype=False,
            check_index_type=False,
            check_exact=True,
        )
        observations_preserved = True
    except AssertionError as error:
        observations_preserved = False
        print(error)

    checks = {
        "Dataset is not empty":
            not regular.empty,

        "No duplicate product-period keys":
            not regular.duplicated(
                ["StockCode", date_column]
            ).any(),

        "No missing values in regular series":
            not regular.isna().any().any(),

        "Stock codes preserved":
            set(original["StockCode"])
            == set(regular["StockCode"]),

        "Original observation count preserved":
            len(recorded) == len(original),

        "Original observations preserved exactly":
            observations_preserved,

        "Inserted periods contain zero values":
            inserted[VALUE_COLUMNS].eq(0).all().all(),

        "No negative demand":
            regular["DemandQuantity"].ge(0).all(),

        "Quantity reconciliation":
            regular["DemandQuantity"].sum()
            == original["DemandQuantity"].sum(),

        "Revenue reconciliation":
            np.isclose(
                regular["Revenue"].sum(),
                original["Revenue"].sum(),
                rtol=0,
                atol=1e-6,
            ),

        "Transaction reconciliation":
            regular["TransactionCount"].sum()
            == original["TransactionCount"].sum(),

        "Order count reconciliation":
            regular["OrderCount"].sum()
            == original["OrderCount"].sum(),

        "Regular time intervals":
            intervals.eq(expected_interval).all(),

        "Recorded sales flag is correct":
            regular["HasRecordedSales"].eq(
                regular["DemandQuantity"].gt(0)
            ).all(),

        "Zero and nonzero periods reconcile":
            (
                patterns["ZeroPeriods"]
                + patterns["NonzeroPeriods"]
            ).eq(patterns["TotalPeriods"]).all(),

        "Zero demand percentages are valid":
            patterns["ZeroDemandPct"]
            .between(0, 100).all(),

        "ADI is at least one when defined":
            patterns["ADI"].dropna().ge(1).all(),

        "CV squared is nonnegative when defined":
            patterns["CV2"].dropna().ge(0).all(),

        "Valid demand classifications":
            patterns["DemandPattern"].isin(
                [
                    "Smooth",
                    "Erratic",
                    "Intermittent",
                    "Lumpy",
                    "InsufficientHistory",
                ]
            ).all(),

        "Complete period counts reconcile":
            patterns["TotalPeriods"].sum()
            == regular["IsCompletePeriod"].sum(),
    }

    validation = pd.DataFrame(
        [
            {
                "Check": name,
                "Status": "PASSED" if passed else "FAILED",
            }
            for name, passed in checks.items()
        ]
    )

    print("\nVALIDATION RESULTS")
    print("-" * 70)
    print(validation.to_string(index=False))

    passed = validation["Status"].eq("PASSED").sum()

    print(
        f"\nValidation checks passed: "
        f"{passed}/{len(validation)}"
    )

    if passed != len(validation):
        raise AssertionError(
            "Demand regularization validation failed"
        )

    return validation


def print_pattern_summary(original, regular, patterns):
    """Display regularization and demand pattern statistics."""

    inserted = (~regular["HasRecordedSales"]).sum()

    print(f"Original observations: {len(original):,}")
    print(f"Regular observations: {len(regular):,}")
    print(f"Inserted zero periods: {inserted:,}")

    print(
        f"Inserted period share: "
        f"{inserted / len(regular) * 100:.2f}%"
    )

    print(
        f"Incomplete boundary observations: "
        f"{(~regular['IsCompletePeriod']).sum():,}"
    )

    print(
        f"Total quantity: "
        f"{regular['DemandQuantity'].sum():,}"
    )

    print(
        f"Median ADI: "
        f"{patterns['ADI'].median():.4f}"
    )

    print(
        f"Median CV2: "
        f"{patterns['CV2'].median():.4f}"
    )

    print("\nDEMAND PATTERN DISTRIBUTION")

    distribution = (
        patterns["DemandPattern"]
        .value_counts()
        .rename("Products")
        .to_frame()
    )

    distribution["SharePct"] = (
        distribution["Products"]
        / len(patterns)
        * 100
    )

    print(distribution.round(2).to_string())

    print("\nEXAMPLE PRODUCT: 22423")

    print(
        patterns.loc[
            patterns["StockCode"].eq("22423")
        ].round(4).to_string(index=False)
    )


def main():
    """Analyze daily and weekly merchandise demand patterns."""

    start_time = perf_counter()

    df = load_processed_data()

    demand = prepare_demand_data(df)

    # Conservatively exclude the first and last
    # dataset dates from complete-period analysis.
    dataset_start = (
        df["InvoiceDate"].min().normalize()
        + pd.Timedelta(days=1)
    )

    dataset_end = (
        df["InvoiceDate"].max().normalize()
        - pd.Timedelta(days=1)
    )

    observation_end = (
        df["InvoiceDate"].max().normalize()
    )

    daily = aggregate_daily_demand(demand)
    weekly = aggregate_weekly_demand(demand)

    configurations = [
        ("DAILY", daily, "DemandDate", "D"),
        ("WEEKLY", weekly, "WeekStart", "W-MON"),
    ]

    total_checks = 0

    for title, original, date_column, frequency in configurations:

        print(f"\n{title} DEMAND PATTERN ANALYSIS")
        print("=" * 70)

        regular = regularize_demand(
            original,
            date_column,
            frequency,
            observation_end,
        )

        regular = mark_complete_periods(
            regular,
            date_column,
            frequency,
            dataset_start,
            dataset_end,
        )

        patterns = analyze_demand_patterns(regular)

        print_pattern_summary(
            original,
            regular,
            patterns,
        )

        validation = validate_regularization(
            original,
            regular,
            patterns,
            date_column,
            frequency,
        )

        total_checks += len(validation)

        # Release large intermediate datasets.
        del regular, patterns

    elapsed = perf_counter() - start_time

    print(f"\nTotal validation checks: {total_checks}")

    print(f"Execution time: {elapsed:.4f} seconds")

    print("\nDEMAND PATTERN ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()


