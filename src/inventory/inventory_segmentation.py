
"""ABC-XYZ segmentation for scenario-based inventory management."""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

from src.etl.data_storage import load_processed_data

from src.inventory.inventory_data_inspection import (
    prepare_inventory_transactions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "inventory"

FIGURE_DIR = REPORT_DIR / "figures"

# Use only history available before the reserved demand test.
ANALYSIS_CUTOFF = pd.Timestamp("2011-08-01")

ABC_A_THRESHOLD = 80.0

ABC_B_THRESHOLD = 95.0

XYZ_X_THRESHOLD = 0.5

XYZ_Y_THRESHOLD = 1.0

MINIMUM_HISTORY_DAYS = 28

MINIMUM_SALES_DAYS = 2

SEGMENTS = [
    "AX", "AY", "AZ",
    "BX", "BY", "BZ",
    "CX", "CY", "CZ",
]

POLICIES = {
    "AX": "Tight inventory control",
    "AY": "Frequent demand review",
    "AZ": "High priority uncertainty monitoring",
    "BX": "Routine inventory control",
    "BY": "Periodic inventory review",
    "BZ": "Flexible replenishment",
    "CX": "Simple inventory control",
    "CY": "Low cost periodic review",
    "CZ": "Cautious replenishment",
    "Unclassified": "Insufficient demand history",
}


def select_historical_transactions(
    data,
    cutoff=ANALYSIS_CUTOFF,
):
    """Exclude transactions at or after the cutoff."""

    cutoff = pd.Timestamp(cutoff)

    history = data.loc[
        data["DemandDate"].lt(cutoff)
    ].copy()

    if history.empty:
        raise ValueError(
            "No transactions before analysis cutoff."
        )

    return history


def calculate_abc_classification(data):
    """Classify products using historical sales revenue."""

    abc = (
        data.groupby("StockCode", sort=True)
        .agg(
            HistoricalRevenue=("Revenue", "sum"),
            HistoricalUnits=("Quantity", "sum"),
        )
        .reset_index()
    )

    abc = abc.sort_values(
        ["HistoricalRevenue", "StockCode"],
        ascending=[False, True],
    ).reset_index(drop=True)

    total_revenue = abc["HistoricalRevenue"].sum()

    if total_revenue <= 0:
        raise ValueError(
            "Total revenue must be positive."
        )

    abc["RevenueSharePct"] = (
        abc["HistoricalRevenue"]
        / total_revenue
        * 100
    )

    abc["CumulativeRevenuePct"] = (
        abc["RevenueSharePct"].cumsum()
    )

    abc["PreviousCumulativeRevenuePct"] = (
        abc["CumulativeRevenuePct"]
        - abc["RevenueSharePct"]
    )

    # Include the product crossing each threshold
    # in the preceding higher-priority category.
    abc["ABCClass"] = np.select(
        [
            abc["PreviousCumulativeRevenuePct"].lt(
                ABC_A_THRESHOLD
            ),
            abc["PreviousCumulativeRevenuePct"].lt(
                ABC_B_THRESHOLD
            ),
        ],
        ["A", "B"],
        default="C",
    )

    abc["RevenueRank"] = np.arange(
        1,
        len(abc) + 1,
    )

    return abc


def calculate_xyz_classification(
    data,
    cutoff=ANALYSIS_CUTOFF,
):
    """Calculate zero-inclusive daily demand variability."""

    cutoff = pd.Timestamp(cutoff)

    if data["DemandDate"].ge(cutoff).any():
        raise ValueError(
            "Transactions exceed historical cutoff."
        )

    observation_end = cutoff - pd.Timedelta(days=1)

    daily = (
        data.groupby(
            ["StockCode", "DemandDate"],
            sort=True,
        )["Quantity"]
        .sum()
        .reset_index(name="DailyDemand")
    )

    daily["SquaredDemand"] = (
        daily["DailyDemand"].astype("float64") ** 2
    )

    xyz = (
        daily.groupby("StockCode", sort=True)
        .agg(
            FirstSaleDate=("DemandDate", "min"),
            LastSaleDate=("DemandDate", "max"),
            NonzeroDays=("DemandDate", "size"),
            TotalDemand=("DailyDemand", "sum"),
            SumSquaredDemand=("SquaredDemand", "sum"),
        )
        .reset_index()
    )

    xyz["ObservationEnd"] = observation_end

    xyz["HistoryDays"] = (
        observation_end - xyz["FirstSaleDate"]
    ).dt.days + 1

    xyz["ZeroDemandDays"] = (
        xyz["HistoryDays"] - xyz["NonzeroDays"]
    )

    xyz["ZeroDemandPct"] = (
        xyz["ZeroDemandDays"]
        / xyz["HistoryDays"]
        * 100
    )

    xyz["MeanDailyDemand"] = (
        xyz["TotalDemand"]
        / xyz["HistoryDays"]
    )

    variance = (
        xyz["SumSquaredDemand"]
        / xyz["HistoryDays"]
        - xyz["MeanDailyDemand"] ** 2
    )

    xyz["DailyDemandStd"] = np.sqrt(
        variance.clip(lower=0)
    )

    xyz["DemandCV"] = (
        xyz["DailyDemandStd"]
        / xyz["MeanDailyDemand"]
    )

    xyz["SufficientHistory"] = (
        xyz["HistoryDays"].ge(
            MINIMUM_HISTORY_DAYS
        )
        & xyz["NonzeroDays"].ge(
            MINIMUM_SALES_DAYS
        )
    )

    xyz["XYZClass"] = np.select(
        [
            ~xyz["SufficientHistory"],
            xyz["DemandCV"].le(XYZ_X_THRESHOLD),
            xyz["DemandCV"].le(XYZ_Y_THRESHOLD),
        ],
        ["Unclassified", "X", "Y"],
        default="Z",
    )

    return xyz


def build_inventory_segments(
    data,
    cutoff=ANALYSIS_CUTOFF,
):
    """Combine ABC and XYZ product classifications."""

    history = select_historical_transactions(
        data,
        cutoff,
    )

    abc = calculate_abc_classification(history)

    xyz = calculate_xyz_classification(
        history,
        cutoff,
    )

    segments = abc.merge(
        xyz,
        on="StockCode",
        how="inner",
        validate="one_to_one",
    )

    segments["InventorySegment"] = np.where(
        segments["XYZClass"].eq("Unclassified"),
        "Unclassified",
        segments["ABCClass"] + segments["XYZClass"],
    )

    segments["RecommendedPolicy"] = (
        segments["InventorySegment"].map(POLICIES)
    )

    segments["AnalysisCutoff"] = pd.Timestamp(
        cutoff
    )

    return segments


def summarize_segments(data, group_column):
    """Summarize product and revenue distribution."""

    summary = (
        data.groupby(group_column, sort=True)
        .agg(
            Products=("StockCode", "nunique"),
            HistoricalRevenue=(
                "HistoricalRevenue", "sum"
            ),
            HistoricalUnits=(
                "HistoricalUnits", "sum"
            ),
            MeanDemandCV=("DemandCV", "mean"),
            MeanZeroDemandPct=(
                "ZeroDemandPct", "mean"
            ),
        )
        .reset_index()
    )

    summary["ProductSharePct"] = (
        summary["Products"]
        / len(data)
        * 100
    )

    summary["RevenueSharePct"] = (
        summary["HistoricalRevenue"]
        / data["HistoricalRevenue"].sum()
        * 100
    )

    return summary


def create_segmentation_matrix(data):
    """Create the nine-cell ABC-XYZ product count matrix."""

    classified = data.loc[
        data["XYZClass"].ne("Unclassified")
    ]

    matrix = pd.crosstab(
        classified["ABCClass"],
        classified["XYZClass"],
    )

    matrix = matrix.reindex(
        index=["A", "B", "C"],
        columns=["X", "Y", "Z"],
        fill_value=0,
    )

    return matrix


def validate_segmentation(
    history,
    segments,
    matrix,
    cutoff=ANALYSIS_CUTOFF,
):
    """Verify segmentation integrity and temporal boundaries."""

    cutoff = pd.Timestamp(cutoff)

    eligible = segments["SufficientHistory"]

    x = segments["XYZClass"].eq("X")

    y = segments["XYZClass"].eq("Y")

    z = segments["XYZClass"].eq("Z")

    checks = {
        "HistoryNotEmpty":
            not history.empty,

        "SegmentsNotEmpty":
            not segments.empty,

        "HistoricalCutoffRespected":
            history["DemandDate"].lt(cutoff).all(),

        "UniqueProductIdentifiers":
            segments["StockCode"].is_unique,

        "ProductCountReconciled":
            len(segments)
            == history["StockCode"].nunique(),

        "RevenueReconciled":
            np.isclose(
                segments["HistoricalRevenue"].sum(),
                history["Revenue"].sum(),
            ),

        "QuantityReconciled":
            segments["HistoricalUnits"].sum()
            == history["Quantity"].sum(),

        "DemandQuantityReconciled":
            segments["TotalDemand"].sum()
            == history["Quantity"].sum(),

        "RevenueShareTotal":
            np.isclose(
                segments["RevenueSharePct"].sum(),
                100.0,
            ),

        "FinalCumulativeRevenue":
            np.isclose(
                segments["CumulativeRevenuePct"].iloc[-1],
                100.0,
            ),

        "RevenueSorted":
            segments["HistoricalRevenue"]
            .is_monotonic_decreasing,

        "CumulativeRevenueIncreasing":
            segments["CumulativeRevenuePct"]
            .is_monotonic_increasing,

        "ValidABCClasses":
            segments["ABCClass"].isin(
                ["A", "B", "C"]
            ).all(),

        "ValidXYZClasses":
            segments["XYZClass"].isin(
                ["X", "Y", "Z", "Unclassified"]
            ).all(),

        "PositiveHistoryDays":
            segments["HistoryDays"].gt(0).all(),

        "PositiveNonzeroDays":
            segments["NonzeroDays"].gt(0).all(),

        "NonnegativeZeroDemandDays":
            segments["ZeroDemandDays"].ge(0).all(),

        "HistoryDaysReconciled":
            (
                segments["ZeroDemandDays"]
                + segments["NonzeroDays"]
            ).eq(segments["HistoryDays"]).all(),

        "ValidZeroDemandPercentage":
            segments["ZeroDemandPct"].between(
                0, 100
            ).all(),

        "PositiveMeanDemand":
            segments["MeanDailyDemand"].gt(0).all(),

        "NonnegativeDemandStd":
            segments["DailyDemandStd"].ge(0).all(),

        "FiniteDemandCV":
            np.isfinite(segments["DemandCV"]).all(),

        "NonnegativeDemandCV":
            segments["DemandCV"].ge(0).all(),

        "ValidObservationEnd":
            segments["ObservationEnd"].eq(
                cutoff - pd.Timedelta(days=1)
            ).all(),

        "ValidSaleDateOrder":
            segments["FirstSaleDate"].le(
                segments["LastSaleDate"]
            ).all(),

        "LastSaleBeforeCutoff":
            segments["LastSaleDate"].lt(cutoff).all(),

        "MinimumHistoryRespected":
            segments.loc[
                eligible, "HistoryDays"
            ].ge(MINIMUM_HISTORY_DAYS).all(),

        "MinimumSalesDaysRespected":
            segments.loc[
                eligible, "NonzeroDays"
            ].ge(MINIMUM_SALES_DAYS).all(),

        "InsufficientHistoryUnclassified":
            segments.loc[
                ~eligible, "XYZClass"
            ].eq("Unclassified").all(),

        "EligibleProductsClassified":
            segments.loc[
                eligible, "XYZClass"
            ].isin(["X", "Y", "Z"]).all(),

        "ValidXThreshold":
            segments.loc[
                x, "DemandCV"
            ].le(XYZ_X_THRESHOLD).all(),

        "ValidYThreshold":
            (
                segments.loc[y, "DemandCV"]
                .gt(XYZ_X_THRESHOLD)
                & segments.loc[y, "DemandCV"]
                .le(XYZ_Y_THRESHOLD)
            ).all(),

        "ValidZThreshold":
            segments.loc[
                z, "DemandCV"
            ].gt(XYZ_Y_THRESHOLD).all(),

        "ValidCombinedSegments":
            segments["InventorySegment"].isin(
                SEGMENTS + ["Unclassified"]
            ).all(),

        "PoliciesAssigned":
            segments["RecommendedPolicy"].notna().all(),

        "MatrixShape":
            matrix.shape == (3, 3),

        "MatrixCountReconciled":
            matrix.to_numpy().sum()
            == eligible.sum(),

        "AnalysisCutoffConsistent":
            segments["AnalysisCutoff"].eq(cutoff).all(),
    }

    results = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    failed = results.loc[
        results["Status"].eq("FAILED")
    ]

    if not failed.empty:
        raise AssertionError(
            failed.to_string(index=False)
        )

    return results


def save_figure(fig, filename):
    """Save and verify a generated visualization."""

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURE_DIR / filename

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

    if width < 800 or height < 400:
        raise ValueError(
            f"Figure dimensions too small: {filename}"
        )

    return {
        "Figure": filename,
        "Width": width,
        "Height": height,
        "SizeBytes": path.stat().st_size,
        "Status": "PASSED",
    }


def create_visualizations(
    segments,
    abc_summary,
    xyz_summary,
    segment_summary,
    matrix,
):
    """Create inventory segmentation visualizations."""

    results = []

    # 1. ABC Pareto curve
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        segments["RevenueRank"],
        segments["CumulativeRevenuePct"],
        color="steelblue",
        linewidth=2,
    )

    ax.axhline(
        80,
        color="green",
        linestyle="--",
        label="A threshold",
    )

    ax.axhline(
        95,
        color="orange",
        linestyle="--",
        label="B threshold",
    )

    ax.set_title("ABC Revenue Concentration")

    ax.set_xlabel("Product revenue rank")

    ax.set_ylabel("Cumulative revenue (%)")

    ax.legend()

    ax.grid(alpha=0.2)

    results.append(
        save_figure(fig, "abc_pareto_curve.png")
    )

    # 2. ABC product distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        abc_summary["ABCClass"],
        abc_summary["Products"],
        color="steelblue",
    )

    ax.set_title("Products by ABC Classification")

    ax.set_ylabel("Products")

    results.append(
        save_figure(
            fig,
            "abc_product_distribution.png",
        )
    )

    # 3. ABC revenue distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        abc_summary["ABCClass"],
        abc_summary["RevenueSharePct"],
        color="seagreen",
    )

    ax.set_title("Revenue Share by ABC Class")

    ax.set_ylabel("Revenue share (%)")

    results.append(
        save_figure(
            fig,
            "abc_revenue_distribution.png",
        )
    )

    # 4. XYZ product distribution
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        xyz_summary["XYZClass"],
        xyz_summary["Products"],
        color="darkorange",
    )

    ax.set_title("Products by XYZ Classification")

    ax.set_ylabel("Products")

    results.append(
        save_figure(
            fig,
            "xyz_product_distribution.png",
        )
    )

    # 5. Demand variability distribution
    fig, ax = plt.subplots(figsize=(10, 5))

    eligible = segments.loc[
        segments["SufficientHistory"]
    ]

    ax.hist(
        eligible["DemandCV"],
        bins=50,
        color="mediumpurple",
        edgecolor="white",
    )

    ax.axvline(
        XYZ_X_THRESHOLD,
        color="green",
        linestyle="--",
        label="X threshold",
    )

    ax.axvline(
        XYZ_Y_THRESHOLD,
        color="red",
        linestyle="--",
        label="Y threshold",
    )

    ax.set_title("Daily Demand Variability")

    ax.set_xlabel("Coefficient of variation")

    ax.set_ylabel("Products")

    ax.legend()

    results.append(
        save_figure(
            fig,
            "xyz_demand_variability.png",
        )
    )

    # 6. ABC-XYZ matrix
    fig, ax = plt.subplots(figsize=(9, 6))

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="Blues",
    )

    ax.set_xticks(
        range(3),
        labels=matrix.columns,
    )

    ax.set_yticks(
        range(3),
        labels=matrix.index,
    )

    for row in range(3):
        for column in range(3):

            value = int(matrix.iloc[row, column])

            color = (
                "white"
                if value > matrix.to_numpy().max() / 2
                else "black"
            )

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=13,
            )

    ax.set_title("ABC-XYZ Inventory Segmentation")

    ax.set_xlabel("Demand variability class")

    ax.set_ylabel("Revenue importance class")

    fig.colorbar(image, ax=ax, label="Products")

    results.append(
        save_figure(
            fig,
            "abc_xyz_segmentation_matrix.png",
        )
    )

    # 7. Revenue by inventory segment
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        segment_summary["InventorySegment"],
        segment_summary["RevenueSharePct"],
        color="teal",
    )

    ax.set_title("Revenue Share by Inventory Segment")

    ax.set_ylabel("Revenue share (%)")

    ax.tick_params(axis="x", rotation=30)

    results.append(
        save_figure(
            fig,
            "inventory_segment_revenue.png",
        )
    )

    return pd.DataFrame(results)


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("ABC-XYZ INVENTORY SEGMENTATION")
    print("=" * 70)

    print("Analysis cutoff:", ANALYSIS_CUTOFF.date())

    print("\nLoading merchandise transactions...")

    raw = load_processed_data()

    data = prepare_inventory_transactions(raw)

    history = select_historical_transactions(data)

    print("Historical transactions:", len(history))

    print("Historical products:", history["StockCode"].nunique())

    print("\nBuilding inventory segments...")

    segments = build_inventory_segments(history)

    abc_summary = summarize_segments(
        segments,
        "ABCClass",
    )

    xyz_summary = summarize_segments(
        segments,
        "XYZClass",
    )

    segment_summary = summarize_segments(
        segments,
        "InventorySegment",
    )

    matrix = create_segmentation_matrix(segments)

    checks = validate_segmentation(
        history,
        segments,
        matrix,
    )

    print("\nCreating visualizations...")

    figure_checks = create_visualizations(
        segments,
        abc_summary,
        xyz_summary,
        segment_summary,
        matrix,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = {
        "inventory_product_segments.csv":
            segments,

        "inventory_abc_summary.csv":
            abc_summary,

        "inventory_xyz_summary.csv":
            xyz_summary,

        "inventory_segment_summary.csv":
            segment_summary,

        "inventory_abc_xyz_matrix.csv":
            matrix.reset_index(),

        "inventory_segmentation_validation.csv":
            checks,

        "inventory_segmentation_figure_validation.csv":
            figure_checks,
    }

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        print("Saved:", filename)

    print("\nABC CLASSIFICATION")

    print(
        abc_summary.round(4).to_string(index=False)
    )

    print("\nXYZ CLASSIFICATION")

    print(
        xyz_summary.round(4).to_string(index=False)
    )

    print("\nABC-XYZ MATRIX")

    print(matrix.to_string())

    print("\nINVENTORY SEGMENT SUMMARY")

    print(
        segment_summary.round(4).to_string(index=False)
    )

    print("\nValidation checks passed:", len(checks))

    print("Visualizations verified:", len(figure_checks))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nABC-XYZ INVENTORY SEGMENTATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
