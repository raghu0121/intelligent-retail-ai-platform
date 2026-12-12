
"""Scenario-based reorder point modelling."""

import time
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.inventory.inventory_config import (
    REPORT_DIR,
    ANALYSIS_CUTOFF,
    DEFAULT_LEAD_TIME_DAYS,
    SERVICE_LEVEL_BY_ABC,
    LEAD_TIME_SCENARIOS,
    SERVICE_LEVEL_SCENARIOS,
    ASSUMPTION_TYPE,
)

from src.inventory.safety_stock import (
    calculate_expected_lead_time_demand,
)

from src.inventory.inventory_segmentation import (
    save_figure,
)


REQUIRED_COLUMNS = [
    "StockCode",
    "ABCClass",
    "InventorySegment",
    "MeanDailyDemand",
    "DailyDemandStd",
    "LeadTimeDays",
    "TargetServiceLevel",
    "ExpectedLeadTimeDemand",
    "SafetyStockUnits",
    "AssumptionType",
    "AnalysisCutoff",
]


def calculate_reorder_point(
    mean_daily_demand,
    lead_time_days,
    safety_stock_units,
):
    """Calculate the whole-unit reorder threshold."""

    safety_stock_units = float(safety_stock_units)

    if not np.isfinite(safety_stock_units):
        raise ValueError(
            "Safety stock must be finite."
        )

    if safety_stock_units < 0:
        raise ValueError(
            "Safety stock cannot be negative."
        )

    expected_demand = (
        calculate_expected_lead_time_demand(
            mean_daily_demand,
            lead_time_days,
        )
    )

    return math.ceil(
        expected_demand + safety_stock_units
    )


def calculate_inventory_position(
    on_hand,
    on_order=0,
    backorders=0,
):
    """Calculate inventory position from supplied balances."""

    values = np.asarray(
        [on_hand, on_order, backorders],
        dtype="float64",
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Inventory balances must be finite."
        )

    if (values < 0).any():
        raise ValueError(
            "Inventory balances cannot be negative."
        )

    return float(
        values[0] + values[1] - values[2]
    )


def should_reorder(
    inventory_position,
    reorder_point,
):
    """Determine whether replenishment is triggered."""

    inventory_position = float(inventory_position)

    reorder_point = float(reorder_point)

    if not np.isfinite(
        [inventory_position, reorder_point]
    ).all():
        raise ValueError(
            "Inventory inputs must be finite."
        )

    if reorder_point < 0:
        raise ValueError(
            "Reorder point cannot be negative."
        )

    return inventory_position <= reorder_point


def load_safety_stock_scenarios():
    """Load previously validated safety stock results."""

    path = (
        REPORT_DIR
        / "inventory_safety_stock_scenarios.csv"
    )

    data = pd.read_csv(
        path,
        dtype={"StockCode": str},
    )

    missing = (
        set(REQUIRED_COLUMNS)
        - set(data.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError(
            "Safety stock scenarios are empty."
        )

    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing scenario inputs."
        )

    keys = [
        "StockCode",
        "LeadTimeDays",
        "TargetServiceLevel",
    ]

    if data.duplicated(keys).any():
        raise ValueError(
            "Duplicate safety stock scenarios."
        )

    data["AnalysisCutoff"] = pd.to_datetime(
        data["AnalysisCutoff"]
    )

    if not data["AnalysisCutoff"].eq(
        ANALYSIS_CUTOFF
    ).all():
        raise ValueError(
            "Unexpected historical cutoff."
        )

    numeric_columns = [
        "MeanDailyDemand",
        "DailyDemandStd",
        "LeadTimeDays",
        "TargetServiceLevel",
        "ExpectedLeadTimeDemand",
        "SafetyStockUnits",
    ]

    if not np.isfinite(
        data[numeric_columns].to_numpy(
            dtype="float64"
        )
    ).all():
        raise ValueError(
            "Non-finite scenario inputs."
        )

    if not data["MeanDailyDemand"].gt(0).all():
        raise ValueError(
            "Mean daily demand must be positive."
        )

    if not data["LeadTimeDays"].gt(0).all():
        raise ValueError(
            "Lead time must be positive."
        )

    if not data["SafetyStockUnits"].ge(0).all():
        raise ValueError(
            "Negative safety stock."
        )

    if not np.allclose(
        data["ExpectedLeadTimeDemand"],
        data["MeanDailyDemand"]
        * data["LeadTimeDays"],
    ):
        raise ValueError(
            "Expected demand formula mismatch."
        )

    return data


def build_reorder_point_scenarios(data):
    """Calculate reorder points for every scenario."""

    result = data.copy()

    result["UnroundedReorderPoint"] = (
        result["ExpectedLeadTimeDemand"]
        + result["SafetyStockUnits"]
    )

    result["ReorderPointUnits"] = np.ceil(
        result["UnroundedReorderPoint"]
    ).astype("int64")

    result["ReorderPointCoverageDays"] = (
        result["ReorderPointUnits"]
        / result["MeanDailyDemand"]
    )

    result["SafetyStockSharePct"] = (
        result["SafetyStockUnits"]
        / result["ReorderPointUnits"]
        * 100
    )

    result["ReorderMethod"] = (
        "ExpectedLeadTimeDemandPlusSafetyStock"
    )

    return result


def select_default_reorder_policy(scenarios):
    """Select the default ABC service-level policy."""

    target = scenarios["ABCClass"].map(
        SERVICE_LEVEL_BY_ABC
    )

    default = scenarios.loc[
        scenarios["LeadTimeDays"].eq(
            DEFAULT_LEAD_TIME_DAYS
        )
        & np.isclose(
            scenarios["TargetServiceLevel"],
            target,
        )
    ].copy()

    default["PolicyType"] = (
        "ABCServiceLevelPolicy"
    )

    return default.reset_index(drop=True)


def build_inventory_position_examples(default):
    """Demonstrate decisions using hypothetical stock."""

    records = []

    for label, ratio in [
        ("BelowReorderPoint", 0.50),
        ("AtReorderPoint", 1.00),
        ("AboveReorderPoint", 1.50),
    ]:

        example = default[
            [
                "StockCode",
                "ABCClass",
                "InventorySegment",
                "ReorderPointUnits",
            ]
        ].copy()

        example["PositionScenario"] = label

        example["AssumedOnHandUnits"] = np.ceil(
            example["ReorderPointUnits"] * ratio
        ).astype("int64")

        # Guarantee the below-threshold example
        # is strictly below even for small ROP values.
        if label == "BelowReorderPoint":

            example["AssumedOnHandUnits"] = (
                np.minimum(
                    example["AssumedOnHandUnits"],
                    example["ReorderPointUnits"] - 1,
                )
            )

        example["AssumedOnOrderUnits"] = 0

        example["AssumedBackorderUnits"] = 0

        example["InventoryPositionUnits"] = (
            example["AssumedOnHandUnits"]
            + example["AssumedOnOrderUnits"]
            - example["AssumedBackorderUnits"]
        )

        example["ReorderRequired"] = (
            example["InventoryPositionUnits"]
            .le(example["ReorderPointUnits"])
        )

        example["UnitsAboveReorderPoint"] = (
            example["InventoryPositionUnits"]
            - example["ReorderPointUnits"]
        )

        example["Recommendation"] = np.where(
            example["ReorderRequired"],
            "TriggerReplenishment",
            "ContinueMonitoring",
        )

        example["AssumptionType"] = (
            ASSUMPTION_TYPE
        )

        records.append(example)

    return pd.concat(
        records,
        ignore_index=True,
    )


def summarize_reorder_scenarios(scenarios):

    return (
        scenarios.groupby(
            ["LeadTimeDays", "TargetServiceLevel"],
            sort=True,
        )
        .agg(
            Products=("StockCode", "nunique"),
            TotalReorderPointUnits=(
                "ReorderPointUnits", "sum"
            ),
            MeanReorderPointUnits=(
                "ReorderPointUnits", "mean"
            ),
            MedianReorderPointUnits=(
                "ReorderPointUnits", "median"
            ),
            TotalSafetyStockUnits=(
                "SafetyStockUnits", "sum"
            ),
            TotalExpectedLeadTimeDemand=(
                "ExpectedLeadTimeDemand", "sum"
            ),
        )
        .reset_index()
    )


def summarize_default_policy(default):

    return (
        default.groupby(
            "InventorySegment",
            sort=True,
        )
        .agg(
            Products=("StockCode", "nunique"),
            TotalReorderPointUnits=(
                "ReorderPointUnits", "sum"
            ),
            MeanReorderPointUnits=(
                "ReorderPointUnits", "mean"
            ),
            MeanCoverageDays=(
                "ReorderPointCoverageDays", "mean"
            ),
            TotalSafetyStockUnits=(
                "SafetyStockUnits", "sum"
            ),
        )
        .reset_index()
    )


def validate_reorder_points(
    source,
    scenarios,
    default,
    examples,
    summary,
    segment_summary,
):

    products = source["StockCode"].nunique()

    combinations = (
        len(LEAD_TIME_SCENARIOS)
        * len(SERVICE_LEVEL_SCENARIOS)
    )

    keys = [
        "StockCode",
        "LeadTimeDays",
        "TargetServiceLevel",
    ]

    lead_order = scenarios.sort_values([
        "StockCode",
        "TargetServiceLevel",
        "LeadTimeDays",
    ])

    lead_change = (
        lead_order.groupby(
            ["StockCode", "TargetServiceLevel"]
        )["ReorderPointUnits"].diff().dropna()
    )

    service_order = scenarios.sort_values([
        "StockCode",
        "LeadTimeDays",
        "TargetServiceLevel",
    ])

    service_change = (
        service_order.groupby(
            ["StockCode", "LeadTimeDays"]
        )["ReorderPointUnits"].diff().dropna()
    )

    below = examples["PositionScenario"].eq(
        "BelowReorderPoint"
    )

    equal = examples["PositionScenario"].eq(
        "AtReorderPoint"
    )

    above = examples["PositionScenario"].eq(
        "AboveReorderPoint"
    )

    checks = {
        "SourceNotEmpty":
            not source.empty,

        "ScenarioRowsPreserved":
            len(scenarios) == len(source),

        "ScenarioKeysUnique":
            not scenarios.duplicated(keys).any(),

        "CompleteScenarioCoverage":
            scenarios.groupby("StockCode").size()
            .eq(combinations).all(),

        "ExpectedLeadTimes":
            set(scenarios["LeadTimeDays"])
            == set(LEAD_TIME_SCENARIOS),

        "ExpectedServiceLevels":
            set(scenarios["TargetServiceLevel"])
            == set(SERVICE_LEVEL_SCENARIOS),

        "SafetyStockPreserved":
            np.array_equal(
                source["SafetyStockUnits"],
                scenarios["SafetyStockUnits"],
            ),

        "ExpectedDemandPreserved":
            np.allclose(
                source["ExpectedLeadTimeDemand"],
                scenarios["ExpectedLeadTimeDemand"],
            ),

        "ReorderFormulaCorrect":
            np.allclose(
                scenarios["UnroundedReorderPoint"],
                scenarios["ExpectedLeadTimeDemand"]
                + scenarios["SafetyStockUnits"],
            ),

        "ReorderRoundingCorrect":
            np.array_equal(
                scenarios["ReorderPointUnits"],
                np.ceil(
                    scenarios["UnroundedReorderPoint"]
                ),
            ),

        "PositiveReorderPoints":
            scenarios["ReorderPointUnits"].gt(0).all(),

        "IntegerReorderPoints":
            pd.api.types.is_integer_dtype(
                scenarios["ReorderPointUnits"]
            ),

        "ReorderPointCoversSafetyStock":
            scenarios["ReorderPointUnits"].ge(
                scenarios["SafetyStockUnits"]
            ).all(),

        "ReorderPointCoversExpectedDemand":
            scenarios["ReorderPointUnits"].ge(
                scenarios["ExpectedLeadTimeDemand"]
            ).all(),

        "FiniteCoverageDays":
            np.isfinite(
                scenarios["ReorderPointCoverageDays"]
            ).all(),

        "CoverageAtLeastLeadTime":
            (
                scenarios["ReorderPointCoverageDays"]
                + 1e-8
            ).ge(scenarios["LeadTimeDays"]).all(),

        "ValidSafetyStockShare":
            scenarios["SafetyStockSharePct"]
            .between(0, 100).all(),

        "MonotonicLeadTimeResponse":
            lead_change.ge(0).all(),

        "MonotonicServiceLevelResponse":
            service_change.ge(0).all(),

        "DefaultProductCount":
            len(default) == products,

        "DefaultProductKeysUnique":
            default["StockCode"].is_unique,

        "DefaultLeadTimeCorrect":
            default["LeadTimeDays"].eq(
                DEFAULT_LEAD_TIME_DAYS
            ).all(),

        "DefaultServiceLevelCorrect":
            np.allclose(
                default["TargetServiceLevel"],
                default["ABCClass"].map(
                    SERVICE_LEVEL_BY_ABC
                ),
            ),

        "PositionExampleCount":
            len(examples) == products * 3,

        "PositionExampleKeysUnique":
            not examples.duplicated([
                "StockCode",
                "PositionScenario",
            ]).any(),

        "InventoryPositionFormula":
            examples["InventoryPositionUnits"].eq(
                examples["AssumedOnHandUnits"]
                + examples["AssumedOnOrderUnits"]
                - examples["AssumedBackorderUnits"]
            ).all(),

        "BelowThresholdTriggersReorder":
            examples.loc[
                below, "ReorderRequired"
            ].all(),

        "EqualThresholdTriggersReorder":
            examples.loc[
                equal, "ReorderRequired"
            ].all(),

        "AboveThresholdDoesNotTrigger":
            not examples.loc[
                above, "ReorderRequired"
            ].any(),

        "ReorderDecisionFormulaCorrect":
            examples["ReorderRequired"].eq(
                examples["InventoryPositionUnits"].le(
                    examples["ReorderPointUnits"]
                )
            ).all(),

        "NonnegativeAssumedOnHand":
            examples["AssumedOnHandUnits"].ge(0).all(),

        "ScenarioSummaryCount":
            len(summary) == combinations,

        "ScenarioSummaryProductCount":
            summary["Products"].eq(products).all(),

        "ScenarioSummaryUnitsReconciled":
            summary["TotalReorderPointUnits"].sum()
            == scenarios["ReorderPointUnits"].sum(),

        "SegmentSummaryProductsReconciled":
            segment_summary["Products"].sum()
            == len(default),

        "SegmentSummaryUnitsReconciled":
            segment_summary["TotalReorderPointUnits"].sum()
            == default["ReorderPointUnits"].sum(),

        "HistoricalCutoffPreserved":
            scenarios["AnalysisCutoff"].eq(
                ANALYSIS_CUTOFF
            ).all(),

        "HypotheticalPositionsExplicit":
            examples["AssumptionType"].eq(
                ASSUMPTION_TYPE
            ).all(),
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


def create_visualizations(
    default,
    summary,
    segment_summary,
):

    results = []

    # 1. Lead-time sensitivity
    fig, ax = plt.subplots(figsize=(10, 6))

    for service, group in summary.groupby(
        "TargetServiceLevel"
    ):

        ax.plot(
            group["LeadTimeDays"],
            group["TotalReorderPointUnits"],
            marker="o",
            label=f"{service:.1%}",
        )

    ax.set_title(
        "Reorder Point Sensitivity to Lead Time"
    )

    ax.set_xlabel("Assumed lead time (days)")

    ax.set_ylabel("Total reorder point units")

    ax.legend(title="Target service level")

    ax.grid(alpha=0.2)

    results.append(
        save_figure(
            fig,
            "reorder_point_lead_time_sensitivity.png",
        )
    )

    # 2. Reorder point by inventory segment
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        segment_summary["InventorySegment"],
        segment_summary["TotalReorderPointUnits"],
        color="steelblue",
    )

    ax.set_title(
        "Default Reorder Points by Inventory Segment"
    )

    ax.set_ylabel("Total reorder point units")

    results.append(
        save_figure(
            fig,
            "reorder_point_by_segment.png",
        )
    )

    # 3. Demand and safety stock components
    top = default.nlargest(
        15,
        "ReorderPointUnits",
    ).sort_values("ReorderPointUnits")

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        top["StockCode"],
        top["ExpectedLeadTimeDemand"],
        label="Expected lead-time demand",
        color="steelblue",
    )

    ax.barh(
        top["StockCode"],
        top["SafetyStockUnits"],
        left=top["ExpectedLeadTimeDemand"],
        label="Safety stock",
        color="darkorange",
    )

    ax.set_title(
        "Top 15 Reorder Point Components"
    )

    ax.set_xlabel("Units before final rounding")

    ax.legend()

    results.append(
        save_figure(
            fig,
            "reorder_point_components.png",
        )
    )

    # 4. Reorder point distribution
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        np.log1p(default["ReorderPointUnits"]),
        bins=40,
        color="seagreen",
        edgecolor="white",
    )

    ax.set_title(
        "Product Reorder Point Distribution"
    )

    ax.set_xlabel("log(1 + reorder point units)")

    ax.set_ylabel("Products")

    results.append(
        save_figure(
            fig,
            "reorder_point_distribution.png",
        )
    )

    # 5. Inventory coverage by ABC class
    fig, ax = plt.subplots(figsize=(10, 6))

    coverage = (
        default.groupby("ABCClass")[
            "ReorderPointCoverageDays"
        ].median()
    )

    ax.bar(
        coverage.index,
        coverage.values,
        color="mediumpurple",
    )

    ax.set_title(
        "Median Reorder Coverage by ABC Class"
    )

    ax.set_ylabel("Demand coverage days")

    results.append(
        save_figure(
            fig,
            "reorder_point_coverage_by_abc.png",
        )
    )

    return pd.DataFrame(results)


def run_synthetic_checks():

    assert calculate_reorder_point(
        20, 7, 35
    ) == 175

    assert calculate_reorder_point(
        2.5, 3, 4
    ) == 12

    assert calculate_reorder_point(
        0, 7, 0
    ) == 0

    assert calculate_inventory_position(
        100, 50, 20
    ) == 130

    assert calculate_inventory_position(
        0, 0, 10
    ) == -10

    assert should_reorder(174, 175)

    assert should_reorder(175, 175)

    assert not should_reorder(176, 175)

    assert should_reorder(-10, 175)

    print("9/9 synthetic formula checks passed")


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("INVENTORY REORDER POINT ENGINE")
    print("=" * 70)

    run_synthetic_checks()

    source = load_safety_stock_scenarios()

    scenarios = build_reorder_point_scenarios(
        source
    )

    default = select_default_reorder_policy(
        scenarios
    )

    examples = build_inventory_position_examples(
        default
    )

    summary = summarize_reorder_scenarios(
        scenarios
    )

    segment_summary = summarize_default_policy(
        default
    )

    checks = validate_reorder_points(
        source,
        scenarios,
        default,
        examples,
        summary,
        segment_summary,
    )

    figure_checks = create_visualizations(
        default,
        summary,
        segment_summary,
    )

    reports = {
        "inventory_reorder_point_scenarios.csv":
            scenarios,

        "inventory_default_reorder_points.csv":
            default,

        "inventory_reorder_point_scenario_summary.csv":
            summary,

        "inventory_reorder_point_segment_summary.csv":
            segment_summary,

        "inventory_position_examples.csv":
            examples,

        "inventory_reorder_point_validation.csv":
            checks,

        "inventory_reorder_point_figure_validation.csv":
            figure_checks,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, report in reports.items():

        report.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        print("Saved:", filename)

    print("\nREORDER POINT SCENARIO SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nDEFAULT REORDER POLICY BY SEGMENT")

    print(
        segment_summary.round(4).to_string(
            index=False
        )
    )

    print("\nHYPOTHETICAL INVENTORY DECISIONS")

    print(
        examples.groupby(
            ["PositionScenario", "Recommendation"]
        ).size().to_string()
    )

    print("\nDefault policy products:", len(default))

    print("Scenario combinations:", len(summary))

    print("Product scenario rows:", len(scenarios))

    print("Inventory position examples:", len(examples))

    print("Validation checks passed:", len(checks))

    print("Visualizations verified:", len(figure_checks))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nREORDER POINT MODELLING COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
