
"""Scenario-based safety stock estimation."""

import time
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.inventory.inventory_config import (
    REPORT_DIR,
    ANALYSIS_CUTOFF,
    LEAD_TIME_SCENARIOS,
    DEFAULT_LEAD_TIME_DAYS,
    SERVICE_LEVEL_BY_ABC,
    SERVICE_LEVEL_SCENARIOS,
    MINIMUM_HISTORY_DAYS,
    MINIMUM_SALES_DAYS,
    DEMAND_SOURCE,
    ASSUMPTION_TYPE,
    SAFETY_STOCK_METHOD,
)

from src.inventory.inventory_segmentation import (
    save_figure,
)


REQUIRED_COLUMNS = [
    "StockCode",
    "ABCClass",
    "XYZClass",
    "InventorySegment",
    "MeanDailyDemand",
    "DailyDemandStd",
    "HistoryDays",
    "NonzeroDays",
    "SufficientHistory",
    "AnalysisCutoff",
    "LastSaleDate",
]


def calculate_z_score(service_level):
    """Return the standard normal quantile."""

    service_level = float(service_level)

    if not np.isfinite(service_level):
        raise ValueError("Service level must be finite.")

    if not 0.5 < service_level < 1.0:
        raise ValueError(
            "Service level must be between 0.5 and 1."
        )

    return NormalDist().inv_cdf(service_level)


def calculate_safety_stock(
    daily_demand_std,
    lead_time_days,
    service_level,
):
    """Calculate whole-unit safety stock."""

    daily_demand_std = float(daily_demand_std)

    lead_time_days = float(lead_time_days)

    if not np.isfinite(daily_demand_std):
        raise ValueError(
            "Demand standard deviation must be finite."
        )

    if daily_demand_std < 0:
        raise ValueError(
            "Demand standard deviation cannot be negative."
        )

    if not np.isfinite(lead_time_days):
        raise ValueError("Lead time must be finite.")

    if lead_time_days <= 0:
        raise ValueError("Lead time must be positive.")

    z_score = calculate_z_score(service_level)

    result = (
        z_score
        * daily_demand_std
        * np.sqrt(lead_time_days)
    )

    return int(np.ceil(result))


def calculate_expected_lead_time_demand(
    mean_daily_demand,
    lead_time_days,
):
    """Calculate expected demand during lead time."""

    mean_daily_demand = float(mean_daily_demand)

    lead_time_days = float(lead_time_days)

    if not np.isfinite(mean_daily_demand):
        raise ValueError("Mean demand must be finite.")

    if mean_daily_demand < 0:
        raise ValueError("Mean demand cannot be negative.")

    if not np.isfinite(lead_time_days):
        raise ValueError("Lead time must be finite.")

    if lead_time_days <= 0:
        raise ValueError("Lead time must be positive.")

    return mean_daily_demand * lead_time_days


def load_inventory_segments():
    """Load and validate historical product segments."""

    path = REPORT_DIR / "inventory_product_segments.csv"

    data = pd.read_csv(
        path,
        dtype={"StockCode": str},
    )

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Inventory segments are empty.")

    if not data["StockCode"].is_unique:
        raise ValueError("Duplicate product identifiers.")

    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Missing inventory input values.")

    data["AnalysisCutoff"] = pd.to_datetime(
        data["AnalysisCutoff"]
    )

    data["LastSaleDate"] = pd.to_datetime(
        data["LastSaleDate"]
    )

    if not data["AnalysisCutoff"].eq(
        ANALYSIS_CUTOFF
    ).all():
        raise ValueError("Unexpected analysis cutoff.")

    if not data["LastSaleDate"].lt(
        ANALYSIS_CUTOFF
    ).all():
        raise ValueError("Future transactions detected.")

    if not data["ABCClass"].isin(
        SERVICE_LEVEL_BY_ABC
    ).all():
        raise ValueError("Invalid ABC classification.")

    numeric = data[
        ["MeanDailyDemand", "DailyDemandStd"]
    ].to_numpy(dtype="float64")

    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite demand statistics.")

    if (numeric < 0).any():
        raise ValueError("Negative demand statistics.")

    return data


def select_eligible_products(data):
    """Exclude products with insufficient demand history."""

    mask = (
        data["SufficientHistory"].eq(True)
        & data["HistoryDays"].ge(MINIMUM_HISTORY_DAYS)
        & data["NonzeroDays"].ge(MINIMUM_SALES_DAYS)
        & data["XYZClass"].isin(["X", "Y", "Z"])
    )

    eligible = data.loc[mask].copy()

    excluded = data.loc[~mask].copy()

    excluded["ExclusionReason"] = (
        "Insufficient historical demand information"
    )

    if eligible.empty:
        raise ValueError("No eligible inventory products.")

    return eligible, excluded


def build_safety_stock_scenarios(products):
    """Evaluate all lead-time and service-level combinations."""

    results = []

    columns = [
        "StockCode",
        "ABCClass",
        "XYZClass",
        "InventorySegment",
        "MeanDailyDemand",
        "DailyDemandStd",
        "HistoryDays",
        "NonzeroDays",
    ]

    for lead_time in LEAD_TIME_SCENARIOS:

        for service_level in SERVICE_LEVEL_SCENARIOS:

            scenario = products[columns].copy()

            z_score = calculate_z_score(service_level)

            scenario["LeadTimeDays"] = lead_time

            scenario["TargetServiceLevel"] = service_level

            scenario["ZScore"] = z_score

            scenario["LeadTimeDemandStd"] = (
                scenario["DailyDemandStd"]
                * np.sqrt(lead_time)
            )

            scenario["ExpectedLeadTimeDemand"] = (
                scenario["MeanDailyDemand"]
                * lead_time
            )

            scenario["UnroundedSafetyStock"] = (
                z_score
                * scenario["LeadTimeDemandStd"]
            )

            scenario["SafetyStockUnits"] = np.ceil(
                scenario["UnroundedSafetyStock"]
            ).astype("int64")

            scenario["SafetyStockDays"] = (
                scenario["SafetyStockUnits"]
                / scenario["MeanDailyDemand"]
            )

            scenario["DemandSource"] = DEMAND_SOURCE

            scenario["AssumptionType"] = ASSUMPTION_TYPE

            scenario["CalculationMethod"] = (
                SAFETY_STOCK_METHOD
            )

            scenario["AnalysisCutoff"] = ANALYSIS_CUTOFF

            results.append(scenario)

    return pd.concat(
        results,
        ignore_index=True,
    )


def select_default_safety_stock(scenarios):
    """Select the assumed default policy for each product."""

    target = scenarios["ABCClass"].map(
        SERVICE_LEVEL_BY_ABC
    )

    selected = scenarios.loc[
        scenarios["LeadTimeDays"].eq(
            DEFAULT_LEAD_TIME_DAYS
        )
        & np.isclose(
            scenarios["TargetServiceLevel"],
            target,
        )
    ].copy()

    selected["PolicyType"] = "ABCServiceLevelPolicy"

    return selected.reset_index(drop=True)


def summarize_scenarios(scenarios):
    """Summarize inventory requirements by scenario."""

    return (
        scenarios.groupby(
            ["LeadTimeDays", "TargetServiceLevel"],
            sort=True,
        )
        .agg(
            Products=("StockCode", "nunique"),
            TotalSafetyStockUnits=(
                "SafetyStockUnits", "sum"
            ),
            MeanSafetyStockUnits=(
                "SafetyStockUnits", "mean"
            ),
            MedianSafetyStockUnits=(
                "SafetyStockUnits", "median"
            ),
            TotalExpectedLeadTimeDemand=(
                "ExpectedLeadTimeDemand", "sum"
            ),
        )
        .reset_index()
    )


def summarize_default_policy(default):
    """Summarize default buffer stock by inventory segment."""

    return (
        default.groupby(
            ["InventorySegment", "TargetServiceLevel"],
            sort=True,
        )
        .agg(
            Products=("StockCode", "nunique"),
            TotalSafetyStockUnits=(
                "SafetyStockUnits", "sum"
            ),
            MeanSafetyStockUnits=(
                "SafetyStockUnits", "mean"
            ),
            MedianSafetyStockUnits=(
                "SafetyStockUnits", "median"
            ),
            MeanSafetyStockDays=(
                "SafetyStockDays", "mean"
            ),
        )
        .reset_index()
    )


def validate_safety_stock(
    products,
    eligible,
    excluded,
    scenarios,
    default,
    summary,
    segment_summary,
):
    """Validate formulas, scenario coverage and policies."""

    expected_scenarios = (
        len(LEAD_TIME_SCENARIOS)
        * len(SERVICE_LEVEL_SCENARIOS)
    )

    lead_time_order = scenarios.sort_values([
        "StockCode",
        "TargetServiceLevel",
        "LeadTimeDays",
    ])

    lead_time_change = (
        lead_time_order.groupby(
            ["StockCode", "TargetServiceLevel"]
        )["SafetyStockUnits"].diff().dropna()
    )

    service_order = scenarios.sort_values([
        "StockCode",
        "LeadTimeDays",
        "TargetServiceLevel",
    ])

    service_change = (
        service_order.groupby(
            ["StockCode", "LeadTimeDays"]
        )["SafetyStockUnits"].diff().dropna()
    )

    expected_z = scenarios["TargetServiceLevel"].map(
        calculate_z_score
    )

    checks = {
        "EligibleProductsExist":
            not eligible.empty,

        "EligibilityPopulationReconciled":
            len(eligible) + len(excluded) == len(products),

        "EligibleIdentifiersUnique":
            eligible["StockCode"].is_unique,

        "ExcludedIdentifiersUnique":
            excluded["StockCode"].is_unique,

        "EligibleExcludedDisjoint":
            set(eligible["StockCode"]).isdisjoint(
                excluded["StockCode"]
            ),

        "MinimumHistoryRespected":
            eligible["HistoryDays"].ge(
                MINIMUM_HISTORY_DAYS
            ).all(),

        "MinimumSalesDaysRespected":
            eligible["NonzeroDays"].ge(
                MINIMUM_SALES_DAYS
            ).all(),

        "PositiveMeanDemand":
            eligible["MeanDailyDemand"].gt(0).all(),

        "ExpectedScenarioRows":
            len(scenarios)
            == len(eligible) * expected_scenarios,

        "ScenarioKeysUnique":
            not scenarios.duplicated([
                "StockCode",
                "LeadTimeDays",
                "TargetServiceLevel",
            ]).any(),

        "AllProductsRepresented":
            set(scenarios["StockCode"])
            == set(eligible["StockCode"]),

        "AllLeadTimesRepresented":
            set(scenarios["LeadTimeDays"])
            == set(LEAD_TIME_SCENARIOS),

        "AllServiceLevelsRepresented":
            set(scenarios["TargetServiceLevel"])
            == set(SERVICE_LEVEL_SCENARIOS),

        "CompleteProductScenarios":
            scenarios.groupby("StockCode").size()
            .eq(expected_scenarios).all(),

        "PositiveLeadTimes":
            scenarios["LeadTimeDays"].gt(0).all(),

        "ValidServiceLevels":
            scenarios["TargetServiceLevel"]
            .between(0.5, 1.0, inclusive="neither").all(),

        "CorrectZScores":
            np.allclose(
                scenarios["ZScore"],
                expected_z,
            ),

        "LeadTimeStdFormulaCorrect":
            np.allclose(
                scenarios["LeadTimeDemandStd"],
                scenarios["DailyDemandStd"]
                * np.sqrt(scenarios["LeadTimeDays"]),
            ),

        "ExpectedDemandFormulaCorrect":
            np.allclose(
                scenarios["ExpectedLeadTimeDemand"],
                scenarios["MeanDailyDemand"]
                * scenarios["LeadTimeDays"],
            ),

        "SafetyStockFormulaCorrect":
            np.allclose(
                scenarios["UnroundedSafetyStock"],
                scenarios["ZScore"]
                * scenarios["LeadTimeDemandStd"],
            ),

        "SafetyStockRoundingCorrect":
            np.array_equal(
                scenarios["SafetyStockUnits"],
                np.ceil(
                    scenarios["UnroundedSafetyStock"]
                ),
            ),

        "NonnegativeSafetyStock":
            scenarios["SafetyStockUnits"].ge(0).all(),

        "IntegerSafetyStock":
            pd.api.types.is_integer_dtype(
                scenarios["SafetyStockUnits"]
            ),

        "FiniteSafetyStockDays":
            np.isfinite(
                scenarios["SafetyStockDays"]
            ).all(),

        "SafetyStockDaysFormulaCorrect":
            np.allclose(
                scenarios["SafetyStockDays"],
                scenarios["SafetyStockUnits"]
                / scenarios["MeanDailyDemand"],
            ),

        "MonotonicLeadTimeResponse":
            lead_time_change.ge(0).all(),

        "MonotonicServiceLevelResponse":
            service_change.ge(0).all(),

        "ZeroVariabilityZeroSafetyStock":
            scenarios.loc[
                scenarios["DailyDemandStd"].eq(0),
                "SafetyStockUnits",
            ].eq(0).all(),

        "DefaultPolicyProductCount":
            len(default) == len(eligible),

        "DefaultPolicyUniqueProducts":
            default["StockCode"].is_unique,

        "DefaultLeadTimeCorrect":
            default["LeadTimeDays"].eq(
                DEFAULT_LEAD_TIME_DAYS
            ).all(),

        "DefaultServiceLevelsCorrect":
            np.allclose(
                default["TargetServiceLevel"],
                default["ABCClass"].map(
                    SERVICE_LEVEL_BY_ABC
                ),
            ),

        "ScenarioSummaryCount":
            len(summary) == expected_scenarios,

        "ScenarioSummaryProducts":
            summary["Products"].eq(len(eligible)).all(),

        "ScenarioSummaryStockReconciled":
            summary["TotalSafetyStockUnits"].sum()
            == scenarios["SafetyStockUnits"].sum(),

        "SegmentSummaryProductsReconciled":
            segment_summary["Products"].sum()
            == len(default),

        "SegmentSummaryStockReconciled":
            segment_summary["TotalSafetyStockUnits"].sum()
            == default["SafetyStockUnits"].sum(),

        "ScenarioAssumptionsExplicit":
            scenarios["AssumptionType"].eq(
                ASSUMPTION_TYPE
            ).all(),

        "HistoricalDemandSourceExplicit":
            scenarios["DemandSource"].eq(
                DEMAND_SOURCE
            ).all(),

        "TemporalCutoffConsistent":
            scenarios["AnalysisCutoff"].eq(
                ANALYSIS_CUTOFF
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
    """Generate safety stock diagnostic charts."""

    results = []

    # 1. Safety stock sensitivity to lead time
    fig, ax = plt.subplots(figsize=(10, 6))

    for service, group in summary.groupby(
        "TargetServiceLevel"
    ):

        ax.plot(
            group["LeadTimeDays"],
            group["TotalSafetyStockUnits"],
            marker="o",
            label=f"{service:.1%}",
        )

    ax.set_title("Safety Stock Sensitivity to Lead Time")

    ax.set_xlabel("Assumed lead time (days)")

    ax.set_ylabel("Total safety stock units")

    ax.legend(title="Target service level")

    ax.grid(alpha=0.2)

    results.append(
        save_figure(
            fig,
            "safety_stock_lead_time_sensitivity.png",
        )
    )

    # 2. Service level sensitivity
    fig, ax = plt.subplots(figsize=(10, 6))

    for lead_time, group in summary.groupby(
        "LeadTimeDays"
    ):

        ax.plot(
            group["TargetServiceLevel"] * 100,
            group["TotalSafetyStockUnits"],
            marker="o",
            label=f"{lead_time} days",
        )

    ax.set_title("Safety Stock Sensitivity to Service Level")

    ax.set_xlabel("Target service level (%)")

    ax.set_ylabel("Total safety stock units")

    ax.legend(title="Assumed lead time")

    ax.grid(alpha=0.2)

    results.append(
        save_figure(
            fig,
            "safety_stock_service_level_sensitivity.png",
        )
    )

    # 3. Safety stock by inventory segment
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        segment_summary["InventorySegment"],
        segment_summary["TotalSafetyStockUnits"],
        color="steelblue",
    )

    ax.set_title("Default Safety Stock by Inventory Segment")

    ax.set_ylabel("Total safety stock units")

    results.append(
        save_figure(
            fig,
            "safety_stock_by_segment.png",
        )
    )

    # 4. Distribution of safety stock
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        np.log1p(default["SafetyStockUnits"]),
        bins=40,
        color="seagreen",
        edgecolor="white",
    )

    ax.set_title("Product Safety Stock Distribution")

    ax.set_xlabel("log(1 + safety stock units)")

    ax.set_ylabel("Products")

    results.append(
        save_figure(
            fig,
            "safety_stock_distribution.png",
        )
    )

    # 5. Products requiring the largest buffers
    top = default.nlargest(
        20,
        "SafetyStockUnits",
    ).sort_values("SafetyStockUnits")

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        top["StockCode"],
        top["SafetyStockUnits"],
        color="darkorange",
    )

    ax.set_title("Top 20 Products by Default Safety Stock")

    ax.set_xlabel("Safety stock units")

    results.append(
        save_figure(
            fig,
            "top_safety_stock_products.png",
        )
    )

    # 6. Demand variability versus safety stock
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        default["DailyDemandStd"],
        default["SafetyStockUnits"],
        alpha=0.4,
        s=12,
    )

    ax.set_title("Demand Variability and Safety Stock")

    ax.set_xlabel("Daily demand standard deviation")

    ax.set_ylabel("Safety stock units")

    results.append(
        save_figure(
            fig,
            "demand_variability_vs_safety_stock.png",
        )
    )

    return pd.DataFrame(results)


def run_synthetic_checks():
    """Verify safety stock against known examples."""

    assert calculate_safety_stock(
        8, 7, 0.95
    ) == 35

    assert calculate_safety_stock(
        0, 7, 0.95
    ) == 0

    assert calculate_safety_stock(
        10, 14, 0.95
    ) >= calculate_safety_stock(
        10, 7, 0.95
    )

    assert calculate_safety_stock(
        10, 7, 0.99
    ) >= calculate_safety_stock(
        10, 7, 0.90
    )

    assert np.isclose(
        calculate_z_score(0.95),
        1.6448536269514722,
    )

    assert calculate_expected_lead_time_demand(
        20, 7
    ) == 140

    print("6/6 synthetic formula checks passed")


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("INVENTORY SAFETY STOCK ENGINE")
    print("=" * 70)

    run_synthetic_checks()

    products = load_inventory_segments()

    eligible, excluded = select_eligible_products(
        products
    )

    print("\nHistorical products:", len(products))

    print("Eligible products:", len(eligible))

    print("Excluded products:", len(excluded))

    print("\nBuilding safety stock scenarios...")

    scenarios = build_safety_stock_scenarios(
        eligible
    )

    default = select_default_safety_stock(
        scenarios
    )

    summary = summarize_scenarios(scenarios)

    segment_summary = summarize_default_policy(
        default
    )

    checks = validate_safety_stock(
        products,
        eligible,
        excluded,
        scenarios,
        default,
        summary,
        segment_summary,
    )

    figure_checks = create_visualizations(
        default,
        summary,
        segment_summary,
    )

    reports = {
        "inventory_safety_stock_scenarios.csv":
            scenarios,

        "inventory_default_safety_stock.csv":
            default,

        "inventory_safety_stock_scenario_summary.csv":
            summary,

        "inventory_safety_stock_segment_summary.csv":
            segment_summary,

        "inventory_safety_stock_excluded_products.csv":
            excluded,

        "inventory_safety_stock_validation.csv":
            checks,

        "inventory_safety_stock_figure_validation.csv":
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

    print("\nSAFETY STOCK SCENARIO SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nDEFAULT POLICY BY INVENTORY SEGMENT")

    print(
        segment_summary.round(4).to_string(index=False)
    )

    print("\nDefault lead time:", DEFAULT_LEAD_TIME_DAYS)

    print("Scenario combinations:", len(summary))

    print("Product-level scenario rows:", len(scenarios))

    print("Default policy products:", len(default))

    print(
        "Total default safety stock:",
        default["SafetyStockUnits"].sum(),
    )

    print("Validation checks passed:", len(checks))

    print("Visualizations verified:", len(figure_checks))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nSAFETY STOCK CALCULATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()

