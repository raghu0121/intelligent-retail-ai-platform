
"""Reusable scenario-based inventory replenishment engine."""

import math
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.inventory.inventory_config import (
    REPORT_DIR,
    ANALYSIS_CUTOFF,
    ASSUMPTION_TYPE,
)

from src.inventory.inventory_segmentation import save_figure

from src.inventory.reorder_point import (
    calculate_inventory_position,
    should_reorder,
    calculate_reorder_point,
)


SCENARIO_NAMES = [
    "Stockout",
    "BelowSafetyStock",
    "AtReorderPoint",
    "HealthyInventory",
    "PotentialExcess",
    "OutstandingOrder",
    "BackorderPressure",
]

PRIORITY_ORDER = {
    "Critical": 1,
    "High": 2,
    "Normal": 3,
    "Low": 4,
}


def validate_inventory_policy(
    safety_stock,
    reorder_point,
    eoq,
):
    """Validate whole-unit inventory policy parameters."""

    values = np.asarray(
        [safety_stock, reorder_point, eoq],
        dtype="float64",
    )

    if not np.isfinite(values).all():
        raise ValueError("Policy values must be finite.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Policy values must be whole units.")

    if safety_stock < 0:
        raise ValueError("Negative safety stock.")

    if reorder_point < safety_stock:
        raise ValueError(
            "Reorder point cannot be below safety stock."
        )

    if eoq < 1:
        raise ValueError("EOQ must be positive.")


def calculate_replenishment_quantity(
    inventory_position,
    reorder_point,
    eoq,
):
    """Order enough EOQ lots to exceed the threshold."""

    validate_inventory_policy(
        0,
        reorder_point,
        eoq,
    )

    if not should_reorder(
        inventory_position,
        reorder_point,
    ):
        return 0

    lots = (
        math.floor(
            (reorder_point - inventory_position)
            / eoq
        )
        + 1
    )

    return int(lots * eoq)


def calculate_forecast_reorder_point(
    forecast_lead_time_demand,
    safety_stock,
):
    """Accept an externally supplied lead-time forecast."""

    values = np.asarray(
        [forecast_lead_time_demand, safety_stock],
        dtype="float64",
    )

    if not np.isfinite(values).all():
        raise ValueError("Forecast inputs must be finite.")

    if (values < 0).any():
        raise ValueError("Forecast inputs cannot be negative.")

    return math.ceil(
        forecast_lead_time_demand + safety_stock
    )


def generate_recommendation(
    on_hand,
    on_order,
    backorders,
    safety_stock,
    reorder_point,
    eoq,
    procurement_unit_cost,
    ordering_cost,
):
    """Generate an inventory decision from supplied balances."""

    validate_inventory_policy(
        safety_stock,
        reorder_point,
        eoq,
    )

    costs = np.asarray(
        [procurement_unit_cost, ordering_cost],
        dtype="float64",
    )

    if not np.isfinite(costs).all():
        raise ValueError("Costs must be finite.")

    if (costs <= 0).any():
        raise ValueError("Costs must be positive.")

    position = calculate_inventory_position(
        on_hand,
        on_order,
        backorders,
    )

    quantity = calculate_replenishment_quantity(
        position,
        reorder_point,
        eoq,
    )

    if position <= safety_stock:

        recommendation = "UrgentReplenishment"

        priority = "Critical"

    elif position <= reorder_point:

        recommendation = "StandardReplenishment"

        priority = "High"

    elif position > reorder_point + eoq:

        recommendation = "ReviewPotentialExcess"

        priority = "Low"

    else:

        recommendation = "ContinueMonitoring"

        priority = "Normal"

    # One purchase order can contain multiple EOQ lots.
    lots = quantity // eoq

    procurement_cost = (
        quantity * procurement_unit_cost
    )

    order_cost = (
        ordering_cost if quantity > 0 else 0.0
    )

    return {
        "InventoryPositionUnits": position,
        "ReorderRequired": quantity > 0,
        "Recommendation": recommendation,
        "Priority": priority,
        "PriorityRank": PRIORITY_ORDER[priority],
        "RecommendedOrderUnits": quantity,
        "RecommendedEOQLots": int(lots),
        "PostOrderInventoryPosition": position + quantity,
        "UnitsBelowReorderPoint": max(
            0, reorder_point - position
        ),
        "EstimatedProcurementCost": procurement_cost,
        "EstimatedOrderingCost": order_cost,
        "EstimatedOrderExpenditure": (
            procurement_cost + order_cost
        ),
        "ImmediateStockoutFlag": on_hand == 0,
        "BackorderFlag": backorders > 0,
    }


def load_replenishment_policies():
    """Combine default ROP and EOQ product policies."""

    reorder = pd.read_csv(
        REPORT_DIR / "inventory_default_reorder_points.csv",
        dtype={"StockCode": str},
    )

    eoq = pd.read_csv(
        REPORT_DIR / "inventory_default_eoq.csv",
        dtype={"StockCode": str},
    )

    if reorder.empty or eoq.empty:
        raise ValueError("Inventory policy reports are empty.")

    if not reorder["StockCode"].is_unique:
        raise ValueError("Duplicate reorder policies.")

    if not eoq["StockCode"].is_unique:
        raise ValueError("Duplicate EOQ policies.")

    if set(reorder["StockCode"]) != set(eoq["StockCode"]):
        raise ValueError("ROP and EOQ product mismatch.")

    for data in [reorder, eoq]:

        cutoff = pd.to_datetime(
            data["AnalysisCutoff"]
        )

        if not cutoff.eq(ANALYSIS_CUTOFF).all():
            raise ValueError("Unexpected policy cutoff.")

    reorder_columns = [
        "StockCode",
        "ABCClass",
        "XYZClass",
        "InventorySegment",
        "MeanDailyDemand",
        "LeadTimeDays",
        "TargetServiceLevel",
        "SafetyStockUnits",
        "ReorderPointUnits",
    ]

    eoq_columns = [
        "StockCode",
        "EOQUnits",
        "AssumedProcurementUnitCost",
        "OrderingCostPerOrder",
        "AnnualHoldingCostPerUnit",
        "EstimatedAnnualDemand",
    ]

    policies = reorder[reorder_columns].merge(
        eoq[eoq_columns],
        on="StockCode",
        how="inner",
        validate="one_to_one",
    )

    if policies.isna().any().any():
        raise ValueError("Missing inventory policy values.")

    numeric = policies.select_dtypes(
        include="number"
    ).to_numpy(dtype="float64")

    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite inventory policies.")

    for row in policies.itertuples(index=False):

        validate_inventory_policy(
            row.SafetyStockUnits,
            row.ReorderPointUnits,
            row.EOQUnits,
        )

    if not policies["MeanDailyDemand"].gt(0).all():
        raise ValueError("Invalid daily demand.")

    if not policies[
        "AssumedProcurementUnitCost"
    ].gt(0).all():
        raise ValueError("Invalid procurement cost.")

    policies["AnalysisCutoff"] = ANALYSIS_CUTOFF

    policies["DemandBasis"] = (
        "HistoricalMeanDailyRecordedSales"
    )

    return policies


def create_balance_scenarios(
    safety_stock,
    reorder_point,
    eoq,
):
    """Create seven hypothetical inventory states."""

    return [
        ("Stockout", 0, 0, 0),

        (
            "BelowSafetyStock",
            max(0, safety_stock - 1),
            0,
            0,
        ),

        (
            "AtReorderPoint",
            reorder_point,
            0,
            0,
        ),

        (
            "HealthyInventory",
            reorder_point + max(1, eoq // 2),
            0,
            0,
        ),

        (
            "PotentialExcess",
            reorder_point + 2 * eoq,
            0,
            0,
        ),

        (
            "OutstandingOrder",
            max(0, reorder_point // 2),
            reorder_point + eoq,
            0,
        ),

        (
            "BackorderPressure",
            0,
            0,
            max(1, eoq // 2),
        ),
    ]


def build_replenishment_scenarios(policies):
    """Evaluate each product under seven inventory states."""

    records = []

    for product in policies.to_dict("records"):

        scenarios = create_balance_scenarios(
            product["SafetyStockUnits"],
            product["ReorderPointUnits"],
            product["EOQUnits"],
        )

        for name, on_hand, on_order, backorders in scenarios:

            decision = generate_recommendation(
                on_hand=on_hand,
                on_order=on_order,
                backorders=backorders,
                safety_stock=product["SafetyStockUnits"],
                reorder_point=product["ReorderPointUnits"],
                eoq=product["EOQUnits"],
                procurement_unit_cost=product[
                    "AssumedProcurementUnitCost"
                ],
                ordering_cost=product[
                    "OrderingCostPerOrder"
                ],
            )

            records.append({
                **product,
                "InventoryScenario": name,
                "AssumedOnHandUnits": on_hand,
                "AssumedOnOrderUnits": on_order,
                "AssumedBackorderUnits": backorders,
                "AssumptionType": ASSUMPTION_TYPE,
                **decision,
            })

    return pd.DataFrame(records)


def summarize_recommendations(data, groups):
    """Summarize hypothetical replenishment outcomes."""

    result = (
        data.groupby(groups, sort=True)
        .agg(
            ProductScenarios=("StockCode", "size"),
            Products=("StockCode", "nunique"),
            ReplenishmentTriggers=(
                "ReorderRequired", "sum"
            ),
            ImmediateStockoutFlags=(
                "ImmediateStockoutFlag", "sum"
            ),
            RecommendedOrderUnits=(
                "RecommendedOrderUnits", "sum"
            ),
            EstimatedOrderExpenditure=(
                "EstimatedOrderExpenditure", "sum"
            ),
        )
        .reset_index()
    )

    result["ReplenishmentTriggerPct"] = (
        result["ReplenishmentTriggers"]
        / result["ProductScenarios"]
        * 100
    )

    return result


def build_priority_report(data):
    """Rank urgent and standard replenishment scenarios."""

    result = data.loc[
        data["ReorderRequired"]
    ].copy()

    result["ABCImportanceRank"] = (
        result["ABCClass"].map({
            "A": 1,
            "B": 2,
            "C": 3,
        })
    )

    result = result.sort_values(
        [
            "InventoryScenario",
            "PriorityRank",
            "ABCImportanceRank",
            "UnitsBelowReorderPoint",
            "StockCode",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            True,
        ],
    )

    result["ScenarioPriorityRank"] = (
        result.groupby("InventoryScenario")
        .cumcount()
        + 1
    )

    return result.reset_index(drop=True)


def validate_replenishment(
    policies,
    data,
    summary,
    segment_summary,
    priority_report,
):
    """Validate decisions and financial reconciliation."""

    position = data["InventoryPositionUnits"]

    rop = data["ReorderPointUnits"]

    safety = data["SafetyStockUnits"]

    eoq = data["EOQUnits"]

    quantity = data["RecommendedOrderUnits"]

    trigger = data["ReorderRequired"]

    post_order = data["PostOrderInventoryPosition"]

    urgent = position.le(safety)

    standard = (
        position.gt(safety)
        & position.le(rop)
    )

    monitoring = (
        position.gt(rop)
        & position.le(rop + eoq)
    )

    excess = position.gt(rop + eoq)

    outstanding = data["InventoryScenario"].eq(
        "OutstandingOrder"
    )

    backorder = data["InventoryScenario"].eq(
        "BackorderPressure"
    )

    checks = {
        "PoliciesNotEmpty":
            not policies.empty,

        "PolicyProductsUnique":
            policies["StockCode"].is_unique,

        "ExpectedScenarioRows":
            len(data) == len(policies) * 7,

        "UniqueScenarioKeys":
            not data.duplicated([
                "StockCode",
                "InventoryScenario",
            ]).any(),

        "AllScenariosRepresented":
            set(data["InventoryScenario"])
            == set(SCENARIO_NAMES),

        "AllProductsRepresented":
            set(data["StockCode"])
            == set(policies["StockCode"]),

        "CompleteProductScenarios":
            data.groupby("StockCode").size()
            .eq(7).all(),

        "NonnegativeOnHand":
            data["AssumedOnHandUnits"].ge(0).all(),

        "NonnegativeOnOrder":
            data["AssumedOnOrderUnits"].ge(0).all(),

        "NonnegativeBackorders":
            data["AssumedBackorderUnits"].ge(0).all(),

        "InventoryPositionFormula":
            position.eq(
                data["AssumedOnHandUnits"]
                + data["AssumedOnOrderUnits"]
                - data["AssumedBackorderUnits"]
            ).all(),

        "ReorderTriggerCorrect":
            trigger.eq(position.le(rop)).all(),

        "NonnegativeOrderQuantity":
            quantity.ge(0).all(),

        "IntegerOrderQuantity":
            pd.api.types.is_integer_dtype(quantity),

        "PositiveTriggeredOrders":
            quantity.loc[trigger].gt(0).all(),

        "NoUnnecessaryOrders":
            quantity.loc[~trigger].eq(0).all(),

        "OrdersAreEOQMultiples":
            (quantity % eoq).eq(0).all(),

        "EOQLotsReconciled":
            quantity.eq(
                data["RecommendedEOQLots"] * eoq
            ).all(),

        "PostOrderPositionFormula":
            post_order.eq(position + quantity).all(),

        "TriggeredOrdersExceedThreshold":
            post_order.loc[trigger]
            .gt(rop.loc[trigger]).all(),

        "MinimumNecessaryEOQLots":
            (
                post_order.loc[trigger]
                - eoq.loc[trigger]
            ).le(rop.loc[trigger]).all(),

        "UrgentRecommendationCorrect":
            data.loc[urgent, "Recommendation"]
            .eq("UrgentReplenishment").all(),

        "StandardRecommendationCorrect":
            data.loc[standard, "Recommendation"]
            .eq("StandardReplenishment").all(),

        "MonitoringRecommendationCorrect":
            data.loc[monitoring, "Recommendation"]
            .eq("ContinueMonitoring").all(),

        "ExcessRecommendationCorrect":
            data.loc[excess, "Recommendation"]
            .eq("ReviewPotentialExcess").all(),

        "PriorityRankCorrect":
            data["PriorityRank"].eq(
                data["Priority"].map(PRIORITY_ORDER)
            ).all(),

        "OutstandingOrdersPreventDuplicateOrdering":
            not trigger.loc[outstanding].any(),

        "BackordersTriggerReplenishment":
            trigger.loc[backorder].all(),

        "StockoutFlagCorrect":
            data["ImmediateStockoutFlag"].eq(
                data["AssumedOnHandUnits"].eq(0)
            ).all(),

        "BackorderFlagCorrect":
            data["BackorderFlag"].eq(
                data["AssumedBackorderUnits"].gt(0)
            ).all(),

        "ProcurementCostFormula":
            np.allclose(
                data["EstimatedProcurementCost"],
                quantity
                * data["AssumedProcurementUnitCost"],
            ),

        "OrderingCostFormula":
            np.allclose(
                data["EstimatedOrderingCost"],
                np.where(
                    trigger,
                    data["OrderingCostPerOrder"],
                    0,
                ),
            ),

        "ExpenditureReconciled":
            np.allclose(
                data["EstimatedOrderExpenditure"],
                data["EstimatedProcurementCost"]
                + data["EstimatedOrderingCost"],
            ),

        "ScenarioSummaryRows":
            len(summary) == 7,

        "ScenarioPopulationReconciled":
            summary["ProductScenarios"].sum()
            == len(data),

        "ScenarioOrdersReconciled":
            summary["RecommendedOrderUnits"].sum()
            == quantity.sum(),

        "SegmentPopulationReconciled":
            segment_summary["ProductScenarios"].sum()
            == len(data),

        "SegmentOrdersReconciled":
            segment_summary["RecommendedOrderUnits"].sum()
            == quantity.sum(),

        "PriorityPopulationReconciled":
            len(priority_report) == int(trigger.sum()),

        "PriorityReportTriggeredOrdersOnly":
            priority_report["ReorderRequired"].all(),

        "PriorityRanksUniqueWithinScenario":
            not priority_report.duplicated([
                "InventoryScenario",
                "ScenarioPriorityRank",
            ]).any(),

        "HistoricalCutoffPreserved":
            data["AnalysisCutoff"]
            .eq(ANALYSIS_CUTOFF).all(),

        "HypotheticalBalancesExplicit":
            data["AssumptionType"]
            .eq(ASSUMPTION_TYPE).all(),

        "FiniteNumericOutputs":
            np.isfinite(
                data.select_dtypes(
                    include="number"
                ).to_numpy()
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
    data,
    summary,
    priority_report,
):
    """Create replenishment diagnostic charts."""

    results = []

    # 1. Recommendations by inventory scenario

    table = pd.crosstab(
        data["InventoryScenario"],
        data["Recommendation"],
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    table.plot(
        kind="bar",
        stacked=True,
        ax=ax,
    )

    ax.set_title(
        "Replenishment Decisions by Inventory Scenario"
    )

    ax.set_ylabel("Products")

    ax.tick_params(axis="x", rotation=30)

    ax.legend(title="Recommendation")

    results.append(
        save_figure(
            fig,
            "replenishment_decisions_by_scenario.png",
        )
    )

    # 2. Recommended order quantities

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        summary["InventoryScenario"],
        summary["RecommendedOrderUnits"],
        color="steelblue",
    )

    ax.set_title(
        "Recommended Order Units by Scenario"
    )

    ax.set_ylabel("Order units")

    ax.tick_params(axis="x", rotation=30)

    results.append(
        save_figure(
            fig,
            "replenishment_order_units.png",
        )
    )

    # 3. Estimated expenditure

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        summary["InventoryScenario"],
        summary["EstimatedOrderExpenditure"],
        color="darkorange",
    )

    ax.set_title(
        "Hypothetical Replenishment Expenditure"
    )

    ax.set_ylabel("Estimated expenditure (GBP)")

    ax.tick_params(axis="x", rotation=30)

    results.append(
        save_figure(
            fig,
            "replenishment_expenditure.png",
        )
    )

    # 4. Priority distribution by ABC class

    table = pd.crosstab(
        data["ABCClass"],
        data["Priority"],
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    table.plot(
        kind="bar",
        stacked=True,
        ax=ax,
    )

    ax.set_title(
        "Replenishment Priority by ABC Class"
    )

    ax.set_ylabel("Product-scenario observations")

    ax.tick_params(axis="x", rotation=0)

    results.append(
        save_figure(
            fig,
            "replenishment_priority_by_abc.png",
        )
    )

    # 5. Highest expenditure under stockout scenario

    top = (
        priority_report.loc[
            priority_report["InventoryScenario"]
            .eq("Stockout")
        ]
        .nlargest(
            20,
            "EstimatedOrderExpenditure",
        )
        .sort_values(
            "EstimatedOrderExpenditure"
        )
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        top["StockCode"],
        top["EstimatedOrderExpenditure"],
        color="seagreen",
    )

    ax.set_title(
        "Top 20 Stockout Scenario Order Expenditures"
    )

    ax.set_xlabel("Estimated expenditure (GBP)")

    results.append(
        save_figure(
            fig,
            "replenishment_highest_expenditure.png",
        )
    )

    # 6. Replenishment trigger rates

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        summary["InventoryScenario"],
        summary["ReplenishmentTriggerPct"],
        color="mediumpurple",
    )

    ax.set_title(
        "Replenishment Trigger Rate by Scenario"
    )

    ax.set_ylabel("Products requiring replenishment (%)")

    ax.set_ylim(0, 105)

    ax.tick_params(axis="x", rotation=30)

    results.append(
        save_figure(
            fig,
            "replenishment_trigger_rates.png",
        )
    )

    return pd.DataFrame(results)


def run_synthetic_checks():
    """Verify known replenishment decisions."""

    assert calculate_replenishment_quantity(
        175, 175, 250
    ) == 250

    assert calculate_replenishment_quantity(
        176, 175, 250
    ) == 0

    assert calculate_replenishment_quantity(
        -100, 175, 250
    ) == 500

    assert calculate_replenishment_quantity(
        -75, 175, 250
    ) == 500

    assert calculate_forecast_reorder_point(
        140, 35
    ) == 175

    assert calculate_forecast_reorder_point(
        140.5, 35
    ) == 176

    urgent = generate_recommendation(
        10, 0, 0, 35, 175, 250, 2, 25
    )

    assert urgent["Priority"] == "Critical"

    assert urgent["RecommendedOrderUnits"] == 250

    assert urgent["EstimatedOrderExpenditure"] == 525

    standard = generate_recommendation(
        100, 0, 0, 35, 175, 250, 2, 25
    )

    assert standard["Priority"] == "High"

    monitoring = generate_recommendation(
        200, 0, 0, 35, 175, 250, 2, 25
    )

    assert monitoring["Priority"] == "Normal"

    excess = generate_recommendation(
        600, 0, 0, 35, 175, 250, 2, 25
    )

    assert excess["Priority"] == "Low"

    outstanding = generate_recommendation(
        0, 250, 0, 35, 175, 250, 2, 25
    )

    assert outstanding["RecommendedOrderUnits"] == 0

    assert outstanding["ImmediateStockoutFlag"]

    print("14/14 synthetic checks passed")


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("INTELLIGENT REPLENISHMENT ENGINE")
    print("=" * 70)

    run_synthetic_checks()

    policies = load_replenishment_policies()

    print("\nEligible products:", len(policies))

    print("Building replenishment scenarios...")

    data = build_replenishment_scenarios(
        policies
    )

    summary = summarize_recommendations(
        data,
        ["InventoryScenario"],
    )

    segment_summary = summarize_recommendations(
        data,
        [
            "InventoryScenario",
            "InventorySegment",
        ],
    )

    priority_report = build_priority_report(
        data
    )

    checks = validate_replenishment(
        policies,
        data,
        summary,
        segment_summary,
        priority_report,
    )

    figure_checks = create_visualizations(
        data,
        summary,
        priority_report,
    )

    reports = {
        "inventory_integrated_policies.csv":
            policies,

        "inventory_replenishment_scenarios.csv":
            data,

        "inventory_replenishment_summary.csv":
            summary,

        "inventory_replenishment_segment_summary.csv":
            segment_summary,

        "inventory_replenishment_priority.csv":
            priority_report,

        "inventory_replenishment_validation.csv":
            checks,

        "inventory_replenishment_figure_validation.csv":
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

    print("\nREPLENISHMENT SCENARIO SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nRECOMMENDATION DISTRIBUTION")

    print(
        data["Recommendation"]
        .value_counts()
        .to_string()
    )

    print("\nEligible products:", len(policies))

    print("Scenarios per product:", len(SCENARIO_NAMES))

    print("Product-scenario rows:", len(data))

    print("Replenishment triggers:", len(priority_report))

    print("Validation checks passed:", len(checks))

    print("Visualizations verified:", len(figure_checks))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nINTELLIGENT REPLENISHMENT ENGINE COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()

