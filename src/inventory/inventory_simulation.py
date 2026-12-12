
"""Historical recorded-sales inventory policy simulation."""

import math
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.etl.data_storage import load_processed_data

from src.inventory.inventory_data_inspection import (
    prepare_inventory_transactions,
)

from src.inventory.inventory_segmentation import (
    save_figure,
)

from src.inventory.replenishment_engine import (
    load_replenishment_policies,
    calculate_replenishment_quantity,
)

from src.inventory.reorder_point import (
    calculate_reorder_point,
)

from src.inventory.inventory_config import (
    REPORT_DIR,
    ANALYSIS_CUTOFF,
    ANNUALIZATION_DAYS,
    SIMULATION_START,
    SIMULATION_END,
    SAFETY_STOCK_MULTIPLIERS,
    SIMULATION_DEMAND_TREATMENT,
    SIMULATION_INITIAL_STOCK_POLICY,
    ASSUMPTION_TYPE,
)


def get_simulation_dates():
    """Return consecutive simulation dates."""

    return pd.date_range(
        SIMULATION_START,
        SIMULATION_END,
        freq="D",
    )


def simulate_inventory(
    demand,
    initial_inventory,
    reorder_point,
    eoq,
    lead_time_days,
    ordering_cost,
    annual_holding_cost,
    procurement_unit_cost,
):
    """Simulate a daily-review lost-sales inventory system."""

    demand = np.asarray(demand, dtype="float64")

    if demand.ndim != 1 or demand.size == 0:
        raise ValueError("Demand must be a nonempty sequence.")

    if not np.isfinite(demand).all():
        raise ValueError("Non-finite demand values.")

    if (demand < 0).any():
        raise ValueError("Negative demand.")

    if not np.equal(demand, np.floor(demand)).all():
        raise ValueError("Demand must contain whole units.")

    parameters = np.asarray([
        initial_inventory,
        reorder_point,
        eoq,
        lead_time_days,
        ordering_cost,
        annual_holding_cost,
        procurement_unit_cost,
    ], dtype="float64")

    if not np.isfinite(parameters).all():
        raise ValueError("Non-finite simulation parameters.")

    if not np.equal(
        parameters[:4],
        np.floor(parameters[:4]),
    ).all():
        raise ValueError("Inventory parameters must be integers.")

    if initial_inventory < 0 or reorder_point < 0:
        raise ValueError("Invalid inventory parameters.")

    if eoq < 1 or lead_time_days < 1:
        raise ValueError("EOQ and lead time must be positive.")

    if (parameters[4:] <= 0).any():
        raise ValueError("Economic inputs must be positive.")

    demand = demand.astype("int64")

    on_hand = int(initial_inventory)

    outstanding = 0

    arrivals = defaultdict(int)

    records = []

    for day, requested in enumerate(demand):

        requested = int(requested)

        opening_inventory = on_hand

        opening_outstanding = outstanding

        # Receive orders before observing daily demand.

        received = arrivals.pop(day, 0)

        outstanding -= received

        on_hand += received

        available = on_hand

        # Fulfil as much demand as possible.

        fulfilled = min(on_hand, requested)

        lost_sales = requested - fulfilled

        on_hand -= fulfilled

        # Evaluate replenishment after daily demand.

        inventory_position = on_hand + outstanding

        order_quantity = (
            calculate_replenishment_quantity(
                inventory_position,
                reorder_point,
                eoq,
            )
        )

        if order_quantity > 0:

            arrival_day = day + int(lead_time_days)

            arrivals[arrival_day] += order_quantity

            outstanding += order_quantity

        daily_holding_cost = (
            on_hand
            * annual_holding_cost
            / ANNUALIZATION_DAYS
        )

        daily_ordering_cost = (
            ordering_cost
            if order_quantity > 0
            else 0.0
        )

        records.append({
            "Day": day,
            "OpeningInventory": opening_inventory,
            "OpeningOutstanding": opening_outstanding,
            "ReceivedUnits": received,
            "AvailableUnits": available,
            "DemandUnits": requested,
            "FulfilledUnits": fulfilled,
            "LostSalesUnits": lost_sales,
            "ClosingInventory": on_hand,
            "PreOrderInventoryPosition": inventory_position,
            "OrderedUnits": order_quantity,
            "OutstandingUnits": outstanding,
            "ClosingInventoryPosition": (
                on_hand + outstanding
            ),
            "OrderPlaced": order_quantity > 0,
            "StockoutDay": lost_sales > 0,
            "ZeroClosingInventory": on_hand == 0,
            "HoldingCost": daily_holding_cost,
            "OrderingCost": daily_ordering_cost,
            "ProcurementExpenditure": (
                order_quantity * procurement_unit_cost
            ),
            "RelevantInventoryCost": (
                daily_holding_cost
                + daily_ordering_cost
            ),
        })

    return pd.DataFrame(records)


def validate_simulation_trace(
    trace,
    initial_inventory,
    reorder_point,
    eoq,
    lead_time_days,
):
    """Verify daily stock flow and order scheduling."""

    demand = trace["DemandUnits"]

    ordered = trace["OrderedUnits"]

    received = trace["ReceivedUnits"]

    expected_receipts = ordered.shift(
        int(lead_time_days),
        fill_value=0,
    )

    checks = {
        "DemandReconciled":
            demand.eq(
                trace["FulfilledUnits"]
                + trace["LostSalesUnits"]
            ).all(),

        "InventoryFlowReconciled":
            trace["ClosingInventory"].eq(
                trace["OpeningInventory"]
                + received
                - trace["FulfilledUnits"]
            ).all(),

        "OutstandingOrdersReconciled":
            trace["OutstandingUnits"].eq(
                trace["OpeningOutstanding"]
                + ordered
                - received
            ).all(),

        "NonnegativeInventory":
            trace["ClosingInventory"].ge(0).all(),

        "NonnegativeOutstanding":
            trace["OutstandingUnits"].ge(0).all(),

        "NonnegativeLostSales":
            trace["LostSalesUnits"].ge(0).all(),

        "FulfilledDemandWithinAvailability":
            trace["FulfilledUnits"].le(
                trace["AvailableUnits"]
            ).all(),

        "ReceiptTimingCorrect":
            received.eq(expected_receipts).all(),

        "OrderMultiplesCorrect":
            (ordered % eoq).eq(0).all(),

        "OrderTriggerCorrect":
            trace["OrderPlaced"].eq(
                trace["PreOrderInventoryPosition"]
                .le(reorder_point)
            ).all(),

        "PostOrderPositionCorrect":
            trace["ClosingInventoryPosition"].eq(
                trace["ClosingInventory"]
                + trace["OutstandingUnits"]
            ).all(),

        "InventoryContinuity":
            np.array_equal(
                trace["OpeningInventory"].iloc[1:],
                trace["ClosingInventory"].iloc[:-1],
            ),

        "OutstandingContinuity":
            np.array_equal(
                trace["OpeningOutstanding"].iloc[1:],
                trace["OutstandingUnits"].iloc[:-1],
            ),

        "InitialInventoryCorrect":
            trace["OpeningInventory"].iloc[0]
            == initial_inventory,

        "InitialOutstandingZero":
            trace["OpeningOutstanding"].iloc[0] == 0,

        "TotalInventoryReconciled":
            initial_inventory
            + received.sum()
            - trace["FulfilledUnits"].sum()
            == trace["ClosingInventory"].iloc[-1],

        "TotalOrdersReconciled":
            ordered.sum() - received.sum()
            == trace["OutstandingUnits"].iloc[-1],

        "StockoutFlagCorrect":
            trace["StockoutDay"].eq(
                trace["LostSalesUnits"].gt(0)
            ).all(),

        "CostsReconciled":
            np.allclose(
                trace["RelevantInventoryCost"],
                trace["HoldingCost"]
                + trace["OrderingCost"],
            ),

        "FiniteNumericOutputs":
            np.isfinite(
                trace.select_dtypes(
                    include="number"
                ).to_numpy()
            ).all(),
    }

    failed = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed:
        raise AssertionError(
            f"Simulation checks failed: {failed}"
        )

    return checks


def summarize_trace(trace):
    """Calculate product-level inventory performance."""

    demand = int(trace["DemandUnits"].sum())

    fulfilled = int(trace["FulfilledUnits"].sum())

    lost = int(trace["LostSalesUnits"].sum())

    demand_days = int(
        trace["DemandUnits"].gt(0).sum()
    )

    stockout_days = int(
        trace["StockoutDay"].sum()
    )

    return {
        "SimulationDays": len(trace),
        "TotalDemandUnits": demand,
        "FulfilledUnits": fulfilled,
        "LostSalesUnits": lost,
        "FillRatePct": (
            fulfilled / demand * 100
            if demand > 0
            else np.nan
        ),
        "DemandDays": demand_days,
        "StockoutDays": stockout_days,
        "StockoutDayPct": (
            stockout_days / len(trace) * 100
        ),
        "DemandDayServicePct": (
            (demand_days - stockout_days)
            / demand_days * 100
            if demand_days > 0
            else np.nan
        ),
        "ZeroInventoryDays": int(
            trace["ZeroClosingInventory"].sum()
        ),
        "OrdersPlaced": int(
            trace["OrderPlaced"].sum()
        ),
        "OrderedUnits": int(
            trace["OrderedUnits"].sum()
        ),
        "ReceivedUnits": int(
            trace["ReceivedUnits"].sum()
        ),
        "AverageClosingInventory": (
            trace["ClosingInventory"].mean()
        ),
        "MaximumClosingInventory": int(
            trace["ClosingInventory"].max()
        ),
        "EndingInventory": int(
            trace["ClosingInventory"].iloc[-1]
        ),
        "EndingOutstandingUnits": int(
            trace["OutstandingUnits"].iloc[-1]
        ),
        "TotalHoldingCost": (
            trace["HoldingCost"].sum()
        ),
        "TotalOrderingCost": (
            trace["OrderingCost"].sum()
        ),
        "TotalRelevantInventoryCost": (
            trace["RelevantInventoryCost"].sum()
        ),
        "TotalProcurementExpenditure": (
            trace["ProcurementExpenditure"].sum()
        ),
    }


def load_simulation_inputs():
    """Load frozen inventory policies and later sales."""

    policies = load_replenishment_policies()

    if SIMULATION_START != ANALYSIS_CUTOFF:
        raise ValueError("Unexpected simulation boundary.")

    raw = load_processed_data()

    transactions = prepare_inventory_transactions(raw)

    transactions = transactions.loc[
        transactions["DemandDate"].between(
            SIMULATION_START,
            SIMULATION_END,
        )
        & transactions["StockCode"].isin(
            policies["StockCode"]
        )
    ].copy()

    dates = get_simulation_dates()

    daily = (
        transactions.groupby(
            ["StockCode", "DemandDate"]
        )["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .reindex(
            index=policies["StockCode"],
            columns=dates,
            fill_value=0,
        )
        .fillna(0)
    )

    values = daily.to_numpy(dtype="float64")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite simulation demand.")

    if (values < 0).any():
        raise ValueError("Negative simulation demand.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Non-integer recorded sales.")

    if not np.isclose(
        values.sum(),
        transactions["Quantity"].sum(),
    ):
        raise AssertionError("Demand aggregation mismatch.")

    return policies, daily.astype("int64"), dates


def run_simulation_experiments(
    policies,
    daily,
    dates,
):
    """Evaluate four policies for every eligible product."""

    records = []

    example_traces = []

    validation_counts = defaultdict(int)

    daily_totals = defaultdict(
        lambda: np.zeros(
            (len(dates), 6),
            dtype="float64",
        )
    )

    # Select example products using historical information.

    example_codes = set(
        policies.nlargest(
            3,
            "EstimatedAnnualDemand",
        )["StockCode"]
    )

    total_products = len(policies)

    for number, product in enumerate(
        policies.to_dict("records"),
        start=1,
    ):

        code = product["StockCode"]

        demand = daily.loc[code].to_numpy(
            dtype="int64"
        )

        initial_inventory = int(
            product["ReorderPointUnits"]
            + product["EOQUnits"]
        )

        for policy_name, multiplier in (
            SAFETY_STOCK_MULTIPLIERS.items()
        ):

            safety_stock = math.ceil(
                product["SafetyStockUnits"]
                * multiplier
            )

            reorder_point = calculate_reorder_point(
                product["MeanDailyDemand"],
                product["LeadTimeDays"],
                safety_stock,
            )

            trace = simulate_inventory(
                demand=demand,
                initial_inventory=initial_inventory,
                reorder_point=reorder_point,
                eoq=product["EOQUnits"],
                lead_time_days=product["LeadTimeDays"],
                ordering_cost=product[
                    "OrderingCostPerOrder"
                ],
                annual_holding_cost=product[
                    "AnnualHoldingCostPerUnit"
                ],
                procurement_unit_cost=product[
                    "AssumedProcurementUnitCost"
                ],
            )

            checks = validate_simulation_trace(
                trace,
                initial_inventory,
                reorder_point,
                product["EOQUnits"],
                product["LeadTimeDays"],
            )

            for check, passed in checks.items():

                validation_counts[check] += int(passed)

            records.append({
                "StockCode": code,
                "ABCClass": product["ABCClass"],
                "XYZClass": product["XYZClass"],
                "InventorySegment": product[
                    "InventorySegment"
                ],
                "Policy": policy_name,
                "SafetyStockMultiplier": multiplier,
                "SafetyStockUnits": safety_stock,
                "ReorderPointUnits": reorder_point,
                "EOQUnits": product["EOQUnits"],
                "LeadTimeDays": product["LeadTimeDays"],
                "InitialInventory": initial_inventory,
                "TargetServiceLevel": product[
                    "TargetServiceLevel"
                ],
                "AssumptionType": ASSUMPTION_TYPE,
                "DemandTreatment": (
                    SIMULATION_DEMAND_TREATMENT
                ),
                "InitialStockPolicy": (
                    SIMULATION_INITIAL_STOCK_POLICY
                ),
                "AnalysisCutoff": ANALYSIS_CUTOFF,
                **summarize_trace(trace),
            })

            daily_totals[policy_name] += trace[[
                "DemandUnits",
                "FulfilledUnits",
                "LostSalesUnits",
                "ClosingInventory",
                "OrderedUnits",
                "RelevantInventoryCost",
            ]].to_numpy(dtype="float64")

            if code in example_codes:

                example = trace.copy()

                example["StockCode"] = code

                example["Policy"] = policy_name

                example["Date"] = dates

                example["ReorderPointUnits"] = (
                    reorder_point
                )

                example["SafetyStockUnits"] = (
                    safety_stock
                )

                example_traces.append(example)

        if number % 250 == 0:

            print(
                f"Simulated {number}/{total_products} products",
                flush=True,
            )

    totals = []

    for policy_name, values in daily_totals.items():

        frame = pd.DataFrame(
            values,
            columns=[
                "DemandUnits",
                "FulfilledUnits",
                "LostSalesUnits",
                "ClosingInventory",
                "OrderedUnits",
                "RelevantInventoryCost",
            ],
        )

        frame["Date"] = dates

        frame["Policy"] = policy_name

        totals.append(frame)

    checks = pd.DataFrame([
        {
            "Check": name,
            "PassedExperiments": count,
            "ExpectedExperiments": (
                len(policies)
                * len(SAFETY_STOCK_MULTIPLIERS)
            ),
            "Status": (
                "PASSED"
                if count == len(policies)
                * len(SAFETY_STOCK_MULTIPLIERS)
                else "FAILED"
            ),
        }
        for name, count in validation_counts.items()
    ])

    return (
        pd.DataFrame(records),
        pd.concat(totals, ignore_index=True),
        pd.concat(example_traces, ignore_index=True),
        checks,
    )


def summarize_policies(results, groups):
    """Aggregate inventory metrics with weighted fill rates."""

    summary = (
        results.groupby(groups, sort=True)
        .agg(
            Products=("StockCode", "nunique"),
            TotalDemandUnits=("TotalDemandUnits", "sum"),
            FulfilledUnits=("FulfilledUnits", "sum"),
            LostSalesUnits=("LostSalesUnits", "sum"),
            StockoutDays=("StockoutDays", "sum"),
            DemandDays=("DemandDays", "sum"),
            ProductDays=("SimulationDays", "sum"),
            OrdersPlaced=("OrdersPlaced", "sum"),
            OrderedUnits=("OrderedUnits", "sum"),
            AverageInventoryUnits=(
                "AverageClosingInventory", "sum"
            ),
            EndingInventory=("EndingInventory", "sum"),
            EndingOutstandingUnits=(
                "EndingOutstandingUnits", "sum"
            ),
            TotalHoldingCost=("TotalHoldingCost", "sum"),
            TotalOrderingCost=("TotalOrderingCost", "sum"),
            TotalRelevantInventoryCost=(
                "TotalRelevantInventoryCost", "sum"
            ),
            TotalProcurementExpenditure=(
                "TotalProcurementExpenditure", "sum"
            ),
        )
        .reset_index()
    )

    summary["FillRatePct"] = (
        summary["FulfilledUnits"]
        / summary["TotalDemandUnits"].replace(0, np.nan)
        * 100
    )

    summary["StockoutDayPct"] = (
        summary["StockoutDays"]
        / summary["ProductDays"]
        * 100
    )

    summary["DemandDayServicePct"] = (
        1
        - summary["StockoutDays"]
        / summary["DemandDays"].replace(0, np.nan)
    ) * 100

    return summary


def compare_with_default(summary):
    """Compare alternative policies with the default."""

    baseline = summary.loc[
        summary["Policy"].eq("DefaultPolicy")
    ].iloc[0]

    comparison = summary.copy()

    comparison["FillRateChangePP"] = (
        comparison["FillRatePct"]
        - baseline["FillRatePct"]
    )

    comparison["LostSalesChangeUnits"] = (
        comparison["LostSalesUnits"]
        - baseline["LostSalesUnits"]
    )

    comparison["RelevantCostChange"] = (
        comparison["TotalRelevantInventoryCost"]
        - baseline["TotalRelevantInventoryCost"]
    )

    comparison["RelevantCostChangePct"] = (
        comparison["RelevantCostChange"]
        / baseline["TotalRelevantInventoryCost"]
        * 100
    )

    comparison["AverageInventoryChange"] = (
        comparison["AverageInventoryUnits"]
        - baseline["AverageInventoryUnits"]
    )

    return comparison


def validate_experiments(
    policies,
    results,
    summary,
    segment_summary,
    daily_totals,
    trace_checks,
    dates,
):
    """Validate experiment coverage and aggregate results."""

    count = len(SAFETY_STOCK_MULTIPLIERS)

    expected = len(policies) * count

    grouped = results.groupby("StockCode")

    default = results.loc[
        results["Policy"].eq("DefaultPolicy")
    ]

    reference = policies.set_index("StockCode")

    checks = {
        "ExpectedExperimentCount":
            len(results) == expected,

        "UniqueExperimentKeys":
            not results.duplicated([
                "StockCode", "Policy"
            ]).any(),

        "CompletePolicyCoverage":
            grouped.size().eq(count).all(),

        "AllProductsRepresented":
            set(results["StockCode"])
            == set(policies["StockCode"]),

        "AllPoliciesRepresented":
            set(results["Policy"])
            == set(SAFETY_STOCK_MULTIPLIERS),

        "EqualSimulationDuration":
            results["SimulationDays"].eq(
                len(dates)
            ).all(),

        "EqualDemandAcrossPolicies":
            grouped["TotalDemandUnits"]
            .nunique().eq(1).all(),

        "EqualInitialInventory":
            grouped["InitialInventory"]
            .nunique().eq(1).all(),

        "EqualEOQ":
            grouped["EOQUnits"]
            .nunique().eq(1).all(),

        "EqualLeadTime":
            grouped["LeadTimeDays"]
            .nunique().eq(1).all(),

        "DemandReconciled":
            results["TotalDemandUnits"].eq(
                results["FulfilledUnits"]
                + results["LostSalesUnits"]
            ).all(),

        "FillRatesWithinBounds":
            results["FillRatePct"]
            .dropna().between(0, 100).all(),

        "ZeroDemandFillRateUndefined":
            results.loc[
                results["TotalDemandUnits"].eq(0),
                "FillRatePct",
            ].isna().all(),

        "StockoutDaysWithinDemandDays":
            results["StockoutDays"].le(
                results["DemandDays"]
            ).all(),

        "NonnegativeEndingInventory":
            results["EndingInventory"].ge(0).all(),

        "NonnegativeOutstanding":
            results["EndingOutstandingUnits"]
            .ge(0).all(),

        "InventoryFlowReconciled":
            results["EndingInventory"].eq(
                results["InitialInventory"]
                + results["ReceivedUnits"]
                - results["FulfilledUnits"]
            ).all(),

        "OutstandingFlowReconciled":
            results["EndingOutstandingUnits"].eq(
                results["OrderedUnits"]
                - results["ReceivedUnits"]
            ).all(),

        "CostsReconciled":
            np.allclose(
                results["TotalRelevantInventoryCost"],
                results["TotalHoldingCost"]
                + results["TotalOrderingCost"],
            ),

        "DefaultSafetyStockPreserved":
            default["SafetyStockUnits"].eq(
                default["StockCode"].map(
                    reference["SafetyStockUnits"]
                )
            ).all(),

        "DefaultROPPreserved":
            default["ReorderPointUnits"].eq(
                default["StockCode"].map(
                    reference["ReorderPointUnits"]
                )
            ).all(),

        "NoBufferPolicyCorrect":
            results.loc[
                results["Policy"].eq("NoSafetyStock"),
                "SafetyStockUnits",
            ].eq(0).all(),

        "SummaryPolicyCount":
            len(summary) == count,

        "SummaryDemandReconciled":
            summary["TotalDemandUnits"].sum()
            == results["TotalDemandUnits"].sum(),

        "SummaryLostSalesReconciled":
            summary["LostSalesUnits"].sum()
            == results["LostSalesUnits"].sum(),

        "SummaryCostsReconciled":
            np.isclose(
                summary["TotalRelevantInventoryCost"].sum(),
                results["TotalRelevantInventoryCost"].sum(),
            ),

        "SegmentPopulationReconciled":
            segment_summary["Products"].sum()
            == len(results),

        "DailyTotalsCoverage":
            len(daily_totals) == count * len(dates),

        "DailyDemandReconciled":
            np.isclose(
                daily_totals["DemandUnits"].sum(),
                results["TotalDemandUnits"].sum(),
            ),

        "DailyLostSalesReconciled":
            np.isclose(
                daily_totals["LostSalesUnits"].sum(),
                results["LostSalesUnits"].sum(),
            ),

        "DailyCostsReconciled":
            np.isclose(
                daily_totals["RelevantInventoryCost"].sum(),
                results["TotalRelevantInventoryCost"].sum(),
            ),

        "HistoricalPolicyCutoffPreserved":
            results["AnalysisCutoff"].eq(
                ANALYSIS_CUTOFF
            ).all(),

        "HypotheticalAssumptionsExplicit":
            results["AssumptionType"].eq(
                ASSUMPTION_TYPE
            ).all(),

        "AllTraceChecksPassed":
            trace_checks["Status"].eq("PASSED").all(),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    failed = validation.loc[
        validation["Status"].eq("FAILED")
    ]

    if not failed.empty:
        raise AssertionError(
            failed.to_string(index=False)
        )

    return validation


def create_visualizations(
    summary,
    daily_totals,
    examples,
):
    """Create inventory policy comparison figures."""

    figures = []

    # 1. Fill rate comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        summary["Policy"],
        summary["FillRatePct"],
        color="seagreen",
    )

    ax.set_title("Simulated Demand Fill Rate by Policy")

    ax.set_ylabel("Unit fill rate (%)")

    ax.set_ylim(0, 105)

    ax.tick_params(axis="x", rotation=15)

    figures.append(
        save_figure(fig, "simulation_fill_rate.png")
    )

    # 2. Lost sales comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        summary["Policy"],
        summary["LostSalesUnits"],
        color="indianred",
    )

    ax.set_title("Simulated Lost Sales by Policy")

    ax.set_ylabel("Unfulfilled demand units")

    ax.tick_params(axis="x", rotation=15)

    figures.append(
        save_figure(fig, "simulation_lost_sales.png")
    )

    # 3. Relevant inventory costs

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        summary["Policy"],
        summary["TotalHoldingCost"],
        label="Holding cost",
    )

    ax.bar(
        summary["Policy"],
        summary["TotalOrderingCost"],
        bottom=summary["TotalHoldingCost"],
        label="Ordering cost",
    )

    ax.set_title("Simulated Relevant Inventory Costs")

    ax.set_ylabel("Estimated cost (GBP)")

    ax.tick_params(axis="x", rotation=15)

    ax.legend()

    figures.append(
        save_figure(fig, "simulation_inventory_costs.png")
    )

    # 4. Daily inventory levels

    fig, ax = plt.subplots(figsize=(12, 6))

    for policy, group in daily_totals.groupby("Policy"):

        ax.plot(
            group["Date"],
            group["ClosingInventory"],
            label=policy,
        )

    ax.set_title("Daily Closing Inventory by Policy")

    ax.set_ylabel("Inventory units")

    ax.legend()

    fig.autofmt_xdate()

    figures.append(
        save_figure(fig, "simulation_daily_inventory.png")
    )

    # 5. Cumulative lost sales

    fig, ax = plt.subplots(figsize=(12, 6))

    for policy, group in daily_totals.groupby("Policy"):

        group = group.sort_values("Date")

        ax.plot(
            group["Date"],
            group["LostSalesUnits"].cumsum(),
            label=policy,
        )

    ax.set_title("Cumulative Simulated Lost Sales")

    ax.set_ylabel("Cumulative unfulfilled units")

    ax.legend()

    fig.autofmt_xdate()

    figures.append(
        save_figure(fig, "simulation_cumulative_lost_sales.png")
    )

    # 6. Service and cost trade-off

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.scatter(
        summary["TotalRelevantInventoryCost"],
        summary["FillRatePct"],
        s=80,
    )

    for row in summary.itertuples(index=False):

        ax.annotate(
            row.Policy,
            (
                row.TotalRelevantInventoryCost,
                row.FillRatePct,
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_title("Inventory Cost and Service Trade-off")

    ax.set_xlabel("Relevant inventory cost (GBP)")

    ax.set_ylabel("Unit fill rate (%)")

    ax.margins(0.15)

    figures.append(
        save_figure(fig, "simulation_cost_service_tradeoff.png")
    )

    # 7-9. Product inventory lifecycle examples

    for code, group in examples.groupby("StockCode"):

        fig, ax = plt.subplots(figsize=(12, 6))

        for policy, policy_data in group.groupby("Policy"):

            ax.plot(
                policy_data["Date"],
                policy_data["ClosingInventory"],
                label=policy,
            )

        ax.set_title(
            f"Simulated Inventory Lifecycle - {code}"
        )

        ax.set_ylabel("Closing inventory units")

        ax.legend()

        fig.autofmt_xdate()

        safe_code = "".join(
            char if char.isalnum() else "_"
            for char in str(code)
        )

        figures.append(
            save_figure(
                fig,
                f"simulation_product_{safe_code}.png",
            )
        )

    return pd.DataFrame(figures)


def run_synthetic_checks():
    """Test known stock flows and delivery timing."""

    trace = simulate_inventory(
        demand=[3, 3, 3, 3],
        initial_inventory=5,
        reorder_point=2,
        eoq=6,
        lead_time_days=2,
        ordering_cost=10,
        annual_holding_cost=2,
        procurement_unit_cost=5,
    )

    assert trace["ReceivedUnits"].tolist() == [
        0, 0, 6, 0
    ]

    assert trace["FulfilledUnits"].tolist() == [
        3, 2, 3, 3
    ]

    assert trace["LostSalesUnits"].tolist() == [
        0, 1, 0, 0
    ]

    assert trace["ClosingInventory"].tolist() == [
        2, 0, 3, 0
    ]

    assert trace["OrderedUnits"].tolist() == [
        6, 0, 0, 6
    ]

    assert trace["OutstandingUnits"].iloc[-1] == 6

    summary = summarize_trace(trace)

    assert summary["TotalDemandUnits"] == 12

    assert summary["FulfilledUnits"] == 11

    assert summary["LostSalesUnits"] == 1

    assert np.isclose(
        summary["FillRatePct"],
        11 / 12 * 100,
    )

    assert summary["StockoutDays"] == 1

    assert summary["OrdersPlaced"] == 2

    checks = validate_simulation_trace(
        trace, 5, 2, 6, 2
    )

    assert all(checks.values())

    print("13/13 synthetic simulation checks passed")


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("INVENTORY POLICY SIMULATION")
    print("=" * 70)

    run_synthetic_checks()

    policies, daily, dates = load_simulation_inputs()

    print("\nEligible products:", len(policies))

    print("Simulation days:", len(dates))

    print("Policies:", len(SAFETY_STOCK_MULTIPLIERS))

    print("Running simulation experiments...")

    results, totals, examples, trace_checks = (
        run_simulation_experiments(
            policies,
            daily,
            dates,
        )
    )

    summary = summarize_policies(
        results,
        ["Policy"],
    )

    segment_summary = summarize_policies(
        results,
        ["Policy", "InventorySegment"],
    )

    comparison = compare_with_default(summary)

    checks = validate_experiments(
        policies,
        results,
        summary,
        segment_summary,
        totals,
        trace_checks,
        dates,
    )

    figures = create_visualizations(
        summary,
        totals,
        examples,
    )

    reports = {
        "inventory_simulation_product_metrics.csv":
            results,

        "inventory_simulation_policy_summary.csv":
            summary,

        "inventory_simulation_segment_summary.csv":
            segment_summary,

        "inventory_simulation_policy_comparison.csv":
            comparison,

        "inventory_simulation_daily_totals.csv":
            totals,

        "inventory_simulation_example_traces.csv":
            examples,

        "inventory_simulation_trace_validation.csv":
            trace_checks,

        "inventory_simulation_validation.csv":
            checks,

        "inventory_simulation_figure_validation.csv":
            figures,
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

    columns = [
        "Policy",
        "FillRatePct",
        "LostSalesUnits",
        "OrdersPlaced",
        "AverageInventoryUnits",
        "TotalRelevantInventoryCost",
    ]

    print("\nINVENTORY POLICY PERFORMANCE")

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nCOMPARISON WITH DEFAULT POLICY")

    print(
        comparison[[
            "Policy",
            "FillRateChangePP",
            "LostSalesChangeUnits",
            "RelevantCostChangePct",
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nProducts:", len(policies))

    print("Policy experiments:", len(results))

    print(
        "Simulated product-policy days:",
        len(results) * len(dates),
    )

    print(
        "Trace validation categories:",
        len(trace_checks),
    )

    print(
        "Individual trace checks passed:",
        trace_checks["PassedExperiments"].sum(),
    )

    print("Aggregate validation checks:", len(checks))

    print("Visualizations verified:", len(figures))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nINVENTORY POLICY SIMULATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
