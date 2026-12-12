
"""Scenario-based economic order quantity estimation."""

import math
import time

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

from src.inventory.inventory_config import (
    REPORT_DIR,
    ANALYSIS_CUTOFF,
    ANNUALIZATION_DAYS,
    ORDERING_COST_SCENARIOS,
    HOLDING_RATE_SCENARIOS,
    DEFAULT_ORDERING_COST,
    DEFAULT_HOLDING_RATE,
    PROCUREMENT_COST_PRICE_RATIO,
    PROCUREMENT_COST_SOURCE,
    COST_CURRENCY,
    ASSUMPTION_TYPE,
)


def validate_positive_inputs(*values):
    """Validate finite positive economic inputs."""

    values = np.asarray(
        values,
        dtype="float64",
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Economic inputs must be finite."
        )

    if (values <= 0).any():
        raise ValueError(
            "Economic inputs must be positive."
        )


def calculate_continuous_eoq(
    annual_demand,
    ordering_cost,
    annual_holding_cost,
):
    """Calculate the classical continuous EOQ."""

    validate_positive_inputs(
        annual_demand,
        ordering_cost,
        annual_holding_cost,
    )

    return math.sqrt(
        2 * annual_demand * ordering_cost
        / annual_holding_cost
    )


def calculate_annual_inventory_cost(
    annual_demand,
    ordering_cost,
    annual_holding_cost,
    order_quantity,
):
    """Calculate annual ordering and cycle holding costs."""

    validate_positive_inputs(
        annual_demand,
        ordering_cost,
        annual_holding_cost,
        order_quantity,
    )

    annual_ordering_cost = (
        annual_demand
        / order_quantity
        * ordering_cost
    )

    annual_cycle_holding_cost = (
        order_quantity
        / 2
        * annual_holding_cost
    )

    return (
        annual_ordering_cost
        + annual_cycle_holding_cost
    )


def calculate_eoq(
    annual_demand,
    ordering_cost,
    annual_holding_cost,
):
    """Find the lowest-cost positive integer EOQ."""

    continuous = calculate_continuous_eoq(
        annual_demand,
        ordering_cost,
        annual_holding_cost,
    )

    candidates = {
        max(1, math.floor(continuous)),
        max(1, math.ceil(continuous)),
    }

    return min(
        candidates,
        key=lambda quantity: (
            calculate_annual_inventory_cost(
                annual_demand,
                ordering_cost,
                annual_holding_cost,
                quantity,
            ),
            quantity,
        ),
    )


def calculate_annual_demand(mean_daily_demand):
    """Annualize historical daily recorded sales."""

    validate_positive_inputs(mean_daily_demand)

    return (
        mean_daily_demand
        * ANNUALIZATION_DAYS
    )


def load_eoq_inputs():
    """Combine reorder policies with historical prices."""

    policies = pd.read_csv(
        REPORT_DIR
        / "inventory_default_reorder_points.csv",
        dtype={"StockCode": str},
    )

    required = [
        "StockCode",
        "ABCClass",
        "InventorySegment",
        "MeanDailyDemand",
        "SafetyStockUnits",
        "ReorderPointUnits",
        "AnalysisCutoff",
    ]

    missing = set(required) - set(policies.columns)

    if missing:
        raise ValueError(
            f"Missing policy columns: {sorted(missing)}"
        )

    if policies.empty:
        raise ValueError("No reorder policies found.")

    if not policies["StockCode"].is_unique:
        raise ValueError("Duplicate product policies.")

    if policies[required].isna().any().any():
        raise ValueError("Missing policy values.")

    policies["AnalysisCutoff"] = pd.to_datetime(
        policies["AnalysisCutoff"]
    )

    if not policies["AnalysisCutoff"].eq(
        ANALYSIS_CUTOFF
    ).all():
        raise ValueError("Invalid analysis cutoff.")

    raw = load_processed_data()

    transactions = prepare_inventory_transactions(raw)

    history = transactions.loc[
        transactions["DemandDate"].lt(
            ANALYSIS_CUTOFF
        )
    ]

    prices = (
        history.groupby("StockCode", sort=True)
        .agg(
            HistoricalUnits=("Quantity", "sum"),
            HistoricalRevenue=("Revenue", "sum"),
            LastPriceObservation=("DemandDate", "max"),
        )
        .reset_index()
    )

    prices["WeightedSellingPrice"] = (
        prices["HistoricalRevenue"]
        / prices["HistoricalUnits"]
    )

    data = policies[required].merge(
        prices,
        on="StockCode",
        how="left",
        validate="one_to_one",
    )

    if data.isna().any().any():
        raise ValueError(
            "Missing historical price information."
        )

    if not data["LastPriceObservation"].lt(
        ANALYSIS_CUTOFF
    ).all():
        raise ValueError("Future price information detected.")

    numeric = data[
        [
            "MeanDailyDemand",
            "WeightedSellingPrice",
            "SafetyStockUnits",
            "ReorderPointUnits",
        ]
    ].to_numpy(dtype="float64")

    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite inventory inputs.")

    if not data["MeanDailyDemand"].gt(0).all():
        raise ValueError("Invalid mean demand.")

    if not data["WeightedSellingPrice"].gt(0).all():
        raise ValueError("Invalid historical selling price.")

    if not data["SafetyStockUnits"].ge(0).all():
        raise ValueError("Invalid safety stock.")

    data["EstimatedAnnualDemand"] = (
        data["MeanDailyDemand"]
        * ANNUALIZATION_DAYS
    )

    data["AssumedProcurementUnitCost"] = (
        data["WeightedSellingPrice"]
        * PROCUREMENT_COST_PRICE_RATIO
    )

    return data


def build_eoq_scenarios(products):
    """Evaluate all ordering and holding cost combinations."""

    results = []

    for ordering_cost in ORDERING_COST_SCENARIOS:

        for holding_rate in HOLDING_RATE_SCENARIOS:

            data = products.copy()

            data["OrderingCostPerOrder"] = (
                ordering_cost
            )

            data["AnnualHoldingRate"] = holding_rate

            data["AnnualHoldingCostPerUnit"] = (
                data["AssumedProcurementUnitCost"]
                * holding_rate
            )

            demand = data["EstimatedAnnualDemand"]

            holding = data["AnnualHoldingCostPerUnit"]

            data["ContinuousEOQ"] = np.sqrt(
                2 * demand * ordering_cost / holding
            )

            lower = np.maximum(
                1,
                np.floor(data["ContinuousEOQ"]),
            )

            upper = np.maximum(
                1,
                np.ceil(data["ContinuousEOQ"]),
            )

            lower_cost = (
                demand * ordering_cost / lower
                + lower * holding / 2
            )

            upper_cost = (
                demand * ordering_cost / upper
                + upper * holding / 2
            )

            data["EOQUnits"] = np.where(
                lower_cost <= upper_cost,
                lower,
                upper,
            ).astype("int64")

            quantity = data["EOQUnits"]

            data["EstimatedOrdersPerYear"] = (
                demand / quantity
            )

            data["EstimatedOrderCycleDays"] = (
                quantity
                / data["MeanDailyDemand"]
            )

            data["AverageCycleStockUnits"] = (
                quantity / 2
            )

            data["EstimatedAverageInventoryUnits"] = (
                data["AverageCycleStockUnits"]
                + data["SafetyStockUnits"]
            )

            data["AnnualOrderingCost"] = (
                data["EstimatedOrdersPerYear"]
                * ordering_cost
            )

            data["AnnualCycleHoldingCost"] = (
                data["AverageCycleStockUnits"]
                * holding
            )

            data["AnnualSafetyStockHoldingCost"] = (
                data["SafetyStockUnits"]
                * holding
            )

            data["AnnualRelevantCost"] = (
                data["AnnualOrderingCost"]
                + data["AnnualCycleHoldingCost"]
            )

            data["AnnualCostIncludingSafetyStock"] = (
                data["AnnualRelevantCost"]
                + data["AnnualSafetyStockHoldingCost"]
            )

            data["EstimatedAnnualProcurementCost"] = (
                demand
                * data["AssumedProcurementUnitCost"]
            )

            data["Currency"] = COST_CURRENCY

            data["ProcurementCostSource"] = (
                PROCUREMENT_COST_SOURCE
            )

            data["AssumptionType"] = ASSUMPTION_TYPE

            results.append(data)

    return pd.concat(
        results,
        ignore_index=True,
    )


def select_default_eoq(scenarios):
    """Select the default economic scenario."""

    result = scenarios.loc[
        np.isclose(
            scenarios["OrderingCostPerOrder"],
            DEFAULT_ORDERING_COST,
        )
        & np.isclose(
            scenarios["AnnualHoldingRate"],
            DEFAULT_HOLDING_RATE,
        )
    ].copy()

    return result.reset_index(drop=True)


def summarize_eoq(data, group_columns):
    """Aggregate EOQ estimates and relevant costs."""

    return (
        data.groupby(group_columns, sort=True)
        .agg(
            Products=("StockCode", "nunique"),
            TotalEOQUnits=("EOQUnits", "sum"),
            MedianEOQUnits=("EOQUnits", "median"),
            MeanOrderCycleDays=(
                "EstimatedOrderCycleDays", "mean"
            ),
            TotalAnnualOrderingCost=(
                "AnnualOrderingCost", "sum"
            ),
            TotalAnnualCycleHoldingCost=(
                "AnnualCycleHoldingCost", "sum"
            ),
            TotalAnnualSafetyStockHoldingCost=(
                "AnnualSafetyStockHoldingCost", "sum"
            ),
            TotalAnnualRelevantCost=(
                "AnnualRelevantCost", "sum"
            ),
            TotalAnnualCostIncludingSafetyStock=(
                "AnnualCostIncludingSafetyStock", "sum"
            ),
        )
        .reset_index()
    )


def validate_eoq(
    products,
    scenarios,
    default,
    summary,
    segment_summary,
):
    """Validate economic formulas and scenario coverage."""

    combinations = (
        len(ORDERING_COST_SCENARIOS)
        * len(HOLDING_RATE_SCENARIOS)
    )

    demand = scenarios["EstimatedAnnualDemand"]

    ordering = scenarios["OrderingCostPerOrder"]

    holding = scenarios["AnnualHoldingCostPerUnit"]

    quantity = scenarios["EOQUnits"]

    relevant = scenarios["AnnualRelevantCost"]

    previous = np.maximum(1, quantity - 1)

    next_quantity = quantity + 1

    previous_cost = (
        demand * ordering / previous
        + previous * holding / 2
    )

    next_cost = (
        demand * ordering / next_quantity
        + next_quantity * holding / 2
    )

    ordering_sorted = scenarios.sort_values([
        "StockCode",
        "AnnualHoldingRate",
        "OrderingCostPerOrder",
    ])

    ordering_change = (
        ordering_sorted.groupby([
            "StockCode",
            "AnnualHoldingRate",
        ])["EOQUnits"].diff().dropna()
    )

    holding_sorted = scenarios.sort_values([
        "StockCode",
        "OrderingCostPerOrder",
        "AnnualHoldingRate",
    ])

    holding_change = (
        holding_sorted.groupby([
            "StockCode",
            "OrderingCostPerOrder",
        ])["EOQUnits"].diff().dropna()
    )

    checks = {
        "ProductsNotEmpty":
            not products.empty,

        "UniqueProductInputs":
            products["StockCode"].is_unique,

        "ExpectedScenarioRows":
            len(scenarios)
            == len(products) * combinations,

        "UniqueScenarioKeys":
            not scenarios.duplicated([
                "StockCode",
                "OrderingCostPerOrder",
                "AnnualHoldingRate",
            ]).any(),

        "CompleteProductScenarios":
            scenarios.groupby("StockCode").size()
            .eq(combinations).all(),

        "ExpectedOrderingCosts":
            set(ordering)
            == set(ORDERING_COST_SCENARIOS),

        "ExpectedHoldingRates":
            set(scenarios["AnnualHoldingRate"])
            == set(HOLDING_RATE_SCENARIOS),

        "PositiveAnnualDemand":
            demand.gt(0).all(),

        "AnnualDemandFormula":
            np.allclose(
                demand,
                scenarios["MeanDailyDemand"]
                * ANNUALIZATION_DAYS,
            ),

        "PositiveProcurementCost":
            scenarios["AssumedProcurementUnitCost"]
            .gt(0).all(),

        "ProcurementCostFormula":
            np.allclose(
                scenarios["AssumedProcurementUnitCost"],
                scenarios["WeightedSellingPrice"]
                * PROCUREMENT_COST_PRICE_RATIO,
            ),

        "PositiveHoldingCost":
            holding.gt(0).all(),

        "HoldingCostFormula":
            np.allclose(
                holding,
                scenarios["AssumedProcurementUnitCost"]
                * scenarios["AnnualHoldingRate"],
            ),

        "ContinuousEOQFormula":
            np.allclose(
                scenarios["ContinuousEOQ"],
                np.sqrt(
                    2 * demand * ordering / holding
                ),
            ),

        "PositiveEOQ":
            quantity.ge(1).all(),

        "IntegerEOQ":
            pd.api.types.is_integer_dtype(quantity),

        "IntegerOptimalityLower":
            np.all(
                relevant <= previous_cost + 1e-8
            ),

        "IntegerOptimalityUpper":
            np.all(
                relevant <= next_cost + 1e-8
            ),

        "OrderingFrequencyFormula":
            np.allclose(
                scenarios["EstimatedOrdersPerYear"],
                demand / quantity,
            ),

        "OrderCycleFormula":
            np.allclose(
                scenarios["EstimatedOrderCycleDays"],
                quantity / scenarios["MeanDailyDemand"],
            ),

        "AverageCycleStockFormula":
            np.allclose(
                scenarios["AverageCycleStockUnits"],
                quantity / 2,
            ),

        "AverageInventoryFormula":
            np.allclose(
                scenarios["EstimatedAverageInventoryUnits"],
                quantity / 2
                + scenarios["SafetyStockUnits"],
            ),

        "AnnualOrderingCostFormula":
            np.allclose(
                scenarios["AnnualOrderingCost"],
                demand * ordering / quantity,
            ),

        "AnnualCycleHoldingCostFormula":
            np.allclose(
                scenarios["AnnualCycleHoldingCost"],
                quantity * holding / 2,
            ),

        "SafetyStockHoldingCostFormula":
            np.allclose(
                scenarios["AnnualSafetyStockHoldingCost"],
                scenarios["SafetyStockUnits"] * holding,
            ),

        "RelevantCostReconciled":
            np.allclose(
                relevant,
                scenarios["AnnualOrderingCost"]
                + scenarios["AnnualCycleHoldingCost"],
            ),

        "TotalHoldingAndOrderingCostReconciled":
            np.allclose(
                scenarios["AnnualCostIncludingSafetyStock"],
                relevant
                + scenarios["AnnualSafetyStockHoldingCost"],
            ),

        "ProcurementCostReconciled":
            np.allclose(
                scenarios["EstimatedAnnualProcurementCost"],
                demand
                * scenarios["AssumedProcurementUnitCost"],
            ),

        "FiniteNumericOutputs":
            np.isfinite(
                scenarios.select_dtypes(
                    include="number"
                ).to_numpy()
            ).all(),

        "MonotonicOrderingCostResponse":
            ordering_change.ge(0).all(),

        "MonotonicHoldingCostResponse":
            holding_change.le(0).all(),

        "DefaultProductCount":
            len(default) == len(products),

        "DefaultProductsUnique":
            default["StockCode"].is_unique,

        "DefaultOrderingCostCorrect":
            default["OrderingCostPerOrder"]
            .eq(DEFAULT_ORDERING_COST).all(),

        "DefaultHoldingRateCorrect":
            default["AnnualHoldingRate"]
            .eq(DEFAULT_HOLDING_RATE).all(),

        "ScenarioSummaryCount":
            len(summary) == combinations,

        "ScenarioSummaryProductCount":
            summary["Products"].eq(len(products)).all(),

        "ScenarioCostsReconciled":
            np.isclose(
                summary["TotalAnnualRelevantCost"].sum(),
                relevant.sum(),
            ),

        "SegmentProductsReconciled":
            segment_summary["Products"].sum()
            == len(default),

        "SegmentCostsReconciled":
            np.isclose(
                segment_summary[
                    "TotalAnnualRelevantCost"
                ].sum(),
                default["AnnualRelevantCost"].sum(),
            ),

        "HistoricalCutoffRespected":
            scenarios["AnalysisCutoff"]
            .eq(ANALYSIS_CUTOFF).all(),

        "HistoricalPricesOnly":
            scenarios["LastPriceObservation"]
            .lt(ANALYSIS_CUTOFF).all(),

        "AssumptionsExplicit":
            scenarios["AssumptionType"]
            .eq(ASSUMPTION_TYPE).all(),

        "CurrencyConsistent":
            scenarios["Currency"]
            .eq(COST_CURRENCY).all(),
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
    """Create EOQ and inventory cost diagnostics."""

    results = []

    # 1. Classical EOQ cost curve

    product = default.sort_values(
        "EOQUnits"
    ).iloc[len(default) // 2]

    demand = product["EstimatedAnnualDemand"]

    ordering = product["OrderingCostPerOrder"]

    holding = product["AnnualHoldingCostPerUnit"]

    eoq = product["ContinuousEOQ"]

    quantities = np.linspace(
        max(0.1, eoq * 0.25),
        max(2.0, eoq * 2.5),
        200,
    )

    ordering_cost = (
        demand * ordering / quantities
    )

    holding_cost = (
        quantities * holding / 2
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        quantities,
        ordering_cost,
        label="Annual ordering cost",
    )

    ax.plot(
        quantities,
        holding_cost,
        label="Annual cycle holding cost",
    )

    ax.plot(
        quantities,
        ordering_cost + holding_cost,
        label="Annual relevant cost",
        linewidth=2,
    )

    ax.axvline(
        eoq,
        linestyle="--",
        color="black",
        label=f"Continuous EOQ: {eoq:.2f}",
    )

    ax.set_title(
        f"EOQ Cost Curve - Product {product['StockCode']}"
    )

    ax.set_xlabel("Order quantity (units)")

    ax.set_ylabel("Estimated annual cost (GBP)")

    ax.legend()

    ax.grid(alpha=0.2)

    results.append(
        save_figure(fig, "eoq_cost_curve.png")
    )

    # 2. Ordering cost sensitivity

    fig, ax = plt.subplots(figsize=(10, 6))

    for rate, group in summary.groupby(
        "AnnualHoldingRate"
    ):

        ax.plot(
            group["OrderingCostPerOrder"],
            group["MedianEOQUnits"],
            marker="o",
            label=f"Holding rate {rate:.0%}",
        )

    ax.set_title("EOQ Sensitivity to Ordering Cost")

    ax.set_xlabel("Assumed ordering cost (GBP)")

    ax.set_ylabel("Median EOQ units")

    ax.legend()

    results.append(
        save_figure(
            fig,
            "eoq_ordering_cost_sensitivity.png",
        )
    )

    # 3. Holding cost sensitivity

    fig, ax = plt.subplots(figsize=(10, 6))

    for cost, group in summary.groupby(
        "OrderingCostPerOrder"
    ):

        ax.plot(
            group["AnnualHoldingRate"] * 100,
            group["MedianEOQUnits"],
            marker="o",
            label=f"Ordering cost GBP {cost:.0f}",
        )

    ax.set_title("EOQ Sensitivity to Holding Rate")

    ax.set_xlabel("Assumed annual holding rate (%)")

    ax.set_ylabel("Median EOQ units")

    ax.legend()

    results.append(
        save_figure(
            fig,
            "eoq_holding_cost_sensitivity.png",
        )
    )

    # 4. Product EOQ distribution

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        np.log1p(default["EOQUnits"]),
        bins=40,
        color="steelblue",
        edgecolor="white",
    )

    ax.set_title("Default EOQ Distribution")

    ax.set_xlabel("log(1 + EOQ units)")

    ax.set_ylabel("Products")

    results.append(
        save_figure(
            fig,
            "eoq_product_distribution.png",
        )
    )

    # 5. Inventory costs by segment

    fig, ax = plt.subplots(figsize=(11, 6))

    segments = segment_summary["InventorySegment"]

    ordering_costs = (
        segment_summary["TotalAnnualOrderingCost"]
    )

    cycle_costs = (
        segment_summary["TotalAnnualCycleHoldingCost"]
    )

    buffer_costs = (
        segment_summary[
            "TotalAnnualSafetyStockHoldingCost"
        ]
    )

    ax.bar(
        segments,
        ordering_costs,
        label="Ordering cost",
    )

    ax.bar(
        segments,
        cycle_costs,
        bottom=ordering_costs,
        label="Cycle holding cost",
    )

    ax.bar(
        segments,
        buffer_costs,
        bottom=ordering_costs + cycle_costs,
        label="Safety stock holding cost",
    )

    ax.set_title(
        "Estimated Annual Inventory Cost by Segment"
    )

    ax.set_ylabel("Annual cost (GBP)")

    ax.legend()

    results.append(
        save_figure(
            fig,
            "eoq_inventory_cost_by_segment.png",
        )
    )

    # 6. Highest estimated annual inventory costs

    top = default.nlargest(
        20,
        "AnnualCostIncludingSafetyStock",
    ).sort_values(
        "AnnualCostIncludingSafetyStock"
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.barh(
        top["StockCode"],
        top["AnnualCostIncludingSafetyStock"],
        color="darkorange",
    )

    ax.set_title(
        "Top 20 Products by Estimated Inventory Cost"
    )

    ax.set_xlabel("Estimated annual cost (GBP)")

    results.append(
        save_figure(
            fig,
            "eoq_highest_cost_products.png",
        )
    )

    return pd.DataFrame(results)


def run_synthetic_checks():
    """Verify known EOQ calculations."""

    assert np.isclose(
        calculate_continuous_eoq(
            10000, 25, 2
        ),
        500,
    )

    assert calculate_eoq(
        10000, 25, 2
    ) == 500

    assert calculate_annual_inventory_cost(
        10000, 25, 2, 500
    ) == 1000

    assert calculate_annual_inventory_cost(
        10000, 25, 2, 250
    ) == 1250

    assert calculate_annual_demand(20) == 7300

    assert calculate_eoq(
        10000, 50, 2
    ) >= calculate_eoq(
        10000, 25, 2
    )

    assert calculate_eoq(
        10000, 25, 4
    ) <= calculate_eoq(
        10000, 25, 2
    )

    assert calculate_eoq(
        0.01, 1, 100
    ) == 1

    assert calculate_eoq(
        10, 1, 3
    ) == 3

    print("9/9 synthetic formula checks passed")


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("ECONOMIC ORDER QUANTITY ENGINE")
    print("=" * 70)

    run_synthetic_checks()

    print("\nLoading historical inventory inputs...")

    products = load_eoq_inputs()

    print("Eligible products:", len(products))

    scenarios = build_eoq_scenarios(products)

    default = select_default_eoq(scenarios)

    summary = summarize_eoq(
        scenarios,
        [
            "OrderingCostPerOrder",
            "AnnualHoldingRate",
        ],
    )

    segment_summary = summarize_eoq(
        default,
        ["InventorySegment"],
    )

    checks = validate_eoq(
        products,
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
        "inventory_eoq_scenarios.csv":
            scenarios,

        "inventory_default_eoq.csv":
            default,

        "inventory_eoq_scenario_summary.csv":
            summary,

        "inventory_eoq_segment_summary.csv":
            segment_summary,

        "inventory_eoq_validation.csv":
            checks,

        "inventory_eoq_figure_validation.csv":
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

    print("\nEOQ SCENARIO SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nDEFAULT EOQ POLICY BY SEGMENT")

    print(
        segment_summary.round(4).to_string(
            index=False
        )
    )

    print("\nDefault policy products:", len(default))

    print("Scenario combinations:", len(summary))

    print("Product scenario rows:", len(scenarios))

    print(
        "Median default EOQ:",
        default["EOQUnits"].median(),
    )

    print(
        "Estimated annual relevant cost (GBP):",
        round(
            default["AnnualRelevantCost"].sum(),
            2,
        ),
    )

    print("Validation checks passed:", len(checks))

    print("Visualizations verified:", len(figure_checks))

    print("CSV reports generated:", len(reports))

    print(
        "Execution time:",
        round(time.perf_counter() - started, 4),
        "seconds",
    )

    print("\nECONOMIC ORDER QUANTITY COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()
