
"""Automated tests for inventory optimization and simulation."""

import numpy as np
import pytest

from src.inventory.economic_order_quantity import (
    calculate_continuous_eoq,
    calculate_eoq,
    calculate_annual_inventory_cost,
    calculate_annual_demand,
)

from src.inventory.replenishment_engine import (
    validate_inventory_policy,
    calculate_replenishment_quantity,
    calculate_forecast_reorder_point,
    generate_recommendation,
)

from src.inventory.reorder_point import (
    calculate_inventory_position,
    should_reorder,
    calculate_reorder_point,
)

from src.inventory.inventory_simulation import (
    simulate_inventory,
    summarize_trace,
    validate_simulation_trace,
    get_simulation_dates,
)


# ==========================================
# ECONOMIC ORDER QUANTITY
# ==========================================

def test_continuous_eoq():
    assert calculate_continuous_eoq(
        10000, 25, 2
    ) == pytest.approx(500)


def test_integer_eoq():
    assert calculate_eoq(10000, 25, 2) == 500


def test_minimum_eoq():
    assert calculate_eoq(0.01, 1, 100) == 1


def test_integer_eoq_optimality():
    quantity = calculate_eoq(10, 1, 3)

    assert quantity == 3

    selected_cost = calculate_annual_inventory_cost(
        10, 1, 3, quantity
    )

    for alternative in range(1, 20):

        assert selected_cost <= (
            calculate_annual_inventory_cost(
                10, 1, 3, alternative
            ) + 1e-10
        )


def test_eoq_ordering_cost_sensitivity():
    assert calculate_eoq(
        10000, 50, 2
    ) > calculate_eoq(
        10000, 25, 2
    )


def test_eoq_holding_cost_sensitivity():
    assert calculate_eoq(
        10000, 25, 4
    ) < calculate_eoq(
        10000, 25, 2
    )


def test_annual_inventory_cost():
    assert calculate_annual_inventory_cost(
        10000, 25, 2, 500
    ) == pytest.approx(1000)


def test_annual_demand():
    assert calculate_annual_demand(20) == 7300


@pytest.mark.parametrize(
    "inputs",
    [
        (0, 25, 2),
        (-100, 25, 2),
        (10000, 0, 2),
        (10000, 25, 0),
        (np.nan, 25, 2),
        (10000, np.inf, 2),
    ],
)
def test_invalid_eoq_inputs(inputs):
    with pytest.raises(ValueError):
        calculate_eoq(*inputs)


# ==========================================
# REORDER POINT
# ==========================================

def test_inventory_position():
    assert calculate_inventory_position(
        100, 50, 20
    ) == 130


def test_negative_inventory_position():
    assert calculate_inventory_position(
        0, 0, 20
    ) == -20


def test_reorder_point_formula():
    assert calculate_reorder_point(
        20, 7, 35
    ) == 175


def test_reorder_boundary():
    assert should_reorder(175, 175)


def test_above_reorder_boundary():
    assert not should_reorder(176, 175)


def test_forecast_reorder_point():
    assert calculate_forecast_reorder_point(
        140.5, 35
    ) == 176


# ==========================================
# REPLENISHMENT ENGINE
# ==========================================

@pytest.mark.parametrize(
    "position,expected",
    [
        (175, 250),
        (176, 0),
        (100, 250),
        (-75, 500),
        (-100, 500),
        (600, 0),
    ],
)
def test_replenishment_quantity(position, expected):
    assert calculate_replenishment_quantity(
        position, 175, 250
    ) == expected


@pytest.mark.parametrize(
    "safety,rop,eoq",
    [
        (-1, 175, 250),
        (200, 175, 250),
        (35, 175, 0),
        (35, 175, 2.5),
        (np.nan, 175, 250),
    ],
)
def test_invalid_inventory_policy(safety, rop, eoq):
    with pytest.raises(ValueError):
        validate_inventory_policy(
            safety, rop, eoq
        )


@pytest.mark.parametrize(
    "on_hand,priority",
    [
        (0, "Critical"),
        (35, "Critical"),
        (100, "High"),
        (175, "High"),
        (200, "Normal"),
        (425, "Normal"),
        (426, "Low"),
    ],
)
def test_recommendation_priority(on_hand, priority):
    result = generate_recommendation(
        on_hand, 0, 0,
        35, 175, 250,
        2, 25,
    )

    assert result["Priority"] == priority


def test_recommendation_expenditure():
    result = generate_recommendation(
        100, 0, 0,
        35, 175, 250,
        2, 25,
    )

    assert result["EstimatedOrderExpenditure"] == 525


def test_outstanding_order_prevents_duplicate():
    result = generate_recommendation(
        0, 250, 0,
        35, 175, 250,
        2, 25,
    )

    assert result["RecommendedOrderUnits"] == 0

    assert result["ImmediateStockoutFlag"]


def test_backorder_pressure():
    result = generate_recommendation(
        0, 0, 100,
        35, 175, 250,
        2, 25,
    )

    assert result["RecommendedOrderUnits"] == 500

    assert result["BackorderFlag"]


# ==========================================
# INVENTORY SIMULATION
# ==========================================

@pytest.fixture
def simulation_trace():

    return simulate_inventory(
        demand=[3, 3, 3, 3],
        initial_inventory=5,
        reorder_point=2,
        eoq=6,
        lead_time_days=2,
        ordering_cost=10,
        annual_holding_cost=2,
        procurement_unit_cost=5,
    )


def test_simulation_delivery_timing(simulation_trace):

    assert simulation_trace["ReceivedUnits"].tolist() == [
        0, 0, 6, 0
    ]


def test_simulation_fulfilled_demand(simulation_trace):

    assert simulation_trace["FulfilledUnits"].tolist() == [
        3, 2, 3, 3
    ]


def test_simulation_lost_sales(simulation_trace):

    assert simulation_trace["LostSalesUnits"].sum() == 1


def test_simulation_closing_inventory(simulation_trace):

    assert simulation_trace["ClosingInventory"].tolist() == [
        2, 0, 3, 0
    ]


def test_simulation_orders(simulation_trace):

    assert simulation_trace["OrderedUnits"].tolist() == [
        6, 0, 0, 6
    ]


def test_simulation_fill_rate(simulation_trace):

    summary = summarize_trace(simulation_trace)

    assert summary["FillRatePct"] == pytest.approx(
        11 / 12 * 100
    )


def test_simulation_stockout_days(simulation_trace):

    summary = summarize_trace(simulation_trace)

    assert summary["StockoutDays"] == 1


def test_simulation_ordering_cost(simulation_trace):

    summary = summarize_trace(simulation_trace)

    assert summary["TotalOrderingCost"] == 20


def test_simulation_holding_cost(simulation_trace):

    summary = summarize_trace(simulation_trace)

    assert summary["TotalHoldingCost"] == pytest.approx(
        5 * 2 / 365
    )


def test_simulation_trace_validation(simulation_trace):

    checks = validate_simulation_trace(
        simulation_trace,
        5, 2, 6, 2,
    )

    assert len(checks) == 20

    assert all(checks.values())


def test_zero_demand_simulation():

    trace = simulate_inventory(
        [0, 0, 0],
        10, 2, 6, 2,
        10, 2, 5,
    )

    summary = summarize_trace(trace)

    assert np.isnan(summary["FillRatePct"])

    assert summary["LostSalesUnits"] == 0

    assert summary["EndingInventory"] == 10

    assert summary["OrdersPlaced"] == 0


@pytest.mark.parametrize(
    "demand",
    [
        [],
        [-1, 2],
        [np.nan, 2],
        [np.inf, 2],
        [1.5, 2],
    ],
)
def test_invalid_simulation_demand(demand):

    with pytest.raises(ValueError):

        simulate_inventory(
            demand,
            5, 2, 6, 2,
            10, 2, 5,
        )


def test_invalid_lead_time():

    with pytest.raises(ValueError):

        simulate_inventory(
            [1, 2, 3],
            5, 2, 6, 0,
            10, 2, 5,
        )


def test_simulation_date_range():

    dates = get_simulation_dates()

    assert len(dates) == 130

    assert str(dates[0].date()) == "2011-08-01"

    assert str(dates[-1].date()) == "2011-12-08"
