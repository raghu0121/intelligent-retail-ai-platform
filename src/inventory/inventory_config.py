
"""Configurable assumptions for inventory optimization."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "inventory"

FIGURE_DIR = REPORT_DIR / "figures"

ANALYSIS_CUTOFF = pd.Timestamp("2011-08-01")

LEAD_TIME_SCENARIOS = [3, 7, 14, 30]

DEFAULT_LEAD_TIME_DAYS = 7

SERVICE_LEVEL_BY_ABC = {
    "A": 0.99,
    "B": 0.95,
    "C": 0.90,
}

SERVICE_LEVEL_SCENARIOS = [
    0.90,
    0.95,
    0.975,
    0.99,
]

MINIMUM_HISTORY_DAYS = 28

MINIMUM_SALES_DAYS = 2

DEMAND_SOURCE = "HistoricalRecordedSales"

ASSUMPTION_TYPE = "HypotheticalScenario"

SAFETY_STOCK_METHOD = "NormalApproximation"

ASSUMED_CONSTANT_LEAD_TIME = True

ASSUMED_INDEPENDENT_DAILY_DEMAND = True
# Economic order quantity assumptions

ANNUALIZATION_DAYS = 365

ORDERING_COST_SCENARIOS = [
    10.0,
    25.0,
    50.0,
]

HOLDING_RATE_SCENARIOS = [
    0.15,
    0.25,
    0.35,
]

DEFAULT_ORDERING_COST = 25.0

DEFAULT_HOLDING_RATE = 0.25

PROCUREMENT_COST_PRICE_RATIO = 0.60

COST_CURRENCY = "GBP"

PROCUREMENT_COST_SOURCE = (
    "AssumedFractionOfHistoricalSellingPrice"
)
# Inventory simulation assumptions

SIMULATION_START = pd.Timestamp("2011-08-01")

SIMULATION_END = pd.Timestamp("2011-12-08")

SAFETY_STOCK_MULTIPLIERS = {
    "NoSafetyStock": 0.0,
    "ReducedSafetyStock": 0.5,
    "DefaultPolicy": 1.0,
    "IncreasedSafetyStock": 1.5,
}

SIMULATION_DEMAND_TREATMENT = "LostSales"

SIMULATION_INITIAL_STOCK_POLICY = (
    "DefaultReorderPointPlusEOQ"
)