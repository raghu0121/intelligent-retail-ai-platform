
"""Integrate future demand forecasts with inventory policies."""

import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.forecasting.final_model_refit import (
    calculate_hash,
)

from src.forecasting.demand_intelligence import (
    load_verified_forecasts,
)

from src.inventory.replenishment_engine import (
    load_replenishment_policies,
    calculate_forecast_reorder_point,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "reports" / "forecasting"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand"
    / "future_forecasts"
)

INTELLIGENCE_PATH = (
    OUTPUT_DIR / "product_demand_intelligence.csv"
)

DAILY_PATH = (
    OUTPUT_DIR / "future_daily_forecasts.parquet"
)

INTELLIGENCE_MANIFEST_PATH = (
    REPORT_DIR / "demand_intelligence_manifest.json"
)

FORECAST_MANIFEST_PATH = (
    REPORT_DIR / "future_forecast_manifest.json"
)

POLICY_COLUMNS = [
    "StockCode",
    "ABCClass",
    "XYZClass",
    "InventorySegment",
    "MeanDailyDemand",
    "LeadTimeDays",
    "TargetServiceLevel",
    "SafetyStockUnits",
    "ReorderPointUnits",
    "EOQUnits",
    "AssumedProcurementUnitCost",
    "AnalysisCutoff",
]


# ==========================================================
# VERIFIED INPUTS
# ==========================================================


def load_inputs():

    _, forecast_manifest = load_verified_forecasts()

    intelligence_manifest = json.loads(
        INTELLIGENCE_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        calculate_hash(INTELLIGENCE_PATH)
        != intelligence_manifest["intelligence_sha256"]
    ):
        raise ValueError(
            "Demand intelligence fingerprint mismatch."
        )

    if (
        calculate_hash(FORECAST_MANIFEST_PATH)
        != intelligence_manifest["forecast_manifest_sha256"]
    ):
        raise ValueError(
            "Forecast manifest fingerprint mismatch."
        )

    intelligence = pd.read_csv(
        INTELLIGENCE_PATH,
        dtype={"StockCode": str},
        parse_dates=["ForecastOrigin"],
    )

    daily = pd.read_parquet(DAILY_PATH)

    daily["StockCode"] = (
        daily["StockCode"].astype(str)
    )

    policies = load_replenishment_policies()

    missing = set(POLICY_COLUMNS) - set(policies.columns)

    if missing:
        raise ValueError(
            f"Missing inventory policy columns: {missing}"
        )

    policies = policies[POLICY_COLUMNS].copy()

    policies["StockCode"] = (
        policies["StockCode"].astype(str)
    )

    policies["AnalysisCutoff"] = pd.to_datetime(
        policies["AnalysisCutoff"],
        errors="raise",
    )

    origin = pd.Timestamp(
        forecast_manifest["forecast_origin"]
    )

    if not intelligence["ForecastOrigin"].eq(origin).all():
        raise ValueError("Forecast origin mismatch.")

    if not policies["StockCode"].is_unique:
        raise ValueError("Duplicate inventory policies.")

    if not intelligence["StockCode"].is_unique:
        raise ValueError("Duplicate intelligence products.")

    if policies["AnalysisCutoff"].gt(origin).any():
        raise ValueError("Future inventory policy information.")

    return intelligence, daily, policies, forecast_manifest


# ==========================================================
# LEAD-TIME FORECAST
# ==========================================================


def calculate_lead_time_forecasts(daily, policies):

    matched = daily.merge(
        policies[["StockCode", "LeadTimeDays"]],
        on="StockCode",
        how="inner",
        validate="many_to_one",
    )

    lead_times = matched["LeadTimeDays"].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(lead_times).all():
        raise ValueError("Invalid lead times.")

    if not np.equal(
        lead_times,
        np.floor(lead_times),
    ).all():
        raise ValueError("Lead times must be whole days.")

    if (lead_times <= 0).any():
        raise ValueError("Nonpositive lead times.")

    selected = matched.loc[
        matched["LeadTimeDays"].le(30)
        & matched["HorizonDay"].le(
            matched["LeadTimeDays"]
        )
    ]

    result = (
        selected.groupby(
            "StockCode",
            as_index=False,
        )
        .agg(
            ForecastLeadTimeDemand=(
                "PredictedDemand", "sum"
            ),
            ForecastLeadTimeDays=(
                "HorizonDay", "size"
            ),
        )
    )

    return result


# ==========================================================
# INVENTORY POLICY RECOMMENDATIONS
# ==========================================================


def classify_policy_adjustment(
    historical_rop,
    forecast_rop,
):

    if forecast_rop > historical_rop:
        return "Increase Reorder Point"

    if forecast_rop < historical_rop:
        return "Decrease Reorder Point"

    return "Maintain Reorder Point"


def build_inventory_recommendations(
    intelligence,
    daily,
    policies,
):

    result = intelligence.merge(
        policies,
        on="StockCode",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    result["InventoryPolicyAvailable"] = (
        result["_merge"].eq("both")
    )

    result = result.drop(columns="_merge")

    lead_time = calculate_lead_time_forecasts(
        daily,
        policies,
    )

    result = result.merge(
        lead_time,
        on="StockCode",
        how="left",
        validate="one_to_one",
    )

    eligible = (
        result["InventoryPolicyAvailable"]
        & result["LeadTimeDays"].between(1, 30)
        & result["ForecastLeadTimeDays"].eq(
            result["LeadTimeDays"]
        )
    )

    result["ForecastPolicyAvailable"] = eligible

    result["ForecastReorderPointUnits"] = np.nan

    result.loc[
        eligible,
        "ForecastReorderPointUnits",
    ] = [
        calculate_forecast_reorder_point(
            demand,
            safety_stock,
        )
        for demand, safety_stock in zip(
            result.loc[
                eligible, "ForecastLeadTimeDemand"
            ],
            result.loc[
                eligible, "SafetyStockUnits"
            ],
        )
    ]

    result["ReorderPointChangeUnits"] = (
        result["ForecastReorderPointUnits"]
        - result["ReorderPointUnits"]
    )

    result["ReorderPointChangePct"] = (
        100
        * result["ReorderPointChangeUnits"]
        / result["ReorderPointUnits"].where(
            result["ReorderPointUnits"].gt(0)
        )
    )

    result["InventoryPolicyAction"] = (
        "Inventory Policy Unavailable"
    )

    result.loc[
        result["InventoryPolicyAvailable"] & ~eligible,
        "InventoryPolicyAction",
    ] = "Lead Time Outside Forecast Coverage"

    result.loc[
        eligible,
        "InventoryPolicyAction",
    ] = [
        classify_policy_adjustment(old, new)
        for old, new in zip(
            result.loc[eligible, "ReorderPointUnits"],
            result.loc[
                eligible, "ForecastReorderPointUnits"
            ],
        )
    ]

    # These are planning quantities, not purchase orders.

    result["PlanningDemand7Units"] = np.ceil(
        result["ForecastDemand7"]
    ).astype("int64")

    result["PlanningDemand30Units"] = np.ceil(
        result["ForecastDemand30"]
    ).astype("int64")

    result["InventoryPositionAvailable"] = False

    result["PurchaseQuantityAvailable"] = False

    result["SafetyStockBasis"] = np.where(
        eligible,
        "ExistingHistoricalScenario",
        "Unavailable",
    )

    result["PolicyBasis"] = (
        "ScenarioBasedForecastPlanning"
    )

    return result.sort_values([
        "DemandRank30",
        "StockCode",
    ]).reset_index(drop=True)


# ==========================================================
# BUSINESS REPORTS
# ==========================================================


def build_reports(data):

    coverage = (
        data.groupby(
            [
                "InventoryPolicyAvailable",
                "ForecastPolicyAvailable",
            ],
            as_index=False,
        )
        .agg(
            Products=("StockCode", "size"),
            ForecastDemand30=(
                "ForecastDemand30", "sum"
            ),
        )
    )

    actions = (
        data.groupby(
            "InventoryPolicyAction",
            as_index=False,
        )
        .agg(
            Products=("StockCode", "size"),
            ForecastDemand7=(
                "ForecastDemand7", "sum"
            ),
            ForecastDemand30=(
                "ForecastDemand30", "sum"
            ),
        )
    )

    eligible = data.loc[
        data["ForecastPolicyAvailable"]
    ]

    columns = [
        "StockCode",
        "InventorySegment",
        "DemandVolumeClass",
        "DemandTrend",
        "ForecastLeadTimeDemand",
        "SafetyStockUnits",
        "ReorderPointUnits",
        "ForecastReorderPointUnits",
        "ReorderPointChangeUnits",
        "EOQUnits",
        "InventoryPolicyAction",
    ]

    increases = (
        eligible.loc[
            eligible["ReorderPointChangeUnits"].gt(0)
        ]
        .sort_values(
            ["ReorderPointChangeUnits", "StockCode"],
            ascending=[False, True],
        )
        .head(20)
    )

    decreases = (
        eligible.loc[
            eligible["ReorderPointChangeUnits"].lt(0)
        ]
        .sort_values([
            "ReorderPointChangeUnits",
            "StockCode",
        ])
        .head(20)
    )

    return {
        "forecast_inventory_coverage.csv":
            coverage,

        "forecast_inventory_actions.csv":
            actions,

        "top_reorder_point_increases.csv":
            increases[columns],

        "top_reorder_point_decreases.csv":
            decreases[columns],
    }


# ==========================================================
# VALIDATION
# ==========================================================


def validate_integration(
    data,
    intelligence,
    daily,
    reports,
):

    eligible = data.loc[
        data["ForecastPolicyAvailable"]
    ]

    unavailable = data.loc[
        ~data["ForecastPolicyAvailable"]
    ]

    expected_rop = np.ceil(
        eligible["ForecastLeadTimeDemand"]
        + eligible["SafetyStockUnits"]
    )

    seven = (
        daily.loc[daily["HorizonDay"].le(7)]
        .groupby("StockCode")["PredictedDemand"]
        .sum()
        .sort_index()
    )

    integrated_seven = (
        data.set_index("StockCode")["ForecastDemand7"]
        .sort_index()
    )

    checks = {
        "Nonempty integrated output":
            not data.empty,

        "Product count preserved":
            len(data) == len(intelligence),

        "Unique product keys":
            data["StockCode"].is_unique,

        "Product population preserved":
            set(data["StockCode"])
            == set(intelligence["StockCode"]),

        "Seven-day forecasts preserved":
            seven.index.equals(integrated_seven.index)
            and np.allclose(seven, integrated_seven),

        "Thirty-day forecasts preserved":
            np.isclose(
                data["ForecastDemand30"].sum(),
                intelligence["ForecastDemand30"].sum(),
            ),

        "At least one eligible inventory policy":
            not eligible.empty,

        "Eligible products have inventory policies":
            eligible["InventoryPolicyAvailable"].all(),

        "Lead-time coverage correct":
            eligible["ForecastLeadTimeDays"].eq(
                eligible["LeadTimeDays"]
            ).all(),

        "Lead-time demand nonnegative":
            eligible["ForecastLeadTimeDemand"].ge(0).all(),

        "Lead-time demand within thirty-day forecast":
            (
                eligible["ForecastLeadTimeDemand"]
                <= eligible["ForecastDemand30"] + 1e-8
            ).all(),

        "Safety stock nonnegative":
            eligible["SafetyStockUnits"].ge(0).all(),

        "Forecast reorder points finite":
            np.isfinite(
                eligible["ForecastReorderPointUnits"]
            ).all(),

        "Forecast reorder points nonnegative":
            eligible["ForecastReorderPointUnits"]
            .ge(0).all(),

        "Forecast reorder point formula correct":
            np.allclose(
                eligible["ForecastReorderPointUnits"],
                expected_rop,
            ),

        "Reorder point changes correct":
            np.allclose(
                eligible["ReorderPointChangeUnits"],
                eligible["ForecastReorderPointUnits"]
                - eligible["ReorderPointUnits"],
            ),

        "Missing policies not fabricated":
            unavailable["ForecastReorderPointUnits"]
            .isna().all(),

        "Seven-day planning quantities correct":
            np.allclose(
                data["PlanningDemand7Units"],
                np.ceil(data["ForecastDemand7"]),
            ),

        "Thirty-day planning quantities correct":
            np.allclose(
                data["PlanningDemand30Units"],
                np.ceil(data["ForecastDemand30"]),
            ),

        "Actual inventory not fabricated":
            not data["InventoryPositionAvailable"].any(),

        "Purchase quantities not fabricated":
            not data["PurchaseQuantityAvailable"].any(),

        "Policy coverage report reconciled":
            reports["forecast_inventory_coverage.csv"][
                "Products"
            ].sum() == len(data),

        "Policy actions report reconciled":
            reports["forecast_inventory_actions.csv"][
                "Products"
            ].sum() == len(data),
    }

    validation = pd.DataFrame([
        {
            "Check": name,
            "Status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    print("\nINTEGRATION VALIDATION")

    print(validation.to_string(index=False))

    if not validation["Status"].eq("PASSED").all():
        raise AssertionError(
            "Forecast inventory integration failed."
        )

    return validation


# ==========================================================
# MAIN EXECUTION
# ==========================================================


def main():

    started = perf_counter()

    intelligence, daily, policies, manifest = (
        load_inputs()
    )

    print("Forecast products:", len(intelligence))

    print("Existing inventory policies:", len(policies))

    integrated = build_inventory_recommendations(
        intelligence,
        daily,
        policies,
    )

    reports = build_reports(integrated)

    validation = validate_integration(
        integrated,
        intelligence,
        daily,
        reports,
    )

    reports[
        "forecast_inventory_validation.csv"
    ] = validation

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "forecast_inventory_recommendations.csv"
    )

    integrated.to_csv(
        output_path,
        index=False,
    )

    for filename, frame in reports.items():

        frame.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

    eligible = integrated.loc[
        integrated["ForecastPolicyAvailable"]
    ]

    metadata = {
        "schema_version": 1,

        "forecast_origin": manifest["forecast_origin"],

        "strategy": manifest["strategy"],

        "forecast_products": len(integrated),

        "matched_inventory_policies": int(
            integrated["InventoryPolicyAvailable"].sum()
        ),

        "forecast_policy_products": len(eligible),

        "validation_checks": len(validation),

        "actual_inventory_available": False,

        "automatic_purchase_orders": False,

        "safety_stock_recalibrated": False,

        "eoq_recalculated": False,

        "inventory_policy_basis":
            "HistoricalScenarioWithForecastDemand",

        "forecast_manifest_sha256":
            calculate_hash(FORECAST_MANIFEST_PATH),

        "intelligence_manifest_sha256":
            calculate_hash(INTELLIGENCE_MANIFEST_PATH),

        "recommendations_sha256":
            calculate_hash(output_path),
    }

    (
        REPORT_DIR / "forecast_inventory_manifest.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nINVENTORY POLICY COVERAGE")

    print(
        reports["forecast_inventory_coverage.csv"]
        .to_string(index=False)
    )

    print("\nINVENTORY POLICY ACTIONS")

    print(
        reports["forecast_inventory_actions.csv"]
        .to_string(index=False)
    )

    print("\nProducts integrated:", len(integrated))

    print("Forecast-driven policies:", len(eligible))

    print("Validation checks passed:", len(validation))

    print("CSV reports generated:", len(reports))

    print("Integration CSV files: 1")

    print("JSON manifests: 1")

    print("Existing EOQ preserved: YES")

    print("Actual purchase orders generated: NO")

    print(
        "Execution time:",
        round(perf_counter() - started, 4),
        "seconds",
    )

    print("FORECAST INVENTORY INTEGRATION COMPLETED")


if __name__ == "__main__":
    main()
