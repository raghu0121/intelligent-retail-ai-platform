# Inventory Intelligence and Optimization

## Overview

The Inventory Intelligence and Optimization module converts historical retail transaction data into scenario-based inventory planning recommendations.

The module combines product segmentation, safety stock estimation, reorder point modelling, economic order quantity optimization, replenishment recommendations and historical inventory simulation.

## Objectives

- Identify inventory planning priorities using ABC–XYZ segmentation.
- Estimate safety stock under assumed supplier lead times and service levels.
- Determine replenishment thresholds.
- Calculate economically justified integer order quantities.
- Generate reusable replenishment recommendations.
- Evaluate inventory cost and service-level trade-offs through simulation.

## Data Source

The module uses cleaned Online Retail II transaction data and the project's merchandise classification pipeline.

Historical recorded sales are used as a proxy for demand. The dataset does not contain actual warehouse inventory balances, supplier lead times, procurement costs or observed stockout events.

## Temporal Design

Inventory planning parameters are estimated using observations before 1 August 2011.

The retrospective simulation evaluates recorded sales from 1 August 2011 through 8 December 2011, covering 130 calendar days.

Inventory policies are held fixed during each simulation experiment.

## Architecture

Historical retail transactions → Merchandise filtering → ABC–XYZ segmentation → Safety stock → Reorder point → Economic order quantity → Replenishment engine → Inventory simulation → Validation and reporting.

## Inventory Position

Inventory position equals on-hand inventory plus outstanding orders minus backorders.

Replenishment is triggered when inventory position reaches or falls below the reorder point.

## Economic Order Quantity

The classical EOQ model balances annual ordering costs and annual cycle-stock holding costs.

The implementation evaluates neighboring integer quantities and selects the lower-cost feasible quantity.

Procurement costs are estimated using an assumed fraction of historical weighted selling prices.

## Replenishment Recommendations

The deterministic decision engine supports four recommendation categories:

- Urgent replenishment
- Standard replenishment
- Continue monitoring
- Review potential excess inventory

Orders are expressed as EOQ multiples sufficient to raise inventory position above the reorder threshold.

## Simulation Methodology

Four safety stock policies are evaluated:

| Policy | Safety stock multiplier |
|---|---:|
| NoSafetyStock | 0.0 |
| ReducedSafetyStock | 0.5 |
| DefaultPolicy | 1.0 |
| IncreasedSafetyStock | 1.5 |

Each product is evaluated using identical demand observations, initial inventory, EOQ, supplier lead time and economic assumptions across policies.

The simulation receives scheduled deliveries before observing daily demand. Replenishment decisions are evaluated after daily demand fulfilment.

Unfulfilled demand is treated as lost sales.

## Evaluation Metrics

- Unit fill rate
- Simulated lost sales
- Stockout days
- Demand-day service percentage
- Average closing inventory
- Ordering frequency
- Estimated holding costs
- Estimated ordering costs
- Relevant inventory costs
- Procurement expenditure

## Validation

The implementation includes synthetic formula tests, daily inventory flow reconciliation, order receipt timing checks, scenario coverage validation, temporal boundary checks and independent artifact verification.

Automated tests are located in `tests/inventory/`.

Generated reports and visualizations are located in `reports/inventory/`.

## Limitations

All inventory balances and economic parameters are hypothetical.

Historical recorded sales may underestimate unconstrained customer demand.

The simulation assumes constant supplier lead times, daily inventory review and lost sales rather than backorder fulfilment.

Relevant inventory costs exclude stockout penalties, transportation costs, initial inventory acquisition and terminal inventory valuation.

Demand-day service and unit fill rate are not equivalent to cycle service level.

The simulation is retrospective and does not establish actual business savings or globally optimal inventory policies.

## Future Extensions

- Automatic integration with demand forecasting models.
- Validated multi-period lead-time demand forecasting.
- Stochastic supplier lead times.
- Supplier minimum order quantities.
- Storage and procurement budget constraints.
- Inventory monitoring dashboards.
- FastAPI integration.
- AI-assisted inventory recommendations.

The replenishment engine currently accepts externally supplied lead-time demand forecasts. Automatic forecast-driven inventory optimization remains a future integration task.