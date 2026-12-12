# Inventory Simulation Results

## Evaluation period

1 August 2011 to 8 December 2011.

Results represent hypothetical inventory performance using historical recorded sales.

## Verified implementation artifacts

| Metric | Value |
|---|---:|
| CSVReports | 47 |
| PNGFigures | 39 |
| ValidationReports | 14 |
| ValidationReportRows | 323 |
| IndividualTraceChecks | 352,320 |
| EligibleProducts | 4,404 |
| SimulationExperiments | 17,616 |
| SimulatedProductPolicyDays | 2,290,080 |

## Inventory policy performance

| Policy | Fill rate (%) | Lost sales units | Orders placed | Relevant cost (GBP) |
|---|---:|---:|---:|---:|
| DefaultPolicy | 94.4352 | 127,350 | 1,763 | 200,177.96 |
| IncreasedSafetyStock | 95.4702 | 103,663 | 1,905 | 210,254.36 |
| NoSafetyStock | 90.8147 | 210,205 | 1,478 | 184,836.49 |
| ReducedSafetyStock | 93.3049 | 153,217 | 1,622 | 192,062.72 |

## Comparison with default policy

| Policy | Fill rate change (pp) | Lost sales change | Relevant cost change (%) |
|---|---:|---:|---:|
| DefaultPolicy | 0.0000 | 0 | 0.0000 |
| IncreasedSafetyStock | 1.0350 | -23,687 | 5.0337 |
| NoSafetyStock | -3.6205 | 82,855 | -7.6639 |
| ReducedSafetyStock | -1.1303 | 25,867 | -4.0540 |

## Interpretation

These experiments illustrate the trade-off between inventory availability and relevant inventory costs.

No policy is declared globally optimal.

Actual inventory balances, supplier lead times and procurement costs were unavailable.

Selecting a policy using these retrospective results requires additional unseen data for independent validation.
