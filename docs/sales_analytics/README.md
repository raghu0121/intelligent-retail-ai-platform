
# Retail Sales Analytics and Exploratory Data Analysis

## 1. Overview

The Retail Sales Analytics module is part of the Intelligent Retail AI Platform.

It transforms cleaned retail transaction data into reusable business statistics, sales trend reports, product intelligence, geographical analysis and exploratory visualizations.

## 2. Dataset

- Dataset: Online Retail II
- Source: Cleaned Parquet dataset
- Transaction records: 1,007,913
- Dataset columns: 9
- Unique invoices: 40,077
- Unique stock codes: 4,917
- Identified customers: 5,878
- Country categories: 43
- Start date: 1 December 2009
- End date: 9 December 2011

The module reuses the existing validated ETL pipeline instead of repeatedly processing the original Excel dataset.

## 3. Architecture

```mermaid
flowchart TD
    A[Online Retail II Dataset] --> B[ETL Pipeline]
    B --> C[Cleaned Parquet Dataset]
    C --> D[Descriptive Statistics]
    C --> E[Sales Trend Analysis]
    C --> F[Product and Country Analysis]
    D --> G[CSV Reports]
    E --> G
    F --> G
    G --> H[EDA Visualizations]
    C --> H
    H --> I[PNG Reports]
    G --> J[Future Business Intelligence Integration]
    I --> J
```

## 4. Implementation Modules

| Module | Responsibility |
|---|---|
| descriptive_statistics.py | Business KPIs and descriptive statistics |
| sales_trends.py | Daily, weekly and monthly sales analysis |
| product_country_analysis.py | Product rankings, geographical analysis and ABC classification |
| sales_visualizations.py | Exploratory data visualization |

All modules are located in src/analytics/.

## 5. Business KPIs

| Metric | Result |
|---|---:|
| Total positive-sales revenue | GBP 20,476,260.45 |
| Total quantity sold | 11,205,148 |
| Average order value | GBP 510.92 |
| Median transaction revenue | GBP 10.08 |
| Average daily revenue | GBP 27,708.07 |
| Average weekly revenue | GBP 193,172.27 |

## 6. Temporal Sales Analysis

The pipeline generates:

- 739 daily periods
- 106 weekly periods
- 25 monthly periods
- Seven weekday categories
- Twelve monthly seasonality indices
- Rolling revenue averages
- Month-over-month growth
- Year-over-year growth
- Partial-period indicators

November 2011 recorded the highest monthly revenue at GBP 1,503,866.78.

November's seasonality index was 1.795, indicating average November revenue approximately 79.5 percent above the complete-month average.

Thursday recorded the highest average daily revenue.

## 7. ABC Product Classification

| Class | Stock Codes | Product Share | Revenue Share |
|---|---:|---:|---:|
| A | 1,009 | 20.52% | 80.01% |
| B | 1,288 | 26.19% | 14.99% |
| C | 2,620 | 53.28% | 5.00% |

Approximately one-fifth of stock codes account for four-fifths of positive-sales revenue.

This classification provides a starting point for inventory prioritization and demand forecasting.

## 8. Geographical Analysis

The United Kingdom contributes approximately 85.03 percent of total positive-sales revenue.

Leading country categories:

| Country | Revenue Share |
|---|---:|
| United Kingdom | 85.03% |
| EIRE | 3.22% |
| Netherlands | 2.71% |
| Germany | 2.08% |
| France | 1.71% |

The dataset demonstrates substantial geographical revenue dependency.

## 9. Revenue Concentration

| Metric | Products | Countries |
|---|---:|---:|
| Top 1 share | 1.66% | 85.03% |
| Top 5 share | 6.92% | 94.74% |
| Top 10 share | 10.29% | 97.37% |
| Top 20 share | 13.85% | 99.33% |
| HHI | 21.36 | 7256.36 |

Revenue is distributed across many stock codes but concentrated geographically.

## 10. Visualizations

The visualization module generates 15 PNG figures:

1. Daily revenue
2. Rolling revenue averages
3. Weekly revenue
4. Monthly revenue
5. Monthly revenue growth
6. Monthly seasonality
7. Weekday sales
8. Top products by revenue
9. Top products by quantity
10. Country revenue
11. Geographical dependency
12. ABC classification
13. Product Pareto analysis
14. Revenue concentration
15. Numerical feature distributions

Example visualizations:

![Monthly Revenue](../../reports/sales_analytics/figures/04_monthly_revenue.png)

![Monthly Seasonality](../../reports/sales_analytics/figures/06_monthly_seasonality.png)

![ABC Classification](../../reports/sales_analytics/figures/12_abc_classification.png)

![Product Pareto Analysis](../../reports/sales_analytics/figures/13_product_pareto.png)

![Revenue Concentration](../../reports/sales_analytics/figures/14_revenue_concentration.png)

## 11. Validation

| Component | Passed Checks |
|---|---:|
| Descriptive statistics | 15 |
| Sales trend analysis | 25 |
| Product and country analysis | 30 |
| Visualization validation | 15 |
| Total | 85 |

The pipeline produces 19 CSV reports and 15 PNG visualizations.

Validation includes revenue reconciliation, quantity reconciliation, transaction counts, unique identifiers, chronological ordering, revenue shares and image integrity.

## 12. Reproduction

Run from the project root with the virtual environment activated.

```bash
python -W error -m src.analytics.descriptive_statistics
python -W error -m src.analytics.sales_trends
python -W error -m src.analytics.product_country_analysis
python -W error -m src.analytics.sales_visualizations
```

The cleaned Parquet dataset must already be available.

Generated reports are stored in:

- reports/sales_analytics/
- reports/sales_analytics/figures/

## 13. Limitations

- Revenue excludes cancelled and negative-quantity transactions.
- Revenue does not represent net revenue or profit.
- Stock codes may include postage, fees and non-merchandise entries.
- Missing customer identifiers limit customer-level analysis.
- Extreme transactions require further investigation.
- Historical seasonality is based on limited observations.
- Boundary periods may not be directly comparable.
- ABC classification is based on revenue rather than profitability.
- Geographical concentration describes historical revenue distribution, not future market risk.
- Image integrity checks do not replace visual review.
- The analytics validation checks are not equivalent to dedicated unit tests.

## 14. Future Integration

- Demand forecasting
- Inventory intelligence
- Financial analytics
- PostgreSQL data warehouse
- Power BI dashboards
- FastAPI analytics endpoints
- Automated business intelligence reporting

## 15. Contributions

Raghu: Reusable full-dataset sales analytics modules, validation, visualization and technical documentation.

Sneha: Earlier exploratory retail analytics and revenue concentration analysis, which provided related analytical foundations.

Individual contributions are maintained separately.
