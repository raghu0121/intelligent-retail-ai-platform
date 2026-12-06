
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# STEP 28: ADVANCED BUSINESS ANALYTICS
# STEP 28.1: DATASET INSPECTION
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

print("ADVANCED BUSINESS ANALYTICS")
print("=" * 50)

# 1. Load cleaned dataset

file_path = "data/processed/cleaned_retail_data.csv"

df = pd.read_csv(file_path)

# 2. Display dataset information

print("\nDATASET SHAPE:")
print(df.shape)

print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nFIRST FIVE RECORDS:")
print(df.head())

# 3. Check missing values

print("\nMISSING VALUES:")
print(df.isnull().sum())

# 4. Check customer information

print("\nCUSTOMER COLUMN CHECK:")

customer_columns = [
    col for col in df.columns
    if "customer" in col.lower()
]

print(customer_columns)

print("\nSTEP 28.1 COMPLETED!")

# ============================================
# STEP 28.2: PREPARE CUSTOMER DATA
# ============================================

print("\nSTEP 28.2: CUSTOMER DATA PREPARATION")
print("=" * 50)

# 1. Convert InvoiceDate into datetime

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

# 2. Remove records without Customer ID
# Only for customer-level analysis

customer_df = df.dropna(
    subset=["Customer ID", "InvoiceDate"]
).copy()

# 3. Convert Customer ID to integer

customer_df["Customer ID"] = (
    customer_df["Customer ID"].astype("int64")
)

# 4. Verify customer dataset

print("\nORIGINAL DATASET:")
print(df.shape)

print("\nCUSTOMER ANALYSIS DATASET:")
print(customer_df.shape)

# 5. Count unique customers

unique_customers = (
    customer_df["Customer ID"].nunique()
)

print("\nUNIQUE CUSTOMERS:")
print(unique_customers)

# 6. Check date range

print("\nTRANSACTION DATE RANGE:")
print("First transaction:",
      customer_df["InvoiceDate"].min())

print("Last transaction:",
      customer_df["InvoiceDate"].max())

# 7. Check missing values

print("\nMISSING VALUES AFTER PREPARATION:")
print(customer_df.isnull().sum())

print("\nSTEP 28.2 COMPLETED!")

# =====================================================
# STEP 28.3: RFM ANALYSIS
# =====================================================

print("\nSTEP 28.3: RFM ANALYSIS")
print("=" * 50)

# 1. Set reference date
reference_date = (
    customer_df["InvoiceDate"].max()
    + pd.Timedelta(days=1)
)

# 2. Calculate RFM metrics
rfm = (
    customer_df.groupby("Customer ID")
    .agg({
        "InvoiceDate": lambda x: (
            reference_date - x.max()
        ).days,
        "Invoice": "nunique",
        "Revenue": "sum"
    })
)

# 3. Rename columns
rfm.rename(
    columns={
        "InvoiceDate": "Recency",
        "Invoice": "Frequency",
        "Revenue": "Monetary"
    },
    inplace=True
)

# 4. Display first five customers
print("\nFIRST FIVE CUSTOMERS - RFM:")
print(rfm.head())

# 5. Display RFM summary
print("\nRFM SUMMARY:")
print(rfm.describe())

# 6. Verify missing values
print("\nMISSING VALUES:")
print(rfm.isnull().sum())

# 7. Verify customer count
print("\nTOTAL CUSTOMERS:")
print(rfm.shape[0])

print("\nSTEP 28.3 COMPLETED!")

# =====================================================
# STEP 28.4: CUSTOMER SEGMENTATION
# =====================================================

print("\nSTEP 28.4: CUSTOMER SEGMENTATION")
print("=" * 50)

# Create RFM scores

rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    4,
    labels=[4, 3, 2, 1]
)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    4,
    labels=[1, 2, 3, 4]
)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    4,
    labels=[1, 2, 3, 4]
)

# Calculate combined RFM score

rfm["RFM_Score"] = (
    rfm["R_Score"].astype(int) +
    rfm["F_Score"].astype(int) +
    rfm["M_Score"].astype(int)
)

# Define customer segments

def segment_customer(row):

    if row["RFM_Score"] >= 10:
        return "Champions"

    elif row["RFM_Score"] >= 8:
        return "Loyal Customers"

    elif row["RFM_Score"] >= 6:
        return "Potential Loyalists"

    elif row["RFM_Score"] >= 4:
        return "At Risk"

    else:
        return "Hibernating Customers"


rfm["Customer_Segment"] = rfm.apply(
    segment_customer,
    axis=1
)

# Display customer segmentation

print("\nCUSTOMER SEGMENT DISTRIBUTION:")

print(
    rfm["Customer_Segment"]
    .value_counts()
)

print("\nSTEP 28.4 COMPLETED!")

# =====================================================
# STEP 28.5: RFM VISUALIZATION
# =====================================================

print("\nSTEP 28.5: RFM VISUALIZATION")

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Calculate segment distribution

segment_counts = rfm["Customer_Segment"].value_counts()

# Create output directory

os.makedirs("reports/figures", exist_ok=True)

# Create chart

plt.figure(figsize=(10, 6))

sns.barplot(
    x=segment_counts.index,
    y=segment_counts.values
)

plt.title("Customer Segmentation - RFM Analysis")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")

plt.xticks(rotation=30)

plt.tight_layout()

# Save chart

plt.savefig(
    "reports/figures/customer_segmentation.png",
    dpi=300
)

plt.show()

print("RFM visualization saved successfully!")

print("\nSTEP 28.5 COMPLETED!")

# ============================================================
# STEP 28.6: CUSTOMER SEGMENTATION BUSINESS INSIGHTS
# ============================================================

print("\nSTEP 28.6: CUSTOMER SEGMENTATION BUSINESS INSIGHTS")
print("=" * 60)

# 1. Calculate customer segment percentages

segment_counts = rfm["Customer_Segment"].value_counts()

segment_percentages = (
    segment_counts / len(rfm) * 100
).round(2)

print("\nCUSTOMER SEGMENT PERCENTAGES:")
print(segment_percentages)

# 2. Create business insights summary

segment_summary = pd.DataFrame({
    "Customer_Count": segment_counts,
    "Percentage": segment_percentages
})

print("\nCUSTOMER SEGMENT SUMMARY:")
print(segment_summary)

# 3. Save business insights report

segment_summary.to_csv(
    "reports/customer_segment_insights.csv"
)

print("\nBusiness insights report saved!")

print("\nSTEP 28.6.1 COMPLETED!")

# =====================================================
# STEP 28.7: REVENUE PERFORMANCE ANALYSIS
# =====================================================

print("\nSTEP 28.7: REVENUE PERFORMANCE ANALYSIS")
print("=" * 60)

# 1. Calculate total revenue

total_revenue = df["Revenue"].sum()

# 2. Calculate total transactions

total_transactions = df["Invoice"].nunique()

# 3. Calculate total units sold

total_units_sold = df["Quantity"].sum()

# 4. Calculate average transaction value

average_transaction_value = (
    total_revenue / total_transactions
)

# 5. Calculate revenue per customer

revenue_per_customer = (
    total_revenue / customer_df["Customer ID"].nunique()
)

# 6. Display financial KPIs

print("\nREVENUE PERFORMANCE SUMMARY:")

print(f"Total Revenue: {total_revenue:,.2f}")

print(f"Total Transactions: {total_transactions:,}")

print(f"Total Units Sold: {total_units_sold:,}")

print(
    f"Average Transaction Value: "
    f"{average_transaction_value:,.2f}"
)

print(
    f"Revenue Per Customer: "
    f"{revenue_per_customer:,.2f}"
)

print("\nSTEP 28.7 COMPLETED!")

# =====================================================
# STEP 28.8: CUSTOMER PURCHASING BEHAVIOUR
# =====================================================

print("\nSTEP 28.8: CUSTOMER PURCHASING BEHAVIOUR")
print("=" * 60)

# 1. Calculate purchasing behaviour per customer

customer_behavior = (
    customer_df.groupby("Customer ID")
    .agg({
        "Invoice": "nunique",
        "Quantity": "sum",
        "Revenue": "sum"
    })
)

# 2. Rename columns

customer_behavior.columns = [
    "Total_Orders",
    "Total_Quantity",
    "Total_Spending"
]

# 3. Calculate average spending per order

customer_behavior["Average_Order_Value"] = (
    customer_behavior["Total_Spending"] /
    customer_behavior["Total_Orders"]
)

# 4. Display first five customers

print("\nCUSTOMER PURCHASING BEHAVIOUR:")

print(customer_behavior.head())

# 5. Calculate overall purchasing statistics

print("\nPURCHASING BEHAVIOUR SUMMARY:")

print(customer_behavior.describe().round(2))

# 6. Identify top five customers by order frequency

top_frequent_customers = (
    customer_behavior
    .sort_values("Total_Orders", ascending=False)
    .head(5)
)

print("\nTOP FIVE CUSTOMERS BY ORDER FREQUENCY:")

print(top_frequent_customers)

# 7. Save customer behaviour report

customer_behavior.to_csv(
    "reports/customer_purchasing_behavior.csv"
)

print("\nCustomer purchasing report saved!")

print("\nSTEP 28.8 COMPLETED!")

# ============================================================
# STEP 28.9: TOP CUSTOMERS BY REVENUE
# ============================================================

print("\nSTEP 28.9: TOP CUSTOMERS BY REVENUE")
print("=" * 60)

# 1. Calculate revenue generated by each customer

top_customers = (
    customer_df.groupby("Customer ID")
    .agg({
        "Revenue": "sum",
        "Invoice": "nunique"
    })
)

# 2. Rename columns

top_customers.rename(
    columns={
        "Revenue": "Total_Revenue",
        "Invoice": "Total_Orders"
    },
    inplace=True
)

# 3. Sort customers by revenue

top_customers = top_customers.sort_values(
    by="Total_Revenue",
    ascending=False
)

# 4. Display top 10 customers

print("\nTOP 10 CUSTOMERS BY REVENUE:")
print(top_customers.head(10))

# 5. Save report

top_customers.to_csv(
    "reports/top_customers_by_revenue.csv"
)

print("\nTop customers report saved!")

print("\nSTEP 28.9 COMPLETED!")

# ============================================================
# STEP 28.10: PRODUCT PERFORMANCE ANALYSIS
# ============================================================

print("\nSTEP 28.10: PRODUCT PERFORMANCE ANALYSIS")
print("=" * 60)

# 1. Calculate product performance

product_performance = (
    customer_df.groupby(["StockCode", "Description"])
    .agg({
        "Revenue": "sum",
        "Quantity": "sum",
        "Invoice": "nunique"
    })
)

# 2. Rename columns

product_performance.rename(
    columns={
        "Revenue": "Total_Revenue",
        "Quantity": "Total_Quantity",
        "Invoice": "Total_Orders"
    },
    inplace=True
)

# 3. Sort by revenue

product_performance = product_performance.sort_values(
    by="Total_Revenue",
    ascending=False
)

# 4. Display top 10 products

print("\nTOP 10 PRODUCTS BY REVENUE:")
print(product_performance.head(10))

# 5. Display product performance summary

print("\nPRODUCT PERFORMANCE SUMMARY:")
print(product_performance.describe())

# 6. Save report

product_performance.to_csv(
    "reports/product_performance.csv"
)

print("\nProduct performance report saved!")

print("\nSTEP 28.10 COMPLETED!")

# ============================================================
# STEP 28.11: COUNTRY-WISE BUSINESS PERFORMANCE
# ============================================================

print("\nSTEP 28.11: COUNTRY-WISE BUSINESS PERFORMANCE")
print("=" * 60)

# 1. Calculate country-wise performance

country_performance = (
    customer_df.groupby("Country")
    .agg({
        "Revenue": "sum",
        "Invoice": "nunique",
        "Customer ID": "nunique",
        "Quantity": "sum"
    })
)

# 2. Rename columns

country_performance = country_performance.rename(
    columns={
        "Revenue": "Total_Revenue",
        "Invoice": "Total_Orders",
        "Customer ID": "Total_Customers",
        "Quantity": "Total_Quantity"
    }
)

# 3. Sort by revenue

country_performance = country_performance.sort_values(
    by="Total_Revenue",
    ascending=False
)

# 4. Display top 10 countries

print("\nTOP 10 COUNTRIES BY REVENUE:")
print(country_performance.head(10))

# 5. Display country performance summary

print("\nCOUNTRY PERFORMANCE SUMMARY:")
print(country_performance.describe())

# 6. Save report

country_performance.to_csv(
    "reports/country_performance.csv"
)

print("\nCountry performance report saved!")

print("\nSTEP 28.11 COMPLETED!")

# ============================================================
# STEP 28.12: REVENUE CONTRIBUTION ANALYSIS
# ============================================================

print("\nSTEP 28.12: REVENUE CONTRIBUTION ANALYSIS")
print("=" * 60)

# 1. Calculate total revenue
total_revenue = customer_df["Revenue"].sum()

print(f"\nTOTAL BUSINESS REVENUE: {total_revenue:,.2f}")

# 2. COUNTRY-WISE REVENUE CONTRIBUTION

country_contribution = country_performance.copy()

country_contribution["Revenue_Contribution_%"] = (
    country_contribution["Total_Revenue"]
    / total_revenue
) * 100

country_contribution = country_contribution.sort_values(
    by="Revenue_Contribution_%",
    ascending=False
)

print("\nTOP 10 COUNTRIES BY REVENUE CONTRIBUTION:")

print(
    country_contribution[
        ["Total_Revenue", "Revenue_Contribution_%"]
    ].head(10).round(2)
)

# 3. PRODUCT-WISE REVENUE CONTRIBUTION

product_contribution = product_performance.copy()

product_contribution["Revenue_Contribution_%"] = (
    product_contribution["Total_Revenue"]
    / total_revenue
) * 100

product_contribution = product_contribution.sort_values(
    by="Revenue_Contribution_%",
    ascending=False
)

print("\nTOP 10 PRODUCTS BY REVENUE CONTRIBUTION:")

print(
    product_contribution.head(10).round(2)
)

# 4. SAVE COUNTRY CONTRIBUTION REPORT

country_contribution.to_csv(
    "reports/country_revenue_contribution.csv"
)

# 5. SAVE PRODUCT CONTRIBUTION REPORT

product_contribution.to_csv(
    "reports/product_revenue_contribution.csv"
)

print("\nRevenue contribution reports saved!")

print("\nSTEP 28.12 COMPLETED!")

# ============================================================
# STEP 28.13: REVENUE CONCENTRATION ANALYSIS
# ============================================================

print("\nSTEP 28.13: REVENUE CONCENTRATION ANALYSIS")
print("=" * 60)

# 1. Calculate top 1, 3 and 5 country revenue shares

country_revenue_share = (
    country_performance["Total_Revenue"] / total_revenue
) * 100

top_country_shares = country_revenue_share.sort_values(
    ascending=False
)

print("\nCOUNTRY REVENUE CONCENTRATION:")

for n in [1, 3, 5]:
    share = top_country_shares.head(n).sum()
    print(f"Top {n} countries revenue share: {share:.2f}%")

# 2. Calculate top 1, 5 and 10 product revenue shares

product_revenue_share = (
    product_performance["Total_Revenue"] / total_revenue
) * 100

top_product_shares = product_revenue_share.sort_values(
    ascending=False
)

print("\nPRODUCT REVENUE CONCENTRATION:")

for n in [1, 5, 10]:
    share = top_product_shares.head(n).sum()
    print(f"Top {n} products revenue share: {share:.2f}%")

# 3. Save concentration report

concentration_report = pd.DataFrame({
    "Category": [
        "Top 1 Country",
        "Top 3 Countries",
        "Top 5 Countries",
        "Top 1 Product",
        "Top 5 Products",
        "Top 10 Products"
    ],
    "Revenue_Contribution_%": [
        top_country_shares.head(1).sum(),
        top_country_shares.head(3).sum(),
        top_country_shares.head(5).sum(),
        top_product_shares.head(1).sum(),
        top_product_shares.head(5).sum(),
        top_product_shares.head(10).sum()
    ]
})

concentration_report.to_csv(
    "reports/revenue_concentration_report.csv",
    index=False
)

print("\nREVENUE CONCENTRATION REPORT:")
print(concentration_report.round(2))

print("\nRevenue concentration report saved!")
print("\nSTEP 28.13 COMPLETED!")

# ============================================================
# STEP 28.14: REVENUE CONCENTRATION BUSINESS INSIGHTS
# ============================================================

print("\nSTEP 28.14: REVENUE CONCENTRATION BUSINESS INSIGHTS")
print("=" * 65)

# Extract concentration metrics
metrics = dict(zip(
    concentration_report["Category"],
    concentration_report["Revenue_Contribution_%"]
))

top_1_country = metrics["Top 1 Country"]
top_3_countries = metrics["Top 3 Countries"]
top_5_countries = metrics["Top 5 Countries"]

top_1_product = metrics["Top 1 Product"]
top_5_products = metrics["Top 5 Products"]
top_10_products = metrics["Top 10 Products"]

# Country concentration assessment
if top_5_countries >= 90:
    country_risk = "VERY HIGH"
elif top_5_countries >= 70:
    country_risk = "HIGH"
else:
    country_risk = "MODERATE"

# Product diversification assessment
if top_10_products < 10:
    product_status = "HIGHLY DIVERSIFIED"
elif top_10_products < 25:
    product_status = "MODERATELY DIVERSIFIED"
else:
    product_status = "HIGHLY CONCENTRATED"

# Generate business insights
insights = [
    "REVENUE CONCENTRATION - BUSINESS INSIGHTS",
    "=" * 55,
    "",
    "1. COUNTRY REVENUE ANALYSIS",
    f"Top country revenue share: {top_1_country:.2f}%",
    f"Top 3 countries revenue share: {top_3_countries:.2f}%",
    f"Top 5 countries revenue share: {top_5_countries:.2f}%",
    f"Country concentration classification: {country_risk}",
    "",
    "2. PRODUCT REVENUE ANALYSIS",
    f"Top product revenue share: {top_1_product:.2f}%",
    f"Top 5 products revenue share: {top_5_products:.2f}%",
    f"Top 10 products revenue share: {top_10_products:.2f}%",
    f"Product portfolio classification: {product_status}",
    "",
    "3. BUSINESS RECOMMENDATIONS",
    "- Monitor dependence on major revenue-generating countries.",
    "- Explore opportunities in underrepresented markets.",
    "- Maintain a diversified product portfolio.",
    "- Monitor revenue concentration regularly.",
    "",
    "END OF BUSINESS INSIGHTS REPORT"
]

# Display insights
for line in insights:
    print(line)

# Save report
with open(
    "reports/revenue_concentration_business_insights.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(insights))

print("\nBusiness insights report saved successfully!")
print("STEP 28.14 COMPLETED!")

# ============================================================
# STEP 28.15: REVENUE CONCENTRATION RISK ASSESSMENT
# ============================================================

print("\nSTEP 28.15: REVENUE CONCENTRATION RISK ASSESSMENT")
print("=" * 65)

# 1. COUNTRY CONCENTRATION RISK

top_country_share = top_country_shares.head(1).sum()

if top_country_share >= 70:
    country_risk = "VERY HIGH"
elif top_country_share >= 50:
    country_risk = "HIGH"
elif top_country_share >= 30:
    country_risk = "MODERATE"
else:
    country_risk = "LOW"


# 2. PRODUCT CONCENTRATION RISK

top_product_share = top_product_shares.head(1).sum()

if top_product_share >= 40:
    product_risk = "VERY HIGH"
elif top_product_share >= 25:
    product_risk = "HIGH"
elif top_product_share >= 15:
    product_risk = "MODERATE"
else:
    product_risk = "LOW"


# 3. OVERALL CONCENTRATION RISK

if country_risk == "VERY HIGH" or product_risk == "VERY HIGH":
    overall_risk = "VERY HIGH"
elif country_risk == "HIGH" or product_risk == "HIGH":
    overall_risk = "HIGH"
elif country_risk == "MODERATE" or product_risk == "MODERATE":
    overall_risk = "MODERATE"
else:
    overall_risk = "LOW"


# 4. CREATE RISK REPORT

risk_report = pd.DataFrame({
    "Risk_Category": [
        "Country Revenue Risk",
        "Product Revenue Risk",
        "Overall Revenue Risk"
    ],
    "Revenue Share Percentage (N/A for Overall Risk)": [
    top_country_share,
    top_product_share,
    "N/A"
    ],
    "Risk_Level": [
        country_risk,
        product_risk,
        overall_risk
    ]
})

# 5. DISPLAY RESULTS

print("\nREVENUE CONCENTRATION RISK REPORT:")
print(risk_report.round(2))

# 6. SAVE REPORT

risk_report.to_csv(
    "reports/revenue_concentration_risk_report.csv",
    index=False
)

print("\nRisk assessment report saved successfully!")
print("\nSTEP 28.15 COMPLETED!")

# ============================================================
# STEP 28.16: REVENUE CONCENTRATION RISK VISUALIZATION
# ============================================================

print("\nSTEP 28.16: REVENUE CONCENTRATION RISK VISUALIZATION")
print("=" * 65)

# 1. COUNTRY REVENUE CONCENTRATION CHART

plt.figure(figsize=(10, 6))

country_chart = top_country_shares.head(10)

plt.bar(
    country_chart.index.astype(str),
    country_chart.values
)

plt.title("Top 10 Countries - Revenue Contribution")
plt.xlabel("Country")
plt.ylabel("Revenue Share (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "reports/figures/country_revenue_concentration_risk.png",
    dpi=300
)

plt.show()


# 2. PRODUCT REVENUE CONCENTRATION CHART

plt.figure(figsize=(10, 6))

product_chart = top_product_shares.head(10)

plt.bar(
    [str(index) for index in product_chart.index],
    product_chart.values
)

plt.title("Top 10 Products - Revenue Contribution")
plt.xlabel("Product")
plt.ylabel("Revenue Share (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "reports/figures/product_revenue_concentration_risk.png",
    dpi=300
)

plt.show()


# 3. OVERALL REVENUE RISK CHART

risk_categories = [
    "Country Revenue Risk",
    "Product Revenue Risk"
]

risk_values = [
    top_country_share,
    top_product_share
]

plt.figure(figsize=(9, 6))

plt.bar(
    risk_categories,
    risk_values
)

plt.title("Country vs Product Revenue Concentration")
plt.ylabel("Revenue Share (%)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "reports/figures/overall_revenue_concentration_risk.png",
    dpi=300
)

plt.show()


# 4. COMPLETION MESSAGE

print("\nRevenue concentration risk charts saved successfully!")
print("STEP 28.16 COMPLETED!")

