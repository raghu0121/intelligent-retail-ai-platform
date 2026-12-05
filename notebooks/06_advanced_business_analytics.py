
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
