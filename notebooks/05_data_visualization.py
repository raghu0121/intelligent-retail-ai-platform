
# ============================================
# INTELLIGENT RETAIL AI PLATFORM
# STEP 27: DATA VISUALIZATION
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. Load cleaned dataset

file_path = "data/processed/cleaned_retail_data.csv"

df = pd.read_csv(file_path)

print("DATA VISUALIZATION")

# 2. Convert InvoiceDate into datetime

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

# 3. Create monthly revenue column

df["Month"] = df["InvoiceDate"].dt.to_period("M")

# 4. Create output directory

os.makedirs("reports/figures", exist_ok=True)

# ============================================
# CHART 1: MONTHLY REVENUE
# ============================================

monthly_revenue = (
    df.groupby("Month")["Revenue"]
    .sum()
)

plt.figure(figsize=(12, 6))

monthly_revenue.plot(kind="line", marker="o")

plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/figures/monthly_revenue.png"
)

plt.show() #plt.close()

# ============================================
# CHART 2: TOP 10 COUNTRIES
# ============================================

country_revenue = (
    df.groupby("Country")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

country_revenue.plot(kind="bar")

plt.title("Top 10 Countries by Revenue")
plt.xlabel("Country")
plt.ylabel("Revenue")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "reports/figures/top_countries.png"
)

plt.show() #plt.close()

# ============================================
# CHART 3: TOP 10 PRODUCTS
# ============================================

product_quantity = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

product_quantity.plot(kind="bar")

plt.title("Top 10 Products by Quantity Sold")
plt.xlabel("Product")
plt.ylabel("Quantity Sold")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    "reports/figures/top_products.png"
)

plt.show() #plt.close()

# ============================================
# CHART 4: REVENUE DISTRIBUTION
# ============================================

plt.figure(figsize=(10, 6))

plt.hist(df["Revenue"], bins=50)

plt.title("Revenue Distribution")
plt.xlabel("Revenue")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    "reports/figures/revenue_distribution.png"
)

plt.show() #plt.close()

# ============================================
# FINAL VERIFICATION
# ============================================

print("\nVISUALIZATION COMPLETED!")

print("Dataset shape:", df.shape)

print("\nGenerated chart files:")

print(os.listdir("reports/figures"))
