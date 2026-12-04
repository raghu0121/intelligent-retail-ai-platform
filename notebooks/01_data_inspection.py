# ==========================================
# INTELLIGENT RETAIL AI PLATFORM
# STEP 1: DATA INSPECTION
# ==========================================

import pandas as pd
import os

print("Data Inspection Started Successfully!")

print("Pandas Version:", pd.__version__)

# STEP 2: LOAD THE RETAIL DATASET

import os

# Define dataset path
file_path = "data/raw/online_retail_II.xlsx"

# Check whether the dataset exists
if os.path.exists(file_path):
    print("Dataset found successfully!")
else:
    print("Dataset not found!")

# STEP 3: INSPECT EXCEL SHEETS

excel_file = pd.ExcelFile(file_path)

print("\nAvailable Sheets:")
print(excel_file.sheet_names)

# STEP 4: LOAD THE DATASET

df = pd.read_excel(file_path, sheet_name="Year 2009-2010")

print("\nDataset Loaded Successfully!")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# STEP 5: UNDERSTAND DATASET STRUCTURE

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nStatistical Summary:")
print(df.describe())


# STEP 6: MISSING VALUE ANALYSIS

print("\nMissing Values Per Column:")

missing_values = df.isnull().sum()

print(missing_values)

print("\nMissing Value Percentage:")

missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage)

print("\nTotal Missing Values:")

print(df.isnull().sum().sum())

# ==========================================
# STEP 7: DUPLICATE RECORD ANALYSIS
# ==========================================

print("\nDuplicate Record Analysis:")

# Count all duplicate rows
duplicate_count = df.duplicated().sum()

print("Total Duplicate Rows:", duplicate_count)

# Calculate duplicate percentage
duplicate_percentage = (duplicate_count / len(df)) * 100

print("Duplicate Percentage:", duplicate_percentage)

# Display duplicate records
print("\nFirst 5 Duplicate Records:")

print(df[df.duplicated()].head())


# ==========================================
# STEP 8: NEGATIVE AND ZERO VALUE ANALYSIS
# ==========================================

print("\nNegative and Zero Value Analysis:")

# Check negative quantities
negative_quantity = (df["Quantity"] < 0).sum()

print("Negative Quantities:", negative_quantity)

# Check zero quantities
zero_quantity = (df["Quantity"] == 0).sum()

print("Zero Quantities:", zero_quantity)

# Check negative prices
negative_price = (df["Price"] < 0).sum()

print("Negative Prices:", negative_price)

# Check zero prices
zero_price = (df["Price"] == 0).sum()

print("Zero Prices:", zero_price)

# Display records with negative quantities
print("\nFirst 5 Negative Quantity Records:")

print(df[df["Quantity"] < 0].head())

# Display records with zero or negative prices
print("\nFirst 5 Zero or Negative Price Records:")

print(df[df["Price"] <= 0].head())


# =====================================================
# STEP 9: INVOICE AND TRANSACTION ANALYSIS
# =====================================================

print("\nINVOICE AND TRANSACTION ANALYSIS")

# 1. Count unique invoices
unique_invoices = df["Invoice"].nunique()

print("Total Unique Invoices:", unique_invoices)


# 2. Identify cancelled invoices
cancelled_invoices = df[
    df["Invoice"].astype(str).str.startswith("C")
]

print("Cancelled Invoice Records:", len(cancelled_invoices))


# 3. Count unique cancelled invoices
unique_cancelled = cancelled_invoices["Invoice"].nunique()

print("Unique Cancelled Invoices:", unique_cancelled)


# 4. Identify normal transactions
normal_transactions = df[
    ~df["Invoice"].astype(str).str.startswith("C")
]

print("Normal Transaction Records:", len(normal_transactions))


# 5. Count unique customers
unique_customers = df["Customer ID"].nunique()

print("Unique Customers:", unique_customers)


# 6. Calculate average products per invoice
products_per_invoice = df.groupby("Invoice")["StockCode"].count()

average_products = products_per_invoice.mean()

print("Average Products Per Invoice:", average_products)


# 7. Display cancelled invoice examples
print("\nFirst 5 Cancelled Invoice Records:")

print(cancelled_invoices.head())


# ==========================================
# STEP 9: COUNTRY-WISE ANALYSIS
# ==========================================

print("\nCOUNTRY-WISE TRANSACTION ANALYSIS")

# Count transactions by country
country_counts = df["Country"].value_counts()

print("\nTop 10 Countries by Transaction Records:")
print(country_counts.head(10))

# Count unique countries
unique_countries = df["Country"].nunique()

print("\nTotal Unique Countries:", unique_countries)

# Display country with the highest number of records
top_country = country_counts.idxmax()

print("\nCountry with Highest Transactions:", top_country)
print("Number of Transaction Records:", country_counts.max())

# ==========================================
# STEP 9: COUNTRY-WISE ANALYSIS
# ==========================================

print("\nCOUNTRY-WISE TRANSACTION ANALYSIS")

country_counts = df["Country"].value_counts()

print("\nTop 10 Countries:")
print(country_counts.head(10))

unique_countries = df["Country"].nunique()

print("\nTotal Unique Countries:", unique_countries)

top_country = country_counts.idxmax()

print("\nCountry with Highest Transactions:", top_country)
print("Number of Transaction Records:", country_counts.max())

# ==========================================
# STEP 12: MONTHLY TRANSACTION ANALYSIS
# ==========================================

print("\nMONTHLY TRANSACTION ANALYSIS")

# Create a copy of the dataset
df_monthly = df.copy()

# Extract year and month from InvoiceDate
df_monthly["YearMonth"] = df_monthly["InvoiceDate"].dt.to_period("M")

# Count transactions per month
monthly_transactions = (
    df_monthly.groupby("YearMonth")["Invoice"]
    .nunique()
)

print("\nMonthly Invoice Counts:")
print(monthly_transactions)

# Calculate monthly revenue
df_monthly["Revenue"] = (
    df_monthly["Quantity"] * df_monthly["Price"]
)

monthly_revenue = (
    df_monthly.groupby("YearMonth")["Revenue"]
    .sum()
)

print("\nMonthly Revenue:")
print(monthly_revenue)

# ==========================================
# STEP 13: PRODUCT-WISE ANALYSIS
# ==========================================

print("\nPRODUCT-WISE ANALYSIS")

# Keep only normal sales transactions
sales_df = df[
    (df["Quantity"] > 0) &
    (df["Price"] > 0) &
    (~df["Invoice"].astype(str).str.startswith("C"))
].copy()

# Calculate revenue
sales_df["Revenue"] = (
    sales_df["Quantity"] * sales_df["Price"]
)

# Top 10 products by quantity sold
top_products_quantity = (
    sales_df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Products by Quantity Sold:")
print(top_products_quantity)

# Top 10 products by revenue
top_products_revenue = (
    sales_df.groupby("Description")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Products by Revenue:")
print(top_products_revenue)

# Overall sales statistics
print("\nTotal Quantity Sold:", sales_df["Quantity"].sum())

print("Total Revenue:", sales_df["Revenue"].sum())

# ==========================================
# STEP 14: CUSTOMER-WISE ANALYSIS
# ==========================================

print("\nCUSTOMER-WISE ANALYSIS")

# Remove records without Customer ID
customer_df = sales_df.dropna(
    subset=["Customer ID"]
).copy()

# Top 10 customers by revenue
top_customers_revenue = (
    customer_df.groupby("Customer ID")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Customers by Spending:")
print(top_customers_revenue)

# Top 10 customers by invoice count
customer_invoice_count = (
    customer_df.groupby("Customer ID")["Invoice"]
    .nunique()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Customers by Number of Invoices:")
print(customer_invoice_count)

# Total unique customers
total_customers = customer_df["Customer ID"].nunique()

print("\nTotal Unique Customers:", total_customers)

# Average spending per customer
average_customer_spending = (
    customer_df.groupby("Customer ID")["Revenue"]
    .sum()
    .mean()
)

print(
    "Average Spending Per Customer:",
    average_customer_spending
)

