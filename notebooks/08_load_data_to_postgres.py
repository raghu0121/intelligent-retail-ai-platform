
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ============================================================
# 1. Load environment configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# 2. Database configuration
# ============================================================

DB_USER = os.getenv("RETAIL_DB_USER")
DB_PASSWORD = os.getenv("RETAIL_DB_PASSWORD")
DB_HOST = os.getenv("RETAIL_DB_HOST", "localhost")
DB_PORT = os.getenv("RETAIL_DB_PORT", "5432")
DB_NAME = os.getenv(
    "RETAIL_DB_NAME",
    "intelligent_retail_db"
)

if not DB_USER or not DB_PASSWORD:
    raise RuntimeError(
        "Missing RETAIL_DB_USER or RETAIL_DB_PASSWORD. "
        "Configure the database credentials in .env."
    )


# ============================================================
# 3. Read cleaned CSV
# ============================================================

CSV_PATH = (
    PROJECT_ROOT / "data/processed/cleaned_retail_data.csv"
)

if not CSV_PATH.is_file():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)


# ============================================================
# 4. Clean column names for PostgreSQL
# ============================================================

df.columns = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
    "revenue"
]


# ============================================================
# 5. Convert data types
# ============================================================

df["invoice_date"] = pd.to_datetime(
    df["invoice_date"],
    errors="coerce"
)

df["customer_id"] = pd.to_numeric(
    df["customer_id"],
    errors="coerce"
).astype("Int64")


# ============================================================
# 6. Create PostgreSQL database connection
# ============================================================

connection_string = URL.create(
    drivername="postgresql+psycopg",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=int(DB_PORT),
    database=DB_NAME
)

engine = create_engine(connection_string)


# ============================================================
# 7. Load data into the existing staging table
# ============================================================

try:

    with engine.begin() as connection:

        # Full refresh: removes existing staging records
        # and resets the identity sequence.
        connection.execute(
            text(
                "TRUNCATE TABLE "
                "retail.online_retail_staging "
                "RESTART IDENTITY"
            )
        )

        df.to_sql(
            "online_retail_staging",
            connection,
            schema="retail",
            if_exists="append",
            index=False,
            chunksize=5000,
            method="multi"
        )

    print("Data successfully loaded!")


    # ========================================================
    # 8. Verify PostgreSQL row count
    # ========================================================

    with engine.connect() as connection:

        result = connection.execute(
            text(
                "SELECT COUNT(*) "
                "FROM retail.online_retail_staging"
            )
        )

        print("Rows in PostgreSQL:", result.scalar())


finally:

    # Close database connections
    engine.dispose()
