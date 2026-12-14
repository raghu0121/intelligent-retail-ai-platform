
import pandas as pd
import psycopg2
from sqlalchemy import create_engine, text

# 1. Read cleaned CSV
CSV_PATH = "data/processed/cleaned_retail_data.csv"

df = pd.read_csv(CSV_PATH)

# 2. Clean column names for PostgreSQL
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

# 3. Convert data types
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], errors="coerce"
)

df["customer_id"] = pd.to_numeric(
    df["customer_id"], errors="coerce"
).astype("Int64")

# 4. Database connection
DB_USER = "postgres"
DB_PASSWORD = "REDACTED_CREDENTIAL"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "intelligent_retail_db"

from sqlalchemy.engine import URL

connection_string = URL.create(
    drivername="postgresql+psycopg2",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=int(DB_PORT),
    database=DB_NAME
)

engine = create_engine(connection_string)

# 5. Load into existing staging table safely
with engine.begin() as connection:

    connection.execute(
        text("TRUNCATE TABLE retail.online_retail_staging RESTART IDENTITY")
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

# 6. Verify row count
with engine.connect() as connection:
    from sqlalchemy import text

    result = connection.execute(
        text("SELECT COUNT(*) FROM retail.online_retail_staging")
    )

    print("Rows in PostgreSQL:", result.scalar())

engine.dispose()


