"""Secure and reusable PostgreSQL connectivity."""

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


def get_database_url():

    required_variables = [
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
        "DB_SCHEMA",
    ]

    missing = [
        name
        for name in required_variables
        if not os.getenv(name)
    ]

    if missing:
        raise RuntimeError(
            f"Missing database configuration: {missing}"
        )

    return URL.create(
        drivername="postgresql+psycopg",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
    )


def get_schema():

    return os.environ.get(
        "DB_SCHEMA",
        "retail_ml",
    )


def get_engine():

    return create_engine(
        get_database_url(),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        connect_args={
            "connect_timeout": 10,
        },
    )


def verify_connection():

    engine = get_engine()

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text(
                    """
                    SELECT
                        current_database() AS database,
                        current_user AS username,
                        version() AS version
                    """
                )
            ).mappings().one()

            schema = get_schema()

            schema_exists = connection.execute(
                text(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM information_schema.schemata
                        WHERE schema_name = :schema
                    )
                    """
                ),
                {"schema": schema},
            ).scalar_one()

            if not schema_exists:

                raise RuntimeError(
                    "Required database schema unavailable"
                )

            can_create = connection.execute(
                text(
                    """
                    SELECT has_schema_privilege(
                        current_user,
                        :schema,
                        'CREATE'
                    )
                    """
                ),
                {"schema": schema},
            ).scalar_one()

            if not can_create:

                raise RuntimeError(
                    "Application user cannot create tables"
                )

            print("=" * 60)
            print("POSTGRESQL CONNECTION SUCCESSFUL")
            print("=" * 60)

            print("Database:", result["database"])
            print("User:", result["username"])
            print("Version:", result["version"])
            print("Schema:", schema)
            print("Schema available:", schema_exists)
            print("Table creation permitted:", can_create)

            print("=" * 60)

    finally:

        engine.dispose()


if __name__ == "__main__":

    verify_connection()