"""Main application for the Intelligent Retail AI Platform."""

from fastapi import FastAPI

from src.api.config import (
    API_TITLE,
    API_VERSION,
    API_DESCRIPTION,
    API_PREFIX,
)

from src.api.routers import (
    health,
    analytics,
    forecasting,
    churn,
    customer,
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    application = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    application.include_router(health.router)

    application.include_router(
        analytics.router,
        prefix=API_PREFIX,
    )

    application.include_router(
        forecasting.router,
        prefix=API_PREFIX,
    )

    application.include_router(
        churn.router,
        prefix=API_PREFIX,
    )

    application.include_router(
        customer.router,
        prefix=API_PREFIX,
    )

    return application


app = create_app()