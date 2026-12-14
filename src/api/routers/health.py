"""Application health and service information endpoints."""

from fastapi import APIRouter

from src.api.config import API_TITLE, API_VERSION

from src.api.schemas.health import (
    HealthResponse,
    RootResponse,
)


router = APIRouter(tags=["System"])


@router.get(
    "/",
    response_model=RootResponse,
    summary="API service information",
)
def root() -> RootResponse:
    """Return application information."""

    return RootResponse(
        name=API_TITLE,
        version=API_VERSION,
        documentation="/docs",
        health="/health",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application liveness check",
)
def health_check() -> HealthResponse:
    """Confirm that the API application is responding."""

    return HealthResponse(
        status="healthy",
        service="retail-ai-api",
        version=API_VERSION,
    )