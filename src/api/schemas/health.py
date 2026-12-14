"""Response schemas for API health endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Validated application health response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy"]

    service: str

    version: str


class RootResponse(BaseModel):
    """API entry-point response."""

    model_config = ConfigDict(extra="forbid")

    name: str

    version: str

    documentation: str

    health: str
    