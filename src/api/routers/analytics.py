"""REST endpoints for historical retail analytics."""

from datetime import date
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from src.api.schemas.analytics import (
    BusinessSummaryResponse,
    SalesTrendResponse,
    ProductSalesResponse,
    CountrySalesResponse,
)

from src.api.services.analytics_service import (
    AnalyticsDataError,
    get_business_summary,
    get_sales_trends,
    get_top_products,
    get_top_countries,
)


router = APIRouter(
    prefix="/analytics",
    tags=["Retail Analytics"],
)


@router.get(
    "/summary",
    response_model=BusinessSummaryResponse,
)
def business_summary():

    try:
        return get_business_summary()

    except AnalyticsDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@router.get(
    "/sales-trends",
    response_model=SalesTrendResponse,
)
def sales_trends(
    frequency: Literal[
        "daily", "weekly", "monthly"
    ] = "monthly",
    start_date: date | None = None,
    end_date: date | None = None,
    include_partial: bool = True,
):

    if (
        start_date is not None
        and end_date is not None
        and start_date > end_date
    ):
        raise HTTPException(
            status_code=422,
            detail="start_date must not exceed end_date",
        )

    try:
        return get_sales_trends(
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_partial=include_partial,
        )

    except AnalyticsDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@router.get(
    "/top-products",
    response_model=ProductSalesResponse,
)
def top_products(
    limit: int = Query(default=10, ge=1, le=100),
):

    try:
        return get_top_products(limit)

    except AnalyticsDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@router.get(
    "/top-countries",
    response_model=CountrySalesResponse,
)
def top_countries(
    limit: int = Query(default=10, ge=1, le=100),
):

    try:
        return get_top_countries(limit)

    except AnalyticsDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc