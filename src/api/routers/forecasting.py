"""Forecasting and inventory REST endpoints."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Path

from src.api.schemas.forecasting import (
    ForecastSummaryResponse,
    ProductForecastResponse,
    ProductDemandResponse,
    InventoryResponse,
)

from src.api.services import forecasting_service as service


router = APIRouter(
    prefix="/forecasting",
    tags=["Forecasting and Inventory"],
)


def execute_service(function, **kwargs):

    try:
        return function(**kwargs)

    except service.ProductNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except service.ForecastDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@router.get(
    "/summary",
    response_model=ForecastSummaryResponse,
    summary="Historical forecast portfolio summary",
)
def forecast_summary():

    return execute_service(
        service.get_forecast_summary
    )


@router.get(
    "/products",
    response_model=ProductForecastResponse,
    summary="Paginated product demand forecasts",
)
def product_forecasts(
    horizon: Literal['7', '30'] = '30',
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):

    return execute_service(
        service.get_product_forecasts,
        horizon=int(horizon),
        limit=limit,
        offset=offset,
    )


@router.get(
    "/demand/{stock_code}",
    response_model=ProductDemandResponse,
    summary="Daily demand forecast for one product",
)
def product_demand(
    stock_code: str = Path(
        min_length=1,
        max_length=50,
    ),
    horizon: Literal['7', '30'] = '30',
):

    return execute_service(
        service.get_product_demand,
        stock_code=stock_code,
        horizon=int(horizon),
    )


@router.get(
    "/inventory",
    response_model=InventoryResponse,
    summary="Historical scenario-based inventory policies",
)
def inventory_recommendations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):

    return execute_service(
        service.get_inventory_recommendations,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/inventory/{stock_code}",
    response_model=InventoryResponse,
    summary="Inventory policy for one product",
)
def product_inventory(
    stock_code: str = Path(
        min_length=1,
        max_length=50,
    ),
):

    return execute_service(
        service.get_product_inventory,
        stock_code=stock_code,
    )
