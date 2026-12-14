"""Aggregate customer intelligence REST endpoints."""

from fastapi import APIRouter, HTTPException

from src.api.schemas.customer import (
    CustomerSummaryResponse,
    SegmentResponse,
    ClusterResponse,
    RetentionResponse,
    CustomerValueResponse,
    CustomerIntelligenceResponse,
)

from src.api.services import customer_service as service


router = APIRouter(
    prefix="/customers",
    tags=["Customer Intelligence"],
)


def execute_service(function, *args):

    try:

        return function(*args)

    except service.CustomerDataError as exc:

        raise HTTPException(
            status_code=503,
            detail="Customer intelligence data unavailable or invalid",
        ) from exc


@router.get(
    "/summary",
    response_model=CustomerSummaryResponse,
    summary="Historical customer portfolio KPIs",
)
def customer_summary():

    return execute_service(
        service.get_customer_summary
    )


@router.get(
    "/segments",
    response_model=SegmentResponse,
    summary="RFM customer segment profiles",
)
def customer_segments():

    return execute_service(
        service.get_customer_group,
        "segments",
    )


@router.get(
    "/clusters",
    response_model=ClusterResponse,
    summary="K-Means customer cluster profiles",
)
def customer_clusters():

    return execute_service(
        service.get_customer_group,
        "clusters",
    )


@router.get(
    "/retention",
    response_model=RetentionResponse,
    summary="Customer retention priority analysis",
)
def customer_retention():

    return execute_service(
        service.get_customer_group,
        "retention",
    )


@router.get(
    "/value",
    response_model=CustomerValueResponse,
    summary="Customer value classification",
)
def customer_value():

    return execute_service(
        service.get_customer_group,
        "value",
    )


@router.get(
    "/intelligence",
    response_model=CustomerIntelligenceResponse,
    summary="Unified aggregate customer intelligence",
)
def customer_intelligence():

    return execute_service(
        service.get_customer_intelligence
    )