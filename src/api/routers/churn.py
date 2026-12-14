"""REST endpoints for customer churn inference."""

from fastapi import APIRouter, HTTPException

from src.api.schemas.churn import (
    ChurnFeatures,
    ChurnBatchRequest,
    ChurnMetadata,
    ChurnFeatureResponse,
    ChurnPredictionResponse,
    ChurnBatchResponse,
)

from src.api.services import churn_service as service


router = APIRouter(
    prefix="/churn",
    tags=["Customer Churn Prediction"],
)


def execute_service(function, *args):

    try:

        return function(*args)

    except service.ChurnModelError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@router.get(
    "/metadata",
    response_model=ChurnMetadata,
    summary="Locked churn model metadata",
)
def churn_metadata():

    return execute_service(
        service.get_model_metadata
    )


@router.get(
    "/features",
    response_model=ChurnFeatureResponse,
    summary="Required churn prediction features",
)
def churn_features():

    return execute_service(
        service.get_feature_contract
    )


@router.post(
    "/predict",
    response_model=ChurnPredictionResponse,
    summary="Predict churn for one customer",
)
def predict_customer(customer: ChurnFeatures):

    return execute_service(
        service.predict_single,
        customer,
    )


@router.post(
    "/predict-batch",
    response_model=ChurnBatchResponse,
    summary="Predict churn for up to 100 customers",
)
def predict_customers(request: ChurnBatchRequest):

    return execute_service(
        service.predict_batch,
        request.customers,
    )