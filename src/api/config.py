"""Central configuration for the retail intelligence API."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

API_TITLE = "Intelligent Retail AI Platform"

API_VERSION = "1.0.0"

API_PREFIX = "/api/v1"

API_DESCRIPTION = (
    "REST API for retail analytics, demand forecasting, "
    "inventory intelligence, customer churn prediction "
    "and customer segmentation."
)

DATA_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR = PROJECT_ROOT / "models"

FORECAST_DIR = (
    DATA_DIR / "demand" / "future_forecasts"
)

CUSTOMER_DIR = DATA_DIR / "customer"

CUSTOMER_INTEGRATION_DIR = (
    CUSTOMER_DIR / "integration"
)

CHURN_MODEL_PATH = (
    MODEL_DIR / "churn" / "final_churn_model.joblib"
)