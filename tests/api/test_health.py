"""Automated tests for the FastAPI foundation."""

from fastapi.testclient import TestClient

from src.api.config import API_TITLE, API_VERSION
from src.api.main import create_app


client = TestClient(create_app())


def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "name": API_TITLE,
        "version": API_VERSION,
        "documentation": "/docs",
        "health": "/health",
    }


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "service": "retail-ai-api",
        "version": API_VERSION,
    }


def test_health_response_content_type():

    response = client.get("/health")

    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_swagger_documentation():

    response = client.get("/docs")

    assert response.status_code == 200


def test_redoc_documentation():

    response = client.get("/redoc")

    assert response.status_code == 200


def test_openapi_schema():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == API_TITLE
    assert "/health" in schema["paths"]
    assert "/" in schema["paths"]


def test_unknown_endpoint():

    response = client.get("/unknown-endpoint")

    assert response.status_code == 404


def test_unsupported_http_method():

    response = client.post("/health")

    assert response.status_code == 405