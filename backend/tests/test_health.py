from fastapi.testclient import TestClient

from app import __version__
from app.core.config import get_settings
from app.db.session import _build_engine


def test_liveness_reports_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["environment"] == "development"


def test_readiness_reports_ready_when_database_answers(client: TestClient) -> None:
    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "database": "ok"}


def test_readiness_reports_503_when_database_is_unreachable(
    monkeypatch, client: TestClient
) -> None:
    # Port 1 on localhost refuses connections immediately, so the probe fails fast.
    monkeypatch.setenv("FV_DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:1/none")
    get_settings.cache_clear()
    _build_engine.cache_clear()

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "database": "unreachable"}


def test_openapi_documents_health_routes(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert "/api/v1/health" in schema["paths"]
    assert "/api/v1/health/ready" in schema["paths"]
