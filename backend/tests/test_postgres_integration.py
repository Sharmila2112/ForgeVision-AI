"""Integration tests against a real PostgreSQL server.

Skipped unless FV_TEST_POSTGRES_URL is set, e.g.:

    FV_TEST_POSTGRES_URL=postgresql+psycopg://forge:secret@127.0.0.1:5432/forgevision pytest -q
"""

import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import _build_engine, get_session_factory

PG_URL = os.environ.get("FV_TEST_POSTGRES_URL")

pytestmark = pytest.mark.skipif(
    not PG_URL, reason="set FV_TEST_POSTGRES_URL to run PostgreSQL integration tests"
)


@pytest.fixture
def postgres_app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from app.main import create_app

    assert PG_URL is not None
    monkeypatch.setenv("FV_DATABASE_URL", PG_URL)
    get_settings.cache_clear()
    _build_engine.cache_clear()
    return TestClient(create_app())


def test_session_executes_queries_on_postgresql(monkeypatch: pytest.MonkeyPatch) -> None:
    assert PG_URL is not None
    monkeypatch.setenv("FV_DATABASE_URL", PG_URL)
    get_settings.cache_clear()
    _build_engine.cache_clear()

    session = get_session_factory()()
    try:
        version_num = session.execute(text("select current_setting('server_version_num')")).scalar_one()
        assert int(version_num) >= 150000  # PostgreSQL 15 or newer
    finally:
        session.close()


def test_readiness_reports_ready_against_postgresql(postgres_app_client: TestClient) -> None:
    response = postgres_app_client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "database": "ok"}


def test_upload_search_and_stats_on_postgresql(
    postgres_app_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """ILIKE with ESCAPE, the task filter and the stats query on the real dialect (SQLite differs)."""
    import io
    import uuid

    from PIL import Image

    from alembic import command
    from alembic.config import Config

    from app.core.config import BACKEND_DIR

    monkeypatch.setenv("FV_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("FV_MODEL_DIR", str(tmp_path / "models"))
    get_settings.cache_clear()
    # The schema comes from the real migrations (a no-op when already at head). create_all() would leave tables
    # without an Alembic stamp, and the CI step that runs `alembic upgrade head` afterwards would then fail.
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    command.upgrade(cfg, "head")

    tag = uuid.uuid4().hex[:8]  # the test database is shared between runs; filter on a unique name
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (90, 90, 90)).save(buf, format="PNG")
    for name in (f"pg_{tag}_a.png", f"pgX{tag}Xb.png"):
        r = postgres_app_client.post("/api/v1/inspections", files={"image": (name, buf.getvalue(), "image/png")})
        assert r.status_code == 201, r.text

    assert postgres_app_client.get("/api/v1/inspections", params={"q": tag.upper()}).json()["total"] == 2
    literal = postgres_app_client.get("/api/v1/inspections", params={"q": f"pg_{tag}"}).json()
    assert [i["image"]["original_filename"] for i in literal["items"]] == [f"pg_{tag}_a.png"]
    assert postgres_app_client.get("/api/v1/inspections", params={"task": "segment", "q": tag}).json()["total"] == 0

    stats = postgres_app_client.get("/api/v1/stats")
    assert stats.status_code == 200
    assert stats.json()["total_inspections"] >= 2
    assert stats.json()["inspections_per_day"][-1]["count"] >= 2
