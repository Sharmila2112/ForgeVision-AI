"""Shared fixtures. Every test starts with clean settings and engine caches."""

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, get_settings
from app.db import models as _models  # noqa: F401  (registers every table on Base.metadata)
from app.db.base import Base
from app.db.session import _build_engine, get_engine

OPTIONAL_SMOKE_MODELS = ("synthetic-detector-smoke", "synthetic-unet-smoke")

_FV_VARS = (
    "FV_DATABASE_URL",
    "FV_ENVIRONMENT",
    "FV_LOG_LEVEL",
    "FV_CORS_ORIGINS",
    "FV_APP_NAME",
    "FV_STORAGE_DIR",
    "FV_MODEL_DIR",
    "FV_KNOWLEDGE_DIR",
    "FV_LLM_PROVIDER",
    "FV_OLLAMA_BASE_URL",
    "FV_OLLAMA_MODEL",
)


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in _FV_VARS:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    _build_engine.cache_clear()
    yield
    get_settings.cache_clear()
    _build_engine.cache_clear()


@pytest.fixture
def sqlite_url(tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("FV_DATABASE_URL", url)
    get_settings.cache_clear()
    _build_engine.cache_clear()
    return url


@pytest.fixture
def schema(sqlite_url: str) -> str:
    """Create every table on the temporary database (the migration path is tested separately)."""
    Base.metadata.create_all(get_engine())
    return sqlite_url


@pytest.fixture
def isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Storage, empty model and knowledge directories that never touch the repository."""
    dirs = {
        "storage": tmp_path / "storage",
        "models": tmp_path / "models",
        "knowledge": BACKEND_DIR / "knowledge",
    }
    dirs["models"].mkdir()
    monkeypatch.setenv("FV_STORAGE_DIR", str(dirs["storage"]))
    monkeypatch.setenv("FV_MODEL_DIR", str(dirs["models"]))
    monkeypatch.setenv("FV_KNOWLEDGE_DIR", str(dirs["knowledge"]))
    get_settings.cache_clear()
    return dirs


@pytest.fixture
def smoke_models(isolated_dirs: dict[str, Path]) -> dict[str, Path]:
    """Copy the trained synthetic smoke models into the isolated model directory.

    The models are produced by ml/scripts/train_smoke.py and are not committed. Without them this
    fixture skips, so the suite still runs in CI, where the API tests with a model are not required.
    """
    # FV_SMOKE_MODEL_DIR keeps synthetic test artifacts out of backend/models, which the live API serves.
    source = Path(os.environ.get("FV_SMOKE_MODEL_DIR", BACKEND_DIR / "models"))
    names = ["synthetic-cnn-smoke", "synthetic-autoencoder-smoke"]
    if not all((source / name / "model.pt").is_file() for name in names):
        pytest.skip("smoke models not present; run ml/scripts/train_smoke.py to produce them")
    # Detection and segmentation smoke models are optional: their tests skip when they are absent.
    for name in names + [n for n in OPTIONAL_SMOKE_MODELS if (source / n / "model.pt").is_file()]:
        shutil.copytree(source / name, isolated_dirs["models"] / name)
    get_settings.cache_clear()
    return isolated_dirs


@pytest.fixture
def client(sqlite_url: str) -> Iterator[TestClient]:
    # Imported here so settings are read after the fixture sets the environment.
    from app.main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def schema_client(schema: str, isolated_dirs: dict[str, Path]) -> Iterator[TestClient]:
    from app.main import create_app

    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client
