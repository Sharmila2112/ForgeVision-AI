"""Alembic migrations apply, roll back and re-apply on SQLite."""

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from app.core.config import BACKEND_DIR, get_settings

EXPECTED = {"uploaded_images", "inspections", "predictions", "model_versions", "reports", "experiment_records"}


def _config() -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    return cfg


def test_upgrade_downgrade_and_reupgrade(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'migrated.db'}"
    monkeypatch.setenv("FV_DATABASE_URL", url)
    get_settings.cache_clear()
    cfg = _config()

    command.upgrade(cfg, "head")
    tables = set(inspect(create_engine(url)).get_table_names())
    assert EXPECTED <= tables

    command.downgrade(cfg, "base")
    remaining = set(inspect(create_engine(url)).get_table_names()) - {"alembic_version"}
    assert not (EXPECTED & remaining)

    command.upgrade(cfg, "head")
    assert EXPECTED <= set(inspect(create_engine(url)).get_table_names())
