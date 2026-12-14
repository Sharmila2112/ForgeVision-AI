import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_defaults_are_local_development_safe() -> None:
    settings = Settings(_env_file=None)

    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.database_url.startswith("sqlite")
    assert settings.cors_origin_list == ["http://localhost:3000"]


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FV_ENVIRONMENT", "production")
    monkeypatch.setenv("FV_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("FV_CORS_ORIGINS", "https://a.example, https://b.example ,")

    settings = Settings(_env_file=None)

    assert settings.environment == "production"
    assert settings.log_level == "WARNING"
    assert settings.cors_origin_list == ["https://a.example", "https://b.example"]


def test_invalid_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FV_ENVIRONMENT", "staging-ish")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_log_level_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FV_LOG_LEVEL", "VERBOSE")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
