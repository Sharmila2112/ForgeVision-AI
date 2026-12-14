"""Typed application configuration loaded from environment variables.

All settings use the ``FV_`` prefix, e.g. ``FV_DATABASE_URL``. A ``.env`` file in
the backend directory is read when present. Secrets have no real defaults here.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
Environment = Literal["development", "test", "production"]
LLMProviderName = Literal["template", "ollama"]

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FV_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ForgeVision AI"
    environment: Environment = "development"
    log_level: LogLevel = "INFO"

    # SQLite keeps local development working without Docker; Compose sets PostgreSQL.
    database_url: str = Field(default="sqlite:///./forgevision.db")

    cors_origins: str = "http://localhost:3000"

    # Uploaded images and generated artifacts (heatmaps). Never committed.
    storage_dir: Path = Field(default=BACKEND_DIR / "data")
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=25_000_000, gt=0)

    # Trained model directories (metadata.json + model.pt each). Produced by ml/scripts.
    model_dir: Path = Field(default=BACKEND_DIR / "models")

    # Verified quality-control reference documents for retrieval. Only those with a recorded licence.
    knowledge_dir: Path = Field(default=BACKEND_DIR / "knowledge")

    # Reasoning layer. "template" needs no model; "ollama" is optional and falls back to the template.
    llm_provider: LLMProviderName = "template"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:0.8b"
    ollama_timeout_seconds: float = Field(default=20.0, gt=0)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
