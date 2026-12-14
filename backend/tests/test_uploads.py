"""Upload validation: every rejection path, with a valid image accepted."""

import io

import pytest
from PIL import Image

from app.core.config import get_settings
from app.core.errors import AppError
from app.services.uploads import validate_image_bytes


def _png(width: int = 64, height: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buf, "PNG")
    return buf.getvalue()


def _settings(monkeypatch, **env: str):
    for key, value in env.items():
        monkeypatch.setenv(f"FV_{key}", value)
    get_settings.cache_clear()
    return get_settings()


def _code(raw: bytes, settings) -> str:
    with pytest.raises(AppError) as info:
        validate_image_bytes(raw, settings)
    return info.value.code


def test_valid_png_is_accepted(monkeypatch):
    fmt, content_type, width, height = validate_image_bytes(_png(), _settings(monkeypatch))
    assert (fmt, content_type, width, height) == ("PNG", "image/png", 64, 48)


def test_empty_file(monkeypatch):
    assert _code(b"", _settings(monkeypatch)) == "empty_file"


def test_oversized_file(monkeypatch):
    settings = _settings(monkeypatch, MAX_UPLOAD_BYTES="100")
    assert _code(_png(), settings) == "file_too_large"


def test_wrong_signature(monkeypatch):
    assert _code(b"GIF89a" + b"0" * 64, _settings(monkeypatch)) == "unsupported_media_type"


def test_truncated_png_is_unreadable(monkeypatch):
    truncated = _png()[:40]
    assert _code(truncated, _settings(monkeypatch)) == "image_unreadable"


def test_too_small_image(monkeypatch):
    assert _code(_png(8, 8), _settings(monkeypatch)) == "image_too_small"


def test_pixel_budget(monkeypatch):
    settings = _settings(monkeypatch, MAX_IMAGE_PIXELS="1000")
    assert _code(_png(64, 48), settings) == "image_too_large"
