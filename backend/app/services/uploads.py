"""Image upload validation and storage.

Checks, in order: size, emptiness, file signature (not the file extension),
pixel budget (before decoding), minimum size, and full decodability. The file is
stored byte-for-byte under a random name; the user's filename is kept only as
metadata and never used as a path.
"""

from __future__ import annotations

import hashlib
import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.db.models import UploadedImage

MIN_DIMENSION = 16
_SIGNATURES: dict[str, tuple[bytes, str, str]] = {
    "PNG": (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    "JPEG": (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
}
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class StoredImage:
    row: UploadedImage
    path: Path


def sanitize_filename(name: str | None) -> str:
    """Keep only the final path component and strip control characters. Never used for storage."""
    if not name:
        return "upload"
    base = Path(name.replace("\\", "/")).name
    base = _CONTROL_CHARS.sub("", base).strip()
    return (base or "upload")[:255]


def image_storage_dir(settings: Settings) -> Path:
    return settings.storage_dir / "uploads"


def artifact_dir(settings: Settings, inspection_id: int) -> Path:
    return settings.storage_dir / "artifacts" / str(inspection_id)


def validate_image_bytes(raw: bytes, settings: Settings) -> tuple[str, str, int, int]:
    """Return (format, content_type, width, height) or raise AppError. Pure function: no I/O."""
    if len(raw) > settings.max_upload_bytes:
        raise AppError(
            "file_too_large",
            f"Upload exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
            status_code=413,
        )
    if not raw:
        raise AppError("empty_file", "The uploaded file is empty.", status_code=422)

    detected = next((fmt for fmt, (sig, _, _) in _SIGNATURES.items() if raw.startswith(sig)), None)
    if detected is None:
        raise AppError(
            "unsupported_media_type",
            "Only PNG and JPEG images are accepted.",
            status_code=415,
        )

    try:
        probe = Image.open(io.BytesIO(raw))
    except (UnidentifiedImageError, OSError) as exc:
        raise AppError("image_unreadable", "The file could not be read as an image.", status_code=422) from exc

    width, height = probe.size
    if width * height > settings.max_image_pixels:
        raise AppError(
            "image_too_large",
            f"Image has {width * height:,} pixels; the limit is {settings.max_image_pixels:,}.",
            status_code=422,
        )
    if min(width, height) < MIN_DIMENSION:
        raise AppError("image_too_small", f"Images must be at least {MIN_DIMENSION} px on each side.", status_code=422)

    try:
        with Image.open(io.BytesIO(raw)) as full:
            full.verify()  # detects truncation and corruption without a full decode
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise AppError("image_unreadable", "The image is corrupted or truncated.", status_code=422) from exc

    _, content_type, _ = _SIGNATURES[detected]
    return detected, content_type, width, height


def store_upload(session: Session, settings: Settings, raw: bytes, filename: str | None) -> StoredImage:
    fmt, content_type, width, height = validate_image_bytes(raw, settings)
    _, _, suffix = _SIGNATURES[fmt]

    storage_key = f"{uuid.uuid4().hex}{suffix}"
    directory = image_storage_dir(settings)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / storage_key
    path.write_bytes(raw)

    row = UploadedImage(
        sha256=hashlib.sha256(raw).hexdigest(),
        original_filename=sanitize_filename(filename),
        content_type=content_type,
        width=width,
        height=height,
        byte_size=len(raw),
        storage_key=storage_key,
    )
    session.add(row)
    session.flush()
    return StoredImage(row=row, path=path)


def stored_path(settings: Settings, row: UploadedImage) -> Path:
    return image_storage_dir(settings) / row.storage_key
