"""ORM models: inspections, images, predictions, model versions, reports, experiments.

Every row that describes a model result carries a link to the model version
that produced it, and each model version carries its checkpoint hash, so a
prediction can always be traced to the exact weights that made it.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class UploadedImage(Base):
    __tablename__ = "uploaded_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(50))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    byte_size: Mapped[int] = mapped_column(Integer)
    storage_key: Mapped[str] = mapped_column(String(80), unique=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelVersion(Base):
    """A registered model checkpoint. Identity is the checkpoint hash, so retraining always creates a new version."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("checkpoint_sha256", name="uq_model_versions_checkpoint"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(120))
    task: Mapped[str] = mapped_column(String(40))
    architecture: Mapped[str] = mapped_column(String(60))
    status: Mapped[str] = mapped_column(String(40))  # synthetic_smoke | real_dataset
    dataset_id: Mapped[str] = mapped_column(String(120))
    dataset_version: Mapped[str] = mapped_column(String(40))
    checkpoint_sha256: Mapped[str] = mapped_column(String(64))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    registered_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("uploaded_images.id"))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    image: Mapped[UploadedImage] = relationship(lazy="joined")
    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan", order_by="Prediction.id"
    )
    reports: Mapped[list[Report]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan", order_by="Report.id"
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    task: Mapped[str] = mapped_column(String(40))
    result_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    artifacts_json: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    inference_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    inspection: Mapped[Inspection] = relationship(back_populates="predictions")
    model_version: Mapped[ModelVersion] = relationship(lazy="joined")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(40))  # mock | ollama | fallback
    provider_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    grounded: Mapped[bool] = mapped_column(default=False)
    fallback_reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    inspection: Mapped[Inspection] = relationship(back_populates="reports")


class ExperimentRecord(Base):
    """A training or evaluation run imported from a metadata.json file. Only recorded numbers are stored."""

    __tablename__ = "experiment_records"
    __table_args__ = (UniqueConstraint("checkpoint_sha256", name="uq_experiments_checkpoint"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(120))
    task: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(40))
    dataset_id: Mapped[str] = mapped_column(String(120))
    dataset_version: Mapped[str] = mapped_column(String(40))
    seed: Mapped[int] = mapped_column(Integer)
    checkpoint_sha256: Mapped[str] = mapped_column(String(64))
    training_config_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    imported_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
