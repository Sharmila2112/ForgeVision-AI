"""Response models for inspections, predictions and reports."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ImageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    content_type: str
    width: int
    height: int
    byte_size: int
    sha256: str


class PredictionOut(BaseModel):
    id: int
    task: Literal["classify", "anomaly", "detect", "segment"]
    model_name: str
    model_status: str = Field(description="synthetic_smoke or real_dataset; synthetic results are not benchmarks")
    model_version: str = Field(description="first 12 characters of the checkpoint SHA-256")
    result: dict[str, Any]
    artifacts: dict[str, str] = Field(description="artifact name -> URL path under this inspection")
    inference_ms: float
    created_at: dt.datetime


class UnavailableTask(BaseModel):
    task: str
    reason: str


class TaskOutcomeOut(BaseModel):
    task: str
    status: Literal["completed", "unavailable", "failed"]
    reason: str | None = None


class InspectionSummary(BaseModel):
    id: int
    created_at: dt.datetime
    image: ImageOut
    completed_tasks: list[str]
    # Copied from the latest stored prediction of each task. None when that task has not run.
    predicted_class: str | None = None
    class_confidence: float | None = None
    is_anomalous: bool | None = None
    anomaly_score: float | None = None
    detection_count: int | None = None
    defect_pixel_fraction: float | None = None
    model_statuses: list[str] = []
    report_count: int = 0


class InspectionDetail(InspectionSummary):
    predictions: list[PredictionOut]
    unavailable_tasks: list[UnavailableTask]
    report_count: int


class InspectionCreated(InspectionDetail):
    task_outcomes: list[TaskOutcomeOut]


class InspectionList(BaseModel):
    items: list[InspectionSummary]
    total: int
    limit: int
    offset: int


class ReportOut(BaseModel):
    id: int
    inspection_id: int
    provider: str
    provider_model: str | None
    text: str
    grounded: bool = Field(description="True when the text passed the automated grounding checks")
    fallback_reason: str | None
    citations: list[dict[str, Any]]
    evidence: dict[str, Any]
    created_at: dt.datetime


class ModelOut(BaseModel):
    directory: str
    model_name: str
    task: str
    architecture: str
    status: str
    dataset_id: str
    dataset_version: str
    checkpoint_sha256: str
    available: bool
    unavailable_reason: str | None
    class_names: list[str] = []
    image_size: int | None = None
    created_at: str | None = None
    framework_version: str | None = None
    license: str | None = None
    split_sizes: dict[str, int] | None = None
    test_metrics: dict[str, Any] | None = None


class ModelList(BaseModel):
    items: list[ModelOut]
    ml_dependencies_installed: bool
    llm_provider: str


class CountItem(BaseModel):
    key: str
    count: int


class TaskTiming(BaseModel):
    task: str
    predictions: int
    mean_inference_ms: float


class DayCount(BaseModel):
    date: dt.date
    count: int


class StatsOut(BaseModel):
    """Aggregates computed from stored rows only. Empty lists mean no data yet, never placeholder values."""

    total_inspections: int
    total_predictions: int
    total_reports: int
    grounded_reports: int
    inspections_with_results: int
    anomaly_flagged: int
    anomaly_clear: int
    predicted_classes: list[CountItem]
    predictions_by_model_status: list[CountItem]
    task_timings: list[TaskTiming]
    inspections_per_day: list[DayCount]
