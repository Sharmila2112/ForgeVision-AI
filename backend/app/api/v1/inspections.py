"""Inspection endpoints: upload, list, fetch, run a task, read artifacts, generate reports."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import Inspection, Prediction, Report
from app.db.session import get_db
from app.schemas.inspections import (
    InspectionCreated,
    InspectionDetail,
    InspectionList,
    InspectionSummary,
    PredictionOut,
    ReportOut,
    TaskOutcomeOut,
    UnavailableTask,
)
from app.services.inspections import create_inspection, get_inspection, list_inspections, rerun_task
from app.services.model_registry import unavailability_reason
from app.services.predictions import TASK_TO_ML, artifact_path
from app.services.reports import generate_report
from app.services.uploads import stored_path

router = APIRouter(prefix="/inspections", tags=["inspections"])

ML_TO_TASK = {v: k for k, v in TASK_TO_ML.items()}


def _prediction_out(prediction: Prediction, inspection_id: int) -> PredictionOut:
    version = prediction.model_version
    base = f"/api/v1/inspections/{inspection_id}/artifacts"
    return PredictionOut(
        id=prediction.id,
        task=prediction.task,  # type: ignore[arg-type]
        model_name=version.model_name,
        model_status=version.status,
        model_version=version.checkpoint_sha256[:12],
        result=prediction.result_json,
        artifacts={name: f"{base}/{file}" for name, file in prediction.artifacts_json.items()},
        inference_ms=prediction.inference_ms,
        created_at=prediction.created_at,
    )


def _latest_by_task(inspection: Inspection) -> dict[str, Prediction]:
    latest: dict[str, Prediction] = {}
    for prediction in inspection.predictions:
        latest[prediction.task] = prediction
    return latest


def _detail(inspection: Inspection, settings: Settings) -> InspectionDetail:
    latest = _latest_by_task(inspection)
    completed = sorted(latest)
    unavailable = [
        UnavailableTask(task=task, reason=unavailability_reason(settings, TASK_TO_ML[task]))
        for task in ("classify", "anomaly")
        if task not in latest
    ]
    return InspectionDetail(
        id=inspection.id,
        created_at=inspection.created_at,
        image=inspection.image,  # type: ignore[arg-type]
        completed_tasks=completed,
        predictions=[_prediction_out(p, inspection.id) for p in inspection.predictions],
        unavailable_tasks=unavailable,
        report_count=len(inspection.reports),
    )


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _summary(inspection: Inspection) -> InspectionSummary:
    latest = _latest_by_task(inspection)
    cls = latest["classify"].result_json if "classify" in latest else {}
    ano = latest["anomaly"].result_json if "anomaly" in latest else {}
    det = latest["detect"].result_json if "detect" in latest else None
    seg = latest["segment"].result_json if "segment" in latest else {}
    return InspectionSummary(
        id=inspection.id,
        created_at=inspection.created_at,
        image=inspection.image,  # type: ignore[arg-type]
        completed_tasks=sorted(latest),
        predicted_class=cls.get("predicted_class") if isinstance(cls.get("predicted_class"), str) else None,
        class_confidence=_num(cls.get("confidence")),
        is_anomalous=ano.get("is_anomalous") if isinstance(ano.get("is_anomalous"), bool) else None,
        anomaly_score=_num(ano.get("anomaly_score")),
        detection_count=len(det.get("detections", [])) if isinstance(det, dict) else None,
        defect_pixel_fraction=_num(seg.get("defect_pixel_fraction")),
        model_statuses=sorted({p.model_version.status for p in latest.values()}),
        report_count=len(inspection.reports),
    )


def _report_out(report: Report) -> ReportOut:
    return ReportOut(
        id=report.id,
        inspection_id=report.inspection_id,
        provider=report.provider,
        provider_model=report.provider_model,
        text=report.text,
        grounded=report.grounded,
        fallback_reason=report.fallback_reason,
        citations=report.citations_json,
        evidence=report.evidence_json,
        created_at=report.created_at,
    )


@router.post("", status_code=201, response_model=InspectionCreated, summary="Upload an image and run available models")
def create(
    image: UploadFile = File(..., description="PNG or JPEG image"),
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> InspectionCreated:
    raw = image.file.read(settings.max_upload_bytes + 1)  # never read more than the limit
    created = create_inspection(session, settings, raw, image.filename)
    inspection = get_inspection(session, created.inspection.id)
    detail = _detail(inspection, settings)
    return InspectionCreated(
        **detail.model_dump(),
        task_outcomes=[TaskOutcomeOut(task=o.task, status=o.status, reason=o.reason) for o in created.outcomes],  # type: ignore[arg-type]
    )


@router.get("", response_model=InspectionList, summary="List inspections, newest first")
def list_all(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    q: str | None = Query(None, max_length=100, description="Case-insensitive match on the original filename"),
    task: str | None = Query(None, description="Only inspections with a prediction for this task"),
    session: Session = Depends(get_db),
) -> InspectionList:
    if task is not None and task not in TASK_TO_ML:
        raise AppError("unknown_task", "Task must be one of: classify, anomaly, detect, segment.", status_code=400)
    rows, total = list_inspections(session, limit=limit, offset=offset, q=q or None, task=task)
    return InspectionList(items=[_summary(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/{inspection_id}", response_model=InspectionDetail, summary="Fetch one inspection with its predictions")
def get_one(
    inspection_id: int,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> InspectionDetail:
    return _detail(get_inspection(session, inspection_id), settings)


@router.get("/{inspection_id}/image", summary="Original uploaded image, byte for byte")
def get_image(
    inspection_id: int,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    inspection = get_inspection(session, inspection_id)
    path = stored_path(settings, inspection.image)
    if not path.is_file():
        raise AppError("image_missing", "The stored image file is missing.", status_code=404)
    return FileResponse(path, media_type=inspection.image.content_type)


@router.get("/{inspection_id}/artifacts/{name}", summary="Explanation artifact (Grad-CAM or anomaly heatmap)")
def get_artifact(
    inspection_id: int,
    name: str,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    get_inspection(session, inspection_id)  # 404 if the inspection does not exist
    return FileResponse(artifact_path(settings, inspection_id, name), media_type="image/png")


@router.post(
    "/{inspection_id}/predictions/{task}",
    response_model=PredictionOut,
    summary="Run one task (classify, anomaly, detect or segment) on a stored inspection",
)
def run_prediction(
    inspection_id: int,
    task: str,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> PredictionOut:
    if task not in TASK_TO_ML:
        raise AppError("unknown_task", "Task must be one of: classify, anomaly, detect, segment.", status_code=400)
    outcome = rerun_task(session, settings, inspection_id, task)
    if outcome.status != "completed" or outcome.prediction is None:
        raise AppError(
            "model_unavailable" if outcome.status == "unavailable" else "inference_failed",
            outcome.reason or "The task could not be completed.",
            status_code=503 if outcome.status == "unavailable" else 500,
        )
    session.refresh(outcome.prediction)
    return _prediction_out(outcome.prediction, inspection_id)


@router.post("/{inspection_id}/report", status_code=201, response_model=ReportOut, summary="Generate an inspection report")
def create_report(
    inspection_id: int,
    session: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ReportOut:
    report = generate_report(session, settings, inspection_id)
    return _report_out(report)


@router.get("/{inspection_id}/reports", response_model=list[ReportOut], summary="Reports generated for an inspection")
def list_reports(inspection_id: int, session: Session = Depends(get_db)) -> list[ReportOut]:
    get_inspection(session, inspection_id)
    rows = session.scalars(select(Report).where(Report.inspection_id == inspection_id).order_by(Report.id.desc())).all()
    return [_report_out(r) for r in rows]
