"""Inspection lifecycle: create (upload + run available models), list and fetch."""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.errors import AppError
from app.db.models import Inspection, Prediction, UploadedImage
from app.services.predictions import TaskOutcome, run_task
from app.services.uploads import store_upload

DEFAULT_TASKS = ("classify", "anomaly")


@dataclass
class CreatedInspection:
    inspection: Inspection
    outcomes: list[TaskOutcome] = field(default_factory=list)


def create_inspection(
    session: Session,
    settings: Settings,
    raw: bytes,
    filename: str | None,
    tasks: tuple[str, ...] = DEFAULT_TASKS,
) -> CreatedInspection:
    stored = store_upload(session, settings, raw, filename)
    inspection = Inspection(image_id=stored.row.id, image=stored.row)
    session.add(inspection)
    session.flush()

    outcomes = [run_task(session, settings, inspection, task) for task in tasks]
    session.commit()
    session.refresh(inspection)
    return CreatedInspection(inspection=inspection, outcomes=outcomes)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_inspections(
    session: Session, limit: int, offset: int, q: str | None = None, task: str | None = None
) -> tuple[list[Inspection], int]:
    """Newest first. ``q`` matches the original filename (case-insensitive); ``task`` keeps inspections
    that have at least one prediction for that task. Values are bound parameters, never SQL text."""
    stmt = select(Inspection)
    if q:
        stmt = stmt.join(UploadedImage, Inspection.image_id == UploadedImage.id).where(
            UploadedImage.original_filename.ilike(f"%{_escape_like(q)}%", escape="\\")
        )
    if task:
        stmt = stmt.where(Inspection.predictions.any(Prediction.task == task))
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = session.scalars(
        stmt.options(selectinload(Inspection.predictions), selectinload(Inspection.reports))
        .order_by(Inspection.id.desc())
        .limit(limit)
        .offset(offset)
    ).unique().all()
    return list(rows), int(total)


def get_inspection(session: Session, inspection_id: int) -> Inspection:
    inspection = session.get(Inspection, inspection_id)
    if inspection is None:
        raise AppError("inspection_not_found", f"Inspection {inspection_id} does not exist.", status_code=404)
    return inspection


def rerun_task(session: Session, settings: Settings, inspection_id: int, task: str) -> TaskOutcome:
    inspection = get_inspection(session, inspection_id)
    outcome = run_task(session, settings, inspection, task)
    session.commit()
    return outcome
