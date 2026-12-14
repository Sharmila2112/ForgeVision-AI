"""Dashboard statistics, computed only from stored inspections, predictions and reports.

Nothing here estimates, samples or fills gaps: an empty database gives zeros and empty lists, and the
interface shows an empty state. Class and anomaly figures use the latest prediction of each task per
inspection, so re-running a task does not double-count an image.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Inspection, ModelVersion, Prediction, Report
from app.schemas.inspections import CountItem, DayCount, StatsOut, TaskTiming

DAYS = 14


def compute_stats(session: Session, today: dt.date | None = None) -> StatsOut:
    total_inspections = session.scalar(select(func.count()).select_from(Inspection)) or 0
    total_reports = session.scalar(select(func.count()).select_from(Report)) or 0
    grounded_reports = session.scalar(select(func.count()).select_from(Report).where(Report.grounded.is_(True))) or 0

    # (inspection_id, task, prediction_id, status, inference_ms, result) ordered so the last one per task wins.
    rows = session.execute(
        select(
            Prediction.inspection_id,
            Prediction.task,
            ModelVersion.status,
            Prediction.inference_ms,
            Prediction.result_json,
        )
        .join(ModelVersion, Prediction.model_version_id == ModelVersion.id)
        .order_by(Prediction.id)
    ).all()

    latest: dict[tuple[int, str], dict] = {}
    by_status: Counter[str] = Counter()
    timing: dict[str, list[float]] = defaultdict(list)
    for inspection_id, task, status, inference_ms, result in rows:
        latest[(inspection_id, task)] = result or {}
        by_status[status] += 1
        timing[task].append(float(inference_ms))

    classes: Counter[str] = Counter()
    flagged = clear = 0
    for (_, task), result in latest.items():
        if task == "classify" and isinstance(result.get("predicted_class"), str):
            classes[result["predicted_class"]] += 1
        elif task == "anomaly" and isinstance(result.get("is_anomalous"), bool):
            if result["is_anomalous"]:
                flagged += 1
            else:
                clear += 1

    today = today or dt.datetime.now(dt.timezone.utc).date()
    start = today - dt.timedelta(days=DAYS - 1)
    per_day: Counter[dt.date] = Counter()
    for (created_at,) in session.execute(
        select(Inspection.created_at).where(
            Inspection.created_at >= dt.datetime.combine(start, dt.time.min, tzinfo=dt.timezone.utc)
        )
    ):
        if created_at.tzinfo is None:  # SQLite returns naive datetimes; the app always stores UTC.
            created_at = created_at.replace(tzinfo=dt.timezone.utc)
        per_day[created_at.astimezone(dt.timezone.utc).date()] += 1

    return StatsOut(
        total_inspections=int(total_inspections),
        total_predictions=len(rows),
        total_reports=int(total_reports),
        grounded_reports=int(grounded_reports),
        inspections_with_results=len({inspection_id for inspection_id, _ in latest}),
        anomaly_flagged=flagged,
        anomaly_clear=clear,
        predicted_classes=[CountItem(key=k, count=v) for k, v in classes.most_common()],
        predictions_by_model_status=[CountItem(key=k, count=v) for k, v in by_status.most_common()],
        task_timings=[
            TaskTiming(task=t, predictions=len(v), mean_inference_ms=round(sum(v) / len(v), 2))
            for t, v in sorted(timing.items())
        ],
        inspections_per_day=[
            DayCount(date=start + dt.timedelta(days=i), count=per_day.get(start + dt.timedelta(days=i), 0))
            for i in range(DAYS)
        ],
    )
