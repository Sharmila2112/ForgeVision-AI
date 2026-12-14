"""Aggregate statistics for the dashboard, computed from stored records only."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.inspections import StatsOut
from app.services.stats import compute_stats

router = APIRouter(prefix="/stats", tags=["stats"])


@router.get("", response_model=StatsOut, summary="Inspection statistics from stored records")
def stats(session: Session = Depends(get_db)) -> StatsOut:
    return compute_stats(session)
