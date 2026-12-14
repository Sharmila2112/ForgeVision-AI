"""Imported training runs and their recorded metrics."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ExperimentRecord
from app.db.session import get_db

router = APIRouter(prefix="/experiments", tags=["experiments"])


class ExperimentOut(BaseModel):
    id: int
    model_name: str
    task: str
    status: str = Field(description="synthetic_smoke or real_dataset")
    dataset_id: str
    dataset_version: str
    seed: int
    checkpoint_sha256: str
    training_config: dict
    metrics: dict


@router.get("", response_model=list[ExperimentOut], summary="Imported training runs, newest first")
def list_experiments(session: Session = Depends(get_db)) -> list[ExperimentOut]:
    rows = session.scalars(select(ExperimentRecord).order_by(ExperimentRecord.id.desc())).all()
    return [
        ExperimentOut(
            id=r.id,
            model_name=r.model_name,
            task=r.task,
            status=r.status,
            dataset_id=r.dataset_id,
            dataset_version=r.dataset_version,
            seed=r.seed,
            checkpoint_sha256=r.checkpoint_sha256,
            training_config=r.training_config_json,
            metrics=r.metrics_json,
        )
        for r in rows
    ]
