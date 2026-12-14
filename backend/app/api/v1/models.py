"""Model registry endpoint: which trained models exist, and whether each can serve requests."""

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.inspections import ModelList, ModelOut
from app.services.model_registry import discover_models, ml_dependencies_installed

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelList, summary="Registered models and their availability")
def list_models(settings: Settings = Depends(get_settings)) -> ModelList:
    entries = discover_models(settings)
    return ModelList(
        items=[ModelOut(**entry.public()) for entry in entries],
        ml_dependencies_installed=ml_dependencies_installed(),
        llm_provider=settings.llm_provider,
    )
