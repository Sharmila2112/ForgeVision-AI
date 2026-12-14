from fastapi import APIRouter

from app.api.v1 import experiments, health, inspections, models, stats

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(inspections.router)
api_router.include_router(models.router)
api_router.include_router(experiments.router)
api_router.include_router(stats.router)
