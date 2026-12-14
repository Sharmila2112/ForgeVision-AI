"""Liveness and readiness endpoints.

- ``GET /api/v1/health``        liveness: the process is up.
- ``GET /api/v1/health/ready``  readiness: the process can reach its database.
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import __version__
from app.core.config import get_settings
from app.db.session import database_is_reachable

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", summary="Liveness check")
def liveness() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": __version__,
        "environment": settings.environment,
    }


@router.get("/ready", summary="Readiness check (database reachable)")
def readiness() -> JSONResponse:
    db_ok = database_is_reachable()
    body = {"status": "ready" if db_ok else "unavailable", "database": "ok" if db_ok else "unreachable"}
    return JSONResponse(status_code=200 if db_ok else 503, content=body)
