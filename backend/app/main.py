"""FastAPI application factory.

Run locally from the ``backend`` directory:

    uvicorn app.main:app --reload

Interactive API docs are served at /docs.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging

logger = logging.getLogger("forgevision")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Industrial inspection and defect reasoning API. Computer-vision "
            "predictions come from trained models; LLM text only explains them."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    register_error_handlers(app)
    app.include_router(api_router)
    logger.info("application configured", extra={"environment": settings.environment})
    return app


app = create_app()
