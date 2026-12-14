"""Application error type and the JSON error envelope used by every endpoint.

Clients always receive ``{"error": {"code": ..., "message": ...}}``. Unexpected
exceptions are logged with their traceback on the server and reported to the
client only as a generic ``internal_error``, so no internal detail leaks out.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("forgevision.errors")


class AppError(Exception):
    """An error the API can describe to the client.

    ``code`` is a stable machine-readable identifier; ``message`` is safe to show
    users and must never contain secrets, paths or stack traces.
    """

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=error_body(exc.code, exc.message))

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled exception",
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={"path": request.url.path, "method": request.method},
        )
        return JSONResponse(
            status_code=500,
            content=error_body("internal_error", "An unexpected error occurred. The details were logged."),
        )
