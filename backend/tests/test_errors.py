from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.errors import AppError, register_error_handlers


def _app_raising(error: AppError) -> FastAPI:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/boom")
    def boom() -> None:
        raise error

    return app


def test_app_error_is_rendered_as_json_envelope() -> None:
    app = _app_raising(AppError("image_unreadable", "The uploaded file is not an image.", 422))

    response = TestClient(app).get("/boom")

    assert response.status_code == 422
    assert response.json() == {
        "error": {"code": "image_unreadable", "message": "The uploaded file is not an image."}
    }


def test_default_status_code_is_400() -> None:
    app = _app_raising(AppError("bad_request", "Missing field."))

    response = TestClient(app).get("/boom")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
