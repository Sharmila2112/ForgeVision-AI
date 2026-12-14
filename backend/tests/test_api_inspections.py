"""HTTP behaviour of the inspection and model endpoints."""

import io

from PIL import Image


def _png(width: int = 64, height: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (120, 120, 120)).save(buf, "PNG")
    return buf.getvalue()


def _upload(client, raw: bytes, name: str = "part.png"):
    return client.post("/api/v1/inspections", files={"image": (name, raw, "image/png")})


def test_upload_without_models_is_stored_and_marked_unavailable(schema_client):
    response = _upload(schema_client, _png())
    assert response.status_code == 201
    body = response.json()
    assert body["completed_tasks"] == []
    assert {t["task"] for t in body["unavailable_tasks"]} == {"classify", "anomaly"}
    assert all(t["reason"] for t in body["unavailable_tasks"])
    assert {o["status"] for o in body["task_outcomes"]} == {"unavailable"}


def test_stored_image_is_returned_byte_for_byte(schema_client):
    raw = _png()
    inspection_id = _upload(schema_client, raw).json()["id"]
    response = schema_client.get(f"/api/v1/inspections/{inspection_id}/image")
    assert response.status_code == 200
    assert response.content == raw


def test_report_without_evidence_states_insufficient_evidence(schema_client):
    inspection_id = _upload(schema_client, _png()).json()["id"]
    response = schema_client.post(f"/api/v1/inspections/{inspection_id}/report")
    assert response.status_code == 201
    body = response.json()
    assert body["provider"] == "template"
    assert "Insufficient evidence" in body["text"]
    assert body["grounded"] is True
    assert body["citations"] == [] or all(c["source_id"].startswith("S") for c in body["citations"])


def test_rejects_non_image_with_envelope(schema_client):
    response = schema_client.post("/api/v1/inspections", files={"image": ("x.png", b"hello", "image/png")})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_unknown_inspection_is_404(schema_client):
    response = schema_client.get("/api/v1/inspections/9999")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "inspection_not_found"


def test_list_is_paginated_newest_first(schema_client):
    for _ in range(3):
        _upload(schema_client, _png())
    body = schema_client.get("/api/v1/inspections", params={"limit": 2}).json()
    assert body["total"] == 3
    assert len(body["items"]) == 2
    assert body["items"][0]["id"] > body["items"][1]["id"]


def test_invalid_limit_is_rejected(schema_client):
    assert schema_client.get("/api/v1/inspections", params={"limit": 0}).status_code == 422


def test_unknown_task_is_rejected(schema_client):
    inspection_id = _upload(schema_client, _png()).json()["id"]
    response = schema_client.post(f"/api/v1/inspections/{inspection_id}/predictions/bogus")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unknown_task"


def test_models_endpoint_lists_nothing_when_no_models(schema_client):
    body = schema_client.get("/api/v1/models").json()
    assert body["items"] == []
    assert "llm_provider" in body


def test_artifact_name_traversal_is_refused(schema_client):
    inspection_id = _upload(schema_client, _png()).json()["id"]
    response = schema_client.get(f"/api/v1/inspections/{inspection_id}/artifacts/..%2Fsecret")
    assert response.status_code in (400, 404)


def test_end_to_end_with_smoke_models(smoke_models, schema_client):
    body = _upload(schema_client, _png()).json()
    assert sorted(body["completed_tasks"]) == ["anomaly", "classify"]
    for prediction in body["predictions"]:
        assert prediction["model_status"] == "synthetic_smoke"
    gradcam = schema_client.get(f"/api/v1/inspections/{body['id']}/artifacts/gradcam.png")
    assert gradcam.status_code == 200
    assert gradcam.headers["content-type"] == "image/png"
    report = schema_client.post(f"/api/v1/inspections/{body['id']}/report").json()
    assert report["grounded"] is True
    assert report["evidence"]["findings"]


def test_missing_ml_dependencies_do_not_crash_the_api(smoke_models, schema_client, monkeypatch):
    """The API must stay up and explain the gap when torch or forgevision_ml is not installed."""
    import app.api.v1.models as models_api
    from app.services import model_registry

    monkeypatch.setattr(model_registry, "ml_dependencies_installed", lambda: False)
    monkeypatch.setattr(models_api, "ml_dependencies_installed", lambda: False)
    listing = schema_client.get("/api/v1/models")
    assert listing.status_code == 200
    assert listing.json()["ml_dependencies_installed"] is False
    assert all(item["available"] is False for item in listing.json()["items"])

    response = _upload(schema_client, _png())
    assert response.status_code == 201
    body = response.json()
    assert body["completed_tasks"] == []
    assert all("ML dependencies" in t["reason"] for t in body["unavailable_tasks"])
