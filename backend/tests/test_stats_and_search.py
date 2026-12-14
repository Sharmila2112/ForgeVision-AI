"""Dashboard statistics and inspection search/filtering."""

from __future__ import annotations

import io

from PIL import Image


def _png(shade: int = 120) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (shade, shade, shade)).save(buf, format="PNG")
    return buf.getvalue()


def _upload(client, name: str) -> dict:
    response = client.post("/api/v1/inspections", files={"image": (name, _png(), "image/png")})
    assert response.status_code == 201, response.text
    return response.json()


def test_stats_on_empty_database_are_zero_not_placeholders(schema_client):
    body = schema_client.get("/api/v1/stats").json()
    assert body["total_inspections"] == 0
    assert body["total_predictions"] == 0
    assert body["predicted_classes"] == []
    assert body["task_timings"] == []
    assert len(body["inspections_per_day"]) == 14
    assert all(day["count"] == 0 for day in body["inspections_per_day"])


def test_stats_count_uploads_without_models(schema_client):
    _upload(schema_client, "a.png")
    _upload(schema_client, "b.png")
    body = schema_client.get("/api/v1/stats").json()
    assert body["total_inspections"] == 2
    assert body["inspections_with_results"] == 0
    assert body["inspections_per_day"][-1]["count"] == 2


def test_search_by_filename_and_like_wildcards_are_literal(schema_client):
    _upload(schema_client, "weld_seam_01.png")
    _upload(schema_client, "plate-02.png")
    _upload(schema_client, "weldXseam.png")

    hits = schema_client.get("/api/v1/inspections", params={"q": "WELD"}).json()
    assert hits["total"] == 2
    # "_" must match a literal underscore, not any character.
    literal = schema_client.get("/api/v1/inspections", params={"q": "weld_seam"}).json()
    assert [i["image"]["original_filename"] for i in literal["items"]] == ["weld_seam_01.png"]
    assert schema_client.get("/api/v1/inspections", params={"q": "%"}).json()["total"] == 0
    assert schema_client.get("/api/v1/inspections", params={"q": "' OR 1=1 --"}).json()["total"] == 0


def test_task_filter_rejects_unknown_task(schema_client):
    assert schema_client.get("/api/v1/inspections", params={"task": "bogus"}).status_code == 400
    assert schema_client.get("/api/v1/inspections", params={"task": "classify"}).json()["total"] == 0


def test_summary_and_stats_reflect_stored_predictions(smoke_models, schema_client):
    created = _upload(schema_client, "smoke.png")
    summary = schema_client.get("/api/v1/inspections").json()["items"][0]
    assert summary["id"] == created["id"]
    assert summary["predicted_class"] is not None
    assert 0.0 <= summary["class_confidence"] <= 1.0
    assert isinstance(summary["is_anomalous"], bool)
    assert summary["model_statuses"] == ["synthetic_smoke"]

    assert schema_client.get("/api/v1/inspections", params={"task": "classify"}).json()["total"] == 1
    assert schema_client.get("/api/v1/inspections", params={"task": "detect"}).json()["total"] == 0

    stats = schema_client.get("/api/v1/stats").json()
    assert stats["inspections_with_results"] == 1
    assert stats["predicted_classes"] == [{"key": summary["predicted_class"], "count": 1}]
    assert stats["anomaly_flagged"] + stats["anomaly_clear"] == 1
    assert {t["task"] for t in stats["task_timings"]} == {"classify", "anomaly"}
    assert stats["predictions_by_model_status"] == [{"key": "synthetic_smoke", "count": 2}]
