"""Detection and segmentation in the backend: report wording stays grounded, and the API runs both tasks."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app.core.config import BACKEND_DIR
from app.reasoning.grounding import check_grounding
from app.reasoning.template import build_template_report

MODEL = {"model_name": "synthetic-detector-smoke", "version": "0123456789ab", "status": "synthetic_smoke", "dataset_id": "synthetic"}
EVIDENCE = {
    "inspection_id": 3,
    "image": {"width": 200, "height": 150},
    "findings": [
        {
            "task": "detect",
            "model": MODEL,
            "detection_count": 2,
            "detections_by_class": {"crack": 1, "scratch": 1},
            "score_threshold": 0.5,
        },
        {
            "task": "segment",
            "model": {**MODEL, "model_name": "synthetic-unet-smoke"},
            "defect_pixel_count": 300,
            "defect_pixel_fraction": 0.01,
            "mask_threshold": 0.5,
        },
    ],
    "unavailable_tasks": [],
}


def test_template_report_states_detection_and_segmentation_grounded():
    text = build_template_report(EVIDENCE, {})
    assert "returned 2 box(es)" in text
    assert "crack: 1, scratch: 1" in text
    assert "marked 300 pixels (1.0% of the image)" in text
    result = check_grounding(text, EVIDENCE, set())
    assert result.ok, result.violations


def test_template_report_warns_when_models_are_not_real_dataset_trained():
    text = build_template_report(EVIDENCE, {})
    assert text.splitlines()[1].startswith("WARNING: not trained on real industrial data: synthetic-detector-smoke")
    assert check_grounding(text, EVIDENCE, set()).ok
    real = {**EVIDENCE, "findings": [{**f, "model": {**MODEL, "status": "real_dataset"}} for f in EVIDENCE["findings"]]}
    assert "WARNING" not in build_template_report(real, {})


def test_template_report_rejects_invented_detection_count():
    text = build_template_report(EVIDENCE, {}).replace("returned 2 box(es)", "returned 7 box(es)")
    assert not check_grounding(text, EVIDENCE, set()).ok


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (110, 110, 110)).save(buf, format="PNG")
    return buf.getvalue()


def test_detect_and_segment_run_through_the_api(smoke_models, schema_client):
    from app.services.model_registry import discover_models
    from app.core.config import get_settings

    available = {e.task for e in discover_models(get_settings()) if e.available}
    if "detection" not in available or "segmentation" not in available:
        pytest.skip("detection and segmentation smoke models are not present")

    upload = schema_client.post("/api/v1/inspections", files={"image": ("part.png", _png(), "image/png")})
    assert upload.status_code in (200, 201), upload.text
    inspection_id = upload.json()["id"]

    for task, artifact in (("detect", "detections.png"), ("segment", "defect_mask.png")):
        response = schema_client.post(f"/api/v1/inspections/{inspection_id}/predictions/{task}")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["task"] == task
        assert body["model_status"] == "synthetic_smoke"
        assert any(url.endswith(artifact) for url in body["artifacts"].values())
        fetched = schema_client.get(f"/api/v1/inspections/{inspection_id}/artifacts/{artifact}")
        assert fetched.status_code == 200
        assert fetched.headers["content-type"] == "image/png"
