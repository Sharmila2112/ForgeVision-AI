"""Report orchestration: missing evidence, LLM success, and every fallback path."""

import io

import httpx
import pytest
from PIL import Image
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models import Report
from app.db.session import get_session_factory
from app.reasoning.providers import OllamaProvider
from app.services import reports as reports_service
from app.services.inspections import create_inspection

MODEL = "qwen3.5:0.8b"


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 90, 90)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def inspection_id(schema, isolated_dirs):
    settings = get_settings()
    with get_session_factory()() as session:
        created = create_inspection(session, settings, _png(), "part.png", tasks=("classify",))
        return created.inspection.id


def _evidence(inspection_id: int) -> dict:
    return {
        "inspection_id": inspection_id,
        "image": {"width": 64, "height": 48},
        "findings": [
            {
                "task": "classify",
                "model": {"model_name": "m", "version": "514c5c6daef9", "status": "synthetic_smoke", "dataset_id": "d"},
                "predicted_class": "scratch",
                "confidence": 0.74,
            }
        ],
        "unavailable_tasks": [{"task": "anomaly", "reason": "no model"}],
    }


def _ollama(generate_text: str | None = None, unreachable: bool = False) -> OllamaProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        if unreachable:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})
        return httpx.Response(200, json={"response": generate_text})

    return OllamaProvider(base_url="http://ollama.test", model=MODEL, timeout_seconds=2.0, transport=httpx.MockTransport(handler))


def _run(monkeypatch, inspection_id: int, provider, evidence: dict | None = None):
    monkeypatch.setattr(reports_service, "build_provider", lambda *a, **k: provider)
    if evidence is not None:
        monkeypatch.setattr(reports_service, "build_evidence", lambda settings, inspection: evidence)
    with get_session_factory()() as session:
        return reports_service.generate_report(session, get_settings(), inspection_id)


def test_no_predictions_means_no_llm_call_and_insufficient_evidence(monkeypatch, inspection_id):
    calls = []

    class Spy(OllamaProvider):
        def generate(self, system, user):  # pragma: no cover - must not run
            calls.append(user)
            return "should never be used"

    spy = Spy(base_url="http://x", model=MODEL)
    report = _run(monkeypatch, inspection_id, spy)
    assert calls == []
    assert report.provider == "template"
    assert "Insufficient evidence" in report.text
    assert report.grounded is True
    assert report.fallback_reason


def test_grounded_llm_text_is_used_when_available(monkeypatch, inspection_id):
    text = "The classifier predicted scratch with confidence 0.74. A visual check is recommended."
    report = _run(monkeypatch, inspection_id, _ollama(text), _evidence(inspection_id))
    assert report.provider == "ollama"
    assert report.provider_model == MODEL
    assert report.grounded is True
    assert report.fallback_reason is None


def test_invented_number_falls_back_to_template(monkeypatch, inspection_id):
    text = "The classifier is 99.5 percent certain it is a scratch."
    report = _run(monkeypatch, inspection_id, _ollama(text), _evidence(inspection_id))
    assert report.provider == "template"
    assert report.fallback_reason.startswith("generated text failed grounding")
    assert "99.5" not in report.text
    assert report.grounded is True


def test_invented_citation_falls_back_to_template(monkeypatch, inspection_id):
    text = "The classifier predicted scratch with confidence 0.74 [S42]."
    report = _run(monkeypatch, inspection_id, _ollama(text), _evidence(inspection_id))
    assert report.provider == "template"
    assert "[S42]" not in report.text


def test_unreachable_llm_falls_back_without_error(monkeypatch, inspection_id):
    report = _run(monkeypatch, inspection_id, _ollama(unreachable=True), _evidence(inspection_id))
    assert report.provider == "template"
    assert report.fallback_reason


def test_report_is_persisted_with_provenance(monkeypatch, inspection_id):
    report = _run(monkeypatch, inspection_id, _ollama(unreachable=True), _evidence(inspection_id))
    with get_session_factory()() as session:
        stored = session.scalars(select(Report).where(Report.id == report.id)).one()
        assert stored.inspection_id == inspection_id
        assert stored.evidence_json["findings"][0]["predicted_class"] == "scratch"
