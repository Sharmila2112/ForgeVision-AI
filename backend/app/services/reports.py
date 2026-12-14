"""Inspection reports: evidence assembly, retrieval, optional LLM text, grounding, and fallback.

Order of decisions for every report:
1. Evidence is built only from stored predictions. Missing tasks are listed, not guessed.
2. With no evidence, no language model is called. The template states that evidence is insufficient.
3. With evidence and a configured LLM, the LLM writes text from the evidence and excerpts.
4. The text must pass the grounding check. Otherwise the template report is used instead.
5. The stored report records which path produced it and why.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Inspection, Report
from app.rag.corpus import ScoredPassage, load_corpus, retrieve
from app.reasoning.grounding import check_grounding
from app.reasoning.prompts import SYSTEM_PROMPT, build_user_prompt
from app.reasoning.providers import OllamaProvider, ProviderUnavailable, TemplateProvider, build_provider
from app.reasoning.template import build_template_report
from app.services.inspections import get_inspection
from app.services.model_registry import unavailability_reason

logger = logging.getLogger("forgevision.reports")

TASK_TO_ML = {
    "classify": "classification",
    "anomaly": "anomaly_detection",
    "detect": "detection",
    "segment": "segmentation",
}


def build_evidence(settings: Settings, inspection: Inspection) -> dict[str, Any]:
    latest: dict[str, Any] = {}
    for prediction in inspection.predictions:
        latest[prediction.task] = prediction  # predictions are ordered by id; later rows win

    findings: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    for task in ("classify", "anomaly"):
        prediction = latest.get(task)
        if prediction is None:
            unavailable.append({"task": task, "reason": unavailability_reason(settings, TASK_TO_ML[task])})
            continue
        version = prediction.model_version
        model = {
            "model_name": version.model_name,
            "version": version.checkpoint_sha256[:12],
            "status": version.status,
            "dataset_id": version.dataset_id,
        }
        result = prediction.result_json
        if task == "classify":
            findings.append(
                {
                    "task": "classify",
                    "model": model,
                    "predicted_class": result["predicted_class"],
                    "confidence": float(result["confidence"]),
                }
            )
        else:
            findings.append(
                {
                    "task": "anomaly",
                    "model": model,
                    "anomaly_score": float(result["anomaly_score"]),
                    "threshold": float(result["threshold"]),
                    "is_anomalous": bool(result["is_anomalous"]),
                }
            )

    # Detection and segmentation are reported when they have been run on this inspection.
    for task in ("detect", "segment"):
        prediction = latest.get(task)
        if prediction is None:
            continue
        version = prediction.model_version
        model = {
            "model_name": version.model_name,
            "version": version.checkpoint_sha256[:12],
            "status": version.status,
            "dataset_id": version.dataset_id,
        }
        result = prediction.result_json
        if task == "detect":
            counts: dict[str, int] = {}
            for det in result["detections"]:
                counts[det["label"]] = counts.get(det["label"], 0) + 1
            findings.append(
                {
                    "task": "detect",
                    "model": model,
                    "detection_count": len(result["detections"]),
                    "detections_by_class": counts,
                    "score_threshold": float(result["score_threshold"]),
                }
            )
        else:
            findings.append(
                {
                    "task": "segment",
                    "model": model,
                    "defect_pixel_count": int(result["defect_pixel_count"]),
                    "defect_pixel_fraction": float(result["defect_pixel_fraction"]),
                    "mask_threshold": float(result["mask_threshold"]),
                }
            )

    return {
        "inspection_id": inspection.id,
        "image": {"width": inspection.image.width, "height": inspection.image.height},
        "findings": findings,
        "unavailable_tasks": unavailable,
    }


def _retrieval_query(evidence: dict[str, Any]) -> str:
    terms = ["surface inspection defect"]
    for finding in evidence["findings"]:
        if finding["task"] == "classify":
            terms.append(finding["predicted_class"].replace("_", " "))
        elif finding["task"] == "anomaly":
            terms.append("anomaly review" if finding["is_anomalous"] else "anomaly score threshold")
        elif finding["task"] == "detect":
            terms.append("object detection bounding box")
        elif finding["task"] == "segment":
            terms.append("defect segmentation mask")
    return " ".join(terms)


def _citations(sources: dict[str, ScoredPassage]) -> list[dict[str, Any]]:
    return [
        {
            "source_id": sid,
            "doc_id": scored.passage.doc_id,
            "title": scored.passage.title,
            "section": scored.passage.section,
            "license": scored.passage.license,
            "score": scored.score,
        }
        for sid, scored in sources.items()
    ]


def generate_report(session: Session, settings: Settings, inspection_id: int) -> Report:
    inspection = get_inspection(session, inspection_id)
    evidence = build_evidence(settings, inspection)

    corpus = load_corpus(settings.knowledge_dir)
    passages = retrieve(_retrieval_query(evidence), corpus, k=3)
    prompt, sources = build_user_prompt(evidence, passages)
    source_ids = set(sources)

    provider = build_provider(
        settings.llm_provider, settings.ollama_base_url, settings.ollama_model, settings.ollama_timeout_seconds
    )

    provider_name = "template"
    provider_model: str | None = None
    fallback_reason: str | None = None
    text: str | None = None

    if not evidence["findings"]:
        fallback_reason = "no model predictions are available for this inspection"
    elif isinstance(provider, OllamaProvider):
        try:
            provider.check_available()
            candidate = provider.generate(SYSTEM_PROMPT, prompt)
            verdict = check_grounding(candidate, evidence, source_ids)
            if verdict.ok:
                text = candidate
                provider_name = provider.name
                provider_model = provider.model_name
            else:
                fallback_reason = "generated text failed grounding: " + "; ".join(verdict.violations[:3])
                logger.warning("ungrounded LLM output replaced by template", extra={"violations": verdict.violations})
        except ProviderUnavailable as exc:
            fallback_reason = str(exc)
    elif not isinstance(provider, TemplateProvider):  # pragma: no cover - build_provider only returns the two above
        fallback_reason = "unknown provider"

    unavailable_note = None
    if not evidence["findings"]:
        unavailable_note = "No model result is available, so this report cannot describe defects."

    if text is None:
        text = build_template_report(evidence, sources, unavailable_reason=unavailable_note)

    grounded = check_grounding(text, evidence, source_ids).ok
    report = Report(
        inspection_id=inspection.id,
        provider=provider_name,
        provider_model=provider_model,
        text=text,
        evidence_json=evidence,
        citations_json=_citations(sources),
        grounded=grounded,
        fallback_reason=fallback_reason,
    )
    session.add(report)
    session.commit()
    session.refresh(report)
    return report
