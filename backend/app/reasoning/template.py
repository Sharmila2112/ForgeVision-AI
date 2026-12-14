"""Deterministic report writer. No language model is involved.

Used when no LLM is configured, when the LLM is unreachable, or when generated text
fails the grounding check. It states the measured values and the cited passages,
and it says plainly when the evidence is insufficient.
"""

from __future__ import annotations

from typing import Any

from app.rag.corpus import ScoredPassage

LIMITATIONS = (
    "Limitations: the models only reflect the data they were trained on. They cannot detect every "
    "possible defect, and a negative result does not confirm that a part is free of defects."
)


def _model_line(finding: dict[str, Any]) -> str:
    model = finding["model"]
    return f"{model['model_name']} (status: {model['status']}, version {model['version']})"


def build_template_report(
    evidence: dict[str, Any],
    sources: dict[str, ScoredPassage],
    unavailable_reason: str | None = None,
) -> str:
    lines: list[str] = []
    width = evidence["image"]["width"]
    height = evidence["image"]["height"]
    lines.append(f"Inspection #{evidence['inspection_id']} ({width} x {height} px image).")
    lines.append("")
    lines.append("Model predictions (measured outputs of the models):")

    findings = evidence["findings"]
    untrained = sorted({f["model"]["model_name"] for f in findings if f["model"].get("status") != "real_dataset"})
    if untrained:
        # Placed before the predictions so nobody reads a smoke-test output as an industrial result.
        lines.insert(
            1,
            "WARNING: not trained on real industrial data: "
            + ", ".join(untrained)
            + ". Their outputs only check that the pipeline runs and must not be used for any quality decision.",
        )
    if not findings:
        lines.append("- No model produced a result for this image. The evidence is insufficient to report on defects.")
    for finding in findings:
        if finding["task"] == "classify":
            lines.append(
                f"- Classifier {_model_line(finding)} predicted '{finding['predicted_class']}' "
                f"with confidence {finding['confidence']:.2f}."
            )
        elif finding["task"] == "anomaly":
            flag = "above" if finding["is_anomalous"] else "at or below"
            lines.append(
                f"- Anomaly model {_model_line(finding)} scored {finding['anomaly_score']:.4f}, "
                f"which is {flag} its calibrated threshold of {finding['threshold']:.4f}."
            )

    for finding in findings:
        if finding["task"] == "detect":
            by_class = ", ".join(f"{name}: {count}" for name, count in sorted(finding["detections_by_class"].items())) or "none"
            lines.append(
                f"- Detector {_model_line(finding)} returned {finding['detection_count']} box(es) at score threshold "
                f"{finding['score_threshold']:.2f} (per class: {by_class})."
            )
        elif finding["task"] == "segment":
            lines.append(
                f"- Segmentation model {_model_line(finding)} marked {finding['defect_pixel_count']} pixels "
                f"({finding['defect_pixel_fraction'] * 100:.1f}% of the image)."
            )

    for missing in evidence["unavailable_tasks"]:
        lines.append(f"- Not run: {missing['task']} ({missing['reason']}).")

    lines.append("")
    lines.append("Retrieved documentation (reference material, not model output):")
    if sources:
        for sid, scored in sources.items():
            snippet = " ".join(scored.passage.text.split())[:220]
            lines.append(f"- [{sid}] {scored.passage.title}, {scored.passage.section}: {snippet}")
    else:
        lines.append("- No reference documents matched this inspection.")

    lines.append("")
    lines.append("Interpretation (template wording, not a language model):")
    anomaly = next((f for f in findings if f["task"] == "anomaly"), None)
    classify = next((f for f in findings if f["task"] == "classify"), None)
    if not findings:
        lines.append("- Insufficient evidence: no model result is available for this image.")
    if anomaly is not None:
        if anomaly["is_anomalous"]:
            lines.append("- The anomaly score exceeds its threshold. Flag the part for human review.")
        else:
            lines.append("- The anomaly score is within the threshold. This does not rule out defects the model cannot see.")
    if classify is not None and classify["predicted_class"] != "no_defect":
        lines.append(f"- The classifier's top class is '{classify['predicted_class']}'. Confirm visually.")
    if unavailable_reason:
        lines.append(f"- Report note: {unavailable_reason}")

    lines.append("")
    lines.append("Suggested next steps: have a qualified inspector review the image and the highlighted regions "
                 "before any disposition decision.")
    lines.append(LIMITATIONS)
    return "\n".join(lines)
