"""Hallucination boundaries: what generated report text is allowed to contain."""

from app.reasoning.grounding import check_grounding

EVIDENCE = {
    "inspection_id": 7,
    "image": {"width": 200, "height": 150},
    "findings": [
        {"task": "classify", "model": {"version": "514c5c6daef9"}, "predicted_class": "scratch", "confidence": 0.7418},
        {"task": "anomaly", "anomaly_score": 0.0008, "threshold": 0.0016, "is_anomalous": False},
    ],
}


def test_supplied_numbers_pass():
    text = "The classifier predicted scratch with confidence 0.74 on a 200 x 150 image [S1]."
    result = check_grounding(text, EVIDENCE, {"S1"})
    assert result.ok, result.violations


def test_invented_number_is_rejected():
    result = check_grounding("The classifier is 99.5 percent confident.", EVIDENCE, set())
    assert not result.ok
    assert any("99.5" in v for v in result.violations)


def test_identifier_digits_are_not_treated_as_measurements():
    # The checkpoint prefix starts with digits; they must not be read as a separate number.
    result = check_grounding("Model version 514c5c6daef9 was used.", EVIDENCE, set())
    assert result.ok, result.violations


def test_citation_to_unsupplied_source_is_rejected():
    result = check_grounding("Per the manual [S5], inspect the area.", EVIDENCE, {"S1"})
    assert not result.ok
    assert any("[S5]" in v for v in result.violations)


def test_measurement_units_are_rejected():
    result = check_grounding("The scratch is 2 mm long.", EVIDENCE, set())
    assert not result.ok
    assert any("mm" in v for v in result.violations)


def test_certification_claims_are_rejected():
    result = check_grounding("This part is certified defect-free.", EVIDENCE, set())
    assert not result.ok


def test_empty_text_is_rejected():
    assert not check_grounding("   ", EVIDENCE, set()).ok
