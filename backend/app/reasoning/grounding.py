"""Grounding checks for generated report text.

A generated report must not contain anything the evidence does not support:
- every number must appear in the evidence (or be a trivial count),
- every citation must refer to a passage that was actually supplied,
- physical measurement units and certification claims are never allowed.

These are mechanical checks. They cannot prove a text is correct. They catch the
failures that matter most for this application: invented numbers, invented
sources, and claims about size or certification. A text that fails any check is
replaced by the template report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.\[])\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_CITATION_RE = re.compile(r"\[S(\d+)\]")
_FORBIDDEN_RE = re.compile(
    r"\b(mm|cm|millimet\w*|microns?|µm|μm|guaranteed|certified|certification|meets? (?:the )?standard)\b",
    re.IGNORECASE,
)
# Counts such as "2 tasks" or "0 predictions" are not evidence values and are allowed.
_TRIVIAL_NUMBERS = frozenset({"0", "1", "2", "100"})


@dataclass
class GroundingResult:
    ok: bool
    violations: list[str] = field(default_factory=list)


def _collect_numbers(value: Any, out: set[str]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, str):
        # digit runs inside identifiers (such as a checkpoint prefix) count as supplied values
        out.update(re.findall(r"\d+(?:\.\d+)?", value))
    elif isinstance(value, int):
        out.add(str(value))
    elif isinstance(value, float):
        for digits in (0, 1, 2, 3, 4):
            out.add(f"{value:.{digits}f}")
        out.add(f"{value * 100:.0f}")
        out.add(f"{value * 100:.1f}")
    elif isinstance(value, dict):
        for item in value.values():
            _collect_numbers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_numbers(item, out)


def allowed_numbers(evidence: dict[str, Any]) -> set[str]:
    numbers: set[str] = set(_TRIVIAL_NUMBERS)
    _collect_numbers(evidence, numbers)
    return numbers


def check_grounding(text: str, evidence: dict[str, Any], source_ids: set[str]) -> GroundingResult:
    violations: list[str] = []
    allowed = allowed_numbers(evidence)

    for match in _NUMBER_RE.finditer(text):
        token = match.group(0)
        if token not in allowed:
            violations.append(f"number not in evidence: {token}")

    for match in _CITATION_RE.finditer(text):
        citation = f"S{match.group(1)}"
        if citation not in source_ids:
            violations.append(f"citation to unsupplied source: [{citation}]")

    for match in _FORBIDDEN_RE.finditer(text):
        violations.append(f"forbidden claim wording: '{match.group(0)}'")

    if not text.strip():
        violations.append("empty report text")

    return GroundingResult(ok=not violations, violations=sorted(set(violations)))
