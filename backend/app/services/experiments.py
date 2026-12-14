"""Import training runs from the metadata.json files written by ml/ into the experiment table.

Only what metadata.json records is imported. Metrics are copied as written; nothing is recomputed,
and a run whose checkpoint hash does not match its file is refused rather than imported silently.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ExperimentRecord
from app.services.model_registry import _checkpoint_matches

METADATA_NAME = "metadata.json"


@dataclass
class ImportResult:
    imported: list[str]
    skipped: list[str]


def _read_metadata(model_dir: Path) -> dict[str, Any] | None:
    path = model_dir / METADATA_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def import_run_directories(session: Session, model_root: Path) -> ImportResult:
    """Import every run directory under model_root. Re-running is safe: known checkpoints are skipped."""
    result = ImportResult(imported=[], skipped=[])
    if not model_root.is_dir():
        return result

    for run_dir in sorted(p for p in model_root.iterdir() if p.is_dir()):
        try:
            md = _read_metadata(run_dir)
        except (OSError, json.JSONDecodeError):
            result.skipped.append(f"{run_dir.name}: unreadable metadata.json")
            continue
        if md is None:
            continue

        checksum = str(md.get("checkpoint_sha256", ""))
        if not _checkpoint_matches(run_dir, checksum):
            result.skipped.append(f"{run_dir.name}: checkpoint missing or does not match its recorded hash")
            continue
        if session.scalars(select(ExperimentRecord).where(ExperimentRecord.checkpoint_sha256 == checksum)).first():
            result.skipped.append(f"{run_dir.name}: already imported")
            continue

        session.add(
            ExperimentRecord(
                model_name=str(md.get("model_name", run_dir.name)),
                task=str(md.get("task", "unknown")),
                status=str(md.get("status", "unknown")),
                dataset_id=str(md.get("dataset_id", "unknown")),
                dataset_version=str(md.get("dataset_version", "unknown")),
                seed=int(md.get("seed", 0)),
                checkpoint_sha256=checksum,
                training_config_json=dict(md.get("training_config", {})),
                metrics_json=dict(md.get("metrics", {})),
            )
        )
        result.imported.append(run_dir.name)
    session.commit()
    return result
