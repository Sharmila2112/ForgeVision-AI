"""Experiment import: records what metadata.json says, refuses tampered checkpoints, and is idempotent."""

import hashlib
import json

from sqlalchemy import select

from app.db.base import Base
from app.db.models import ExperimentRecord
from app.db.session import get_engine, get_session_factory
from app.services.experiments import import_run_directories


def _run(root, name: str, weights: bytes, recorded_hash: str | None = None):
    run = root / name
    run.mkdir()
    (run / "model.pt").write_bytes(weights)
    digest = recorded_hash or hashlib.sha256(weights).hexdigest()
    (run / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": name,
                "task": "classification",
                "status": "synthetic_smoke",
                "dataset_id": "synthetic",
                "dataset_version": "1",
                "seed": 7,
                "checkpoint_sha256": digest,
                "training_config": {"epochs": 1},
                "metrics": {"note": "synthetic"},
            }
        ),
        encoding="utf-8",
    )


def test_imports_matching_runs_and_refuses_tampered_ones(sqlite_url, tmp_path):
    Base.metadata.create_all(get_engine())
    root = tmp_path / "runs"
    root.mkdir()
    _run(root, "good", b"weights-a")
    _run(root, "tampered", b"weights-b", recorded_hash="0" * 64)

    with get_session_factory()() as session:
        result = import_run_directories(session, root)
        assert result.imported == ["good"]
        assert any(line.startswith("tampered:") for line in result.skipped)
        rows = session.scalars(select(ExperimentRecord)).all()
        assert [r.model_name for r in rows] == ["good"]
        assert rows[0].seed == 7
        assert rows[0].metrics_json == {"note": "synthetic"}


def test_reimport_is_idempotent(sqlite_url, tmp_path):
    Base.metadata.create_all(get_engine())
    root = tmp_path / "runs"
    root.mkdir()
    _run(root, "only", b"weights-c")
    with get_session_factory()() as session:
        import_run_directories(session, root)
        second = import_run_directories(session, root)
        assert second.imported == []
        assert len(session.scalars(select(ExperimentRecord)).all()) == 1
