"""Optional experiment tracking with MLflow.

Tracking is off unless ``FV_MLFLOW_TRACKING_URI`` is set AND the ``mlflow`` package is importable.
Nothing in the application requires it. When it is off, ``log_training_run`` returns ``None`` and logs nothing.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("forgevision.tracking")
TRACKING_ENV = "FV_MLFLOW_TRACKING_URI"


def _flatten(prefix: str, value: Any, out: dict[str, float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out[prefix] = float(value)
    elif isinstance(value, dict):
        for key, inner in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), inner, out)


def log_training_run(model_dir: Path, experiment: str = "forgevision") -> str | None:
    """Log a finished run from its metadata.json. Returns the MLflow run id, or None if tracking is off."""
    uri = os.environ.get(TRACKING_ENV)
    if not uri:
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("FV_MLFLOW_TRACKING_URI is set but mlflow is not installed; skipping tracking")
        return None

    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=str(metadata["model_name"])) as run:
        params = {
            "architecture": metadata["architecture"],
            "task": metadata["task"],
            "seed": metadata["seed"],
            "dataset_id": metadata["dataset_id"],
            "dataset_version": metadata["dataset_version"],
            "status": metadata["status"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "dataset_manifest_sha256": metadata["dataset_manifest_sha256"],
        }
        params.update({f"config.{k}": str(v) for k, v in metadata["training_config"].items()})
        mlflow.log_params(params)
        flat: dict[str, float] = {}
        _flatten("", metadata["metrics"], flat)
        _flatten("", metadata.get("extra", {}), flat)
        mlflow.log_metrics({k.replace("/", "_"): v for k, v in flat.items() if not k.startswith("split_sizes")})
        mlflow.log_artifact(str(model_dir / "metadata.json"))
        return run.info.run_id
