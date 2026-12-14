"""Model artifacts: checkpoint plus metadata, with integrity hashes.

Every trained model writes ``model.pt`` and ``metadata.json``. The metadata records
what produced the model so any result can be traced back: architecture, seed,
dataset identity and manifest hash, split hash, training configuration, and the
measured metrics.

``status`` is one of:
- ``synthetic_smoke``: trained on generated data; proves the pipeline runs, not a result.
- ``real_dataset``: trained on a non-synthetic dataset; metrics are real measurements.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from forgevision_ml import __version__

STATUS_SYNTHETIC = "synthetic_smoke"
STATUS_REAL = "real_dataset"
CHECKPOINT_NAME = "model.pt"
METADATA_NAME = "metadata.json"


@dataclass
class ModelMetadata:
    model_name: str
    task: str
    architecture: str
    framework: str
    framework_version: str
    package_version: str
    class_names: list[str]
    image_size: int
    channels: int
    seed: int
    dataset_id: str
    dataset_version: str
    dataset_manifest_sha256: str
    split_csv_sha256: str
    status: str
    training_config: dict[str, Any]
    metrics: dict[str, Any]
    training_history: list[dict[str, float]] = field(default_factory=list)
    checkpoint_sha256: str = ""
    created_at: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_artifacts(output_dir: Path, state_dict: Any, metadata: ModelMetadata) -> Path:
    """Write the checkpoint and metadata into ``output_dir`` and return the metadata path."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / CHECKPOINT_NAME
    torch.save(state_dict, checkpoint_path)
    metadata.checkpoint_sha256 = sha256_bytes(checkpoint_path)
    metadata.created_at = dt.datetime.now(dt.timezone.utc).isoformat()
    metadata.package_version = __version__
    metadata_path = output_dir / METADATA_NAME
    metadata_path.write_text(metadata.to_json(), encoding="utf-8")
    return metadata_path


def load_metadata(model_dir: Path) -> dict[str, Any]:
    return json.loads((model_dir / METADATA_NAME).read_text(encoding="utf-8"))


def verify_checkpoint(model_dir: Path, expected_sha256: str) -> bool:
    """True when the checkpoint file still matches the hash recorded at training time."""
    checkpoint = model_dir / CHECKPOINT_NAME
    return checkpoint.is_file() and sha256_bytes(checkpoint) == expected_sha256


def status_for(synthetic: bool) -> str:
    return STATUS_SYNTHETIC if synthetic else STATUS_REAL
