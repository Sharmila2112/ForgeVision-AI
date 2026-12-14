"""Produce the synthetic smoke detector and U-Net under backend/models.

These exercise the full pipeline (generate -> validate -> train -> evaluate -> save -> load -> predict).
They are trained for one epoch on generated images. Their metrics are wiring checks, not results.

    python scripts/train_smoke_tasks.py                      # writes to backend/models (old default)
    python scripts/train_smoke_tasks.py --out ml/artifacts/smoke --threads 2

Low-memory machines: run this alone (not alongside train_smoke.py or the test suite) and cap
threads. Measured peak on CPU with --threads 2 is recorded in EXECUTION_STATUS.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
REPO = ML_DIR.parent
sys.path.insert(0, str(ML_DIR))

from forgevision_ml.data.synthetic_tasks import generate_detection_smoke, generate_segmentation_smoke  # noqa: E402
from forgevision_ml.training.detection import DetectionTrainConfig, train_detector  # noqa: E402
from forgevision_ml.training.segmentation import SegmentationTrainConfig, train_segmentation  # noqa: E402

DATA = ML_DIR / "data" / "synthetic"
MODELS = REPO / "backend" / "models"


def main() -> None:
    global DATA, MODELS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=MODELS, help="models directory")
    parser.add_argument("--data", type=Path, default=DATA, help="where synthetic data is written")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    args = parser.parse_args()
    DATA, MODELS = args.data, args.out
    if args.threads > 0:
        import torch

        torch.set_num_threads(args.threads)

    det_manifest = DATA / "detection.yaml"
    seg_manifest = DATA / "segmentation.yaml"
    generate_detection_smoke(DATA / "detection", det_manifest, seed=0, n_train=24, n_test=8, size=128)
    generate_segmentation_smoke(DATA / "segmentation", seg_manifest, seed=0, n_train=24, n_test=8, size=128)

    det = train_detector(
        DetectionTrainConfig(
            manifest_path=det_manifest,
            output_dir=MODELS / "synthetic-detector-smoke",
            model_name="synthetic-detector-smoke",
            image_size=128,
            epochs=2,
            batch_size=4,
        )
    )
    seg = train_segmentation(
        SegmentationTrainConfig(
            manifest_path=seg_manifest,
            output_dir=MODELS / "synthetic-unet-smoke",
            model_name="synthetic-unet-smoke",
            image_size=128,
            epochs=3,
            batch_size=4,
        )
    )
    for label, meta in (("detector", det), ("unet", seg)):
        print(label, json.dumps({"status": meta.status, "test": meta.metrics["test"]}, default=str))


if __name__ == "__main__":
    main()
