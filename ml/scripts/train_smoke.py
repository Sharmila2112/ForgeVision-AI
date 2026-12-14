"""Train the two smoke-test models on SYNTHETIC data and write them where the backend loads models.

Output is labelled ``synthetic_smoke`` in every metadata file. These models prove the
pipeline works end to end. They are not trained on industrial data and must not be
presented as benchmark results.

    python ml/scripts/train_smoke.py --out backend/models --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make ml/ importable when the script is run directly (e.g. `python scripts/train_smoke.py` in CI),
# not only inside the backend image where forgevision_ml is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgevision_ml.data.synthetic import generate_anomaly_smoke, generate_classification_smoke  # noqa: E402
from forgevision_ml.training.anomaly import AutoencoderTrainConfig, train_autoencoder  # noqa: E402
from forgevision_ml.training.classifier import ClassifierTrainConfig, train_classifier  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="models directory (e.g. backend/models)")
    parser.add_argument("--data", type=Path, default=Path("ml/data/synthetic"), help="where synthetic data is written")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    args = parser.parse_args()
    if args.threads > 0:
        import torch

        torch.set_num_threads(args.threads)

    cls_manifest = generate_classification_smoke(args.data / "classification", seed=args.seed)
    cls_meta = train_classifier(
        ClassifierTrainConfig(
            manifest_path=cls_manifest,
            output_dir=args.out / "synthetic-cnn-smoke",
            model_name="synthetic-cnn-smoke",
            architecture="small_cnn",
            image_size=64,
            epochs=args.epochs,
            seed=args.seed,
        )
    )

    ano_manifest = generate_anomaly_smoke(args.data / "anomaly", seed=args.seed)
    ano_meta = train_autoencoder(
        AutoencoderTrainConfig(
            manifest_path=ano_manifest,
            output_dir=args.out / "synthetic-autoencoder-smoke",
            model_name="synthetic-autoencoder-smoke",
            image_size=64,
            epochs=args.epochs,
            seed=args.seed,
        )
    )

    summary = {
        "classifier": {
            "status": cls_meta.status,
            "test_accuracy": cls_meta.metrics["test"]["accuracy"],
            "test_macro_f1": cls_meta.metrics["test"]["f1_macro"],
        },
        "autoencoder": {
            "status": ano_meta.status,
            "test_image_auroc": ano_meta.metrics["test"]["image_auroc"],
            "test_pixel_auroc": ano_meta.metrics["test"]["pixel_auroc"],
        },
        "warning": "SYNTHETIC SMOKE TEST ONLY. Not a benchmark result.",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
