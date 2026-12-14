"""Train the classifier architectures on the same manifest, split and seed, and write a comparison.

Writes comparison.json and comparison.md. The report only states numbers that were measured in this run.
Pretrained ImageNet weights are not used for any architecture here, so the comparison is from scratch.

    python scripts/compare_classifiers.py --manifest data/synthetic/cls/manifest.yaml --out runs/compare --epochs 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgevision_ml.training.classifier import ClassifierTrainConfig, train_classifier  # noqa: E402

ARCHITECTURES = ("small_cnn", "resnet18", "vit_small")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = []
    for arch in ARCHITECTURES:
        cfg = ClassifierTrainConfig(
            manifest_path=args.manifest,
            output_dir=args.out / arch,
            model_name=f"{arch}-compare",
            architecture=arch,
            image_size=args.image_size if arch != "vit_small" else max(32, args.image_size - args.image_size % 8),
            epochs=args.epochs,
            seed=args.seed,
        )
        meta = train_classifier(cfg)
        test = meta.metrics["test"]
        results.append(
            {
                "architecture": arch,
                "parameters_note": "see metadata.json",
                "test_accuracy": test.get("accuracy"),
                "test_macro_f1": test.get("f1_macro"),
                "test_auroc": test.get("roc_auc_ovr_macro"),
                "train_seconds": meta.extra.get("duration_seconds"),
                "status": meta.status,
                "checkpoint_sha256": meta.checkpoint_sha256,
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps({"seed": args.seed, "epochs": args.epochs, "results": results}, indent=2))
    lines = [
        "# Classifier comparison",
        "",
        f"Same manifest, split and seed ({args.seed}); {args.epochs} epochs; no pretrained weights.",
        "",
        "| Architecture | Test accuracy | Test macro-F1 | Test AUROC | Status |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        lines.append(f"| {r['architecture']} | {fmt(r['test_accuracy'])} | {fmt(r['test_macro_f1'])} | {fmt(r['test_auroc'])} | {r['status']} |")
    lines += ["", "Numbers are exactly those recorded in each run's metadata.json. A single seed and few epochs do not establish a ranking."]
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out / 'comparison.md'}")


if __name__ == "__main__":
    main()
