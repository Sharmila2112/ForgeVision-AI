"""Regression: a model exported the way the Colab notebooks export it imports cleanly and is served as real.

The path under test is the one a real KolektorSDD2 run takes:
train (forgevision_ml) -> zip RUN_DIR under <model_name>/ exactly like the notebook export cell -> import_model.py ->
registry prefers it over a synthetic model for the same task -> API predictions carry model_status real_dataset ->
the report has no "not trained on real industrial data" warning.

The images here are a tiny generated fixture. They get status ``real_dataset`` only because their manifest is not
marked synthetic, which is exactly the rule real datasets follow. Nothing here is a benchmark result.
The classifier is a ResNet-18 so the Grad-CAM path for that architecture is exercised through the API.
"""

from __future__ import annotations

import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("forgevision_ml")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "import_model.py"
_spec = importlib.util.spec_from_file_location("import_model_for_real_test", SCRIPT)
import_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(import_model)

RNG = np.random.default_rng(0)


def _part(defect: bool, size: int = 48) -> tuple[Image.Image, Image.Image]:
    img = RNG.normal(110, 8, (size, size, 3)).clip(0, 255).astype(np.uint8)
    mask = np.zeros((size, size), np.uint8)
    if defect:
        img[20:28, 8:40] = 245
        mask[20:28, 8:40] = 255
    return Image.fromarray(img), Image.fromarray(mask)


def _fixture_data(root: Path) -> tuple[Path, Path]:
    """Classification tree + MVTec-style anomaly tree, and a non-synthetic manifest for each."""
    cls_root, ano_root = root / "cls", root / "ano"
    for split, n in (("train", 8), ("test", 3)):
        for label in ("no_defect", "defect"):
            folder = cls_root / split / label
            folder.mkdir(parents=True)
            for k in range(n):
                _part(label == "defect")[0].save(folder / f"{split}_{label}_{k}.png")
    part = ano_root / "part"
    for folder in ("train/good", "test/good", "test/defect", "ground_truth/defect"):
        (part / folder).mkdir(parents=True)
    for k in range(10):
        _part(False)[0].save(part / "train" / "good" / f"{k}.png")
    for k in range(3):
        _part(False)[0].save(part / "test" / "good" / f"g{k}.png")
        img, mask = _part(True)
        img.save(part / "test" / "defect" / f"d{k}.png")
        mask.save(part / "ground_truth" / "defect" / f"d{k}_mask.png")

    def manifest(path: Path, dataset_id: str, task: str, data_root: Path, classes: list[str]) -> Path:
        path.write_text(
            f"dataset_id: {dataset_id}\nversion: '1'\ntitle: test fixture\ntask: {task}\nlicense: test-only\n"
            f"root: {data_root}\nclasses: {json.dumps(classes)}\nexpected_counts: {{}}\n"
        )
        return path

    return (
        manifest(root / "cls.yaml", "fixture-cls", "classification", cls_root, ["no_defect", "defect"]),
        manifest(root / "ano.yaml", "fixture-ano", "anomaly_detection", ano_root, []),
    )


def _export_like_the_notebook(run_dir: Path, model_name: str, out: Path) -> Path:
    """Same layout as the notebooks' export cell: every file of RUN_DIR under <model_name>/."""
    (run_dir / "metrics.json").write_text(json.dumps(json.loads((run_dir / "metadata.json").read_text())["metrics"]))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                z.write(path, Path(model_name) / path.relative_to(run_dir))
    return out


@pytest.fixture(scope="module")
def bundles(tmp_path_factory) -> dict[str, Path]:
    from forgevision_ml.data.synthetic import generate_classification_smoke
    from forgevision_ml.training.anomaly import AutoencoderTrainConfig, train_autoencoder
    from forgevision_ml.training.classifier import ClassifierTrainConfig, train_classifier

    root = tmp_path_factory.mktemp("real-import")
    cls_manifest, ano_manifest = _fixture_data(root)
    cls = train_classifier(ClassifierTrainConfig(
        manifest_path=cls_manifest, output_dir=root / "runs" / "cls", model_name="fixture-resnet18",
        architecture="resnet18", image_size=32, epochs=1, batch_size=4, class_weighting="balanced", patience=1,
        extra={"notebook": "test fixture"},
    ))
    ano = train_autoencoder(AutoencoderTrainConfig(
        manifest_path=ano_manifest, output_dir=root / "runs" / "ano", model_name="fixture-autoencoder",
        image_size=32, channels=3, epochs=1, batch_size=4, patience=1,
    ))
    assert cls.status == ano.status == "real_dataset"
    # A synthetic competitor for the classification task, trained the way train_smoke.py trains it.
    smoke_manifest = generate_classification_smoke(root / "smoke", seed=0, per_class_train=4, per_class_test=2)
    smoke = train_classifier(ClassifierTrainConfig(
        manifest_path=smoke_manifest, output_dir=root / "synthetic-cnn-smoke", model_name="synthetic-cnn-smoke",
        architecture="small_cnn", image_size=32, epochs=1, batch_size=4,
    ))
    assert smoke.status == "synthetic_smoke"
    return {
        "classifier": _export_like_the_notebook(root / "runs" / "cls", "fixture-resnet18", root / "fixture-resnet18-bundle.zip"),
        "anomaly": _export_like_the_notebook(root / "runs" / "ano", "fixture-autoencoder", root / "fixture-autoencoder-bundle.zip"),
        "synthetic_dir": root / "synthetic-cnn-smoke",
    }


def _png(defect: bool) -> bytes:
    buf = io.BytesIO()
    _part(defect, size=64)[0].save(buf, "PNG")
    return buf.getvalue()


def test_notebook_style_bundle_passes_import_validation(bundles, tmp_path):
    for bundle in (bundles["classifier"], bundles["anomaly"]):
        assert import_model.main([str(bundle), "--models", str(tmp_path), "--dry-run"]) == 0
    assert list(tmp_path.iterdir()) == []  # --dry-run installs nothing


def test_imported_real_models_are_preferred_and_reported_without_warning(bundles, schema_client, isolated_dirs):
    import shutil

    models = isolated_dirs["models"]
    shutil.copytree(bundles["synthetic_dir"], models / "synthetic-cnn-smoke")
    for bundle in (bundles["classifier"], bundles["anomaly"]):
        assert import_model.main([str(bundle), "--models", str(models)]) == 0
    assert sorted(p.name for p in models.iterdir()) == ["fixture-autoencoder", "fixture-resnet18", "synthetic-cnn-smoke"]

    listing = {m["model_name"]: m for m in schema_client.get("/api/v1/models").json()["items"]}
    assert listing["fixture-resnet18"]["status"] == "real_dataset"
    assert listing["fixture-autoencoder"]["status"] == "real_dataset"
    assert listing["synthetic-cnn-smoke"]["status"] == "synthetic_smoke"
    assert listing["fixture-resnet18"]["class_names"] == ["no_defect", "defect"]

    response = schema_client.post("/api/v1/inspections", files={"image": ("part.png", _png(True), "image/png")})
    assert response.status_code == 201, response.text
    body = response.json()
    assert sorted(body["completed_tasks"]) == ["anomaly", "classify"]
    by_task = {p["task"]: p for p in body["predictions"]}
    assert by_task["classify"]["model_name"] == "fixture-resnet18"  # real beats synthetic for the same task
    assert {p["model_status"] for p in body["predictions"]} == {"real_dataset"}

    # Grad-CAM works for ResNet-18 through the API (regression: it used to raise and fail the whole task).
    assert "gradcam" in by_task["classify"]["artifacts"]
    assert by_task["classify"]["result"]["explained_class"] in ("no_defect", "defect")
    assert schema_client.get(f"/api/v1/inspections/{body['id']}/artifacts/gradcam.png").status_code == 200

    report = schema_client.post(f"/api/v1/inspections/{body['id']}/report").json()
    assert report["grounded"] is True
    assert "WARNING" not in report["text"]
    assert "not trained on real industrial data" not in report["text"]
    assert {f["model"]["status"] for f in report["evidence"]["findings"]} == {"real_dataset"}

    summary = schema_client.get("/api/v1/inspections").json()["items"][0]
    assert summary["model_statuses"] == ["real_dataset"]


def test_synthetic_model_still_warns_when_it_is_the_only_one(bundles, schema_client, isolated_dirs):
    import shutil

    shutil.copytree(bundles["synthetic_dir"], isolated_dirs["models"] / "synthetic-cnn-smoke")
    body = schema_client.post("/api/v1/inspections", files={"image": ("p.png", _png(False), "image/png")}).json()
    assert {p["model_status"] for p in body["predictions"]} == {"synthetic_smoke"}
    report = schema_client.post(f"/api/v1/inspections/{body['id']}/report").json()
    assert "WARNING: not trained on real industrial data: synthetic-cnn-smoke" in report["text"]
