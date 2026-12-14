"""Generate the Colab notebooks in ml/notebooks/. Run once after editing the cell text below.

Each notebook refuses to train until its licence gate is set, and none of them ships dataset files.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
        "cells": cells,
    }


SETUP = """
# Set this to the URL of your fork of the repository, then run the cell.
REPO_URL = "https://github.com/<your-user>/forgevision-ai.git"
import os, subprocess, sys
if not os.path.exists("forgevision-ai"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)
os.chdir("forgevision-ai/ml")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("working dir:", os.getcwd())
"""

NEU = [
    md("""
# NEU-DET: object detection (Faster R-CNN, MobileNetV3-FPN)

This notebook trains the detector on the NEU surface defect database. **The dataset licence is not verified.**
The download page does not state a licence in the distribution checked, and the download needs an account.
Training is blocked until you confirm the licence yourself.

Results from this notebook are real-dataset results only if the dataset is used under its licence.
Do not publish metrics from it without that confirmation.
"""),
    code("""
# LICENCE GATE. Set to True only after you have read the dataset's licence terms yourself.
LICENCE_CONFIRMED = False
assert LICENCE_CONFIRMED, "Confirm the NEU-DET licence first (see the notes above)."
"""),
    code(SETUP),
    md("""
## Place the data

Download NEU-DET yourself (IEEE DataPort, account required). Arrange it as Pascal VOC files in this layout:

```
ml/data/neu_det/train/images/*.jpg      ml/data/neu_det/train/annotations/*.xml
ml/data/neu_det/test/images/*.jpg       ml/data/neu_det/test/annotations/*.xml
```

Do not commit or redistribute these files.
"""),
    code("""
from pathlib import Path
from forgevision_ml.data.detection import scan_voc_tree, validate_detection
from forgevision_ml.data.manifest import load_manifest

manifest = load_manifest(Path("manifests/neu_det.yaml"))
records, problems = scan_voc_tree(manifest.root)
report = validate_detection(records, manifest.classes, problems)
print("counts:", report.counts)
for line in (report.errors + report.warnings)[:20]:
    print(line)
assert report.ok, "Fix the errors above before training."
"""),
    md("""
## Train

The validation split is carved from the training images with a fixed seed. The test split is evaluated once at the end.
The number of epochs is set by you; the notebook does not pick a result.
"""),
    code("""
from pathlib import Path
from forgevision_ml.training.detection import DetectionTrainConfig, train_detector

meta = train_detector(
    DetectionTrainConfig(
        manifest_path=Path("manifests/neu_det.yaml"),
        output_dir=Path("runs/neu_det_detector"),
        model_name="neu-det-detector",
        image_size=320,
        epochs=20,
        batch_size=8,
        learning_rate=0.01,
        seed=0,
    )
)
print(meta.status, meta.metrics["test"])
"""),
    md("""
The checkpoint and `metadata.json` are written to `runs/neu_det_detector/`. Copy that folder into `backend/models/`
to make it available to the API. Its status is `real_dataset` only because the manifest is not marked synthetic.
"""),
]

KOLEKTOR = [
    md("""
# KolektorSDD2 — real industrial defect segmentation (U-Net)

**First real-data benchmark for ForgeVision AI.** Trains the project's U-Net on KolektorSDD2 (images of electrical
commutators from a real production line, annotated with pixel masks) and exports a bundle the ForgeVision backend can load.

| | |
|---|---|
| Dataset | KolektorSDD2, ViCoS Lab, University of Ljubljana — https://www.vicos.si/resources/kolektorsdd2/ |
| Licence | **CC BY-NC-SA 4.0** (non-commercial, share-alike). Commercial use: contact the dataset authors. |
| Official split (dataset page) | train 246 defective + 2085 clean · test 110 defective + 894 clean · images ≈ 230 × 630 px |
| Citation | J. Božič, D. Tabernik, D. Skočaj, *Mixed supervision for surface-defect detection: from weakly to fully supervised learning*, Computers in Industry, 2021 |

**Run order:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all. Expected time on a free T4: roughly
15–40 minutes (not yet measured; record the real figure in EXPERIMENT_LOG.md).

**Honesty rules for this notebook**
- The test split is evaluated **once**, after training. Early stopping and checkpoint choice use the validation split only.
- The validation split is carved from the official *train* split (stratified by defect presence, seed 0). No test image is
  used for any decision.
- Do not redistribute the dataset. The trained weights are derived from CC BY-NC-SA data: keep them non-commercial and
  do not commit them to a public repository.
"""),
    code("""
# LICENCE GATE. Set to True only after you have read the CC BY-NC-SA 4.0 terms
# (https://creativecommons.org/licenses/by-nc-sa/4.0/) and accept them for your own non-commercial use.
LICENCE_CONFIRMED = False
assert LICENCE_CONFIRMED, "Read and accept the KolektorSDD2 licence (CC BY-NC-SA 4.0) first."
"""),
    md("""
## 1. Get the ForgeVision code

Either set `REPO_URL` to your GitHub fork, or leave it empty and upload `forgevision_colab_bundle.zip`, which you make
locally with `python ml/scripts/make_colab_bundle.py` (it contains only `ml/` code, no data and no weights).

Colab's preinstalled PyTorch (CUDA build) is used as is; reinstalling the pinned CPU build would waste ~2 GB and the GPU.
The exported `state_dict` loads in the project's CPU PyTorch for inference.
"""),
    code("""
REPO_URL = ""  # e.g. "https://github.com/<you>/forgevision-ai.git"; empty = use the uploaded bundle

import os, subprocess, sys, zipfile
from pathlib import Path

WORK = next((Path(p) for p in ("/content", "/kaggle/working") if Path(p).exists()), Path.cwd())
os.chdir(WORK)
if REPO_URL:
    if not (WORK / "forgevision-ai").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)
    ML_DIR = WORK / "forgevision-ai" / "ml"
else:
    bundle = WORK / "forgevision_colab_bundle.zip"
    if not bundle.exists():
        try:
            from google.colab import files  # type: ignore
            print("Choose forgevision_colab_bundle.zip ...")
            files.upload()
        except ImportError:
            raise SystemExit(f"Copy forgevision_colab_bundle.zip to {WORK} and re-run this cell.")
    with zipfile.ZipFile(bundle) as z:
        z.extractall(WORK / "fv")
    ML_DIR = WORK / "fv" / "ml"

os.chdir(ML_DIR)
sys.path.insert(0, str(ML_DIR))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "PyYAML"], check=True)

import numpy, PIL, torch, torchvision
print("working dir:", os.getcwd())
print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| numpy", numpy.__version__, "| pillow", PIL.__version__)
"""),
    md("## 2. GPU check"),
    code("""
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none"
print("device:", DEVICE, "| GPU:", GPU_NAME)
if DEVICE == "cpu":
    print("WARNING: no GPU. Runtime > Change runtime type > T4 GPU, then re-run. CPU training will take hours.")
"""),
    md("""
## 3. Download the dataset from the official link

The link is the "DOWNLOAD HERE" button on the dataset page. If the automatic download fails (for example the link
starts asking for a form), download the archive yourself from the page and upload it as `data/KolektorSDD2.zip`.
"""),
    code("""
import hashlib, shutil, urllib.request, zipfile
from pathlib import Path

DATA_URL = "https://go.vicos.si/kolektorsdd2"  # official link on https://www.vicos.si/resources/kolektorsdd2/
ARCHIVE = Path("data/KolektorSDD2.zip")
RAW = Path("data/kolektorsdd2_raw")
ARCHIVE.parent.mkdir(parents=True, exist_ok=True)

if not ARCHIVE.exists():
    print("downloading", DATA_URL)
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0 (research download)"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(ARCHIVE, "wb") as out:
        shutil.copyfileobj(resp, out)

if not zipfile.is_zipfile(ARCHIVE):
    head = ARCHIVE.read_bytes()[:200]
    ARCHIVE.unlink()
    raise SystemExit(f"The download is not a zip archive (starts with {head[:60]!r}). "
                     "Download it manually from the dataset page and upload it as data/KolektorSDD2.zip.")

digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
print(f"archive: {ARCHIVE.stat().st_size / 1e6:.1f} MB  sha256 {digest}")
if not RAW.exists():
    with zipfile.ZipFile(ARCHIVE) as z:
        z.extractall(RAW)
print("top-level entries:", sorted(p.name for p in RAW.iterdir())[:10])
"""),
    md("""
## 4. Convert to the ForgeVision layout and validate

The distribution stores each image next to a `<id>_GT.png` mask inside `train/` and `test/` folders. This cell copies the
images unchanged and writes binarised masks (0/255) to:

```
data/kolektorsdd2/{train,test}/images/<split>_<id>.png
data/kolektorsdd2/{train,test}/masks/<split>_<id>.png
```

It then checks the counts against the figures on the dataset page, every mask/image pair, and leakage between splits
(identical image bytes in train and test).
"""),
    code("""
import numpy as np
from collections import Counter
from PIL import Image

OUT = Path("data/kolektorsdd2")
if OUT.exists():
    shutil.rmtree(OUT)
counts = Counter()
sizes = Counter()
for gt in sorted(RAW.rglob("*_GT.png")):
    if "__MACOSX" in gt.parts or gt.name.startswith("._"):
        continue  # macOS archive metadata, not data
    parts = [p.lower() for p in gt.parts]
    split = "train" if "train" in parts else "test" if "test" in parts else None
    if split is None:
        raise SystemExit(f"cannot tell the split of {gt}")
    image = gt.with_name(gt.name[: -len("_GT.png")] + ".png")
    if not image.exists():
        raise SystemExit(f"mask without image: {gt}")
    name = f"{split}_{image.stem}.png"
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "masks").mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, OUT / split / "images" / name)
    mask = np.asarray(Image.open(gt).convert("L")) > 0
    Image.fromarray(mask.astype(np.uint8) * 255).save(OUT / split / "masks" / name)
    counts[(split, "defective" if mask.any() else "clean")] += 1
    sizes[Image.open(image).size] += 1

print(dict(counts))
print("most common image sizes (w, h):", sizes.most_common(3))
OFFICIAL = {("train", "defective"): 246, ("train", "clean"): 2085, ("test", "defective"): 110, ("test", "clean"): 894}
for key, expected in OFFICIAL.items():
    flag = "OK" if counts[key] == expected else "MISMATCH"
    print(f"{key}: found {counts[key]}, dataset page says {expected}  {flag}")
assert all(counts[k] == v for k, v in OFFICIAL.items()), "Counts differ from the dataset page; inspect before training."
"""),
    code("""
from forgevision_ml.data.segmentation import leakage_between_splits, scan_mask_pairs

records, problems = scan_mask_pairs(OUT)
problems += leakage_between_splits(records)
print("pairs found:", len(records))
for line in problems[:20]:
    print(line)
assert not problems, "Fix the problems above before training."
"""),
    md("""
## 5. Train

Input 232 × 640 (the native ≈ 230 × 630 rounded up to a multiple of 8, so thin defects are not squashed), U-Net with
16 base channels, BCE + soft Dice, Adam, random flips, early stopping on validation Dice (patience 8, max 60 epochs),
seed 0. Change nothing here after looking at test results; that would turn the test split into a validation split.
"""),
    code("""
from forgevision_ml.training.segmentation import SegmentationTrainConfig, train_segmentation

RUN_DIR = Path("runs/kolektor-unet")
config = SegmentationTrainConfig(
    manifest_path=Path("manifests/kolektorsdd2.yaml"),
    output_dir=RUN_DIR,
    model_name="kolektorsdd2-unet",
    image_size=232,
    image_height=640,
    base_channels=16,
    epochs=60,
    patience=8,
    batch_size=8,
    learning_rate=1e-3,
    augment=True,
    stratify_val=True,
    val_fraction=0.15,
    seed=0,
    device=DEVICE,
    extra={
        "dataset_source_url": "https://www.vicos.si/resources/kolektorsdd2/",
        "dataset_citation": "Bozic, Tabernik, Skocaj. Mixed supervision for surface-defect detection. Computers in Industry, 2021.",
        "trained_on": f"{DEVICE} ({GPU_NAME})",
        "notebook": "ml/notebooks/kolektorsdd2_segmentation.ipynb",
    },
)
meta = train_segmentation(config)
print("status:", meta.status, "| best epoch:", meta.extra["best_epoch"], "| stopped early:", meta.extra["stopped_early"])
print("split sizes:", meta.extra["split_sizes"], "| duration s:", meta.extra["duration_seconds"])
"""),
    md("## 6. Test-set results (computed once)"),
    code("""
import json
test = meta.metrics["test"]
for key in ("mean_dice", "mean_iou", "pixel_precision", "pixel_recall", "image_auroc",
            "image_decision_precision", "image_decision_recall", "image_decision_false_positive_rate"):
    value = test.get(key)
    print(f"{key:36s} {value:.4f}" if isinstance(value, float) else f"{key:36s} {value}")
print("decision rule:", test.get("image_decision_rule"))
print()
print("Note: mean Dice/IoU average over ALL test images; a clean image with an empty prediction scores 1.0.")
print("Read it together with pixel precision/recall and the image-level numbers.")
"""),
    md("## 7. Training curve and example predictions"),
    code("""
import matplotlib.pyplot as plt
from forgevision_ml.inference.predictors import open_predictor

FIG_DIR = RUN_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
hist = meta.training_history
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist]); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
ax[1].plot([h["epoch"] for h in hist], [h["val_mean_dice"] for h in hist]); ax[1].set_title("validation mean Dice"); ax[1].set_xlabel("epoch")
ax[1].axvline(meta.extra["best_epoch"], ls="--", c="gray")
fig.tight_layout(); fig.savefig(FIG_DIR / "training_curve.png", dpi=120); plt.show()

# Per-image scores on the test split, from the exported checkpoint (the same code path the backend uses).
predictor = open_predictor(RUN_DIR)
rows = []
test_records = [r for r in records if r.split == "test"]
for rec in test_records:
    result = predictor.predict(Image.open(rec.image_path))
    label = int(np.asarray(Image.open(rec.mask_path)).any())
    rows.append((rec.image_path.name, label, result["max_defect_probability"], result["defect_pixel_fraction"]))
with open(RUN_DIR / "test_scores.csv", "w") as f:
    f.write("image,has_defect,max_defect_probability,predicted_defect_fraction\\n")
    f.writelines(f"{n},{y},{s:.6f},{p:.6f}\\n" for n, y, s, p in rows)

thr = meta.extra["mask_threshold"]
groups = {
    "true positives (highest score)": sorted([r for r in rows if r[1] and r[2] >= thr], key=lambda r: -r[2])[:3],
    "missed defects (false negatives)": sorted([r for r in rows if r[1] and r[2] < thr], key=lambda r: r[2])[:3],
    "false alarms (false positives)": sorted([r for r in rows if not r[1] and r[2] >= thr], key=lambda r: -r[2])[:3],
}
by_name = {r.image_path.name: r for r in test_records}
for title, items in groups.items():
    if not items:
        print(f"{title}: none"); continue
    fig, axes = plt.subplots(1, len(items) * 3, figsize=(2.2 * len(items) * 3, 4.6))
    axes = np.atleast_1d(axes)
    for i, (name, y, s, _) in enumerate(items):
        rec = by_name[name]
        img = Image.open(rec.image_path).convert("RGB")
        pred = predictor.predict(img)["mask"]
        for j, (panel, label) in enumerate(((img, "image"), (Image.open(rec.mask_path), "ground truth"), (pred, f"pred (max p={s:.2f})"))):
            axes[i * 3 + j].imshow(panel, cmap="gray"); axes[i * 3 + j].set_title(label, fontsize=8); axes[i * 3 + j].axis("off")
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(FIG_DIR / (title.split(" (")[0].replace(" ", "_") + ".png"), dpi=110); plt.show()
"""),
    md("""
## 8. Export a ForgeVision bundle

The zip contains `model.pt`, `metadata.json` (architecture, input size, threshold, dataset provenance, licence, seed,
split sizes, training history, test metrics, checkpoint SHA-256), `test_scores.csv` and the figures. **No dataset files.**

Import on your laptop (from the repository root):

```bash
python backend/scripts/import_model.py ~/Downloads/kolektorsdd2-unet-bundle.zip
```

The importer verifies the checksum and metadata, copies the model to `backend/models/kolektorsdd2-unet/`, and the running
backend picks it up on the next request (real-dataset models take precedence over synthetic ones).
"""),
    code("""
(RUN_DIR / "metrics.json").write_text(json.dumps(meta.metrics, indent=2, default=str))
bundle = WORK / "kolektorsdd2-unet-bundle.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(RUN_DIR.rglob("*")):
        if path.is_file():
            z.write(path, Path("kolektorsdd2-unet") / path.relative_to(RUN_DIR))
print("bundle:", bundle, f"{bundle.stat().st_size / 1e6:.1f} MB")
try:
    from google.colab import files  # type: ignore
    files.download(str(bundle))
except ImportError:
    print("Not on Colab: download the file from the output panel.")
"""),
    md("""
## 9. Record the result

Copy the printed test metrics, the best epoch, the duration and the GPU into `EXPERIMENT_LOG.md` under a dated heading,
exactly as printed. Do not round in your favour and do not compare to paper numbers unless the protocol is identical
(this run uses a 232 × 640 input, a U-Net without pretraining and image-level decisions from the mask).
"""),
]


# --- Shared pieces for the other KolektorSDD2 notebooks ------------------------------------------------------------
# Cells 2..7 of the segmentation notebook: get the code, GPU check, download from the official link.
KSDD2_SHARED = KOLEKTOR[2:8]
assert "REPO_URL" in "".join(KSDD2_SHARED[1]["source"]) and "DATA_URL" in "".join(KSDD2_SHARED[5]["source"])

KSDD2_GATE = KOLEKTOR[1]

KSDD2_ITER = """
import numpy as np
import shutil
from collections import Counter
from PIL import Image

OFFICIAL = {("train", "defective"): 246, ("train", "clean"): 2085, ("test", "defective"): 110, ("test", "clean"): 894}


def ksdd2_items(raw):
    \"\"\"Yield (split, image_path, mask_bool_array, gt_path) for every image in the extracted distribution.\"\"\"
    for gt in sorted(raw.rglob("*_GT.png")):
        if "__MACOSX" in gt.parts or gt.name.startswith("._"):
            continue  # macOS archive metadata, not data
        parts = [p.lower() for p in gt.parts]
        split = "train" if "train" in parts else "test" if "test" in parts else None
        if split is None:
            raise SystemExit(f"cannot tell the split of {gt}")
        image = gt.with_name(gt.name[: -len("_GT.png")] + ".png")
        if not image.exists():
            raise SystemExit(f"mask without image: {gt}")
        yield split, image, np.asarray(Image.open(gt).convert("L")) > 0, gt


def check_counts(counts):
    for key, expected in OFFICIAL.items():
        flag = "OK" if counts[key] == expected else "MISMATCH"
        print(f"{key}: found {counts[key]}, dataset page says {expected}  {flag}")
    assert all(counts[k] == v for k, v in OFFICIAL.items()), "Counts differ from the dataset page; inspect before training."


def check_no_leakage(root):
    \"\"\"No identical image bytes in both the train and the test split.\"\"\"
    import hashlib
    seen = {}
    for path in sorted(root.rglob("*.png")):
        if "ground_truth" in path.parts:
            continue
        split = "train" if "train" in path.parts else "test"
        seen.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), set()).add(split)
    leaks = [h for h, splits in seen.items() if len(splits) > 1]
    print("images hashed:", len(seen), "| identical across train/test:", len(leaks))
    assert not leaks, "the same image appears in train and test"
"""


def export_cells(model_name: str, notebook_name: str) -> list[dict]:
    return [
        md(f"""
## Export a ForgeVision bundle

The zip contains `model.pt`, `metadata.json` (architecture, input size, dataset provenance, licence, seed, split sizes,
training history, test metrics, checkpoint SHA-256), `metrics.json`, `test_scores.csv` and the figures. **No dataset files.**

Import on your laptop (from the repository root):

```bash
python backend/scripts/import_model.py ~/Downloads/{model_name}-bundle.zip
```

Then record the printed numbers in `EXPERIMENT_LOG.md` exactly as printed, with the date, GPU and duration
(`ml/notebooks/{notebook_name}`).
"""),
        code(f"""
import json, zipfile
(RUN_DIR / "metrics.json").write_text(json.dumps(meta.metrics, indent=2, default=str))
bundle = WORK / "{model_name}-bundle.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(RUN_DIR.rglob("*")):
        if path.is_file():
            z.write(path, Path("{model_name}") / path.relative_to(RUN_DIR))
print("bundle:", bundle, f"{{bundle.stat().st_size / 1e6:.1f}} MB")
try:
    from google.colab import files  # type: ignore
    files.download(str(bundle))
except ImportError:
    print("Not on Colab: download the file from the output panel.")
"""),
    ]


KSDD2_PROVENANCE = """
    extra={
        "dataset_source_url": "https://www.vicos.si/resources/kolektorsdd2/",
        "dataset_citation": "Bozic, Tabernik, Skocaj. Mixed supervision for surface-defect detection. Computers in Industry, 2021.",
        "trained_on": f"{DEVICE} ({GPU_NAME})",
        "notebook": "ml/notebooks/%s",
    },"""

KOLEKTOR_CLS = [
    md("""
# KolektorSDD2 — image-level defect classification (ResNet-18)

Trains a binary classifier (`no_defect` / `defect`) on real images of electrical commutators and exports a bundle the
ForgeVision backend can load. Labels come from the official pixel masks: an image is `defect` when its mask has any
non-zero pixel. The official train/test split is kept.

| | |
|---|---|
| Dataset | KolektorSDD2, ViCoS Lab, University of Ljubljana — https://www.vicos.si/resources/kolektorsdd2/ |
| Licence | **CC BY-NC-SA 4.0** (non-commercial, share-alike). Commercial use: contact the dataset authors. |
| Official split | train 246 defective + 2085 clean · test 110 defective + 894 clean (≈ 1 : 8 imbalance) |
| Citation | J. Božič, D. Tabernik, D. Skočaj, *Mixed supervision for surface-defect detection: from weakly to fully supervised learning*, Computers in Industry, 2021 |

**Run order:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all. Runtime not yet measured; record it.

**Protocol (fixed before any result was seen)**
- Primary model: ResNet-18 with ImageNet weights (torchvision download), input 224 × 224, balanced class weights,
  random flips, Adam 1e-4, at most 30 epochs, early stopping on **validation balanced accuracy** (patience 5), seed 0.
- Validation is 20 % of the official train split, stratified by label. The test split is evaluated **once**.
- The ≈ 230 × 630 images are resized to a square, which compresses them horizontally by ≈ 2.7×. Thin defects may become
  harder to see; this is a known limitation of the image-level setup, recorded in the metadata.
- Optional (`COMPARE = True`): the small CNN and the small ViT (trained from scratch) on the same split and seed, for a
  comparison table. Only the primary model is exported.
"""),
    KSDD2_GATE,
    *KSDD2_SHARED,
    md("""
## 4. Convert to the classification layout and validate

```
data/kolektorsdd2_cls/{train,test}/{no_defect,defect}/<split>_<id>.png
```

Images are copied unchanged. The cell checks the counts against the dataset page and that no image appears in both splits.
"""),
    code(KSDD2_ITER + """

OUT = Path("data/kolektorsdd2_cls")
if OUT.exists():
    shutil.rmtree(OUT)
counts = Counter()
for split, image, mask, _ in ksdd2_items(RAW):
    label = "defect" if mask.any() else "no_defect"
    target = OUT / split / label
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, target / f"{split}_{image.stem}.png")
    counts[(split, "defective" if mask.any() else "clean")] += 1
print(dict(counts))
check_counts(counts)
check_no_leakage(OUT)
"""),
    md("## 5. Train the primary model"),
    code("""
from forgevision_ml.training.classifier import ClassifierTrainConfig, train_classifier

RUN_DIR = Path("runs/kolektorsdd2-resnet18")
COMMON = dict(
    manifest_path=Path("manifests/kolektorsdd2_classification.yaml"),
    image_size=224,
    epochs=30,
    patience=5,
    batch_size=32,
    val_fraction=0.2,
    class_weighting="balanced",
    augment=True,
    seed=0,
    device=DEVICE,
)
config = ClassifierTrainConfig(
    output_dir=RUN_DIR,
    model_name="kolektorsdd2-resnet18",
    architecture="resnet18",
    pretrained=True,
    learning_rate=1e-4,
    **COMMON,%s
)
meta = train_classifier(config)
print("status:", meta.status, "| best epoch:", meta.extra.get("best_epoch"), "| stopped early:", meta.extra.get("stopped_early"))
""" % (KSDD2_PROVENANCE % "kolektorsdd2_classification.ipynb")),
    md("## 6. Test-set results (computed once)"),
    code("""
test = meta.metrics["test"]
for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"):
    value = test.get(key)
    print(f"{key:20s} {value:.4f}" if isinstance(value, float) else f"{key:20s} {value}")
for name, row in test["per_class"].items():
    print(f"  {name:10s} precision {row['precision']:.4f}  recall {row['recall']:.4f}  f1 {row['f1']:.4f}  support {row['support']}")
print("confusion matrix (rows = truth, columns = prediction, order", test["class_names"], "):")
print(np.array(test["confusion_matrix"]))
print()
print("With ≈ 1 : 8 imbalance, accuracy alone is misleading: read defect recall and the confusion matrix.")
"""),
    md("## 7. Confusion matrix, per-image scores and Grad-CAM examples"),
    code("""
import matplotlib.pyplot as plt
from forgevision_ml.inference.predictors import open_predictor

FIG_DIR = RUN_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
cm = np.array(test["confusion_matrix"])
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center", color="black")
ax.set_xticks(range(len(test["class_names"])), test["class_names"]); ax.set_yticks(range(len(test["class_names"])), test["class_names"])
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("test confusion matrix")
fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=120); plt.show()

hist = meta.training_history
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist]); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
ax[1].plot([h["epoch"] for h in hist], [h["val_balanced_accuracy"] for h in hist]); ax[1].set_title("validation balanced accuracy"); ax[1].set_xlabel("epoch")
fig.tight_layout(); fig.savefig(FIG_DIR / "training_curve.png", dpi=120); plt.show()

# Per-image P(defect) from the exported checkpoint: the same code path the backend uses.
predictor = open_predictor(RUN_DIR)
rows = []
for label in ("no_defect", "defect"):
    for path in sorted((OUT / "test" / label).glob("*.png")):
        p = predictor.predict(Image.open(path))["probabilities"]["defect"]
        rows.append((path, int(label == "defect"), p))
with open(RUN_DIR / "test_scores.csv", "w") as f:
    f.write("image,has_defect,p_defect\\n")
    f.writelines(f"{p.name},{y},{s:.6f}\\n" for p, y, s in rows)

groups = {
    "true_positives": sorted([r for r in rows if r[1] and r[2] >= 0.5], key=lambda r: -r[2])[:3],
    "missed_defects": sorted([r for r in rows if r[1] and r[2] < 0.5], key=lambda r: r[2])[:3],
    "false_alarms": sorted([r for r in rows if not r[1] and r[2] >= 0.5], key=lambda r: -r[2])[:3],
}
defect_index = predictor.class_names.index("defect")
for title, items in groups.items():
    if not items:
        print(f"{title}: none"); continue
    fig, axes = plt.subplots(1, len(items) * 2, figsize=(2.4 * len(items) * 2, 4.6))
    axes = np.atleast_1d(axes)
    for i, (path, y, s) in enumerate(items):
        img = Image.open(path).convert("RGB")
        heat, _ = predictor.explain(img, class_index=defect_index)
        axes[2 * i].imshow(img); axes[2 * i].set_title(f"p(defect)={s:.2f}", fontsize=8); axes[2 * i].axis("off")
        axes[2 * i + 1].imshow(img.resize((predictor.size, predictor.size))); axes[2 * i + 1].imshow(heat, cmap="jet", alpha=0.45)
        axes[2 * i + 1].set_title("Grad-CAM (defect)", fontsize=8); axes[2 * i + 1].axis("off")
    fig.suptitle(title.replace("_", " ")); fig.tight_layout(); fig.savefig(FIG_DIR / f"{title}.png", dpi=110); plt.show()
"""),
    md("""
## 8. Optional: architecture comparison

Leave `COMPARE = False` for the main run. When True, it trains the small CNN and the small ViT on the same split, seed
and budget and prints one table. These runs are **not** exported and must not replace the primary model after you see
test numbers (that would select on the test split).
"""),
    code("""
COMPARE = False
if COMPARE:
    table = [("resnet18 (ImageNet init)", meta.metrics["test"])]
    for arch, lr in (("small_cnn", 1e-3), ("vit_small", 3e-4)):
        m = train_classifier(ClassifierTrainConfig(output_dir=Path(f"runs/compare-{arch}"), model_name=f"kolektorsdd2-{arch}",
                                                   architecture=arch, learning_rate=lr, **COMMON))
        table.append((f"{arch} (from scratch)", m.metrics["test"]))
    print(f"{'model':28s} {'accuracy':>9s} {'f1 macro':>9s} {'defect recall':>14s} {'AUROC':>7s}")
    for name, t in table:
        print(f"{name:28s} {t['accuracy']:9.4f} {t['f1_macro']:9.4f} {t['per_class']['defect']['recall']:14.4f} "
              f"{(t['roc_auc_ovr_macro'] or float('nan')):7.4f}")
"""),
    *export_cells("kolektorsdd2-resnet18", "kolektorsdd2_classification.ipynb"),
]

KOLEKTOR_ANOMALY = [
    md("""
# KolektorSDD2 — unsupervised anomaly detection (convolutional autoencoder)

Trains the reconstruction-based anomaly model on **defect-free** training images only, calibrates its threshold on
held-out defect-free images, and evaluates once on the official test split (with the official masks for pixel AUROC).

| | |
|---|---|
| Dataset | KolektorSDD2, ViCoS Lab, University of Ljubljana — https://www.vicos.si/resources/kolektorsdd2/ |
| Licence | **CC BY-NC-SA 4.0** (non-commercial, share-alike). Commercial use: contact the dataset authors. |
| Data used | train: the 2085 clean images only (246 defective training images are **not** used) · test: 894 clean + 110 defective |
| Citation | J. Božič, D. Tabernik, D. Skočaj, *Mixed supervision for surface-defect detection: from weakly to fully supervised learning*, Computers in Industry, 2021 |

**Protocol (fixed before any result was seen):** input 256 × 256 RGB (images are resized to a square), Adam 1e-3, at most
40 epochs, early stopping on the reconstruction error of held-out **normal** images (patience 5), 20 % of the clean
training images held out for calibration, threshold = 99th percentile of their scores, seed 0.

A plain autoencoder is a baseline, not the state of the art for this dataset. Report its numbers as such.
"""),
    KSDD2_GATE,
    *KSDD2_SHARED,
    md("""
## 4. Convert to the anomaly layout and validate

```
data/kolektorsdd2_anomaly/kolektorsdd2/train/good/                      clean training images only
data/kolektorsdd2_anomaly/kolektorsdd2/test/{good,defect}/              official test split
data/kolektorsdd2_anomaly/kolektorsdd2/ground_truth/defect/<id>_mask.png official masks, binarised to 0/255
```
"""),
    code(KSDD2_ITER + """

OUT = Path("data/kolektorsdd2_anomaly")
if OUT.exists():
    shutil.rmtree(OUT)
CAT = OUT / "kolektorsdd2"
counts = Counter()
for split, image, mask, _ in ksdd2_items(RAW):
    defective = bool(mask.any())
    counts[(split, "defective" if defective else "clean")] += 1
    name = f"{split}_{image.stem}"
    if split == "train":
        if defective:
            continue  # unsupervised setting: defective training images are never used
        target = CAT / "train" / "good"
    else:
        target = CAT / "test" / ("defect" if defective else "good")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, target / f"{name}.png")
    if split == "test" and defective:
        (CAT / "ground_truth" / "defect").mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(CAT / "ground_truth" / "defect" / f"{name}_mask.png")
print(dict(counts))
check_counts(counts)
check_no_leakage(OUT)
print("train/good:", len(list((CAT / "train" / "good").glob("*.png"))),
      "| test/good:", len(list((CAT / "test" / "good").glob("*.png"))),
      "| test/defect:", len(list((CAT / "test" / "defect").glob("*.png"))))
"""),
    md("## 5. Train"),
    code("""
from forgevision_ml.training.anomaly import AutoencoderTrainConfig, train_autoencoder

RUN_DIR = Path("runs/kolektorsdd2-autoencoder")
config = AutoencoderTrainConfig(
    manifest_path=Path("manifests/kolektorsdd2_anomaly.yaml"),
    output_dir=RUN_DIR,
    model_name="kolektorsdd2-autoencoder",
    image_size=256,
    channels=3,
    epochs=40,
    patience=5,
    batch_size=32,
    learning_rate=1e-3,
    calibration_fraction=0.2,
    threshold_quantile=0.99,
    seed=0,
    device=DEVICE,%s
)
meta = train_autoencoder(config)
print("status:", meta.status, "| best epoch:", meta.extra["best_epoch"], "| stopped early:", meta.extra["stopped_early"])
print("split sizes:", meta.extra["split_sizes"], "| threshold:", meta.extra["threshold"])
""" % (KSDD2_PROVENANCE % "kolektorsdd2_anomaly.ipynb")),
    md("## 6. Test-set results (computed once)"),
    code("""
test = meta.metrics["test"]
for key in ("image_auroc", "pixel_auroc", "false_positive_rate_on_good", "detection_rate_on_defects", "threshold",
            "num_good_test_images", "num_defect_test_images"):
    value = test.get(key)
    print(f"{key:30s} {value:.4f}" if isinstance(value, float) else f"{key:30s} {value}")
print("calibration:", meta.metrics["calibration"])
"""),
    md("## 7. Score distribution and heatmap examples"),
    code("""
import matplotlib.pyplot as plt
from forgevision_ml.inference.predictors import open_predictor

FIG_DIR = RUN_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
predictor = open_predictor(RUN_DIR)
rows = []
for label in ("good", "defect"):
    for path in sorted((CAT / "test" / label).glob("*.png")):
        rows.append((path, int(label == "defect"), predictor.predict(Image.open(path))["anomaly_score"]))
with open(RUN_DIR / "test_scores.csv", "w") as f:
    f.write("image,has_defect,anomaly_score\\n")
    f.writelines(f"{p.name},{y},{s:.8f}\\n" for p, y, s in rows)

thr = meta.extra["threshold"]
fig, ax = plt.subplots(figsize=(6, 3.2))
bins = np.linspace(min(r[2] for r in rows), max(r[2] for r in rows), 50)
ax.hist([r[2] for r in rows if not r[1]], bins=bins, alpha=0.6, label="good (test)")
ax.hist([r[2] for r in rows if r[1]], bins=bins, alpha=0.6, label="defect (test)")
ax.axvline(thr, ls="--", c="gray", label="calibrated threshold")
ax.set_xlabel("anomaly score (mean squared reconstruction error)"); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "score_histogram.png", dpi=120); plt.show()

hist = meta.training_history
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], label="train loss")
ax.plot([h["epoch"] for h in hist], [h["val_normal_mse"] for h in hist], label="held-out normal MSE")
ax.set_xlabel("epoch"); ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "training_curve.png", dpi=120); plt.show()

top = sorted([r for r in rows if r[1]], key=lambda r: -r[2])[:3]
fig, axes = plt.subplots(1, 9, figsize=(16, 4.6))
for i, (path, _, s) in enumerate(top):
    img = Image.open(path).convert("RGB")
    heat = predictor.predict(img)["heatmap"]
    gt = Image.open(CAT / "ground_truth" / "defect" / f"{path.stem}_mask.png")
    for j, (panel, title) in enumerate(((img, f"score {s:.4f}"), (gt, "ground truth"), (heat, "error map"))):
        axes[i * 3 + j].imshow(panel, cmap="gray" if j else None); axes[i * 3 + j].set_title(title, fontsize=8); axes[i * 3 + j].axis("off")
fig.tight_layout(); fig.savefig(FIG_DIR / "highest_scoring_defects.png", dpi=110); plt.show()
"""),
    *export_cells("kolektorsdd2-autoencoder", "kolektorsdd2_anomaly.ipynb"),
]

MVTEC = [
    md("""
# MVTec AD — unsupervised anomaly detection, one category (convolutional autoencoder)

MVTec AD is licensed **CC BY-NC-SA 4.0** (non-commercial, share-alike). The official download page asks you to fill in a
form before it gives you the archive. **This notebook does not bypass that form**: you fill it in, download the archive
(or a single category archive) yourself, and upload it here or place it on your Google Drive.

The model trains on the category's *good* training images only, calibrates its threshold on held-out good images, and
evaluates once on the category's test split with the official masks. A plain autoencoder is a baseline, not the state of
the art for MVTec AD; report it as such and do not compare it with paper numbers unless the protocol matches.
"""),
    code("""
# LICENCE GATE. Set to True only after you have read the CC BY-NC-SA 4.0 terms, completed the MVTec download form
# yourself and accept the terms for your own non-commercial use.
LICENCE_CONFIRMED = False
assert LICENCE_CONFIRMED, "Confirm the MVTec AD licence terms and download the dataset through the official form first."
"""),
    *KSDD2_SHARED[:4],
    md("""
## 3. Provide the archive you downloaded

Set `ARCHIVE` to the file you downloaded from https://www.mvtec.com/company/research/datasets/mvtec-ad (the full
`mvtec_anomaly_detection.tar.xz`, or a single-category `.tar.xz`). On Colab you can mount Drive or upload it with the
file panel. Only the chosen `CATEGORY` is extracted.
"""),
    code("""
import tarfile
from pathlib import Path

CATEGORY = "metal_nut"  # one of the 15 MVTec AD categories, e.g. bottle, cable, metal_nut, screw, tile ...
ARCHIVE = Path("data/mvtec_anomaly_detection.tar.xz")  # or Path("/content/drive/MyDrive/...")
ROOT = Path("data/mvtec_ad_one")

if not ARCHIVE.exists():
    raise SystemExit(f"{ARCHIVE} not found. Download it through the official form and upload it, then re-run.")
if not (ROOT / CATEGORY).exists():
    ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE) as tar:
        members = [m for m in tar.getmembers()
                   if (m.name.startswith(f"{CATEGORY}/") or f"/{CATEGORY}/" in m.name) and (m.isfile() or m.isdir())]
        if not members:
            raise SystemExit(f"category {CATEGORY!r} not found in {ARCHIVE}")
        for m in members:
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise SystemExit(f"unsafe path in archive: {m.name}")
            m.name = m.name[m.name.index(f"{CATEGORY}/"):]
        try:
            tar.extractall(ROOT, members=members, filter="data")
        except TypeError:  # Python without the extraction filter
            tar.extractall(ROOT, members=members)
for sub in ("train/good", "test/good", "ground_truth"):
    print(sub, ":", sum(1 for _ in (ROOT / CATEGORY / sub).rglob("*.png")))
"""),
    md("""
## 4. Write a one-category manifest and validate

The manifest points at the extracted category only, so the scanner sees nothing else.
"""),
    code("""
import yaml
from forgevision_ml.data.manifest import load_manifest
from forgevision_ml.data.records import scan_anomaly_tree
from forgevision_ml.data.validate import validate_records

MANIFEST = Path(f"data/mvtec_ad_{CATEGORY}.yaml")
MANIFEST.write_text(yaml.safe_dump({
    "dataset_id": f"mvtec-ad-{CATEGORY}",
    "version": "1",
    "title": f"MVTec AD, category {CATEGORY}",
    "task": "anomaly_detection",
    "license": "CC BY-NC-SA 4.0",
    "source_url": "https://www.mvtec.com/company/research/datasets/mvtec-ad",
    "root": str(ROOT.resolve()),
    "classes": [],
    "expected_counts": {},
}, sort_keys=False))
manifest = load_manifest(MANIFEST)
records = scan_anomaly_tree(manifest.root)
report = validate_records(manifest, records)
print("records:", len(records), "| ok:", report.ok)
assert report.ok, report
"""),
    md("## 5. Train"),
    code("""
from forgevision_ml.training.anomaly import AutoencoderTrainConfig, train_autoencoder

RUN_DIR = Path(f"runs/mvtec-{CATEGORY}-autoencoder")
meta = train_autoencoder(
    AutoencoderTrainConfig(
        manifest_path=MANIFEST,
        output_dir=RUN_DIR,
        model_name=f"mvtec-{CATEGORY.replace('_', '-')}-autoencoder",
        image_size=256,
        channels=3,
        epochs=60,
        patience=8,
        batch_size=16,
        learning_rate=1e-3,
        seed=0,
        device=DEVICE,
        extra={
            "dataset_source_url": "https://www.mvtec.com/company/research/datasets/mvtec-ad",
            "dataset_category": CATEGORY,
            "trained_on": f"{DEVICE} ({GPU_NAME})",
            "notebook": "ml/notebooks/mvtec_ad_anomaly.ipynb",
        },
    )
)
test = meta.metrics["test"]
print("status:", meta.status, "| best epoch:", meta.extra["best_epoch"])
for key in ("image_auroc", "pixel_auroc", "false_positive_rate_on_good", "detection_rate_on_defects", "threshold"):
    print(f"{key:30s} {test.get(key)}")
"""),
    md("""
## 6. Export

The bundle holds the checkpoint and metadata only (no images). Weights derived from MVTec AD are CC BY-NC-SA:
keep them non-commercial and do not commit them to a public repository.
"""),
    code("""
import json, zipfile
WORK = Path(next((p for p in ("/content", "/kaggle/working") if Path(p).exists()), "."))
(RUN_DIR / "metrics.json").write_text(json.dumps(meta.metrics, indent=2, default=str))
name = meta.model_name
bundle = WORK / f"{name}-bundle.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(RUN_DIR.rglob("*")):
        if path.is_file():
            z.write(path, Path(name) / path.relative_to(RUN_DIR))
print("bundle:", bundle)
print(f"import with: python backend/scripts/import_model.py ~/Downloads/{bundle.name}")
"""),
]


NOTEBOOKS = {
    "neu_det_detection.ipynb": NEU,
    "mvtec_ad_anomaly.ipynb": MVTEC,
    "kolektorsdd2_segmentation.ipynb": KOLEKTOR,
    "kolektorsdd2_classification.ipynb": KOLEKTOR_CLS,
    "kolektorsdd2_anomaly.ipynb": KOLEKTOR_ANOMALY,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        (OUT / name).write_text(json.dumps(notebook(cells), indent=1) + "\n", encoding="utf-8")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
