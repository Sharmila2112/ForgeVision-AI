# Model training and import

Real training happens on a free GPU (Google Colab or Kaggle). The laptop only runs CPU inference.

## First real benchmark: KolektorSDD2 → U-Net segmentation

| | |
|---|---|
| Notebook | `ml/notebooks/kolektorsdd2_segmentation.ipynb` (generated from `ml/scripts/make_notebooks.py`; edit the script, not the JSON) |
| Dataset | KolektorSDD2, https://www.vicos.si/resources/kolektorsdd2/ |
| Licence | CC BY-NC-SA 4.0, verified on the dataset page on 2026-12-08. Non-commercial; share-alike; attribution required. |
| Official split | train 246 defective + 2085 clean; test 110 defective + 894 clean; ≈ 230 × 630 px |
| Why this dataset | real production images with pixel masks; a free-to-access download link; small enough for a T4 in well under an hour; U-Net inference is cheap on CPU; masks give pixel- and image-level metrics |

### What the notebook does

1. **Licence gate**: refuses to run until you set `LICENCE_CONFIRMED = True` yourself.
2. **Code**: clones your fork (`REPO_URL`) or extracts the uploaded `forgevision_colab_bundle.zip`. It keeps Colab's
   preinstalled CUDA PyTorch.
3. **GPU check**: prints the device and warns if no GPU is attached.
4. **Download** from the official link `https://go.vicos.si/kolektorsdd2`. If the link stops returning a zip, the cell stops
   and tells you to upload the archive manually. It also prints the archive's SHA-256.
5. **Conversion and validation**: copies images, binarises `<id>_GT.png` masks to 0/255 and checks the per-split
   defective and clean counts against the dataset page. It then validates every image/mask pair and checks for
   byte-identical images across train and test (leakage).
6. **Training**:
   - Input 232 × 640 (native aspect ratio).
   - U-Net with base 16, BCE + soft Dice loss, Adam at 1e-3, random flips, seed 0.
   - Validation split: 15% of *train*, stratified by defect presence.
   - Early stopping on validation Dice (patience 8, max 60 epochs); the best weights are restored.
7. **Test evaluation, once**:
   - Pixel level: mean Dice, mean IoU, pixel precision and recall.
   - Image level: AUROC of the max defect probability, plus precision, recall and FPR of the rule
     "defective if max p ≥ 0.5".
8. **Figures**: training curve, true positives, missed defects and false alarms (image / ground truth / prediction),
   plus `test_scores.csv` with one row per test image.
9. **Export**: `kolektorsdd2-unet-bundle.zip` containing `model.pt`, `metadata.json`, `metrics.json`, `test_scores.csv`
   and the figures. It contains no dataset files.

### Exact steps for you

1. On the laptop: `python3 ml/scripts/make_colab_bundle.py` → `dist/forgevision_colab_bundle.zip`.
2. https://colab.research.google.com → File → Upload notebook → `ml/notebooks/kolektorsdd2_segmentation.ipynb`.
3. Runtime → Change runtime type → **T4 GPU** → Save.
4. Read https://creativecommons.org/licenses/by-nc-sa/4.0/; in the first code cell set `LICENCE_CONFIRMED = True`.
5. Runtime → **Run all**. When the first code cell asks, upload `forgevision_colab_bundle.zip`.
6. When the last cell finishes, the browser downloads `kolektorsdd2-unet-bundle.zip`.
7. On the laptop, from the repository root:
   ```bash
   python3 backend/scripts/import_model.py ~/Downloads/kolektorsdd2-unet-bundle.zip
   ```
   (On WSL, Windows downloads are under `/mnt/c/Users/<you>/Downloads/`.)
8. Open http://localhost:3000/models. The model appears as **Real data · Serving**.
9. Copy the printed test metrics, best epoch, duration and GPU into `EXPERIMENT_LOG.md`.

### What has and has not been verified

- **Verified:** every code cell was executed end to end on CPU on 2026-12-08. The run used a *synthetic stand-in
  archive* with the KolektorSDD2 folder layout (48 generated 230 × 630 images) and 3 epochs. It covered bundle
  extraction, macOS-junk skipping, mask binarisation, count checks, validation, training with early stopping,
  evaluation, figures and export. The exported bundle was imported into a throwaway directory and served by the same
  predictor the backend uses (230 × 630 in, mask back at 630 × 230, ≈ 214 ms on CPU).
- **Not verified:** the official download link's behaviour from Colab, the real archive's layout, and any real metric.
  The numbers printed by the dry run are meaningless and are not recorded anywhere as results.

## Other notebooks

All use the same code bundle, GPU check and (for KolektorSDD2) the same official download cell, and all end with an
export cell that zips the run folder for `import_model.py`. Their protocols were fixed before any result was seen.

| Notebook | Protocol | Status |
|---|---|---|
| `kolektorsdd2_classification.ipynb` | Labels from the official masks (any defect pixel → `defect`), official split. **ResNet-18, ImageNet init**, 224 × 224 (images are squashed ≈ 2.7× horizontally — stated limitation), balanced class weights, flips, Adam 1e-4, ≤ 30 epochs, early stopping on validation balanced accuracy (patience 5), validation 20 % stratified, seed 0. Prints per-class P/R, confusion matrix, AUROC; saves confusion matrix, training curve, Grad-CAM examples and `test_scores.csv`. Optional `COMPARE = True` adds small CNN and small ViT (from scratch) on the same split, not exported. | Dry-run on synthetic stand-in, every cell (2026-12-08). Not run on real data. |
| `kolektorsdd2_anomaly.ipynb` | Unsupervised: trains only on the 2085 clean training images (defective training images are not used). Autoencoder, 256 × 256 RGB, ≤ 40 epochs, early stopping on held-out **normal** reconstruction error (patience 5), threshold = 99th percentile of held-out normal scores. Test: image AUROC, pixel AUROC (official masks), FPR on good, detection rate; score histogram and error maps. A plain autoencoder is a baseline, not state of the art. | Dry-run on synthetic stand-in, every cell (2026-12-08). Not run on real data. |
| `mvtec_ad_anomaly.ipynb` | MVTec AD is CC BY-NC-SA 4.0 and its page asks you to fill in a form first: **do that yourself** (https://www.mvtec.com/company/research/datasets/mvtec-ad); the notebook never downloads it. Point `ARCHIVE` at the `.tar.xz` you downloaded; only `CATEGORY` is extracted (path-checked, `filter="data"`). Writes a one-category manifest, validates, trains the autoencoder (256 × 256, ≤ 60 epochs, patience 8) and exports. | Dry-run on a fake two-category archive (2026-12-08). Not run on real data. |
| `neu_det_detection.ipynb` | — | Blocked: NEU-DET's licence is not stated in the distribution checked. Do not train or publish until it is confirmed. |

The Colab bundle (`python3 ml/scripts/make_colab_bundle.py`) is reproducible: the same sources give a byte-identical
zip, and the build prints its SHA-256. It contains only `forgevision_ml` sources, the manifests, `requirements.txt` and
a `BUNDLE_CONTENTS.txt` listing every file's SHA-256 (`ml/tests/test_colab_bundle.py`).

**After a real run, import every bundle the same way** and record each run's printed numbers in `EXPERIMENT_LOG.md`.
Real models then take precedence over the synthetic ones for their task; the synthetic model for that task is shown as
*Standby* in the Model lab.

## Importing any model

`backend/scripts/import_model.py` accepts a zip or a folder, and needs only the Python standard library.

- **Zip safety:** rejects absolute paths, `..` and unexpected file types; total size must be under 500 MB.
- **Metadata:** checks the required fields, a known task and status, and a safe model name.
- **Integrity:** verifies the checkpoint SHA-256.
- **Install:** atomic, and refuses to overwrite unless `--replace` is given. `--dry-run` validates without writing.

Models trained on CC BY-NC-SA data are derived works: keep them non-commercial and out of public repositories
(`backend/models/` is git-ignored).
