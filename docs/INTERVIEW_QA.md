# Interview Q&A

Answers describe what the code actually does, with the file to open if asked to show it. Where something is not done,
the answer says so. Keep it that way: an interviewer who opens the repository should find exactly what you described.

---

## The project in one minute

**Q: What is ForgeVision AI?**
A full-stack visual inspection platform. Three things make it up:
- a FastAPI backend that runs four kinds of computer-vision models on an uploaded part image (classification, anomaly
  detection, object detection, segmentation) and stores every prediction with the checkpoint hash that produced it;
- a Next.js dashboard to upload, inspect, compare and report;
- a report writer that explains the stored results. It is a deterministic template by default; an optional local LLM's
  text is only accepted if it is grounded in the evidence.

Training happens in generated Colab notebooks, and trained models come back as verified bundles.

**Q: What results do you have?**
Be exact here.
- Today the app runs **synthetic smoke models**. They were trained on generated images to prove the pipeline end to
  end, and they are labelled `synthetic_smoke` in the API, UI and reports.
- The real-data notebooks for KolektorSDD2 (segmentation, classification, anomaly) and MVTec AD have been dry-run on
  synthetic stand-in data, so every cell is known to execute.
- The real metrics go in `EXPERIMENT_LOG.md` once the GPU runs are done.
- *(Replace this answer with the logged numbers after the run.)*

---

## Machine learning

**Q: Why these four tasks and these architectures?**

| Task | Model | Why | File |
|---|---|---|---|
| Classification | small CNN, ResNet-18 (optional ImageNet init), small ViT | three capacity points on the same protocol, to show the data-size trade-off | `ml/forgevision_ml/models/architectures.py` |
| Anomaly | convolutional autoencoder | defects are rare and varied, so it learns "normal" from good parts only | `ml/forgevision_ml/training/anomaly.py` |
| Detection | torchvision Faster R-CNN, MobileNetV3-FPN | BSD licence and CPU-friendly (YOLO's Ultralytics code is AGPL) | `ml/forgevision_ml/models/detector.py` |
| Segmentation | U-Net | pixel masks exist and inference is cheap | `ml/forgevision_ml/models/unet.py` |

**Q: How do you prevent data leakage?**
- The dataset's official test split is never touched until a single evaluation at the end.
- Validation is carved from the train split only, stratified by label or defect presence, with seed 0
  (`ml/forgevision_ml/data/splits.py`).
- Each notebook hashes every image's bytes and fails if one appears in both train and test.
- The split is written to `split.csv`, and its SHA-256 is stored in the model metadata.

**Q: How do you choose the checkpoint and stop training?**
- Early stopping watches a **validation** metric, and the best weights are restored before the test evaluation:
  - classifier: balanced accuracy;
  - U-Net: mean Dice;
  - autoencoder: reconstruction error on held-out **normal** images only.
- The test split never influences the choice (`training/classifier.py`, `training/segmentation.py`,
  `training/anomaly.py`).

**Q: KolektorSDD2 is about 1 : 8 defective to clean. How do you handle the imbalance?**
- The classifier uses class weights inversely proportional to the training-split counts (`class_weighting="balanced"`).
- Early stopping uses balanced accuracy, not accuracy.
- The notebook prints per-class precision and recall and the confusion matrix, and says outright that accuracy alone
  is misleading.
- For segmentation, mean Dice over all images is flattering, because a clean image with an empty prediction scores 1.0.
  So the notebook also reports pixel precision/recall and image-level AUROC with decision precision/recall/FPR.

**Q: How is the anomaly threshold set?**
- 20 % of the defect-free training images are held out as calibration data.
- The threshold is the 99th percentile of their scores (`calibrate_threshold` in `inference/anomaly.py`).
- No defective or test image is used.
- The test split then reports image AUROC, pixel AUROC (against the official masks), the false-positive rate on good
  parts, and the detection rate on defects.

**Q: What does Grad-CAM show, and where can it mislead?**
- It weights the last convolutional feature map by the gradient of the class score, then keeps the positive part
  (`ml/forgevision_ml/explain/gradcam.py`). It shows where the model looked, not a defect outline, and the UI caption
  says so.
- The target layer is per architecture: the small CNN's last block, or `layer4` for ResNet-18.
- A ViT has no convolutional feature map, so `explain()` raises `ExplanationUnavailable`. The API still returns the
  prediction, with an `explanation_note`, instead of a misleading map.

**Q: Why is the U-Net input 232 × 640 and not square?**
- KolektorSDD2 images are about 230 × 630 and many defects are thin.
- Squashing to a square would compress them about 2.7 times horizontally.
- 232 × 640 is the native size rounded up to a multiple of 8, so the U-Net's pooling stages line up.

The classifier does resize to 224 × 224. That limitation is stated in its notebook.

**Q: Why ImageNet weights for ResNet-18 but none for the ViT?**
- ResNet-18 ImageNet weights are a standard, permissively licensed torchvision download.
- The ViT here is deliberately tiny and trained from scratch: a capacity baseline, not a stand-in for ViT-B/16.
- The primary model and the protocol were fixed before any result, and the comparison is optional and never exported.
  Picking the winner after seeing test numbers would turn the test split into a validation split.

---

## Backend and data

**Q: Walk me through an upload.**
1. `POST /api/v1/inspections`. The API reads at most the size limit + 1 byte, checks PNG/JPEG magic bytes, pixel count
   and minimum size, and runs `Image.verify()`.
2. It stores the file under a random UUID name and records its SHA-256 and dimensions in PostgreSQL.
3. For each default task, the registry picks the best available model (`select_model`): real-dataset before synthetic,
   then by name. It loads it lazily and caches it by checkpoint hash.
4. It runs the prediction, writes the explanation image (Grad-CAM, heatmap, boxes or mask) and stores the prediction
   row with the model name, status and version.
5. A model that fails to load, or an inference error, becomes a `failed` outcome for that task. The upload itself still
   succeeds (`backend/app/services/predictions.py`).

**Q: How does the system know a model is real and not synthetic?**
- The status comes from the dataset manifest at training time: `synthetic: true` gives `synthetic_smoke`, anything else
  gives `real_dataset` (`training/artifacts.py: status_for`).
- It travels in `metadata.json`, which `import_model.py` validates.
- The registry prefers real models. The UI shows a status badge on every result and model card, the overview warns
  only about synthetic models that actually serve a task, and the report gets a WARNING line for any non-real model.
- `backend/tests/test_real_model_import.py` checks the whole chain: train, export like the notebook, import, served as
  real, preferred over synthetic, no warning in the report.

**Q: How do you make sure a checkpoint is the one you trained?**
- `metadata.json` carries the SHA-256 of `model.pt`. The importer and the loader both recompute it, and a mismatch
  makes the model unavailable, not silently used.
- `torch.load(weights_only=True)` means a checkpoint cannot execute code.
- Every prediction stores the first 12 hex characters of the hash as its model version.

**Q: How do the reports avoid hallucination?**
- The template writer only formats stored values and retrieved passages.
- If an LLM (local Ollama) is enabled, `backend/app/reasoning/grounding.py` rejects its text when it:
  - contains a number that is not in the evidence (small counts 0, 1, 2 and 100 excepted),
  - cites a source that was not supplied,
  - uses a physical unit (mm, µm…) or a certification claim.
- A rejected text is replaced by the template, and the report records why.
- With no model evidence at all, no LLM is called. Retrieval is a small hand-written TF-IDF over licensed notes
  (`backend/app/rag/corpus.py`).

**Q: Why PostgreSQL and Alembic for a demo?**
- It is the production-shaped choice, and Alembic migrations are tested upgrade → downgrade → upgrade.
- The search and statistics queries are also tested against real PostgreSQL, not only SQLite. That matters for `ILIKE`
  and for escaping `%` and `_` in the search box.

---

## Engineering, testing and operations

**Q: What was the hardest bug?**
Pick one and tell it as a story.

1. **Backend crash loop.** `httpx` was only in the dev requirements, but a runtime module imported it, so the
   production image crashed at startup.
   - Fix: pin it.
   - Prevention: an AST test that fails if any `backend/app` import is not pinned
     (`tests/test_runtime_requirements.py`).
   - It also caught a second latent failure, `numpy` in the API-only image.
2. **Exit 137 on an 8 GB laptop.** Training and tests were OOM-killed: Docker sees about 3.8 GB, and PyTorch used every
   core's thread pool.
   - Fix: run jobs one at a time with `--memory` caps, `OMP_NUM_THREADS=2` and `--threads 2`.
   - Measured peaks: 620 and 923 MiB, with `oom_kill 0` in the cgroup's `memory.events`.
3. **Grad-CAM on ResNet-18.** `explain()` assumed every model had a `target_layer` attribute. Only the small CNN did, so
   a real ResNet-18 would have failed every classification request.
   - Found by dry-running the new classification notebook before any real training.
   - Fixed with a per-architecture lookup; covered by ML and API tests.

**Q: How is it tested?**
- pytest suites for ML and backend.
- SQLite and PostgreSQL integration tests.
- Frontend `tsc` and a production build.
- In CI: Docker image boot checks and a Compose check (`.github/workflows/ci.yml`, 7 jobs, backend on Python 3.12 and 3.13).
- Notebooks are tested for valid JSON, compiling cells and a licence gate. They are also dry-run end to end on
  synthetic stand-in archives in a memory-capped container.
- The Colab code bundle is tested to be byte-reproducible and to import every module from the extracted zip.

**Q: How does it fit on an 8 GB laptop?**
- CPU-only PyTorch wheels, with torch in its own cached Docker layer.
- Models load lazily on first use and are cached.
- Images are built one at a time, and every heavy job runs under a memory cap.
- Real training runs on free Colab or Kaggle GPUs, never locally.

**Q: What would you change for production?**
- Authentication and roles, rate limiting, an audit log and encrypted storage (see `SECURITY.md`).
- A job queue for inference instead of running it in the request.
- Model rollout with shadow evaluation.
- Probability calibration (reliability diagrams), a stronger anomaly baseline (PatchCore-style) and Playwright E2E tests.
- Nothing here is validated for safety-critical disposition, and the UI does not claim it is.

**Q: What about licences?**
- KolektorSDD2 and MVTec AD are CC BY-NC-SA 4.0: no redistribution, and the weights are non-commercial derivatives.
  Neither the data nor the weights are committed.
- The notebooks have a licence gate, and the MVTec notebook asks you to download through the official form yourself.
- NEU-DET's licence could not be verified, so it is not used.
