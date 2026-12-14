# Portfolio notes

Only implemented and verified work is listed here. Update the bracketed item after the KolektorSDD2 run, using the
exact numbers from `EXPERIMENT_LOG.md`.

## Resume bullets

- Built **ForgeVision AI**, a full-stack industrial inspection platform (FastAPI, PostgreSQL, Next.js/TypeScript,
  Docker Compose). It runs CNN/ResNet-18/ViT classifiers, Faster R-CNN detection, U-Net segmentation and autoencoder
  anomaly detection on CPU, with Grad-CAM, heatmap, box and mask explanations, and persists every prediction against
  a SHA-256-verified checkpoint.
- Designed an **evidence-grounded reporting layer**: TF-IDF retrieval over a licensed knowledge base, a deterministic
  template writer, and an optional local LLM. The LLM's output is rejected unless every number, citation and claim
  traces to stored model outputs, so generated text cannot invent defects or measurements.
- Engineered a **reproducible real-data training pipeline**:
  - Licence-gated Colab notebook for KolektorSDD2 with official-split validation and cross-split leakage checks.
  - Stratified validation split, early stopping and rectangular U-Net input.
  - Pixel-level (Dice, IoU, P/R) and image-level (AUROC, decision P/R/FPR) evaluation.
  - Exported bundles go through a checksum-verifying importer.
  - [Add: "reached test Dice X / image AUROC Y" once the run is done.]
- Hardened the deployment for an 8 GB laptop:
  - Diagnosed a crash-looping backend to a dev-only runtime dependency, plus a second latent startup failure in the
    API-only image.
  - Added AST-based regression tests and a CI job that builds and boots the Docker image.
  - The suite stands at 192 automated tests (98 ML, 94 backend, 3 of which run only against PostgreSQL).

## Interview explanation (talking points)

**Architecture.** Three services in Compose: a Next.js frontend, a FastAPI backend and PostgreSQL 16.
- The frontend's server components call the backend over the internal network; the browser calls it directly for
  uploads and images.
- The backend splits API routes, services (uploads, predictions, registry, reports, stats), a reasoning layer
  (template, grounding, optional Ollama) and retrieval.
- Models live outside images, as folders holding `model.pt` and `metadata.json`. They are mounted read-only and
  loaded lazily, and served only if the checkpoint hash matches.

**Model selection.**
- Classification has three baselines of increasing capacity: a small CNN, ResNet-18 (transfer learning optional) and
  a from-scratch ViT, to show the data-size trade-off.
- Detection uses torchvision's Faster R-CNN with a MobileNetV3 FPN: permissive licence and CPU-friendly.
- Segmentation uses a U-Net because pixel masks exist and inference is cheap.
- Anomaly detection uses a convolutional autoencoder trained only on normal parts, because defects are rare and
  diverse.

**Training and evaluation.**
- Each dataset has a manifest with its licence, and its splits are seeded.
- Validation is carved from train only, stratified by defect presence; the test split is evaluated exactly once.
- Leakage is checked by hashing image bytes across splits.
- Pixel metrics (Dice, IoU, P/R) are reported alongside image-level AUROC, because mean Dice over many clean images
  is flattering.
- Anomaly thresholds are calibrated on held-out normal images.
- Synthetic smoke runs exist only to test wiring and are labelled `synthetic_smoke` all the way to the UI.

**RAG and reasoning.**
- Retrieval is deliberately simple (TF-IDF) over a small corpus with a licence on every note.
- Evidence comes from the latest stored prediction per task. With no evidence, no LLM is called.
- A grounding checker rejects numbers not in the evidence, unknown citations, measurement units and certification
  claims, falling back to the template. The LLM can never override a CV result.

**Deployment and trade-offs.**
- CPU wheels avoid gigabytes of CUDA; torch sits in a cached Docker layer.
- Images are built sequentially and jobs run under memory caps, to fit 3.8 GB of WSL memory alongside other
  services.
- Ports bind to loopback only.
- Trade-offs accepted: a template writer over fluent text, TF-IDF over embeddings, and no pretrained weights where
  licence or size was unclear.
- Not claimed: suitability for safety-critical disposition.

**What I'd do next.** Run the KolektorSDD2 notebook and record its metrics, then bring the MVTec AD notebook up to the
same standard. After that: a PatchCore-style anomaly baseline, calibration (reliability diagrams), and Playwright E2E
tests.
