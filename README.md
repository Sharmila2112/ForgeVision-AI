# ForgeVision AI

**Industrial visual inspection with traceable model outputs, visual explanations and evidence-grounded reports.**

ForgeVision AI takes an image of a manufactured part, runs whichever trained computer-vision models are available
(classification, anomaly detection, object detection, defect segmentation), stores every result against the exact
checkpoint that produced it, shows *why* the model decided (Grad-CAM, anomaly heatmap, boxes, masks) and writes an
inspection report that may only restate stored evidence. If no model can run, it says so instead of guessing.

> **Current status (2026-12-08).** The full stack (FastAPI, PostgreSQL 16, Next.js) runs in Docker Compose and is verified
> end to end on an 8 GB laptop. Test suites: 98 ML, 91 backend (+3 PostgreSQL-only), 4 PostgreSQL integration tests passing.
> **All models trained so far are synthetic smoke models** (labelled as such everywhere). The first real-data
> benchmarks on **KolektorSDD2** (U-Net segmentation, ResNet-18 classification, autoencoder anomaly detection) have
> complete, dry-run-tested Colab notebooks ready to execute on a free GPU; they have **not yet been run**, so no
> real-data metric is claimed anywhere. See [EXECUTION_STATUS.md](EXECUTION_STATUS.md).

![Dashboard](docs/screenshots/overview.png)

## Highlights

| Area | What is implemented |
|---|---|
| Computer vision | Small CNN, ResNet-18 and ViT-small classifiers · Faster R-CNN (MobileNetV3-FPN) detector · U-Net segmentation (square or rectangular input) · convolutional autoencoder anomaly detector trained on normal images only |
| Explainability | Grad-CAM, reconstruction-error heatmaps, detector box overlays, segmentation mask overlays |
| Evaluation | Confusion matrix, macro P/R/F1, ROC-AUC · VOC-style mAP@0.5 and mAP@0.5:0.95 · Dice, IoU, pixel P/R · image-level AUROC and decision P/R/FPR · threshold calibration on held-out normal images |
| Data hygiene | Manifest per dataset with licence field · seeded, stratified splits · cross-split duplicate (leakage) checks · mask/box validation |
| Model registry | `metadata.json` per model (architecture, classes, input size, dataset, licence, splits, seed, metrics) · SHA-256 checkpoint verification · real-dataset models preferred over synthetic · lazy CPU loading |
| Reasoning | TF-IDF retrieval over a small, licensed knowledge base · deterministic template writer (default) · optional local Ollama LLM, accepted only if every number and citation is grounded in the evidence |
| Product | Dark industrial dashboard: live stats, drag-and-drop inspection workspace, layered image viewer, history search/filter, model lab with provenance and metrics |
| Engineering | Alembic migrations · PostgreSQL integration tests · upload validation (signature, decode, size, pixel budget) · path-traversal-safe artifacts · Docker images with health checks · GitHub Actions incl. image boot test |

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|HTTP :3000| FE[Next.js 16 frontend<br/>server components + client workspace]
    FE -->|server side: http://backend:8000| API
    U -->|uploads, images: http://localhost:8000| API
    subgraph Backend [FastAPI backend :8000]
        API[api/v1<br/>inspections · models · stats · experiments · health]
        SVC[services<br/>uploads · predictions · registry · reports · stats]
        RS[reasoning<br/>template · grounding · optional Ollama]
        RAG[rag<br/>TF-IDF over knowledge/]
        API --> SVC --> RS
        RS --> RAG
    end
    SVC -->|SQLAlchemy| DB[(PostgreSQL 16<br/>own container, host :5433)]
    SVC -->|lazy load, SHA-256 checked| M[[backend/models/*<br/>model.pt + metadata.json]]
    M -.produced by.- ML[ml/forgevision_ml<br/>train · evaluate · explain]
    ML -.runs on.- NB[Colab / Kaggle notebooks]
```

```mermaid
sequenceDiagram
    participant UI as Inspection workspace
    participant API as FastAPI
    participant REG as Model registry
    participant DB as PostgreSQL
    UI->>API: POST /inspections (PNG/JPEG)
    API->>API: validate signature, decode, size, pixel budget; SHA-256
    API->>REG: best model per task (real_dataset > synthetic_smoke, hash must match)
    REG-->>API: predictor (CPU) or "unavailable: reason"
    API->>DB: inspection + predictions (model version, status, ms) + artifacts
    UI->>API: POST /inspections/{id}/predictions/detect|segment (optional)
    UI->>API: POST /inspections/{id}/report
    API->>API: evidence from stored outputs → retrieve notes → write → grounding check
    API->>DB: report (provider, grounded, citations, evidence)
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · design decisions: [docs/DECISIONS.md](docs/DECISIONS.md)

## Quick start (Docker)

Requires Docker Desktop (WSL2 on Windows). Every port is bound to `127.0.0.1`. The stack uses its own network,
PostgreSQL container and volumes, and does not touch other containers (for example an existing n8n + Postgres on 5432).

```bash
cp .env.example .env              # set FV_DB_PASSWORD to any local value
docker compose build backend      # build one at a time on low-memory machines
docker compose build frontend
docker compose up -d
```

| Service | URL |
|---|---|
| Web interface | http://localhost:3000 |
| API docs (Swagger) | http://localhost:8000/docs |
| Health / readiness | http://localhost:8000/api/v1/health · `/api/v1/health/ready` |
| PostgreSQL (host access) | `127.0.0.1:5433` (container port 5432) |

Stop with `docker compose stop` (keeps data) or `docker compose down` (keeps the named volumes `pgdata`, `fvdata`).
Never use `docker compose down -v` unless you intend to delete ForgeVision's database and uploads.

Without any model in `backend/models/`, uploads are stored and the interface explains that no model is available.

### Optional: synthetic smoke models (infrastructure demo only)

```bash
# Run one at a time; each peaks below 1 GB RAM with 2 threads.
docker run --rm --memory=1200m -e OMP_NUM_THREADS=2 -e PYTHONPATH=/w/ml -v "$PWD/ml":/w/ml -w /w \
  --entrypoint python forgevision-backend:latest ml/scripts/train_smoke.py --out ml/artifacts/smoke --data /tmp/syn --threads 2
docker run --rm --memory=1500m -e OMP_NUM_THREADS=2 -e PYTHONPATH=/w/ml -v "$PWD/ml":/w/ml -w /w \
  --entrypoint python forgevision-backend:latest ml/scripts/train_smoke_tasks.py --out ml/artifacts/smoke --data /tmp/syn --threads 2
cp -r ml/artifacts/smoke/* backend/models/
```

These are trained on generated shapes. The UI shows a banner and every report begins with
`WARNING: not trained on real industrial data`. Remove the folders from `backend/models/` to go back.

## Real-data training (KolektorSDD2, free Colab GPU)

Full guide: [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md). In short:

1. `python3 ml/scripts/make_colab_bundle.py` → `dist/forgevision_colab_bundle.zip` (code only).
2. Open `ml/notebooks/kolektorsdd2_segmentation.ipynb` in Colab, choose a **T4 GPU** runtime, upload the bundle.
3. Read the CC BY-NC-SA 4.0 licence, set `LICENCE_CONFIRMED = True`, **Run all**.
4. Download `kolektorsdd2-unet-bundle.zip`, then `python3 backend/scripts/import_model.py ~/Downloads/kolektorsdd2-unet-bundle.zip`.
5. Record the printed test metrics in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

The same bundle runs the other notebooks; each has a licence gate and exports a bundle for the same importer.
All were dry-run end to end on synthetic stand-in data (not executed on the real datasets yet):

| Notebook | Task | Dataset (licence) | Model |
|---|---|---|---|
| `kolektorsdd2_segmentation.ipynb` | defect masks | KolektorSDD2 (CC BY-NC-SA 4.0) | U-Net, 232 × 640 input |
| `kolektorsdd2_classification.ipynb` | `no_defect` / `defect` | KolektorSDD2, labels from the official masks | ResNet-18 (ImageNet init); optional small-CNN/ViT comparison |
| `kolektorsdd2_anomaly.ipynb` | unsupervised anomaly | KolektorSDD2, clean training images only | convolutional autoencoder |
| `mvtec_ad_anomaly.ipynb` | unsupervised anomaly, one category | MVTec AD (CC BY-NC-SA 4.0; download via the official form yourself) | convolutional autoencoder |

The importer checks zip paths, metadata and the checkpoint SHA-256, then installs atomically. The running backend
serves the model on the next request; real-dataset models take precedence over synthetic ones.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/inspections` | Upload a PNG/JPEG (≤ 10 MB); runs classification and anomaly if available |
| GET | `/api/v1/inspections?q=&task=&limit=&offset=` | Inspections, newest first; filename search and task filter |
| GET | `/api/v1/inspections/{id}` | One inspection with predictions and unavailable tasks |
| GET | `/api/v1/inspections/{id}/image` | Original image, byte for byte |
| GET | `/api/v1/inspections/{id}/artifacts/{name}` | Grad-CAM, anomaly heatmap, boxes or mask PNG |
| POST | `/api/v1/inspections/{id}/predictions/{task}` | Run `classify`, `anomaly`, `detect` or `segment` |
| POST | `/api/v1/inspections/{id}/report` | Generate an evidence-grounded report |
| GET | `/api/v1/inspections/{id}/reports` | Reports, newest first |
| GET | `/api/v1/stats` | Dashboard aggregates computed from stored rows |
| GET | `/api/v1/models` | Registered models, availability, provenance and test metrics |
| GET | `/api/v1/experiments` | Imported training runs |
| GET | `/api/v1/health` · `/api/v1/health/ready` | Liveness · database readiness |

Errors share one envelope: `{"error": {"code": "...", "message": "..."}}`.

## Tests

| Suite | Command | Result (2026-12-08) |
|---|---|---|
| ML package | `cd ml && pytest -q` | 98 passed |
| Backend (SQLite, with smoke models) | `cd backend && FV_SMOKE_MODEL_DIR=../ml/artifacts/smoke pytest -q` | 91 passed, 3 skipped (PostgreSQL-only) |
| Backend on PostgreSQL 16 | `FV_TEST_POSTGRES_URL=postgresql+psycopg://forge:<pw>@127.0.0.1:5433/forgevision_test pytest -q tests/test_postgres_integration.py tests/test_migrations.py` | 4 passed |
| Frontend | `npm run typecheck && npm run build` | passed |
| Workflow lint | `actionlint` (Docker image `rhysd/actionlint`) | no findings |
| API-only image boot | see `docker-images` job in `.github/workflows/ci.yml` | boots, `/health` 200 |

Python 3.12+ (the pinned numpy 2.5 requires it). On an 8 GB machine run suites one at a time; see [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
Testing details: [docs/TESTING.md](docs/TESTING.md).

## Data, licences and honesty rules

- No dataset or trained weight is committed. KolektorSDD2 and MVTec AD are **CC BY-NC-SA 4.0** (non-commercial);
  NEU-DET's licence is unverified and its notebook is blocked. See [docs/LICENSING.md](docs/LICENSING.md).
- Every metric shown in the UI or docs is read from the evaluation output of an actual run. Synthetic runs are
  labelled synthetic. No number is copied from a paper.
- The report writer cannot introduce numbers, units, certifications or citations that are not in the evidence.
- This is decision support for a portfolio project, **not** a validated system for safety-critical disposition.

## Documentation

[EXECUTION_STATUS.md](EXECUTION_STATUS.md) · [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
[docs/DECISIONS.md](docs/DECISIONS.md) · [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md) · [docs/TESTING.md](docs/TESTING.md) ·
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) · [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) · [docs/PORTFOLIO.md](docs/PORTFOLIO.md) ·
[docs/LICENSING.md](docs/LICENSING.md) · [docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md) · [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md) ·
[SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## Known limitations

- No real-data result yet: the KolektorSDD2 and MVTec notebooks are dry-run tested but not executed on the real data (they need a free Colab/Kaggle GPU session).
- Synthetic smoke models are wiring checks; the smoke detector and U-Net have not learned their toy tasks.
- ViT-small is trained from scratch; the detector uses no pretrained weights.
- Heatmaps and scores are model outputs, not measurements. Reports need human review.
- The knowledge base is three project-written notes, not an industry standard.
- Browser-level E2E automation is limited to screenshots; uploads were verified through the same HTTP calls the UI makes.

## Licence

Code: MIT. Knowledge notes in `backend/knowledge/`: CC BY 4.0. Datasets and trained weights: their own licences.
