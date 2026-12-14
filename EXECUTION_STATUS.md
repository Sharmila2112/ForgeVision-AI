# Execution status

Single source of truth for the production-readiness sprint. Update after every verified step.
Last updated: 2026-12-08, end of session 3.

## 1. What was broken, and the root causes

| # | Symptom | Root cause (from logs) | Fix | Proof |
|---|---|---|---|---|
| 1 | `localhost:8000` refused connections; UI said "Backend: Unreachable (TypeError)" | Backend crash-looped: `ModuleNotFoundError: No module named 'httpx'`. It is imported by `app/reasoning/providers.py` but was listed only in `requirements-dev.txt`, so tests passed while the image failed. | `httpx==0.29.0` added to `backend/requirements.txt`; Dockerfile installs torch first (cached layer) | container healthy; `/health` 200 |
| 2 | (latent) The API-only image (`INSTALL_ML=0`) could not start | `app/services/predictions.py` imports `numpy` at module level; numpy came only from the ML layer | `numpy==2.5.5` pinned in runtime requirements | API-only image boots; `/health`, `/ready`, `/docs` 200; upload stored with "unavailable" reasons |
| 3 | Exit 137 during smoke training and tests | SIGKILL of an **uncapped** container running pip, two training jobs and pytest with torch's default 8 threads while WSL had ~1.9 GB free. Most likely the OOM killer; not provable afterwards because the container was `--rm`. | One job at a time, `--memory` caps, 2 threads, `--threads` flag on the smoke scripts | measured peaks: 620 MiB and 923 MiB; `oom_kill 0` |
| 4 | `backend/models` not writable | Docker created the bind-mount folder as root | ownership set to uid 1000 through a throwaway container | smoke models copied in |
| 5 | KolektorSDD2 notebook could not have worked | Wrong relative paths after `chdir`; no download; manual layout conversion; training ignored the GPU; no early stopping | notebook rewritten (see §3) | dry run end to end |
| 6 | (latent, session 3) Any real **ResNet-18** classifier would have failed every classify request | `ClassifierPredictor.explain` used `model.target_layer`, which only the small CNN has; the backend treats the exception as an inference failure | `find_target_layer()`: CNN `target_layer`, ResNet `layer4`, ViT → `ExplanationUnavailable`; backend keeps the prediction and adds `explanation_note` | found by the classification notebook dry run; `ml/tests/test_preprocess_and_gradcam.py`, `backend/tests/test_real_model_import.py` |
| 7 | (latent) CI `backend (3.11)` could never pass | `numpy==2.5.5` requires Python ≥ 3.12 | supported range is 3.12+; CI matrix 3.12/3.13; DECISIONS entry supersedes D-014 | `python:3.11-slim` install fails; `python:3.13-slim` 91 passed |
| 8 | (latent) CI `backend-postgres` would fail at `alembic upgrade head` | the PostgreSQL search test built tables with `create_all()` (no Alembic stamp) → `DuplicateTable` | the test now runs `alembic upgrade head` | replayed on an empty `forgevision_test`: tests pass, upgrade/downgrade/upgrade clean |
| 9 | (latent) ResNet-18 training crashed when the last batch had one image at small input sizes | BatchNorm needs > 1 value per channel | training loader drops only a single-image tail | regression test with 32 px ResNet |

All dependency pins (torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy 2.5.5, scikit-learn 1.9.1, fastapi 0.165.2,
uvicorn 0.56.0, pillow 13.0.0, …) were checked by actually installing them on Python 3.12 in the image. They are
valid, and torch is the CPU build.

## 2. Verified results

| Area | Result |
|---|---|
| Stack | `forgevision-db-1` (healthy, host 5433), `forgevision-backend-1` (healthy, 8000), `forgevision-frontend-1` (3000). n8n and n8n-postgres untouched. |
| HTTP | health 200 · readiness `database: ok` · Swagger 200 · CORS allows `http://localhost:3000` · frontend container reaches `backend:8000` · all pages 200, unknown inspection 404 |
| E2E (synthetic test images, labelled) | upload 201 → classify + anomaly → Grad-CAM and heatmap PNGs → detect and segment → grounded report (starts with the synthetic WARNING) → history search `q=plate&task=segment` → stats |
| Error handling | unknown task 400 · missing inspection 404 · artifact traversal 404/400 · text-as-PNG 415 · GIF 415 · no file 422 · 11 MB 413 · SQL-ish query 422 |
| Persistence | `docker compose restart db backend` keeps inspections, predictions, reports and artifacts |
| Tests (rebuilt image, session 3) | ML **98 passed** (peak 936 MB) · backend with smoke models **91 passed**, 3 PostgreSQL-only skips (peak 1.22 GB) · PostgreSQL 16 **4 passed** + Alembic cycle · backend on Python 3.13 **91 passed** · frontend `tsc` and `next build` passed · API-only image boots · actionlint clean · `oom_kill 0` everywhere |
| Visual | headless Chromium screenshots of every page at 1440 px and 390 px, inspected, in `docs/screenshots/` |

## 3. Work completed this sprint

- **Backend:**
  - `GET /api/v1/stats`; inspection list with `q`/`task` filters and richer summaries (class, confidence, anomaly
    flag, model statuses, report count).
  - Registry exposes provenance and held-out test metrics.
  - Reports warn when a model is not real-data-trained.
  - `scripts/import_model.py`: zip-slip safe, schema check, SHA-256 verification, atomic install, `--dry-run`/`--replace`.
- **ML:**
  - U-Net training gained device auto (GPU), a rectangular input, flip augmentation, a stratified validation split,
    early stopping with best-weight restore, and image-level AUROC/P/R/FPR.
  - Inference supports rectangular models.
  - Smoke scripts take `--out/--data/--threads`.
- **Notebook:** `kolektorsdd2_segmentation.ipynb`, complete:
  - Licence gate, code via fork or bundle, GPU check, official download with fallback.
  - Conversion, count and leakage checks, then training, a single test evaluation, figures, per-image CSV and the
    export bundle.
  - `ml/scripts/make_colab_bundle.py` builds the code bundle.
  - Dry run: every cell executed on a synthetic stand-in archive.
- **Frontend redesign:**
  - Dark industrial dashboard with sidebar navigation.
  - Overview: system tiles, KPIs, charts and recent inspections.
  - Workspace: drag and drop, per-task model provenance, step progress.
  - Inspection page: layered viewer (boxes, Grad-CAM, heatmap, mask), result cards, run-task buttons and the report
    panel.
  - History with search, filter and pagination; Model Lab with provenance, metrics, comparison and architectures.
  - Empty, error and loading states; synthetic banner; responsive layout.
- **Tests added:**
  - Runtime-requirement and module-level-import guards.
  - Stats and search, on SQLite and PostgreSQL.
  - Importer (10 cases) and the synthetic warning.
  - U-Net real-data options and the image-level metrics maths.
- **CI added:**
  - `backend-with-models`: trains the smoke models so no API test skips.
  - `docker-images`: builds the API-only image and boots it; builds the frontend image.
- **Docs:**
  - README (Mermaid diagrams, real test counts), ARCHITECTURE (Mermaid), MODEL_TRAINING, TESTING, TROUBLESHOOTING.
  - DEMO_SCRIPT, PORTFOLIO (resume bullets, interview notes), DECISIONS entries, EXPERIMENT_LOG entries.
  - CLAUDE.md, PROJECT_STATUS and TODO refreshed.

### Session 3 (2026-12-08)

- **Notebooks** (generated by `ml/scripts/make_notebooks.py`; 5 notebooks, every one licence-gated):
  - New `kolektorsdd2_classification.ipynb` (ResNet-18 ImageNet init, balanced weights, early stopping on balanced
    accuracy, Grad-CAM figures, optional CNN/ViT comparison).
  - New `kolektorsdd2_anomaly.ipynb` (autoencoder on clean training images only, calibrated threshold, pixel AUROC).
  - `mvtec_ad_anomaly.ipynb` rewritten: you download through the official form; the notebook extracts one category
    from your archive, writes a manifest, validates, trains and exports.
  - New manifests `kolektorsdd2_classification.yaml`, `kolektorsdd2_anomaly.yaml`.
  - Trainers: classifier and autoencoder gained `device`, `patience` with best-weight restore, classifier
    `class_weighting` and `augment`.
  - **Dry runs** (synthetic stand-in archives, memory-capped container): classification (with comparison), anomaly and
    MVTec ran every cell; each exported bundle passed `import_model.py` into a throwaway folder. Details in
    docs/TESTING.md. Not runs on real data.
- **Colab bundle**: `make_colab_bundle.py` is now deterministic (sorted entries, fixed timestamps and permissions),
  refuses non-code file types and embeds `BUNDLE_CONTENTS.txt`; `ml/tests/test_colab_bundle.py` (6 tests). Two builds
  gave the same SHA-256.
- **Real-vs-synthetic**: `backend/tests/test_real_model_import.py` (3 tests) covers notebook-style export → importer →
  served as `real_dataset` → preferred over synthetic → report without warning. Frontend: the workspace picks the model
  the backend will actually use (`servingModel`, mirrors `select_model`); the overview banner lists only synthetic
  models that serve a task; Model lab shows **Serving / Standby / Unavailable**.
- **Repository audit** (scratch copy with `git init`, nothing committed): 190 files would be staged; gitleaks: no
  leaks; no `.env` value, email or home path in staged files; no datasets, weights, archives or databases; largest file
  is a 375 KB screenshot. `.gitignore` gained `runs/`, `ml/runs/`, `*-bundle.zip`.
- **Docs**: SECURITY.md, CONTRIBUTING.md, `.github/pull_request_template.md`, 90-second recruiter demo
  (docs/DEMO_SCRIPT.md), docs/INTERVIEW_QA.md, README/TESTING/MODEL_TRAINING/PORTFOLIO/EXPERIMENT_LOG updated.
- **Local CI replay**: see docs/TESTING.md §"Local CI replay".

## 4. Live stack state

- `backend/models/` holds the four **synthetic_smoke** models (copied from `ml/artifacts/smoke`) for the demo. Delete
  those folders to return to the "no models" state.
- Database has 2 inspections from synthetic test images (`synthetic_scratch.png`, `synthetic_plate_02.png`).
- `forgevision_test` database in `forgevision-db-1` was recreated empty in session 3 and is now migrated to head
  (`fa3df1450b35`) by the replayed CI job.
- Backend and frontend images were rebuilt from the current code and are running.

## 5. Remaining — exact next actions

1. **manual:** rebuild the code bundle (`python3 ml/scripts/make_colab_bundle.py`; the Grad-CAM fix is in it) and run
   the KolektorSDD2 notebooks on a Colab T4: segmentation first, then classification and anomaly if time allows. Then
   `python3 backend/scripts/import_model.py <bundle.zip>` for each.
2. Record each run's real metrics in EXPERIMENT_LOG.md (pending entries exist), then update the README status line,
   the bracketed bullet in docs/PORTFOLIO.md and the "What results do you have?" answer in docs/INTERVIEW_QA.md.
3. Optionally delete the smoke models from `backend/models/` so the demo shows only the real model for segmentation.
   Classify, anomaly and detect will then report "no model", which is honest.
4. **Done 2026-12-14:** repository on GitHub (https://github.com/Sharmila2112/ForgeVision-AI, branch `main`). The first
   CI run failed one job: `ml/scripts/train_smoke.py` did not put `ml/` on `sys.path` when run directly (it only
   worked inside the backend image). Fixed in commit `131a80e`; CI run 49347517378 passed all 8 jobs.
5. **manual, optional:** MVTec AD: fill in the official download form, then run `mvtec_ad_anomaly.ipynb` with your
   archive.

## 6. Low-memory rules (8 GB laptop, ~3.8 GB WSL)

- One heavy job at a time: `docker run --memory=<cap> --memory-swap=<cap> --cpus=2 -e OMP_NUM_THREADS=2`.
- Build images sequentially. Never train real models locally.
- Never prune Docker volumes or touch n8n / n8n-postgres.
