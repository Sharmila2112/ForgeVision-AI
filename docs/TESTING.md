# Testing

All counts below were produced on 2026-12-08 inside the `forgevision-backend` image (Python 3.12, CPU PyTorch 2.15.0),
one suite at a time with a memory cap.

| Suite | What it covers | Result |
|---|---|---|
| `ml/tests` (98) | data validation, leakage checks, splits, metrics (classification, detection mAP, Dice/IoU, AUROC), Grad-CAM, U-Net shapes, rectangular U-Net with early stopping and image-level metrics, synthetic end-to-end pipeline, notebook JSON validity and licence gates, manifests, Grad-CAM layer per architecture (CNN, ResNet-18; ViT refused), reproducible and complete Colab bundle | 98 passed |
| `backend/tests` (91 + 3 PostgreSQL-only) | upload validation (signature, MIME, size, decode), artifact path traversal, missing models, prediction errors, inspections API with smoke models, detect/segment through the API, report grounding (invented numbers/citations/units rejected), synthetic-model warning line, LLM fallback, prompt injection, stats and search (LIKE wildcards literal, SQL-ish input inert), model importer (zip slip, checksum, overwrite), runtime-dependency regression tests, real-model import end to end (notebook-style bundle → importer → preferred over synthetic → no report warning) | 91 passed, 3 skipped |
| PostgreSQL 16 integration | sessions, readiness, migrations, search/ILIKE ESCAPE and stats on the real dialect | 4 passed |
| Frontend | `tsc --noEmit`, `next build` | passed |
| Live stack | health, readiness, Swagger, CORS, upload → predictions → artifacts → report → history, error codes (400/404/413/415/422), persistence across `docker compose restart db backend` | passed (curl) |
| Visual | headless Chromium screenshots of every page, desktop and 390 px mobile (`docs/screenshots/`) | inspected |

## Run them on a low-memory machine

```bash
# ML tests
docker run --rm --memory=1200m -e OMP_NUM_THREADS=2 -v "$PWD":/src:ro --entrypoint sh forgevision-backend:latest -c \
  'python -m venv --system-site-packages /tmp/v && /tmp/v/bin/pip install -q pytest==9.2.0 && cp -r /src/ml /tmp/ml && cd /tmp/ml && PYTHONPATH=/tmp/ml /tmp/v/bin/python -m pytest -q'

# Backend tests with the synthetic smoke models (train them first, see README)
docker run --rm --memory=1200m -e OMP_NUM_THREADS=2 -e FV_SMOKE_MODEL_DIR=/src/ml/artifacts/smoke -v "$PWD":/src:ro --entrypoint sh forgevision-backend:latest -c \
  'python -m venv --system-site-packages /tmp/v && /tmp/v/bin/pip install -q pytest==9.2.0 && cd /src/backend && PYTHONPATH=/src/ml:/src/backend /tmp/v/bin/python -m pytest -q'

# PostgreSQL tests against ForgeVision's own database container (create forgevision_test once)
docker exec forgevision-db-1 psql -U forge -d forgevision -c "CREATE DATABASE forgevision_test"
set -a; . ./.env; set +a
docker run --rm --memory=800m --network forgevision_default -e PGPW="$FV_DB_PASSWORD" -v "$PWD":/src:ro --entrypoint sh forgevision-backend:latest -c \
  'python -m venv --system-site-packages /tmp/v && /tmp/v/bin/pip install -q pytest==9.2.0 && cd /src/backend && FV_TEST_POSTGRES_URL="postgresql+psycopg://forge:${PGPW}@db:5432/forgevision_test" PYTHONPATH=/src/ml:/src/backend /tmp/v/bin/python -m pytest -q tests/test_postgres_integration.py tests/test_migrations.py'
```

Synthetic images are used only for infrastructure tests and are labelled synthetic. Real model evaluation happens in
the training notebook on the dataset's held-out test split.

## Regression tests added in this sprint

- `test_runtime_requirements.py`: every third-party import in `backend/app` must be pinned in `requirements.txt`, and
  optional ML packages may never be imported at module level. This guards both real startup crashes found in this
  sprint: `httpx` was only in the dev requirements, and `numpy` was imported by the API but missing from the
  API-only image.
- `test_stats_and_search.py`, PostgreSQL search test, `test_import_model.py`, `test_segmentation_real_options.py`, and
  the synthetic-model warning test in `test_detect_segment.py`.
- `backend/tests/test_real_model_import.py`: trains a tiny ResNet-18 and autoencoder on a non-synthetic fixture
  manifest, zips them exactly like the notebooks' export cell, imports them with `import_model.py`, and checks through
  the API that they are served as `real_dataset`, beat a synthetic model for the same task, produce a Grad-CAM
  (regression: ResNet-18 had no `target_layer`, so every classification request would have failed) and yield a report
  without the synthetic-model warning.
- `ml/tests/test_colab_bundle.py`: two builds are byte-identical; every `forgevision_ml` module imports from the
  extracted zip in an isolated interpreter; every manifest a notebook references is inside; only code and manifest
  file types are allowed (a stray `.pt` stops the build).
- `test_postgres_integration.py` now builds its schema with `alembic upgrade head` instead of `create_all()`, which
  left unstamped tables and made the CI step `alembic upgrade head` fail with `DuplicateTable` afterwards.

## Notebook dry runs (synthetic stand-in data, not results)

Each notebook's code cells are flattened into one script with a few logged substitutions (licence gate on, archive
path, expected counts for the stand-in, 2–3 epochs, batch 4) and run in a memory-capped backend container on a
generated archive with the real dataset's folder layout. 2026-12-08:

| Notebook | Cells run | Peak memory | Exported bundle imports? |
|---|---|---|---|
| `kolektorsdd2_segmentation` | all | (earlier session) | yes |
| `kolektorsdd2_classification` (with `COMPARE = True`) | all | 835 MB | yes |
| `kolektorsdd2_anomaly` | all | 570 MB | yes |
| `mvtec_ad_anomaly` (fake two-category `.tar.xz`, one extracted) | all | 390 MB | yes |

The metrics these runs print come from generated images and mean nothing. The dry-run bundles say `real_dataset`
(their manifests are real-dataset manifests), so they are imported only into throwaway folders, never `backend/models/`.

## Local CI replay (2026-12-08)

| CI job | Local equivalent | Result |
|---|---|---|
| lint | `rhysd/actionlint` on the workflow | clean (after renaming an unused loop variable) |
| backend, Python 3.13 | `python:3.13-slim`, CPU torch + `requirements-dev.txt`, `pytest -q` | 91 passed, 3 skipped |
| backend, Python 3.11 | `python:3.11-slim` | **install fails**: `numpy==2.5.5` needs Python ≥ 3.12 → matrix changed to 3.12/3.13 |
| backend-postgres | pytest then `alembic upgrade/downgrade base/upgrade` on an empty `forgevision_test` | 4 passed; cycle clean |
| compose | `docker compose config -q` | valid |
| ml | memory-capped ML command above | 98 passed |
| backend-with-models | memory-capped backend command above with `FV_SMOKE_MODEL_DIR` | 91 passed, 3 skipped (PostgreSQL-only) |
| docker-images | `docker build --build-arg INSTALL_ML=0`, boot on SQLite | `/health`, `/health/ready`, `/stats`, `/models`, `/docs` all 200; `ml_dependencies_installed: false` |
| frontend | `tsc --noEmit` in `node:22-alpine`; `next build` inside `docker compose build frontend` | passed |
