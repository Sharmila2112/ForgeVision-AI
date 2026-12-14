# Engineering decisions

Each entry records what was decided, why, and what was rejected. Dates are
the day the decision was made.

## D-001: Separate CV inference from LLM reasoning
**Decided:** Two services with a JSON contract between them.
**Why:** A language model that can change a prediction makes the system's
outputs untrustworthy. Separation also lets each side be tested and replaced
independently.
**Rejected:** One "agent" that looks at the image and writes the report.

## D-002: Anomaly detection is a primary track
**Decided:** Autoencoder and PatchCore-style experiments on MVTec AD are core deliverables.
**Why:** Real inspection often meets defects that were never labelled. Supervised
classification alone cannot address this.

## D-003: NEU-DET is a baseline, not the headline result
**Decided:** NEU-DET is used for the first supervised comparison only.
**Why:** It is small (1,800 grayscale 200×200 images), and high accuracy on it
says little about industrial inspection.

## D-004: Only verified-license public data; no dataset redistribution
**Decided:** The repository contains no dataset files. Each dataset has a manifest.
**Why:** Several datasets are non-commercial, and redistributing them would
break their terms. See `docs/LICENSING.md`.

## D-005: MVTec AD 2 is deferred
**Decided:** Not downloaded in Phase 1.
**Why:** Roughly 30 GB, registration-gated, and disk use was not approved.
Revisit after MVTec AD results exist.

## D-006: FastAPI with SQLAlchemy 2.0, not an ORM-less design
**Decided:** SQLAlchemy 2.0 with declarative models.
**Why:** It is the mainstream choice for FastAPI projects, and its typed API is
well documented. Raw SQL would be harder to test and evolve.

## D-007: Typed settings via pydantic-settings
**Decided:** One `Settings` class; all configuration comes from `FV_*` environment variables.
**Why:** Invalid configuration fails at startup with a clear error, not at first use.

## D-008: Standard-library JSON logging
**Decided:** A small `JsonFormatter` on top of `logging`.
**Why:** A structured log format is required, but adding `structlog` would add a
dependency for something achievable in about 30 lines. Revisit if logging needs grow.

## D-009: SQLite locally, PostgreSQL under Compose
**Decided:** `FV_DATABASE_URL` defaults to SQLite; Compose sets PostgreSQL.
**Why:** Developers can run the API without Docker. Production-like behaviour
(pgvector, concurrency) is tested against PostgreSQL before Phase 5.
**Verified:** The integration tests (`FV_TEST_POSTGRES_URL`) pass against PostgreSQL 16.

## D-010: Ports bound to 127.0.0.1 and memory limits in Compose
**Decided:** Every published port is localhost-only, and each service has a `mem_limit`.
**Why:** The development machine has 8 GB of RAM, and nothing should be reachable from the local network by default.

## D-011: No migrations tool yet (superseded by D-017)
**Decided:** Alembic is not added in Phase 1 because no tables exist.
**Why:** Adding it with no models would be unnecessary complexity. It arrives with the first table.

## D-012: Next.js standalone output
**Decided:** `output: "standalone"` for the frontend image.
**Why:** It produces a small runtime image without copying `node_modules`.

## D-013: Pinned versions
**Decided:** Exact versions in `requirements.txt`; `package-lock.json` committed.
**Why:** Reproducibility was a stated requirement. Versions were chosen after checking the registries.

## D-014: Python 3.11 minimum, Python 3.12 in the image (superseded, see 2026-12-08 below)
**Decided:** Code runs on 3.11, 3.12 and 3.13; all three pass the test suite.
**Why:** 3.11 is the oldest version the pinned dependencies support comfortably.

## D-015: TypeScript 5.9 rather than the 7.x line
**Decided:** TypeScript 5.9.3.
**Why:** Next.js 16 documents support for the 5.x line; 7.x was not checked against it.

## D-016: Avoid Ultralytics (AGPL-3.0)
**Decided:** Detection (Phase 4) will use torchvision models unless verification shows a problem.
**Why:** AGPL obligations would apply if the service is hosted. Details are in `LICENSING.md`.

## D-017: Alembic migrations (supersedes D-011)

Schema changes go through Alembic. The initial migration creates six tables. `render_as_batch=True` keeps SQLite
migrations working. The backend container runs `alembic upgrade head` before the server starts. Verified on SQLite and PostgreSQL 16.

## D-018: Model registry reads metadata and verifies hashes; the ML package loads lazily

The API lists models by reading `metadata.json` and comparing the checkpoint's SHA-256 with the recorded value. It does
not import the ML package to do this. The ML package (and PyTorch) is imported only when a prediction runs. Without the ML
dependencies the API still starts and reports models as unavailable with the reason.

## D-019: Upload validation in the service layer, before any decoding of untrusted pixels

Size is checked while reading the body, the format is checked by file signature, the image must decode completely, the
pixel count is bounded, and the minimum size is 16 px. Stored files get server-generated names.

## D-020: The language model is optional and its output is never trusted

Reports are built from stored evidence only. A language model is called only when evidence exists and it is reachable.
Its text must pass grounding checks. A failure at any point falls back to the deterministic template and records the reason.
Provider names are `template` and `ollama` only; there is no third "mock" mode.

## D-021: Reference excerpts are data, with three layers of defence

Excerpts are wrapped and labelled as data, control characters are removed and length is capped, and excerpts that contain
instruction-override phrases are dropped and logged. The grounding check is the final layer. This reduces risk; it does not remove it.

## D-022: Reference notes are project-written, with no figures

The knowledge notes contain no numbers. The grounding check rejects any number not in the evidence, so a note cannot introduce
a figure that the report would then repeat. Each note states its licence and that it is not an industry standard.

## D-023: Experiment records come from metadata files, with refusal on hash mismatch

Training runs are recorded by reading the `metadata.json` written by the ML code. A run whose checkpoint no longer matches its
recorded hash is refused. No metric is recomputed or edited on import. MLflow is optional. The adapter logs a run only when `FV_MLFLOW_TRACKING_URI` is set and `mlflow` is installed; the metadata files remain the record of truth.

## D-024: Frontend talks to the backend through two URLs

Server components use `FV_API_INTERNAL_URL` (the Compose service name inside Docker). Browser code uses
`NEXT_PUBLIC_FV_API_URL`, which is compiled into the bundle at build time. The frontend has no model logic; every value shown
comes from the API response.

## D-025: Backend image builds from the repository root, with models mounted rather than baked in

The image needs `ml/forgevision_ml`, so the Compose build context is the repository root. Trained models are mounted read-only
from `backend/models`, so no weights enter an image. PyTorch is installed from the CPU index because the CUDA wheels are
several gigabytes and this project does not use a GPU.

## 2026-12-08 · Runtime dependencies are tested, not trusted

`httpx` was imported at runtime but listed only in `requirements-dev.txt`, so tests passed while the Docker backend
crash-looped. `numpy` had the same problem in the API-only image. Both are now pinned in `requirements.txt`, and
`tests/test_runtime_requirements.py` parses the code to enforce two rules: every third-party import is pinned, and
optional ML packages are never imported at module level. CI also builds and boots the image.

## 2026-12-08 · KolektorSDD2 as the first real benchmark

Chosen over MVTec AD because of its licence (CC BY-NC-SA 4.0, verified on the dataset page) and its direct download
link (MVTec's page has a form). Other reasons: real production images with pixel masks, a size suited to a free T4,
and cheap CPU inference. The U-Net gained a rectangular input, so the 230 × 630 images are not squashed into a square.
It also gained a stratified validation split, early stopping and image-level metrics. Mean Dice alone is misleading
when 89% of test images are clean.

## 2026-12-08 · Synthetic outputs announce themselves

Reports start with `WARNING: not trained on real industrial data: ...` whenever any finding comes from a model
without `status: real_dataset`, and the UI shows a banner. Synthetic models remain useful for wiring tests and demos;
they must never be mistaken for results.

## 2026-12-08 · Dashboard statistics are computed, never seeded

`/api/v1/stats` aggregates stored rows only; the UI shows empty states rather than demo numbers.

## 2026-12-08 · Minimum Python is 3.12 (supersedes D-014)

A local replay of the CI backend job on `python:3.11-slim` failed at install: the pinned `numpy==2.5.5` requires
Python >= 3.12, so the 3.11 matrix entry could not have passed since numpy was pinned. The project runs on 3.12 (Docker
image) and the pins are deliberate, so the supported range is now 3.12+ and the CI matrix is 3.12 and 3.13.
