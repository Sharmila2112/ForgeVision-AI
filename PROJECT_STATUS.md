# Project status

**The single, current source of truth is [EXECUTION_STATUS.md](EXECUTION_STATUS.md)**: what is verified (with the
command that proved it), what is pending, and the exact next actions. This file summarises it.

As of 2026-12-08:

- **Running and verified on the owner's machine** (Docker Desktop, WSL2, 8 GB): PostgreSQL 16, FastAPI backend,
  Next.js frontend. Covered: health, readiness, Swagger, CORS, upload → predictions → explanation artifacts → grounded
  report → history, error handling, and persistence across restarts.
- **Tests:** ML 98 passed · backend 91 passed (3 PostgreSQL-only skips) · PostgreSQL 16 integration 4 passed, with
  the Alembic upgrade/downgrade cycle · backend also passes on Python 3.13 · frontend typecheck and production build
  passed · API-only Docker image boots · workflow passes actionlint. Supported Python: 3.12+.
- **Models:** synthetic smoke models only, labelled everywhere. No real-data metric exists yet.
- **Real data:** four notebooks are complete and dry-run tested on synthetic stand-in data: KolektorSDD2 segmentation
  (U-Net), classification (ResNet-18) and anomaly detection (autoencoder), plus MVTec AD anomaly detection (one
  category; you download the archive through MVTec's form). None has run on real data yet (docs/MODEL_TRAINING.md).
  NEU-DET is blocked on licence.
- **Import path:** a notebook-style bundle → `import_model.py` → served as `real_dataset`, preferred over synthetic,
  report without warning. This is covered by a backend regression test.
- **Repository audit:** gitleaks clean; no secrets, datasets or weights would be committed.
- **GitHub:** https://github.com/Sharmila2112/ForgeVision-AI; all 8 CI jobs pass on `main` (2026-12-14).
- **Not yet run:** browser-automated
  E2E (screenshots only).
