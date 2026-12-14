# Contributing

Thanks for looking at ForgeVision AI. Issues and pull requests are welcome. Please read the three rules below first:
they matter more than code style.

## Three rules

1. **No invented numbers.** Every metric in code, docs, screenshots or a PR description must come from a run you can
   point to (a notebook output, `metadata.json`, a CI log). Models trained on generated data keep
   `status: synthetic_smoke`, and the UI and reports must keep labelling them.
2. **No dataset files or weights in the repository.** Respect each dataset's licence; never bypass a download form.
   KolektorSDD2 and MVTec AD are CC BY-NC-SA 4.0, so weights trained on them are non-commercial and stay out of git.
3. **No secrets.** `.env` is git-ignored. Use `.env.example` for new settings, with a placeholder value.

## Set up

Requirements: Docker with Compose. Node.js and a local Python are optional, because everything runs in containers.

```bash
cp .env.example .env            # then set FV_DB_PASSWORD
docker compose up -d --build    # frontend :3000, API :8000, PostgreSQL :5433
curl localhost:8000/api/v1/health
```

Synthetic smoke models for local testing: see "Optional: synthetic smoke models" in `README.md`.

## Tests

Every command is in [`docs/TESTING.md`](docs/TESTING.md). They run in memory-capped containers, so they also work on an
8 GB laptop. Before opening a PR, run at least:

- the ML suite (`ml/tests`),
- the backend suite (`backend/tests`), with smoke models if you touched inference or the API,
- the frontend typecheck and build, if you touched `frontend/`.

CI (`.github/workflows/ci.yml`) runs the same suites on Python 3.12 and 3.13, plus PostgreSQL, Docker image and Compose checks.

## Project conventions

- **Backend runtime imports are pinned.** Anything imported by `backend/app` must be in `backend/requirements.txt`.
  torch, torchvision, scikit-learn, mlflow and `forgevision_ml` may only be imported lazily inside functions.
  `backend/tests/test_runtime_requirements.py` enforces both rules.
- **Notebooks are generated.** Edit `ml/scripts/make_notebooks.py` and run it. Do not edit the `.ipynb` JSON by hand.
- **ML changes reach the API only after** `docker compose build backend`, because the image bakes in `ml/forgevision_ml`.
- **Database changes need an Alembic migration** in `backend/migrations/versions/`, tested by `tests/test_migrations.py`.
- **Errors use the JSON envelope** in `backend/app/core/errors.py` (`{"error": {"code", "message"}}`).
- Python: type hints on public functions, `from __future__ import annotations`. TypeScript: strict mode; `tsc --noEmit` must pass.

## Pull requests

Keep a PR to one change. Fill in the template: it asks how you verified the change and whether any number in it came
from a real run.
