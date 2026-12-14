# ForgeVision AI — permanent instructions for coding agents

## Project
Industrial inspection platform: FastAPI backend (`backend/`), Next.js frontend (`frontend/`), PyTorch ML package
(`ml/forgevision_ml`), PostgreSQL 16, Docker Compose. Current state and next actions: `EXECUTION_STATUS.md`.
Update that file after every verified step.

## Hardware constraints (owner's laptop)
- Windows 11 + WSL2 Ubuntu, 8 GB physical RAM, **~3.8 GB visible to WSL/Docker**, Intel iGPU, **no NVIDIA GPU**.
- Never train real models locally; real training runs in `ml/notebooks/*.ipynb` on free Colab/Kaggle GPUs.
- Run heavy jobs **one at a time** with caps: `docker run --memory=<cap> --memory-swap=<cap> --cpus=2 -e OMP_NUM_THREADS=2`.
  Smoke scripts take `--threads 2`. Build images sequentially (`docker compose build backend`, then `frontend`).
- Do not raise the WSL memory limit.
- No Node.js on the host: run `npm`/`tsc` inside `node:22-alpine` or through the frontend Docker build.
- System Python is 3.14; project Python is 3.12, used inside the backend image.

## Protected resources — never touch
- Containers `n8n` (host 5678) and `n8n-postgres` (host 5432), their volumes, networks and data.
- No `docker system prune`, `docker volume prune`, `docker compose down -v`, or removal of non-ForgeVision containers.
- ForgeVision uses its own compose project `forgevision`, network `forgevision_default`, DB on host port **5433**.
- Integration tests use database `forgevision_test` inside `forgevision-db-1` only.

## Honesty rules (non-negotiable)
- Never fabricate metrics, screenshots or results. Every number must come from an actual run's output.
- Synthetic models are `status: synthetic_smoke` and must stay labelled in the UI, reports and docs.
- Do not claim a notebook was executed unless it was; say "dry-run on synthetic stand-in" when that is what happened.
- No paid APIs or services. The LLM provider is optional and off by default (`FV_LLM_PROVIDER=template`).
- Respect dataset licences: no redistribution; CC BY-NC-SA datasets and derived weights stay non-commercial and uncommitted.
- Never print or commit secrets (`.env`); redact `FV_DB_PASSWORD` from command output.

## Engineering rules
- Runtime imports in `backend/app` must be pinned in `backend/requirements.txt`. Optional ML packages (torch, torchvision,
  sklearn, forgevision_ml, mlflow) may only be imported lazily. `tests/test_runtime_requirements.py` enforces both.
- Notebooks are generated: edit `ml/scripts/make_notebooks.py`, then run it. Never hand-edit the `.ipynb` JSON.
- Changes to `ml/forgevision_ml` need `docker compose build backend` before the live API sees them.
- Synthetic smoke models live in `ml/artifacts/smoke` (git-ignored); tests read them via `FV_SMOKE_MODEL_DIR`.
- Commit or push only when the owner asks. Remote: `origin` = https://github.com/Sharmila2112/ForgeVision-AI (branch `main`).

## Common commands
- Stack: `docker compose up -d` · logs: `docker logs --tail 80 forgevision-backend-1` · health: `curl localhost:8000/api/v1/health`
- Tests: see `docs/TESTING.md` (containerised, memory-capped commands).
- Import a trained model: `python3 backend/scripts/import_model.py <bundle.zip>`
