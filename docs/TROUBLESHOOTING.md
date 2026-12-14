# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Frontend shows "Backend: Unreachable (TypeError)"; `localhost:8000` refuses connections | The backend container is crash-looping. In Dec 2026 this was `ModuleNotFoundError: httpx` (a runtime import listed only in dev requirements). | `docker ps -a` (look for `Restarting`), then `docker logs --tail 80 forgevision-backend-1`. Fix the import or requirement, `docker compose build backend && docker compose up -d backend`. |
| A container or `docker run` exits with code **137** | SIGKILL, usually the OOM killer. WSL here has ~3.8 GB total and n8n uses part of it. | Run heavy jobs one at a time, always with `--memory=<cap> --memory-swap=<cap> -e OMP_NUM_THREADS=2`; pass `--threads 2` to the smoke scripts. Measured peaks: classifier/AE smoke 620 MiB, detector/U-Net smoke 923 MiB, backend tests 750–1070 MiB, frontend build 856 MiB. Check with `cat /sys/fs/cgroup/memory.events` inside the container (`oom_kill`). |
| `cp: cannot create directory 'backend/models/...': Permission denied` | Docker created the bind-mount folder as root because it did not exist. | `docker run --rm --user root -v "$PWD/backend/models":/m --entrypoint chown forgevision-backend:latest 1000:1000 /m` |
| Port 5432 already in use | Another Postgres (e.g. `n8n-postgres`) owns it. | ForgeVision publishes its DB on **5433**; nothing to change. Never stop the other container. |
| Models page empty | No model folder in `backend/models/`, or its `model.pt` hash does not match `metadata.json`. | Import with `backend/scripts/import_model.py` (it verifies the hash). The model page shows the reason for each unavailable model. |
| Inspection shows "Synthetic smoke-test models — not industrial results" | Only smoke models are installed. | Expected. Train and import a real model (docs/MODEL_TRAINING.md). |
| Changes to `ml/forgevision_ml` not visible in the API | The backend image copies the package at build time. | `docker compose build backend && docker compose up -d backend`. |
| Browser cannot load images or uploads fail while pages render | `NEXT_PUBLIC_FV_API_URL` is compiled into the browser bundle at build time. | Rebuild the frontend with the right build arg (default `http://localhost:8000`). |
| Docker builds are slow after editing requirements | Torch is installed in an earlier layer than `requirements.txt` so it stays cached; editing the torch pins themselves re-downloads it. | Expected. |

Safe clean-up only: `docker compose down` keeps volumes. Do **not** run `docker system prune --volumes` or
`docker volume prune`; they can delete other projects' data (for example n8n).
