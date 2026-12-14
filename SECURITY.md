# Security

ForgeVision AI is a portfolio and research project. It is built to run on a single machine for demonstrations. It has
**no authentication or authorisation**, so do not expose it to the internet or to an untrusted network as it is.

## Reporting a problem

Please report a vulnerability privately through GitHub's **"Report a vulnerability"** button (Security → Advisories) on
this repository rather than in a public issue. Include the affected file or endpoint, the steps to reproduce it and
what you expected. There is no bug bounty.

## What the code does to stay safe

| Area | Control | Where |
|---|---|---|
| Uploads | Reads at most `FV_MAX_UPLOAD_BYTES + 1` bytes (default 10 MB, 413 above it); accepts PNG/JPEG by magic bytes, not by the declared content type (415 otherwise); limits pixel count (decompression bombs) and minimum size; `Image.verify()` rejects truncated or corrupt files | `backend/app/services/uploads.py`, `backend/app/api/v1/inspections.py` |
| File names | The original name is sanitised and kept for display only. Stored files get a random UUID name, never user input; the SHA-256 of the bytes is recorded | `backend/app/services/uploads.py` |
| Artifact download | Artifact names must match a strict pattern, and paths are built server-side under the inspection's folder (no traversal) | `backend/app/services/predictions.py` |
| Model loading | `torch.load(..., weights_only=True)`: checkpoints are loaded as tensors only, so no pickled code runs; the SHA-256 in `metadata.json` is checked before use | `ml/forgevision_ml/inference/loader.py` |
| Model import | `import_model.py` rejects absolute paths, `..`, backslashes and unexpected file types inside the zip, enforces a size limit, validates the metadata schema and checksum, and installs atomically | `backend/scripts/import_model.py` |
| SQL | SQLAlchemy with bound parameters only; `LIKE` wildcards in the search box are escaped | `backend/app/services/inspections.py` |
| Errors | One JSON error envelope; stack traces are logged, never returned to the client | `backend/app/core/errors.py` |
| CORS | Allowed origins come from `FV_CORS_ORIGINS` (default `http://localhost:3000` only) | `backend/app/main.py` |
| Containers | Backend and frontend run as non-root users; Compose publishes every port on 127.0.0.1 only (frontend 3000, API 8000, database 5433) | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` |
| Secrets | `.env` is git-ignored and `.env.example` holds placeholders; no secret is baked into an image; CI uses throwaway credentials | `.gitignore`, `.github/workflows/ci.yml` |
| LLM | Off by default (`FV_LLM_PROVIDER=template`). The optional Ollama provider runs locally, and its output must pass a grounding check against the stored evidence or the template report is used | `backend/app/reasoning/` |

## Known limitations

- No user accounts, roles, rate limiting or audit log. Anyone who can reach the API can upload images and read results; that is why Compose binds it to localhost.
- Uploaded images are stored unencrypted in the `fvdata` Docker volume.
- Model bundles are trusted once imported. Import only bundles you trained yourself.
- Dependency updates are manual: the pins in `backend/requirements.txt` and `frontend/package-lock.json` were current
  when written and should be re-checked before any deployment.

## Data and licences

No dataset files or trained weights are committed. Datasets such as KolektorSDD2 and MVTec AD are CC BY-NC-SA 4.0:
weights trained on them are non-commercial derivatives and are kept out of the repository (see `.gitignore`).
