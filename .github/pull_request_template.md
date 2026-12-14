## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## How I verified it

<!-- Commands you ran and their result (e.g. "backend tests: 91 passed"). Screenshots for UI changes. -->

- [ ] ML tests (`ml/tests`)
- [ ] Backend tests (`backend/tests`), with smoke models if inference or the API changed
- [ ] Frontend typecheck and build, if `frontend/` changed
- [ ] `docker compose build backend` and a manual check, if `ml/forgevision_ml` changed

## Honesty and data checklist

- [ ] Every metric or result in this PR comes from a run I can point to (no estimates, no placeholders shown as results)
- [ ] Synthetic models are still labelled `synthetic_smoke` wherever they appear
- [ ] No dataset files, trained weights, `.env` or other secrets are included
- [ ] Notebook changes were made in `ml/scripts/make_notebooks.py` and regenerated
- [ ] New backend runtime imports are pinned in `backend/requirements.txt`
