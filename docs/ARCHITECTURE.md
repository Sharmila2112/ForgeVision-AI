# Architecture

## Components

```mermaid
flowchart TB
    subgraph FE [frontend · Next.js 16, React 19, Tailwind 4]
        P1[Overview dashboard] --- P2[Inspection workspace]
        P2 --- P3[Inspection detail + layered viewer]
        P3 --- P4[History search/filter] --- P5[Model lab]
    end
    subgraph BE [backend · FastAPI]
        R[api/v1: inspections · models · stats · experiments · health]
        S[services: uploads · inspections · predictions · model_registry · reports · stats · experiments]
        Q[reasoning: template · grounding · prompts · providers template/ollama]
        G[rag: knowledge loader · TF-IDF]
        D[db: SQLAlchemy models · Alembic]
        R --> S --> Q --> G
        S --> D
    end
    FE -- "server: FV_API_INTERNAL_URL (http://backend:8000)" --> R
    FE -- "browser: NEXT_PUBLIC_FV_API_URL (http://localhost:8000)" --> R
    D --> PG[(PostgreSQL 16)]
    S -- "lazy, SHA-256 checked" --> MD[[backend/models/&lt;name&gt;/model.pt + metadata.json]]
    MD -. "import_model.py" .- NB[ml notebooks on Colab/Kaggle → bundle.zip]
    S -. imports .- ML[ml/forgevision_ml: data · training · evaluation · explain · inference]
```

## Inspection flow

1. `POST /api/v1/inspections` validates the upload (size, signature, decodability, pixel budget) and stores the file under a generated name.
2. For each task (`classify`, `anomaly` on upload; `detect`, `segment` on request) the registry selects the best available model: real-dataset models first, then synthetic. A model is available only when its checkpoint hash matches.
3. The prediction is stored with the model version, checkpoint hash, status, measured values and inference time. Heatmaps are saved as PNG artifacts.
4. Tasks with no model are recorded as unavailable with the reason. Nothing is estimated in their place.

## Report flow

1. Evidence is built from the latest stored prediction for each task, with the list of unavailable tasks.
2. No evidence means no language model call; the template says the evidence is insufficient.
3. Reference notes are retrieved (TF-IDF over the knowledge base) using terms from the evidence. Excerpts are sanitised and labelled as data.
4. If Ollama is configured and reachable, it writes the text from the evidence and excerpts.
5. The text is checked: numbers must come from the evidence, citations must refer to supplied sources, measurement units and certification claims are refused. A failure falls back to the template.
6. The report is stored with its provider, model, grounding result, fallback reason, citations and evidence.

## Boundaries

- The CV models never see language and the language layer never produces measurements.
- The API never imports PyTorch at start-up (enforced by `tests/test_runtime_requirements.py`); the API-only image (`INSTALL_ML=0`) boots and reports models as unavailable.
- Migrations are the only way the schema changes.
- Trained models, datasets and environment files are not part of any image or commit.

## Statistics and search

`GET /api/v1/stats` aggregates stored rows only (latest prediction per task per inspection, so re-runs do not double
count). `GET /api/v1/inspections?q=&task=` filters with bound parameters; LIKE wildcards in `q` are escaped.

## Model import

`backend/scripts/import_model.py` validates a bundle (zip-slip safe, allowed file types, metadata schema, checkpoint
SHA-256) and installs it atomically into `backend/models/`. The registry discovers it on the next request.

## Built, but only on synthetic data so far

Detection (Faster R-CNN), segmentation (U-Net), the ViT-small baseline and the optional MLflow adapter. The KolektorSDD2 notebook is dry-run tested end to end but has not been run on real data, so no real-dataset result exists yet.

## Not yet built

Real-dataset results, PatchCore-style detection, pretrained ViT weights, and a verified public RAG corpus.
