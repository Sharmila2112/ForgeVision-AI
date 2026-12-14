# Demo scripts

## 90-second recruiter version

**Setup (before the call):** `docker compose up -d`, the browser open on http://localhost:3000 (Overview), one test image
on the desktop, and the Model lab in a second tab. Say which kind of model is loaded: the UI labels it anyway.

| Time | Screen | Say (about 220 words in total) | Do |
|---|---|---|---|
| 0:00–0:15 | Overview | "ForgeVision is a full-stack visual inspection platform I built: computer-vision models find defects, and a report writer explains the result without being able to invent anything." | Point at the four status tiles. |
| 0:15–0:40 | Inspect → result | "I upload a part image. Classification, anomaly detection, detection and segmentation run on CPU, the measured time per task is on the dashboard, and every result records which checkpoint produced it." | Drag the image in, click **Run inspection**, flip the viewer tabs: Grad-CAM, heatmap, mask. |
| 0:40–0:55 | Report | "The report is grounded: if an LLM is enabled, any number or citation that is not in the stored evidence gets the text rejected, and a deterministic template is used instead." | Click **Generate report** and point at the grounding badge. |
| 0:55–1:15 | Model lab | "Each model card shows its dataset, licence, split sizes and held-out test metrics. Synthetic test models are labelled everywhere. Real models are trained on KolektorSDD2 in Colab and imported through a checksum-verifying importer." | Show one card's provenance and status badge. |
| 1:15–1:30 | Close | "It's FastAPI, PostgreSQL, Next.js and PyTorch in Docker, with about 190 automated tests, built to run on an 8 GB laptop. Happy to go deeper on any layer." | Stop on the Overview. |

**If only synthetic models are installed**, replace the Model lab line with: "These are synthetic smoke models: they
prove the pipeline end to end and are labelled as such. The real KolektorSDD2 run is a notebook on a free GPU,
dry-run tested, and its bundle drops in with one import command." Never present a synthetic metric as a result.

**One-line answers to expect:** *Why not YOLO?* AGPL licence; torchvision is BSD. *Why a template by default?*
Determinism, no paid API, and nothing to hallucinate. *How did you avoid leakage?* Official test split untouched,
validation carved from train only, and a byte-hash check across splits. More in [INTERVIEW_QA.md](INTERVIEW_QA.md).

## Full walkthrough (about 6 minutes)

**Before the call:** `docker compose up -d`, open http://localhost:3000, have one real or synthetic image ready.
If only smoke models are installed, say so up front. The interface says it too, and that honesty is part of the pitch.

| Time | Screen | Say / do |
|---|---|---|
| 0:00 | Overview | "ForgeVision is an inspection platform: CV models produce evidence, a constrained report writer explains it, and everything is traceable to a checkpoint hash." Point at the four status tiles: API, PostgreSQL, models serving, report writer. |
| 0:40 | Overview banner | "These are synthetic smoke models: they prove the pipeline, not defect performance. The real model is trained on KolektorSDD2 on a free GPU; the importer refuses any checkpoint whose hash doesn't match." |
| 1:00 | Overview charts | "Every number here comes from `/api/v1/stats`, computed from stored rows. An empty database shows empty states, never placeholders." |
| 1:20 | Inspect | Drag in an image. Point at the task list: each task names its model and provenance. Leave detection and segmentation ticked. Click **Run inspection** and narrate the step list. |
| 2:00 | Inspection detail | Walk through the viewer tabs: Original + detector boxes → Grad-CAM → anomaly heatmap → defect mask. "Grad-CAM is attention, not an outline; the heatmap is reconstruction error relative to normal parts." |
| 2:50 | Result cards | Softmax confidence ("not a calibrated probability"), anomaly score vs calibrated threshold, boxes table in pixel coordinates, mask pixel share. Footer: model name, checkpoint version, CPU ms. |
| 3:30 | Report | **Generate report**. "Deterministic template by default. If an LLM is enabled, its text is rejected unless every number and citation appears in the evidence, so it cannot invent a defect or a measurement." Show the grounding badge and sources. |
| 4:20 | History | Search a filename, filter by task. "Bound parameters; LIKE wildcards are escaped. Tested against PostgreSQL itself, not just SQLite." |
| 4:50 | Model lab | Provenance per model: dataset, licence, split sizes, held-out test metrics, checkpoint hash. "Comparison is only valid on identical splits; the page says so." |
| 5:20 | Swagger `/docs` | Show the API surface and the uniform error envelope. |
| 5:40 | Close | "Next step is the real KolektorSDD2 run; the notebook is dry-run tested end to end and exports a bundle the importer verifies." |

**Likely questions:** why not YOLO (AGPL licence; torchvision is BSD) · why a template by default (determinism,
no paid API, grounding) · how leakage is prevented (official split, stratified validation carved from train only,
cross-split hash check) · how it runs on 8 GB (lazy model loading, CPU wheels, memory caps, sequential builds).
