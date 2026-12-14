import Link from "next/link";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";
import { Badge } from "@/components/Badge";
import { PageShell } from "@/components/Layout";
import { Notice } from "@/components/Notice";
import { SyntheticBanner } from "@/components/ui";
import { assetUrl, getInspection, getModels, getReports, publicApiBase } from "@/lib/api";
import { bytesLabel, formatDateTime, numberOf, REGISTRY_TO_API_TASK, statusLabel, TASK_LABELS } from "@/lib/format";
import type { PredictionOut } from "@/lib/types";
import { ReportPanel } from "./ReportPanel";
import { RunTaskButton } from "./RunTaskButton";
import { Viewer, type DetectionBox, type Layer } from "./Viewer";

export const dynamic = "force-dynamic";

const ARTIFACTS: Record<string, { label: string; caption: string }> = {
  gradcam: { label: "Grad-CAM", caption: "Grad-CAM: image regions that most influenced the classifier's top class. Attention, not a defect outline." },
  anomaly_heatmap: { label: "Anomaly heatmap", caption: "Per-pixel reconstruction error of the autoencoder. Bright areas differ most from the normal training images." },
  defect_mask: { label: "Defect mask", caption: "Segmentation mask (red overlay): pixels the U-Net marked as defect above its mask threshold." },
  detections: { label: "Boxes (server)", caption: "Detector boxes rendered by the backend." },
};

const ALL_TASKS = ["classify", "anomaly", "detect", "segment"];

function detectionsOf(prediction: PredictionOut | undefined): DetectionBox[] {
  const raw = prediction?.result.detections;
  if (!Array.isArray(raw)) return [];
  return raw.filter(
    (item): item is DetectionBox =>
      typeof item === "object" && item !== null && Array.isArray((item as DetectionBox).box) && (item as DetectionBox).box.length === 4,
  );
}

function ResultCard({ prediction, children }: { prediction: PredictionOut; children: ReactNode }) {
  const status = statusLabel(prediction.model_status);
  return (
    <article className="rounded-xl border border-line bg-panel">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-5 py-3">
        <h3 className="text-sm font-semibold text-zinc-100">{TASK_LABELS[prediction.task]}</h3>
        <Badge tone={status.tone}>{status.short}</Badge>
      </header>
      <div className="px-5 py-4">{children}</div>
      <footer className="flex flex-wrap gap-x-4 gap-y-1 border-t border-line px-5 py-2.5 text-[11px] text-zinc-500">
        <span className="font-mono">{prediction.model_name}</span>
        <span>version {prediction.model_version}</span>
        <span>{prediction.inference_ms.toFixed(1)} ms CPU</span>
        <span>{formatDateTime(prediction.created_at)}</span>
      </footer>
    </article>
  );
}

function Classification({ prediction }: { prediction: PredictionOut }) {
  const probabilities = Object.entries((prediction.result.probabilities ?? {}) as Record<string, unknown>)
    .map(([name, v]) => [name, numberOf(v) ?? 0] as const)
    .sort((a, b) => b[1] - a[1]);
  const confidence = numberOf(prediction.result.confidence);
  return (
    <>
      <p className="text-2xl font-semibold text-zinc-50">{String(prediction.result.predicted_class ?? "unknown")}</p>
      <p className="text-sm text-zinc-400">Softmax confidence {confidence === null ? "not reported" : `${(confidence * 100).toFixed(1)}%`}</p>
      <ul className="mt-4 space-y-1.5" aria-label="Class probabilities">
        {probabilities.map(([name, p]) => (
          <li key={name} className="grid grid-cols-[7rem_1fr_3.5rem] items-center gap-3 text-xs">
            <span className="truncate text-zinc-300">{name}</span>
            <span className="h-2 rounded-r-[4px] bg-line/60">
              <span className="block h-full rounded-r-[4px] bg-[var(--chart-series)]" style={{ width: `${p * 100}%` }} />
            </span>
            <span className="text-right tabular-nums text-zinc-300">{(p * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-xs text-zinc-500">Softmax confidence is not a calibrated probability of a defect.</p>
    </>
  );
}

function Anomaly({ prediction }: { prediction: PredictionOut }) {
  const score = numberOf(prediction.result.anomaly_score);
  const threshold = numberOf(prediction.result.threshold);
  const flagged = prediction.result.is_anomalous === true;
  return (
    <>
      <Badge tone={flagged ? "rose" : "emerald"} dot>
        {flagged ? "Above threshold — route to human review" : "Within threshold"}
      </Badge>
      <dl className="mt-4 grid grid-cols-2 gap-y-2 text-sm">
        <dt className="text-zinc-500">Anomaly score</dt>
        <dd className="text-right font-mono text-zinc-100">{score === null ? "—" : score.toFixed(4)}</dd>
        <dt className="text-zinc-500">Calibrated threshold</dt>
        <dd className="text-right font-mono text-zinc-100">{threshold === null ? "—" : threshold.toFixed(4)}</dd>
        {score !== null && threshold ? (
          <>
            <dt className="text-zinc-500">Score / threshold</dt>
            <dd className="text-right font-mono text-zinc-100">{(score / threshold).toFixed(2)}×</dd>
          </>
        ) : null}
      </dl>
      <p className="mt-3 text-xs text-zinc-500">Scores are relative to this model; they do not measure defect size or type.</p>
    </>
  );
}

function Detection({ prediction }: { prediction: PredictionOut }) {
  const boxes = detectionsOf(prediction);
  const threshold = numberOf(prediction.result.score_threshold);
  return (
    <>
      <p className="text-2xl font-semibold text-zinc-50">
        {boxes.length} <span className="text-base font-normal text-zinc-400">box{boxes.length === 1 ? "" : "es"} ≥ score {threshold?.toFixed(2) ?? "—"}</span>
      </p>
      {boxes.length > 0 ? (
        <table className="mt-3 w-full text-xs">
          <thead className="text-left text-zinc-500">
            <tr>
              <th className="py-1 font-medium">Class</th>
              <th className="py-1 text-right font-medium">Score</th>
              <th className="py-1 text-right font-medium">x1, y1, x2, y2 (px)</th>
            </tr>
          </thead>
          <tbody>
            {boxes.map((item, i) => (
              <tr key={i} className="border-t border-line text-zinc-300">
                <td className="py-1.5">{item.label}</td>
                <td className="py-1.5 text-right tabular-nums">{item.score.toFixed(3)}</td>
                <td className="py-1.5 text-right font-mono">{item.box.map((v) => Math.round(v)).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="mt-2 text-sm text-zinc-400">No boxes above the score threshold.</p>
      )}
    </>
  );
}

function Segmentation({ prediction }: { prediction: PredictionOut }) {
  const count = numberOf(prediction.result.defect_pixel_count);
  const fraction = numberOf(prediction.result.defect_pixel_fraction);
  return (
    <>
      <dl className="grid grid-cols-2 gap-y-2 text-sm">
        <dt className="text-zinc-500">Pixels marked defect</dt>
        <dd className="text-right font-mono text-zinc-100">{count === null ? "—" : count.toLocaleString()}</dd>
        <dt className="text-zinc-500">Share of image</dt>
        <dd className="text-right font-mono text-zinc-100">{fraction === null ? "—" : `${(fraction * 100).toFixed(2)}%`}</dd>
      </dl>
      <p className="mt-3 text-xs text-zinc-500">A predicted mask, not a measured defect size. Pixel area depends on image resolution.</p>
    </>
  );
}

export default async function InspectionDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id: rawId } = await params;
  const id = Number.parseInt(rawId, 10);
  if (!Number.isInteger(id) || id < 1) notFound();

  const detail = await getInspection(id);
  if (!detail.ok) {
    if (detail.message.includes("does not exist")) notFound();
    return (
      <PageShell title={`Inspection #${id}`}>
        <Notice title="The inspection cannot be loaded right now" tone="error">{detail.message}</Notice>
      </PageShell>
    );
  }
  const [reports, models] = await Promise.all([getReports(id), getModels()]);
  const inspection = detail.data;
  const image = inspection.image;
  const latestReport = reports.ok && reports.data.length > 0 ? reports.data[0] : null;

  // Latest prediction per task (re-runs keep history; the newest is shown).
  const latest = new Map<string, PredictionOut>();
  for (const p of inspection.predictions) latest.set(p.task, p);
  const shown = ALL_TASKS.map((t) => latest.get(t)).filter((p): p is PredictionOut => Boolean(p));

  const layers: Layer[] = shown.flatMap((p) =>
    Object.entries(p.artifacts).map(([name, path]) => ({
      key: `${p.task}-${name}`,
      label: ARTIFACTS[name]?.label ?? name,
      src: assetUrl(path),
      caption: `${ARTIFACTS[name]?.caption ?? name} Model: ${p.model_name} (${statusLabel(p.model_status).short}).`,
    })),
  );
  const syntheticModels = [...new Set(shown.filter((p) => p.model_status !== "real_dataset").map((p) => p.model_name))];
  const availableTasks = new Set(
    (models.ok ? models.data.items : []).filter((m) => m.available).map((m) => REGISTRY_TO_API_TASK[m.task]),
  );
  const notRun = ALL_TASKS.filter((t) => !latest.has(t));

  return (
    <PageShell
      eyebrow={`Inspection #${inspection.id}`}
      title={image.original_filename}
      subtitle={`Uploaded ${formatDateTime(inspection.created_at)} · ${image.width} × ${image.height} px · ${bytesLabel(image.byte_size)} · ${image.content_type}`}
      actions={
        <Link href="/inspections" className="rounded-lg border border-line-strong px-4 py-2 text-sm text-zinc-200 hover:border-zinc-500">
          ← History
        </Link>
      }
    >
      {syntheticModels.length > 0 ? (
        <div className="mb-6">
          <SyntheticBanner models={syntheticModels} />
        </div>
      ) : null}

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <div className="space-y-3">
          <Viewer
            original={`${publicApiBase}/api/v1/inspections/${inspection.id}/image`}
            width={image.width}
            height={image.height}
            boxes={detectionsOf(latest.get("detect"))}
            layers={layers}
          />
          <p className="break-all font-mono text-[11px] text-zinc-600">SHA-256 {image.sha256}</p>
        </div>

        <div className="space-y-4">
          {shown.length === 0 ? (
            <Notice title="No model result for this image" tone="warning">
              The evidence is insufficient to describe defects. Tasks that could not run are listed below with their reasons.
            </Notice>
          ) : null}
          {shown.map((p) => (
            <ResultCard key={p.id} prediction={p}>
              {p.task === "classify" ? <Classification prediction={p} /> : null}
              {p.task === "anomaly" ? <Anomaly prediction={p} /> : null}
              {p.task === "detect" ? <Detection prediction={p} /> : null}
              {p.task === "segment" ? <Segmentation prediction={p} /> : null}
            </ResultCard>
          ))}

          {notRun.length > 0 ? (
            <div className="rounded-xl border border-line bg-panel p-5">
              <h3 className="text-sm font-semibold text-zinc-100">Not run for this inspection</h3>
              <ul className="mt-3 space-y-3">
                {notRun.map((task) => {
                  const reason = inspection.unavailable_tasks.find((u) => u.task === task)?.reason;
                  return (
                    <li key={task} className="flex flex-wrap items-center justify-between gap-2 text-sm">
                      <span>
                        <span className="text-zinc-200">{TASK_LABELS[task]}</span>
                        <span className="block text-xs text-zinc-500">
                          {availableTasks.has(task) ? "A model is available." : reason ?? "No model is loaded for this task."}
                        </span>
                      </span>
                      {availableTasks.has(task) ? <RunTaskButton inspectionId={inspection.id} task={task} label={`Run ${TASK_LABELS[task].toLowerCase()}`} /> : null}
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}
        </div>
      </div>

      <div className="mt-8">
        <ReportPanel inspectionId={inspection.id} initial={latestReport} history={reports.ok ? reports.data.length : 0} />
      </div>
    </PageShell>
  );
}
