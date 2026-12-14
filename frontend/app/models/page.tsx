import { Badge } from "@/components/Badge";
import { PageShell } from "@/components/Layout";
import { Notice } from "@/components/Notice";
import { Card, EmptyState } from "@/components/ui";
import { getModels } from "@/lib/api";
import { formatDateTime, servingModels, statusLabel, TASK_LABELS } from "@/lib/format";
import type { ModelOut } from "@/lib/types";

export const dynamic = "force-dynamic";

/** Pipelines implemented in ml/forgevision_ml. This is code that exists, not trained weights. */
const ARCHITECTURES = [
  { task: "Classification", name: "Small CNN", detail: "3 conv blocks + linear head, from scratch", explain: "Grad-CAM" },
  { task: "Classification", name: "ResNet-18", detail: "torchvision; ImageNet weights optional (pretrained flag)", explain: "Grad-CAM" },
  { task: "Classification", name: "ViT-small", detail: "2-layer baseline, from scratch", explain: "—" },
  { task: "Object detection", name: "Faster R-CNN", detail: "MobileNetV3-Large FPN backbone", explain: "Box overlay" },
  { task: "Segmentation", name: "U-Net", detail: "BCE + soft Dice loss", explain: "Mask overlay" },
  { task: "Anomaly detection", name: "Conv autoencoder", detail: "Trained on normal images only", explain: "Error heatmap" },
];

/** Headline metric keys per task, in display order. Values come verbatim from metadata.json. */
const HEADLINE: Record<string, string[]> = {
  classification: ["accuracy", "macro_f1", "macro_precision", "macro_recall"],
  anomaly_detection: ["image_auroc", "pixel_auroc", "detection_rate_on_defects", "false_positive_rate_on_good", "threshold"],
  detection: ["map50", "map50_95", "precision", "recall"],
  segmentation: ["mean_dice", "mean_iou", "pixel_precision", "pixel_recall"],
};

function metricRows(model: ModelOut): [string, string][] {
  const m = model.test_metrics ?? {};
  const keys = (HEADLINE[model.task] ?? []).filter((k) => k in m);
  const rest = Object.keys(m).filter((k) => !keys.includes(k) && typeof m[k] === "number").slice(0, 4);
  return [...keys, ...rest].map((k) => {
    const v = m[k];
    return [k, typeof v === "number" ? (Number.isInteger(v) && !k.includes("auroc") ? String(v) : v.toFixed(4)) : String(v)];
  });
}

export default async function ModelsPage() {
  const result = await getModels();
  return (
    <PageShell
      eyebrow="Model laboratory"
      title="Models and evaluation"
      subtitle="Every metric on this page is read from the model's metadata.json and was computed once on the held-out test split at training time. A model is served only if its checkpoint matches the SHA-256 recorded at training time."
    >
      {!result.ok ? (
        <Notice title="The model registry is unavailable" tone="error">{result.message}</Notice>
      ) : (
        <div className="space-y-8">
          <div className="grid gap-3 md:grid-cols-3">
            <Card title="ML runtime">
              {result.data.ml_dependencies_installed ? (
                <Badge tone="emerald" dot>PyTorch CPU installed</Badge>
              ) : (
                <p className="text-sm text-zinc-400">Not installed. The API still runs and reports models as unavailable.</p>
              )}
            </Card>
            <Card title="Report writer">
              <p className="text-sm text-zinc-300">
                {result.data.llm_provider === "template" ? "Deterministic template (default, no LLM)" : `Optional LLM: ${result.data.llm_provider}`}
              </p>
              <p className="mt-1 text-xs text-zinc-500">An LLM, if enabled, can never override model outputs; ungrounded text falls back to the template.</p>
            </Card>
            <Card title="Registered models">
              <p className="text-3xl font-semibold tabular-nums text-zinc-50">{result.data.items.length}</p>
              <p className="text-xs text-zinc-500">
                {result.data.items.filter((m) => m.status === "real_dataset").length} trained on real data ·{" "}
                {result.data.items.filter((m) => m.status === "synthetic_smoke").length} synthetic
              </p>
            </Card>
          </div>

          <section>
            <h2 className="mb-3 text-sm font-semibold text-zinc-100">Registered models</h2>
            {result.data.items.length === 0 ? (
              <EmptyState title="No models registered">
                Train a model with a notebook in <code className="font-mono">ml/notebooks/</code>, then import its folder with{" "}
                <code className="font-mono">backend/scripts/import_model.py</code>.
              </EmptyState>
            ) : (
              <div className="grid gap-4 lg:grid-cols-2">
                {result.data.items.map((model, _i, all) => {
                  const status = statusLabel(model.status);
                  const serving = servingModels(all).some((m) => m.directory === model.directory);
                  const rows = metricRows(model);
                  return (
                    <article key={model.directory} className="flex flex-col rounded-xl border border-line bg-panel">
                      <header className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-5 py-4">
                        <div>
                          <p className="text-[11px] uppercase tracking-wider text-zinc-500">{TASK_LABELS[model.task] ?? model.task}</p>
                          <h3 className="font-mono text-sm text-zinc-100">{model.model_name}</h3>
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          <Badge tone={status.tone}>{status.short}</Badge>
                          <Badge tone={!model.available ? "rose" : serving ? "emerald" : "slate"} dot>
                            {!model.available ? "Unavailable" : serving ? "Serving" : "Standby"}
                          </Badge>
                        </div>
                      </header>
                      <div className="grid flex-1 gap-5 px-5 py-4 sm:grid-cols-2">
                        <dl className="space-y-1.5 text-xs">
                          <Row k="Architecture" v={model.architecture} />
                          <Row k="Dataset" v={`${model.dataset_id} (v${model.dataset_version})`} />
                          <Row k="Licence" v={model.license ?? "not recorded"} />
                          <Row k="Splits" v={model.split_sizes ? Object.entries(model.split_sizes).map(([k, v]) => `${k} ${v}`).join(" · ") : "not recorded"} />
                          <Row k="Classes" v={model.class_names.length ? model.class_names.join(", ") : "—"} />
                          <Row k="Input" v={model.image_size ? `${model.image_size} px` : "—"} />
                          <Row k="Trained" v={model.created_at ? formatDateTime(model.created_at) : "—"} />
                          <Row k="Checkpoint" v={<span className="font-mono" title={model.checkpoint_sha256}>{model.checkpoint_sha256.slice(0, 16)}…</span>} />
                        </dl>
                        <div>
                          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">Held-out test metrics</p>
                          {rows.length === 0 ? (
                            <p className="mt-2 text-xs text-zinc-500">No test metrics recorded.</p>
                          ) : (
                            <table className="mt-2 w-full text-xs">
                              <tbody>
                                {rows.map(([k, v]) => (
                                  <tr key={k} className="border-t border-line">
                                    <td className="py-1 text-zinc-400">{k}</td>
                                    <td className="py-1 text-right font-mono text-zinc-100">{v}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          )}
                        </div>
                      </div>
                      <footer className="border-t border-line px-5 py-3 text-xs">
                        {model.status === "synthetic_smoke" ? (
                          <p className="text-amber-200/80">
                            Limitation: trained on generated images to verify the pipeline. These metrics describe a toy task and say nothing about industrial defects.
                          </p>
                        ) : model.status === "real_dataset" ? (
                          <p className="text-zinc-400">
                            Limitation: valid only for images resembling <span className="text-zinc-200">{model.dataset_id}</span> (same part type, camera and lighting). Not validated for safety-critical disposition.
                          </p>
                        ) : (
                          <p className="text-zinc-400">Unknown status: treat outputs as unvalidated.</p>
                        )}
                        {model.unavailable_reason ? <p className="mt-1 text-rose-300">{model.unavailable_reason}</p> : null}
                        {model.available && !serving ? (
                          <p className="mt-1 text-zinc-500">Standby: another model serves this task (real-dataset models are chosen first), so this one is not used for inspections.</p>
                        ) : null}
                      </footer>
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          {result.data.items.length > 1 ? (
            <Card title="Comparison" subtitle="Same-task rows are comparable only when the dataset and split are identical.">
              <div className="overflow-x-auto">
                <table className="w-full min-w-[640px] text-sm">
                  <thead className="text-left text-xs uppercase tracking-wider text-zinc-500">
                    <tr>
                      <th className="py-2 font-medium">Model</th>
                      <th className="py-2 font-medium">Task</th>
                      <th className="py-2 font-medium">Provenance</th>
                      <th className="py-2 font-medium">Dataset</th>
                      <th className="py-2 font-medium">Headline metric (test)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {result.data.items.map((m) => {
                      const [first] = metricRows(m);
                      return (
                        <tr key={m.directory}>
                          <td className="py-2 font-mono text-xs text-zinc-200">{m.model_name}</td>
                          <td className="py-2 text-zinc-300">{TASK_LABELS[m.task] ?? m.task}</td>
                          <td className="py-2"><Badge tone={statusLabel(m.status).tone}>{statusLabel(m.status).short}</Badge></td>
                          <td className="py-2 text-xs text-zinc-400">{m.dataset_id}</td>
                          <td className="py-2 font-mono text-xs text-zinc-200">{first ? `${first[0]} = ${first[1]}` : "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
          ) : null}

          <Card title="Implemented architectures" subtitle="Training and inference code in ml/forgevision_ml. Weights are produced by the notebooks; none ship with the repository.">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[560px] text-sm">
                <thead className="text-left text-xs uppercase tracking-wider text-zinc-500">
                  <tr>
                    <th className="py-2 font-medium">Task</th>
                    <th className="py-2 font-medium">Architecture</th>
                    <th className="py-2 font-medium">Notes</th>
                    <th className="py-2 font-medium">Explanation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {ARCHITECTURES.map((a) => (
                    <tr key={a.name}>
                      <td className="py-2 text-zinc-400">{a.task}</td>
                      <td className="py-2 text-zinc-100">{a.name}</td>
                      <td className="py-2 text-xs text-zinc-400">{a.detail}</td>
                      <td className="py-2 text-xs text-zinc-400">{a.explain}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </PageShell>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[5.5rem_1fr] gap-2">
      <dt className="text-zinc-500">{k}</dt>
      <dd className="min-w-0 break-words text-zinc-300">{v}</dd>
    </div>
  );
}
