import Link from "next/link";
import { Badge } from "@/components/Badge";
import { BarList, ColumnChart, StatusSplit } from "@/components/charts";
import { PageShell } from "@/components/Layout";
import { Notice } from "@/components/Notice";
import { ButtonLink, Card, EmptyState, StatTile, SyntheticBanner } from "@/components/ui";
import { fetchBackendHealth, getInspections, getModels, getReadiness, getStats } from "@/lib/api";
import { formatDateTime, percent, servingModels, statusLabel, TASK_LABELS } from "@/lib/format";
import type { InspectionSummary } from "@/lib/types";

export const dynamic = "force-dynamic";

function Verdict({ item }: { item: InspectionSummary }) {
  if (item.completed_tasks.length === 0) return <Badge tone="slate">No model result</Badge>;
  return (
    <span className="flex flex-wrap gap-1.5">
      {item.is_anomalous !== null ? (
        <Badge tone={item.is_anomalous ? "rose" : "emerald"} dot>
          {item.is_anomalous ? "Anomalous" : "Within threshold"}
        </Badge>
      ) : null}
      {item.predicted_class ? (
        <Badge tone="sky">
          {item.predicted_class}
          {item.class_confidence !== null ? ` · ${percent(item.class_confidence, 0)}` : ""}
        </Badge>
      ) : null}
    </span>
  );
}

export default async function OverviewPage() {
  const [health, ready, models, stats, recent] = await Promise.all([
    fetchBackendHealth(),
    getReadiness(),
    getModels(),
    getStats(),
    getInspections(6, 0),
  ]);
  const items = models.ok ? models.data.items : [];
  const available = items.filter((m) => m.available);
  // Only synthetic models the backend would actually use: a synthetic model shadowed by a real one for the same task
  // never produces a result, so it is not worth a warning here (the Model lab still lists it).
  const serving = servingModels(items);
  const syntheticAvailable = serving.filter((m) => m.status !== "real_dataset").map((m) => m.model_name);
  const s = stats.ok ? stats.data : null;

  const days = s
    ? s.inspections_per_day.map((d) => {
        const date = new Date(`${d.date}T00:00:00Z`);
        return {
          label: date.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }),
          short: date.toLocaleDateString("en-GB", { day: "numeric", timeZone: "UTC" }),
          value: d.count,
        };
      })
    : [];

  return (
    <PageShell
      eyebrow="Operations overview"
      title="Inspection dashboard"
      subtitle="Live figures from the ForgeVision database. Every number on this page is computed from stored records; nothing is estimated or sampled."
      actions={<ButtonLink href="/upload">New inspection</ButtonLink>}
    >
      {/* System status */}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <SystemTile
          label="API"
          ok={health.state === "ok"}
          text={health.state === "ok" ? `Online · v${health.version}` : `Unreachable (${health.reason})`}
        />
        <SystemTile
          label="Database"
          ok={ready.ok && ready.data.database === "ok"}
          text={ready.ok ? (ready.data.database === "ok" ? "PostgreSQL ready" : ready.data.database) : "Not reachable"}
        />
        <SystemTile
          label="Models serving"
          ok={available.length > 0}
          warn={serving.length > 0 && syntheticAvailable.length === serving.length}
          text={
            models.ok
              ? `${available.length} of ${items.length} available${syntheticAvailable.length ? ` · ${syntheticAvailable.length} synthetic` : ""}`
              : "Registry unavailable"
          }
        />
        <SystemTile
          label="Report writer"
          ok={models.ok}
          text={models.ok ? (models.data.llm_provider === "template" ? "Deterministic template" : `LLM: ${models.data.llm_provider}`) : "Unknown"}
        />
      </div>

      {syntheticAvailable.length > 0 ? (
        <div className="mt-6">
          <SyntheticBanner models={syntheticAvailable} />
        </div>
      ) : null}
      {models.ok && available.length === 0 ? (
        <div className="mt-6">
          <Notice title="No trained model is loaded" tone="warning">
            Uploads are stored and listed, but no defect result can be produced. Train a model with the notebook in{" "}
            <code className="font-mono text-zinc-300">ml/notebooks/</code> and import it with{" "}
            <code className="font-mono text-zinc-300">scripts/import_model.py</code> (see the README).
          </Notice>
        </div>
      ) : null}

      {/* KPIs */}
      {!s ? (
        <div className="mt-6">
          <Notice title="Statistics are unavailable" tone="error">{stats.ok ? null : stats.message}</Notice>
        </div>
      ) : (
        <>
          <div className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <StatTile label="Inspections" value={s.total_inspections.toLocaleString()} hint={`${s.inspections_with_results} with a model result`} />
            <StatTile label="Predictions" value={s.total_predictions.toLocaleString()} hint="All tasks, including re-runs" />
            <StatTile
              label="Flagged anomalous"
              value={s.anomaly_flagged + s.anomaly_clear ? s.anomaly_flagged.toLocaleString() : null}
              hint={s.anomaly_flagged + s.anomaly_clear ? `of ${s.anomaly_flagged + s.anomaly_clear} scored` : "No anomaly scores yet"}
            />
            <StatTile
              label="Reports"
              value={s.total_reports.toLocaleString()}
              hint={s.total_reports ? `${s.grounded_reports} passed grounding checks` : "None generated yet"}
            />
          </div>

          <div className="mt-6 grid gap-6 xl:grid-cols-3">
            <Card title="Inspections per day" subtitle="Last 14 days, UTC" className="xl:col-span-2">
              {s.total_inspections === 0 ? (
                <EmptyState title="No inspections yet" action={{ href: "/upload", label: "Run the first inspection" }} />
              ) : (
                <ColumnChart data={days} label="Inspections per day, last 14 days" />
              )}
            </Card>
            <Card title="Anomaly outcome" subtitle="Latest anomaly score per inspection">
              {s.anomaly_flagged + s.anomaly_clear === 0 ? (
                <EmptyState title="No anomaly scores yet">An anomaly model must be loaded.</EmptyState>
              ) : (
                <StatusSplit
                  label="Anomaly outcome"
                  parts={[
                    { key: "Above threshold", value: s.anomaly_flagged, color: "var(--status-critical)", icon: "▲" },
                    { key: "Within threshold", value: s.anomaly_clear, color: "var(--status-good)", icon: "●" },
                  ]}
                />
              )}
              {s.predictions_by_model_status.length > 0 ? (
                <div className="mt-6 border-t border-line pt-4">
                  <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">Predictions by model provenance</p>
                  <ul className="mt-2 space-y-1.5 text-sm">
                    {s.predictions_by_model_status.map((row) => {
                      const st = statusLabel(row.key);
                      return (
                        <li key={row.key} className="flex items-center justify-between">
                          <Badge tone={st.tone}>{st.short}</Badge>
                          <span className="tabular-nums text-zinc-200">{row.count}</span>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ) : null}
            </Card>
          </div>

          <div className="mt-6 grid gap-6 xl:grid-cols-3">
            <Card title="Predicted defect classes" subtitle="Latest classifier output per inspection">
              {s.predicted_classes.length === 0 ? (
                <EmptyState title="No classifications yet" />
              ) : (
                <BarList label="Predicted classes" data={s.predicted_classes.map((c) => ({ key: c.key, value: c.count }))} />
              )}
            </Card>
            <Card title="Mean CPU inference time" subtitle="Per task, measured on this machine">
              {s.task_timings.length === 0 ? (
                <EmptyState title="No predictions yet" />
              ) : (
                <BarList
                  label="Mean inference time per task (ms)"
                  unit=" ms"
                  data={s.task_timings.map((t) => ({ key: TASK_LABELS[t.task] ?? t.task, value: Math.round(t.mean_inference_ms) }))}
                />
              )}
            </Card>
            <Card title="Recent inspections" actions={<Link href="/inspections" className="text-xs text-accent hover:text-accent-strong">View all →</Link>}>
              {!recent.ok ? (
                <p className="text-sm text-zinc-400">{recent.message}</p>
              ) : recent.data.items.length === 0 ? (
                <EmptyState title="Nothing inspected yet" action={{ href: "/upload", label: "Upload an image" }} />
              ) : (
                <ul className="-my-2 divide-y divide-line">
                  {recent.data.items.map((item) => (
                    <li key={item.id} className="py-2.5">
                      <Link href={`/inspections/${item.id}`} className="group block">
                        <span className="flex items-center justify-between gap-2 text-sm">
                          <span className="truncate text-zinc-200 group-hover:text-accent-strong">
                            <span className="font-mono text-zinc-500">#{item.id}</span> {item.image.original_filename}
                          </span>
                        </span>
                        <span className="mt-1 flex flex-wrap items-center justify-between gap-2">
                          <Verdict item={item} />
                          <span className="text-[11px] text-zinc-500">{formatDateTime(item.created_at)}</span>
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>
        </>
      )}
    </PageShell>
  );
}

function SystemTile({ label, ok, warn = false, text }: { label: string; ok: boolean; warn?: boolean; text: string }) {
  const color = !ok ? "var(--status-critical)" : warn ? "var(--status-warning)" : "var(--status-good)";
  const word = !ok ? "Down" : warn ? "Limited" : "OK";
  return (
    <div className="flex items-center gap-3 rounded-xl border border-line bg-panel px-4 py-3.5">
      <span className="relative flex h-2.5 w-2.5 shrink-0" aria-hidden="true">
        {ok ? <span className="absolute inline-flex h-full w-full animate-ping rounded-full opacity-40" style={{ background: color }} /> : null}
        <span className="relative inline-flex h-2.5 w-2.5 rounded-full" style={{ background: color }} />
      </span>
      <div className="min-w-0">
        <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">
          {label} <span className="sr-only">status: {word}</span>
        </p>
        <p className="truncate text-sm text-zinc-200" title={text}>{text}</p>
      </div>
    </div>
  );
}
