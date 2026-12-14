import Link from "next/link";
import { Badge } from "@/components/Badge";
import { PageShell } from "@/components/Layout";
import { Notice } from "@/components/Notice";
import { ButtonLink, EmptyState } from "@/components/ui";
import { getInspections } from "@/lib/api";
import { formatDateTime, percent, statusLabel, TASK_LABELS } from "@/lib/format";

export const dynamic = "force-dynamic";

const PAGE_SIZE = 20;
const TASKS = ["classify", "anomaly", "detect", "segment"];

type Search = { page?: string; q?: string; task?: string };

function href(params: Search): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v) sp.set(k, v);
  const qs = sp.toString();
  return qs ? `/inspections?${qs}` : "/inspections";
}

export default async function InspectionsPage({ searchParams }: { searchParams: Promise<Search> }) {
  const params = await searchParams;
  const page = Math.max(1, Number.parseInt(params.page ?? "1", 10) || 1);
  const q = (params.q ?? "").trim().slice(0, 100);
  const task = TASKS.includes(params.task ?? "") ? params.task! : "";
  const result = await getInspections(PAGE_SIZE, (page - 1) * PAGE_SIZE, { q, task });
  const filtered = Boolean(q || task);

  return (
    <PageShell
      eyebrow="Inspection history"
      title="Inspections"
      subtitle="Every stored image, newest first. Each record keeps the exact model versions and reports that produced it."
      actions={<ButtonLink href="/upload">New inspection</ButtonLink>}
    >
      <form method="get" action="/inspections" className="mb-5 flex flex-wrap items-end gap-3" role="search">
        <label className="min-w-56 flex-1">
          <span className="mb-1 block text-xs font-medium text-zinc-400">Search filename</span>
          <input
            type="search"
            name="q"
            defaultValue={q}
            maxLength={100}
            placeholder="e.g. weld_seam"
            className="w-full rounded-lg border border-line-strong bg-panel px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-600 focus:border-accent focus:outline-none"
          />
        </label>
        <label>
          <span className="mb-1 block text-xs font-medium text-zinc-400">Has result for</span>
          <select
            name="task"
            defaultValue={task}
            className="rounded-lg border border-line-strong bg-panel px-3 py-2 text-sm text-zinc-100 focus:border-accent focus:outline-none"
          >
            <option value="">Any task</option>
            {TASKS.map((t) => (
              <option key={t} value={t}>
                {TASK_LABELS[t]}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" className="rounded-lg border border-line-strong px-4 py-2 text-sm text-zinc-200 hover:border-zinc-500 hover:bg-panel-2">
          Apply
        </button>
        {filtered ? (
          <Link href="/inspections" className="px-2 py-2 text-sm text-zinc-400 hover:text-zinc-100">
            Clear
          </Link>
        ) : null}
      </form>

      {!result.ok ? (
        <Notice title="The inspection list is unavailable" tone="error">{result.message}</Notice>
      ) : result.data.items.length === 0 ? (
        filtered ? (
          <EmptyState title="No inspection matches these filters">Try a shorter search term or a different task.</EmptyState>
        ) : (
          <EmptyState title="No inspections yet" action={{ href: "/upload", label: "Upload the first image" }} />
        )
      ) : (
        <>
          <div className="overflow-x-auto rounded-xl border border-line bg-panel">
            <table className="w-full min-w-[760px] text-sm">
              <thead className="border-b border-line text-left text-xs uppercase tracking-wider text-zinc-500">
                <tr>
                  <th className="px-4 py-3 font-medium">Inspection</th>
                  <th className="px-4 py-3 font-medium">Outcome</th>
                  <th className="px-4 py-3 font-medium">Tasks</th>
                  <th className="px-4 py-3 font-medium">Models</th>
                  <th className="px-4 py-3 text-right font-medium">Reports</th>
                  <th className="px-4 py-3 font-medium">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {result.data.items.map((item) => (
                  <tr key={item.id} className="hover:bg-panel-2">
                    <td className="px-4 py-3">
                      <Link href={`/inspections/${item.id}`} className="group block">
                        <span className="font-mono text-xs text-zinc-500">#{item.id}</span>{" "}
                        <span className="text-zinc-100 group-hover:text-accent-strong">{item.image.original_filename}</span>
                        <span className="block text-xs text-zinc-500">
                          {item.image.width} × {item.image.height} px
                        </span>
                      </Link>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1.5">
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
                        {item.detection_count !== null ? <Badge tone="slate">{item.detection_count} box(es)</Badge> : null}
                        {item.completed_tasks.length === 0 ? <Badge tone="slate">No model result</Badge> : null}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-xs text-zinc-400">
                      {item.completed_tasks.length ? item.completed_tasks.map((t) => TASK_LABELS[t] ?? t).join(", ") : "—"}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1.5">
                        {item.model_statuses.length
                          ? item.model_statuses.map((st) => {
                              const label = statusLabel(st);
                              return (
                                <Badge key={st} tone={label.tone}>
                                  {label.short}
                                </Badge>
                              );
                            })
                          : <span className="text-xs text-zinc-500">—</span>}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-zinc-300">{item.report_count}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs text-zinc-400">{formatDateTime(item.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-4 flex items-center justify-between text-sm text-zinc-400">
            <span>
              {result.data.total} {filtered ? "matching" : "total"} · page {page} of {Math.max(1, Math.ceil(result.data.total / PAGE_SIZE))}
            </span>
            <div className="flex gap-4">
              {page > 1 ? (
                <Link href={href({ q, task, page: String(page - 1) })} className="hover:text-zinc-100">
                  ← Newer
                </Link>
              ) : null}
              {page * PAGE_SIZE < result.data.total ? (
                <Link href={href({ q, task, page: String(page + 1) })} className="hover:text-zinc-100">
                  Older →
                </Link>
              ) : null}
            </div>
          </div>
        </>
      )}
    </PageShell>
  );
}
