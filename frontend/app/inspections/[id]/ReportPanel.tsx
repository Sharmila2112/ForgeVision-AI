"use client";

import { useState } from "react";
import { Badge } from "@/components/Badge";
import { publicApiBase, readApiError } from "@/lib/api";
import { formatDateTime } from "@/lib/format";
import type { ReportOut } from "@/lib/types";

const SECTION_HEADS = ["Model predictions", "Retrieved documentation", "Interpretation", "Suggested next steps", "Limitations"];

/** Render report text with section headings emphasised; the text itself is shown verbatim. */
function ReportText({ text }: { text: string }) {
  return (
    <div className="space-y-1 text-sm leading-relaxed text-zinc-200">
      {text.split("\n").map((line, i) => {
        if (!line.trim()) return <div key={i} className="h-2" />;
        if (line.startsWith("WARNING:"))
          return (
            <p key={i} className="rounded-md border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-amber-100">
              {line}
            </p>
          );
        if (SECTION_HEADS.some((h) => line.startsWith(h)))
          return (
            <p key={i} className="pt-2 font-semibold text-zinc-50">
              {line}
            </p>
          );
        return (
          <p key={i} className={line.startsWith("- ") ? "pl-4 -indent-3 text-zinc-300" : ""}>
            {line}
          </p>
        );
      })}
    </div>
  );
}

export function ReportPanel({ inspectionId, initial, history }: { inspectionId: number; initial: ReportOut | null; history: number }) {
  const [report, setReport] = useState<ReportOut | null>(initial);
  const [count, setCount] = useState(history);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function generate() {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${publicApiBase}/api/v1/inspections/${inspectionId}/report`, { method: "POST" });
      if (!response.ok) {
        setError(await readApiError(response));
        return;
      }
      setReport((await response.json()) as ReportOut);
      setCount((c) => c + 1);
    } catch {
      setError("The backend cannot be reached, so no report was generated.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="rounded-xl border border-line bg-panel">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">Evidence-grounded inspection report</h2>
          <p className="mt-0.5 text-xs text-zinc-500">
            Written only from stored model outputs and retrieved reference notes. Numbers not in the evidence fail the grounding check.
            {count > 1 ? ` ${count} reports stored for this inspection; the latest is shown.` : ""}
          </p>
        </div>
        <button
          onClick={generate}
          disabled={busy}
          className="rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-zinc-950 hover:bg-accent-strong disabled:opacity-50"
        >
          {busy ? "Generating…" : report ? "Regenerate report" : "Generate report"}
        </button>
      </header>
      <div className="p-5">
        {error ? <p role="alert" className="mb-4 text-sm text-rose-300">{error}</p> : null}
        {report ? (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Badge tone={report.provider === "template" ? "slate" : "sky"}>
                {report.provider === "template" ? "Deterministic template (no language model)" : `${report.provider} · ${report.provider_model}`}
              </Badge>
              <Badge tone={report.grounded ? "emerald" : "rose"} dot>
                {report.grounded ? "Passed grounding checks" : "Failed grounding checks"}
              </Badge>
              <span className="text-zinc-500">
                Report #{report.id} · {formatDateTime(report.created_at)}
              </span>
            </div>
            {report.fallback_reason ? <p className="text-xs text-zinc-400">Fallback: {report.fallback_reason}</p> : null}
            <ReportText text={report.text} />
            {report.citations.length > 0 ? (
              <div className="border-t border-line pt-4">
                <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-500">Retrieved sources</h3>
                <ul className="mt-2 space-y-1 text-xs text-zinc-400">
                  {report.citations.map((c) => (
                    <li key={c.source_id}>
                      <span className="font-mono text-zinc-300">[{c.source_id}]</span> {c.title}, {c.section} · {c.license} · relevance{" "}
                      {c.score.toFixed(2)}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : (
          <p className="text-sm text-zinc-400">No report yet. A report is generated only from stored model outputs.</p>
        )}
      </div>
    </section>
  );
}
