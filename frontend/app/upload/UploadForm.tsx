"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { Badge } from "@/components/Badge";
import { publicApiBase, readApiError } from "@/lib/api";
import { bytesLabel, REGISTRY_TO_API_TASK, servingModel, statusLabel, TASK_LABELS } from "@/lib/format";
import type { ModelOut } from "@/lib/types";

const MAX_BYTES = 10 * 1024 * 1024;
const ACCEPTED = ["image/png", "image/jpeg"];
/** Run automatically by POST /inspections. Detection and segmentation are extra calls. */
const AUTO_TASKS = ["classify", "anomaly"];
const OPTIONAL_TASKS = ["detect", "segment"];
const TASK_HELP: Record<string, string> = {
  classify: "Defect class + Grad-CAM",
  anomaly: "Reconstruction-error score + heatmap",
  detect: "Bounding boxes per defect",
  segment: "Pixel mask of defect area",
};

type Step = { key: string; label: string; state: "pending" | "running" | "done" | "skipped" | "failed"; note?: string };

export function UploadForm({ models }: { models: ModelOut[] }) {
  const router = useRouter();
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [steps, setSteps] = useState<Step[]>([]);

  // The model the backend will use (real-dataset models first), else an unavailable one to explain the gap.
  const modelFor = (task: string) => servingModel(models, task) ?? models.find((m) => REGISTRY_TO_API_TASK[m.task] === task);
  const [optional, setOptional] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(OPTIONAL_TASKS.map((t) => [t, Boolean(models.find((m) => m.available && REGISTRY_TO_API_TASK[m.task] === t))])),
  );

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(next: File | undefined) {
    setError(null);
    setSteps([]);
    if (!next) return;
    if (!ACCEPTED.includes(next.type)) {
      setError("Only PNG and JPEG images are accepted.");
      setFile(null);
      return;
    }
    if (next.size > MAX_BYTES) {
      setError(`This file is ${bytesLabel(next.size)}. The limit is 10 MB.`);
      setFile(null);
      return;
    }
    setFile(next);
  }

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    if (!busy) choose(event.dataTransfer.files?.[0]);
  }

  const update = (key: string, patch: Partial<Step>) => setSteps((all) => all.map((s) => (s.key === key ? { ...s, ...patch } : s)));

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file) return;
    const extra = OPTIONAL_TASKS.filter((t) => optional[t]);
    setBusy(true);
    setError(null);
    setSteps([
      { key: "upload", label: "Upload, validate and run classification + anomaly", state: "running" },
      ...extra.map((t) => ({ key: t, label: `Run ${TASK_LABELS[t].toLowerCase()}`, state: "pending" as const })),
    ]);
    try {
      const body = new FormData();
      body.append("image", file);
      const response = await fetch(`${publicApiBase}/api/v1/inspections`, { method: "POST", body });
      if (!response.ok) {
        const message = await readApiError(response);
        update("upload", { state: "failed", note: message });
        setError(message);
        return;
      }
      const created = (await response.json()) as { id: number; task_outcomes: { task: string; status: string }[] };
      const ran = created.task_outcomes.filter((o) => o.status === "completed").map((o) => o.task);
      update("upload", { state: "done", note: ran.length ? `Completed: ${ran.join(", ")}` : "Stored; no model was available" });

      for (const task of extra) {
        update(task, { state: "running" });
        const r = await fetch(`${publicApiBase}/api/v1/inspections/${created.id}/predictions/${task}`, { method: "POST" });
        if (r.ok) update(task, { state: "done" });
        else update(task, { state: r.status === 503 ? "skipped" : "failed", note: await readApiError(r) });
      }
      router.push(`/inspections/${created.id}`);
    } catch {
      setError("The backend cannot be reached. Check that it is running and that NEXT_PUBLIC_FV_API_URL is correct.");
      setSteps((all) => all.map((s) => (s.state === "running" ? { ...s, state: "failed" } : s)));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="grid gap-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
      <div className="space-y-6">
        <label
          onDragOver={(e) => {
            e.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`relative flex min-h-80 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
            dragging ? "border-accent bg-accent/5" : "border-line-strong bg-panel hover:border-zinc-500"
          }`}
        >
          {preview ? (
            <>
              {/* eslint-disable-next-line @next/next/no-img-element -- a local blob URL, not a remote image */}
              <img src={preview} alt="Selected image preview" className="max-h-80 rounded-lg object-contain" />
              <span className="mt-3 text-sm text-zinc-300">
                {file?.name} <span className="text-zinc-500">· {file ? bytesLabel(file.size) : ""}</span>
              </span>
              <span className="mt-1 text-xs text-zinc-500">Drop another image or click to replace</span>
            </>
          ) : (
            <>
              <svg viewBox="0 0 24 24" className="h-10 w-10 text-zinc-500" fill="none" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
                <path d="M4 16l4.6-4.6a2 2 0 012.8 0L16 16m-2-2l1.6-1.6a2 2 0 012.8 0L20 14M14 8h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
              <span className="mt-3 text-sm font-medium text-zinc-200">Drag and drop an inspection image</span>
              <span className="mt-1 text-xs text-zinc-500">or click to browse · PNG or JPEG · max 10 MB</span>
            </>
          )}
          <input
            ref={inputRef}
            type="file"
            accept="image/png,image/jpeg"
            className="sr-only"
            onChange={(e) => choose(e.target.files?.[0])}
            disabled={busy}
          />
        </label>
        {error ? (
          <p role="alert" className="rounded-lg border border-rose-400/40 bg-rose-400/10 p-3 text-sm text-rose-200">
            {error}
          </p>
        ) : null}
      </div>

      <div className="space-y-6">
        <fieldset className="rounded-xl border border-line bg-panel">
          <legend className="sr-only">Tasks to run</legend>
          <p className="border-b border-line px-5 py-4 text-sm font-semibold text-zinc-100">Analysis tasks</p>
          <ul className="divide-y divide-line">
            {[...AUTO_TASKS, ...OPTIONAL_TASKS].map((task) => {
              const model = modelFor(task);
              const auto = AUTO_TASKS.includes(task);
              const usable = Boolean(model?.available);
              const status = model ? statusLabel(model.status) : null;
              return (
                <li key={task} className="flex items-start gap-3 px-5 py-3.5">
                  <input
                    id={`task-${task}`}
                    type="checkbox"
                    className="mt-1 h-4 w-4 accent-[var(--color-accent)]"
                    checked={auto ? usable : Boolean(optional[task]) && usable}
                    disabled={auto || !usable || busy}
                    onChange={(e) => setOptional((o) => ({ ...o, [task]: e.target.checked }))}
                  />
                  <label htmlFor={`task-${task}`} className="min-w-0 flex-1">
                    <span className="flex flex-wrap items-center gap-2 text-sm text-zinc-100">
                      {TASK_LABELS[task]}
                      {auto ? <span className="text-[11px] text-zinc-500">always runs</span> : null}
                    </span>
                    <span className="block text-xs text-zinc-500">{TASK_HELP[task]}</span>
                    <span className="mt-1.5 flex flex-wrap items-center gap-2 text-xs">
                      {model ? (
                        <>
                          <span className="font-mono text-zinc-400">{model.model_name}</span>
                          {status ? <Badge tone={status.tone}>{status.short}</Badge> : null}
                          {!model.available ? <Badge tone="rose">Unavailable</Badge> : null}
                        </>
                      ) : (
                        <Badge tone="slate">No model loaded</Badge>
                      )}
                    </span>
                  </label>
                </li>
              );
            })}
          </ul>
        </fieldset>

        {steps.length > 0 ? (
          <ol className="space-y-2 rounded-xl border border-line bg-panel p-5 text-sm" aria-live="polite">
            {steps.map((s) => (
              <li key={s.key} className="flex items-start gap-3">
                <StepIcon state={s.state} />
                <span>
                  <span className={s.state === "pending" ? "text-zinc-500" : "text-zinc-200"}>{s.label}</span>
                  {s.note ? <span className="block text-xs text-zinc-500">{s.note}</span> : null}
                </span>
              </li>
            ))}
          </ol>
        ) : null}

        <button
          type="submit"
          disabled={!file || busy}
          className="w-full rounded-lg bg-accent px-5 py-3 text-sm font-semibold text-zinc-950 transition-colors hover:bg-accent-strong disabled:cursor-not-allowed disabled:opacity-40"
        >
          {busy ? "Running inspection…" : "Run inspection"}
        </button>
        <p className="text-xs text-zinc-500">
          If no model is available the image is still stored, and the inspection page lists which tasks could not run and why.
        </p>
      </div>
    </form>
  );
}

function StepIcon({ state }: { state: Step["state"] }) {
  if (state === "running")
    return <span className="mt-0.5 h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-accent border-t-transparent" aria-label="running" />;
  const map = {
    pending: { c: "text-zinc-600", t: "○", l: "pending" },
    done: { c: "text-emerald-400", t: "✓", l: "done" },
    skipped: { c: "text-amber-400", t: "–", l: "skipped" },
    failed: { c: "text-rose-400", t: "✕", l: "failed" },
  }[state];
  return (
    <span className={`w-4 shrink-0 text-center ${map.c}`} aria-label={map.l}>
      {map.t}
    </span>
  );
}
