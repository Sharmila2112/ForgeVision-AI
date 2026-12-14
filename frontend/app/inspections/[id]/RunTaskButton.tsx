"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { publicApiBase, readApiError } from "@/lib/api";

export function RunTaskButton({ inspectionId, task, label }: { inspectionId: number; task: string; label: string }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${publicApiBase}/api/v1/inspections/${inspectionId}/predictions/${task}`, { method: "POST" });
      if (!response.ok) {
        setError(await readApiError(response));
        return;
      }
      router.refresh();
    } catch {
      setError("The backend cannot be reached.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <span className="inline-flex flex-col">
      <button
        onClick={run}
        disabled={busy}
        className="rounded-md border border-line-strong px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-accent hover:text-accent-strong disabled:opacity-50"
      >
        {busy ? "Running…" : label}
      </button>
      {error ? <span role="alert" className="mt-1 max-w-56 text-xs text-rose-300">{error}</span> : null}
    </span>
  );
}
