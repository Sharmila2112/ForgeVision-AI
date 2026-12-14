import type { ReactNode } from "react";

export type Tone = "amber" | "emerald" | "rose" | "slate" | "sky";

const tones: Record<Tone, string> = {
  amber: "border-amber-400/40 bg-amber-400/10 text-amber-200",
  emerald: "border-emerald-400/40 bg-emerald-400/10 text-emerald-200",
  rose: "border-rose-400/40 bg-rose-400/10 text-rose-200",
  slate: "border-line-strong bg-panel-2 text-zinc-300",
  sky: "border-sky-400/40 bg-sky-400/10 text-sky-200",
};

const dots: Record<Tone, string> = {
  amber: "bg-amber-400",
  emerald: "bg-emerald-400",
  rose: "bg-rose-400",
  slate: "bg-zinc-500",
  sky: "bg-sky-400",
};

export function Badge({ tone, children, dot = false }: { tone: Tone; children: ReactNode; dot?: boolean }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${tones[tone]}`}>
      {dot ? <span className={`h-1.5 w-1.5 rounded-full ${dots[tone]}`} aria-hidden="true" /> : null}
      {children}
    </span>
  );
}
