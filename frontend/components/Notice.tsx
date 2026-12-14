import type { ReactNode } from "react";

export function Notice({ title, children, tone = "neutral" }: { title: string; children?: ReactNode; tone?: "neutral" | "warning" | "error" }) {
  const styles = {
    neutral: "border-line bg-panel",
    warning: "border-amber-400/30 bg-amber-400/5",
    error: "border-rose-400/30 bg-rose-400/5",
  }[tone];
  return (
    <div className={`rounded-xl border p-5 ${styles}`} role={tone === "error" ? "alert" : undefined}>
      <p className="font-medium text-zinc-100">{title}</p>
      {children ? <div className="mt-1.5 text-sm text-zinc-400">{children}</div> : null}
    </div>
  );
}
