import Link from "next/link";
import type { ReactNode } from "react";

export function Card({ title, subtitle, actions, children, className = "" }: { title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-xl border border-line bg-panel ${className}`}>
      {title ? (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-5 py-4">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">{title}</h2>
            {subtitle ? <p className="mt-0.5 text-xs text-zinc-500">{subtitle}</p> : null}
          </div>
          {actions}
        </header>
      ) : null}
      <div className="p-5">{children}</div>
    </section>
  );
}

/** A single headline number. `value` is null when the backend could not supply it: shown as a dash, never a guess. */
export function StatTile({ label, value, hint }: { label: string; value: ReactNode | null; hint?: ReactNode }) {
  return (
    <div className="rounded-xl border border-line bg-panel px-5 py-4">
      <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">{label}</p>
      <p className="mt-2 text-3xl font-semibold tabular-nums tracking-tight text-zinc-50">{value ?? "—"}</p>
      {hint ? <p className="mt-1 text-xs text-zinc-500">{hint}</p> : null}
    </div>
  );
}

export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: { href: string; label: string } }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-line-strong px-6 py-10 text-center">
      <p className="text-sm font-medium text-zinc-200">{title}</p>
      {children ? <div className="mt-1.5 max-w-md text-sm text-zinc-500">{children}</div> : null}
      {action ? (
        <Link href={action.href} className="mt-4 text-sm font-medium text-accent hover:text-accent-strong">
          {action.label} →
        </Link>
      ) : null}
    </div>
  );
}

export function ButtonLink({ href, children, variant = "primary" }: { href: string; children: ReactNode; variant?: "primary" | "secondary" }) {
  const styles =
    variant === "primary"
      ? "bg-accent text-zinc-950 hover:bg-accent-strong"
      : "border border-line-strong text-zinc-200 hover:border-zinc-500 hover:bg-panel-2";
  return (
    <Link href={href} className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors ${styles}`}>
      {children}
    </Link>
  );
}

/** Shown whenever a result on screen came from a model not trained on real industrial data. */
export function SyntheticBanner({ models }: { models: string[] }) {
  if (models.length === 0) return null;
  return (
    <div role="note" className="flex gap-3 rounded-xl border border-amber-400/40 bg-amber-400/[0.07] px-5 py-4 text-sm text-amber-100">
      <svg viewBox="0 0 24 24" className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" fill="none" stroke="currentColor" strokeWidth={2} aria-hidden="true">
        <path d="M12 9v4m0 4h.01M10.3 3.9L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z" />
      </svg>
      <div>
        <p className="font-medium">Synthetic smoke-test models — not industrial results</p>
        <p className="mt-1 text-amber-100/75">
          {models.join(", ")} {models.length === 1 ? "was" : "were"} trained on generated images only to check that the
          pipeline runs. Their outputs carry no information about real defects. Import a model trained on a real dataset to
          get meaningful predictions.
        </p>
      </div>
    </div>
  );
}
