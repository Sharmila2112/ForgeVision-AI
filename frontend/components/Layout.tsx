import type { ReactNode } from "react";
import { Nav } from "./Nav";

export function PageShell({
  title,
  subtitle,
  eyebrow,
  actions,
  children,
}: {
  title: string;
  subtitle?: ReactNode;
  eyebrow?: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <>
      <Nav />
      <div className="lg:pl-60">
        <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-10 lg:py-10">
          <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
            <div className="min-w-0">
              {eyebrow ? (
                <p className="text-[11px] font-medium uppercase tracking-[0.16em] text-accent">{eyebrow}</p>
              ) : null}
              <h1 className="mt-1 text-2xl font-semibold tracking-tight text-zinc-50 sm:text-3xl">{title}</h1>
              {subtitle ? <div className="mt-2 max-w-3xl text-sm text-zinc-400">{subtitle}</div> : null}
            </div>
            {actions ? <div className="flex shrink-0 gap-2">{actions}</div> : null}
          </div>
          <div className="mt-8">{children}</div>
        </main>
      </div>
    </>
  );
}
