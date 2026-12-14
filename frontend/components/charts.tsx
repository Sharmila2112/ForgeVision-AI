/**
 * Small, dependency-free charts. Every chart plots stored backend data only and has a table view.
 * Single-series forms use one hue (--chart-series), so they need no legend; status splits use the
 * reserved status colours and always carry a text label.
 */
import type { ReactNode } from "react";

/** Axis maximum for integer counts: even, so the midpoint tick is a whole number. */
function niceMax(max: number): number {
  if (max <= 2) return 2;
  if (max <= 4) return 4;
  const magnitude = 10 ** Math.floor(Math.log10(max));
  return Math.ceil(max / magnitude) * magnitude;
}

function TableView({ caption, head, rows }: { caption: string; head: [string, string]; rows: [ReactNode, ReactNode][] }) {
  return (
    <details className="mt-3 text-xs text-zinc-500">
      <summary className="cursor-pointer select-none hover:text-zinc-300">Show as table</summary>
      <table className="mt-2 w-full">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="text-left text-zinc-500">
            <th className="py-1 font-medium">{head[0]}</th>
            <th className="py-1 text-right font-medium">{head[1]}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([a, b], i) => (
            <tr key={i} className="border-t border-line text-zinc-300">
              <td className="py-1">{a}</td>
              <td className="py-1 text-right tabular-nums">{b}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

/** Vertical columns over a short time range (one bar per day). */
export function ColumnChart({ data, label }: { data: { label: string; short: string; value: number }[]; label: string }) {
  const max = niceMax(Math.max(0, ...data.map((d) => d.value)));
  const ticks = [max, max / 2, 0];
  return (
    <figure aria-label={label}>
      <div className="flex h-44 gap-3">
        <div className="flex flex-col justify-between py-0 text-right text-[11px] tabular-nums text-zinc-500" aria-hidden="true">
          {ticks.map((t) => (
            <span key={t} className="-translate-y-1.5 leading-none">{Number.isInteger(t) ? t : t.toFixed(1)}</span>
          ))}
        </div>
        <div className="relative flex-1">
          {ticks.map((t) => (
            <div key={t} className="absolute inset-x-0 border-t border-[var(--chart-grid)]" style={{ bottom: `${(t / max) * 100}%` }} aria-hidden="true" />
          ))}
          <div className="absolute inset-0 flex items-end gap-[2px]">
            {data.map((d) => (
              <div key={d.label} className="group relative flex h-full flex-1 items-end">
                <div
                  className="w-full rounded-t-[4px] bg-[var(--chart-series)] transition-opacity group-hover:opacity-80"
                  style={{ height: d.value === 0 ? 0 : `max(${(d.value / max) * 100}%, 3px)` }}
                />
                <div className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 hidden -translate-x-1/2 whitespace-nowrap rounded-md border border-line-strong bg-panel-2 px-2 py-1 text-xs text-zinc-200 shadow-lg group-hover:block">
                  <span className="text-zinc-400">{d.label}</span> · <span className="tabular-nums">{d.value}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="ml-7 mt-2 flex gap-[2px] text-[10px] text-zinc-500" aria-hidden="true">
        {data.map((d, i) => (
          <span key={d.label} className="flex-1 text-center">{i % 2 === 0 || data.length <= 7 ? d.short : ""}</span>
        ))}
      </div>
      <TableView caption={label} head={["Date", "Inspections"]} rows={data.map((d) => [d.label, d.value])} />
    </figure>
  );
}

/** Horizontal bars, sorted by value, labelled directly (category on the left, value on the right). */
export function BarList({ data, label, unit = "" }: { data: { key: string; value: number; color?: string }[]; label: string; unit?: string }) {
  const max = Math.max(1, ...data.map((d) => d.value));
  return (
    <figure aria-label={label}>
      <ul className="space-y-[2px]">
        {data.map((d) => (
          <li key={d.key} className="group grid grid-cols-[minmax(7rem,10rem)_1fr_minmax(3rem,auto)] items-center gap-3 rounded-md px-1 py-1.5 hover:bg-panel-2">
            <span className="truncate text-sm text-zinc-300" title={d.key}>{d.key}</span>
            <span className="h-3 rounded-r-[4px] bg-[var(--chart-grid)]/40">
              <span
                className="block h-full rounded-r-[4px]"
                style={{ width: `${(d.value / max) * 100}%`, background: d.color ?? "var(--chart-series)", minWidth: d.value ? 3 : 0 }}
              />
            </span>
            <span className="whitespace-nowrap text-right text-sm tabular-nums text-zinc-200">
              {d.value}
              {unit}
            </span>
          </li>
        ))}
      </ul>
      <TableView caption={label} head={["Category", "Count"]} rows={data.map((d) => [d.key, `${d.value}${unit}`])} />
    </figure>
  );
}

/** Two-part status split with a labelled legend (colour is never the only cue). */
export function StatusSplit({ parts, label }: { parts: { key: string; value: number; color: string; icon: string }[]; label: string }) {
  const total = parts.reduce((s, p) => s + p.value, 0);
  return (
    <figure aria-label={label}>
      <div className="flex h-3 gap-[2px] overflow-hidden rounded-[4px]">
        {parts.filter((p) => p.value > 0).map((p) => (
          <div key={p.key} style={{ flexGrow: p.value, background: p.color }} title={`${p.key}: ${p.value}`} />
        ))}
      </div>
      <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {parts.map((p) => (
          <li key={p.key} className="flex items-center gap-2 text-zinc-300">
            <span aria-hidden="true" style={{ color: p.color }}>{p.icon}</span>
            {p.key}
            <span className="tabular-nums text-zinc-100">{p.value}</span>
            <span className="text-zinc-500">({total ? Math.round((p.value / total) * 100) : 0}%)</span>
          </li>
        ))}
      </ul>
    </figure>
  );
}
