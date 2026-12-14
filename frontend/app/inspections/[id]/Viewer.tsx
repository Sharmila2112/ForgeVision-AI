"use client";

import { useState } from "react";

export type DetectionBox = { label: string; score: number; box: number[] };
export type Layer = { key: string; label: string; src: string; caption: string };

/** Image viewer: the original upload, with the detector's boxes as a toggleable overlay, plus each explanation artifact. */
export function Viewer({ original, width, height, boxes, layers }: { original: string; width: number; height: number; boxes: DetectionBox[]; layers: Layer[] }) {
  const all: Layer[] = [{ key: "original", label: "Original", src: original, caption: "Uploaded image, byte for byte." }, ...layers];
  const [active, setActive] = useState("original");
  const [showBoxes, setShowBoxes] = useState(true);
  const layer = all.find((l) => l.key === active) ?? all[0];

  return (
    <div className="rounded-xl border border-line bg-panel">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2">
        <div role="tablist" aria-label="Image layers" className="flex flex-wrap gap-1">
          {all.map((l) => (
            <button
              key={l.key}
              role="tab"
              aria-selected={l.key === active}
              onClick={() => setActive(l.key)}
              className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                l.key === active ? "bg-accent/15 text-accent-strong" : "text-zinc-400 hover:bg-panel-2 hover:text-zinc-100"
              }`}
            >
              {l.label}
            </button>
          ))}
        </div>
        {boxes.length > 0 && active === "original" ? (
          <label className="flex items-center gap-2 text-xs text-zinc-400">
            <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} className="accent-[var(--color-accent)]" />
            Detector boxes ({boxes.length})
          </label>
        ) : null}
      </div>
      <div className="flex min-h-80 items-center justify-center bg-[repeating-conic-gradient(#14171c_0%_25%,#101216_0%_50%)] bg-[length:16px_16px] p-4">
        <div className="relative inline-block max-w-full">
          {/* eslint-disable-next-line @next/next/no-img-element -- served by the backend, not optimised by Next */}
          <img src={layer.src} alt={layer.caption} className="h-auto max-h-[28rem] w-auto min-w-64 max-w-full rounded-md object-contain [image-rendering:pixelated]" />
          {active === "original" && showBoxes && boxes.length > 0 ? <BoxOverlay width={width} height={height} boxes={boxes} /> : null}
        </div>
      </div>
      <p className="border-t border-line px-4 py-2.5 text-xs text-zinc-400">{layer.caption}</p>
    </div>
  );
}

function BoxOverlay({ width, height, boxes }: { width: number; height: number; boxes: DetectionBox[] }) {
  const stroke = Math.max(1, width / 220);
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true">
      {boxes.map((item, index) => {
        const [x1, y1, x2, y2] = item.box;
        const fs = Math.max(8, width / 32);
        const text = `${item.label} ${item.score.toFixed(2)}`;
        return (
          <g key={index}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke="#f5a524" strokeWidth={stroke * 1.5} />
            <rect x={x1} y={Math.max(0, y1 - fs * 1.3)} width={text.length * fs * 0.6 + 4} height={fs * 1.3} fill="#f5a524" />
            <text x={x1 + 2} y={Math.max(fs, y1 - fs * 0.3)} fill="#0b0d10" fontSize={fs} fontWeight={600}>
              {text}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
