// Small UI pieces shared by TestTimeScaling and RlvrSignal: a line chart drawn at its real pixel width, a guided-tour box,
// a labelled range input and a legend swatch. Theme-aware: only CSS variables.
import { scaleLinear, scaleLog } from "d3-scale";
import type { ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";

/** 0.3712 → "37", 0.0781 → "7.8", 0.9987 → "99.9", 0.00004 → "<0.1". */
export const pct = (x: number) => {
  const v = x * 100;
  if (v > 0 && v < 0.1) return "<0.1";
  if (x < 1 && v >= 99.95) return ">99.9";
  if (v < 10 || (v > 99 && v < 100)) return v.toFixed(1);
  return String(Math.round(v));
};
/** Percent with one decimal everywhere (for small differences). */
export const pct1 = (x: number) => (x * 100).toFixed(1);
/** 32000 → "32 000". */
export const n0 = (v: number) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");
/** 2000 → "2k", 128000 → "128k", 1500000 → "1.5M". */
export const kTok = (v: number) => (v >= 1e6 ? `${Number((v / 1e6).toFixed(1))}M` : v >= 1e3 ? `${Number((v / 1e3).toFixed(1))}k` : String(v));
/** Dollars: 0.0042 → "$0.0042", 0.32 → "$0.32", 4.217 → "$4.22", 1234 → "$1 234". */
export const usd = (v: number) => {
  if (!Number.isFinite(v)) return "—";
  if (v >= 100) return `$${n0(v)}`;
  if (v >= 0.1) return `$${v.toFixed(2)}`;
  if (v >= 0.01) return `$${v.toFixed(3)}`;
  return `$${v.toPrecision(2)}`;
};

export interface Series { pts: number[][]; color: string; width: number; dash?: string; opacity?: number }
export interface Mark { x: number; y: number; color: string }

/** Line chart, 1 SVG unit = 1 CSS pixel (text keeps its size on any screen). x is log2 or linear; y is linear. */
export function Chart({
  x, y, xLog, xTicks, xFmt, xSub, yTicks, yFmt, xLabel, series, marks = [], vline, hline, aria, tr, height = 240, under, over,
}: {
  x: [number, number]; y: [number, number]; xLog?: boolean; xTicks: number[]; xFmt?: (v: number) => string; xSub?: (v: number) => string;
  yTicks: number[]; yFmt: (v: number) => string; xLabel: string; series: Series[]; marks?: Mark[];
  vline?: { x: number; label?: string }; hline?: { y: number; label?: string; color?: string }; aria: string; tr?: string; height?: number;
  under?: (sx: (v: number) => number, sy: (v: number) => number, box: { l: number; r: number; t: number; b: number }) => ReactNode;
  over?: (sx: (v: number) => number, sy: (v: number) => number, box: { l: number; r: number; t: number; b: number }) => ReactNode;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(560, 240);
  const ml = 40, mr = 10, mt = 10, mb = xSub ? 44 : 32, H = height;
  const sxS = xLog ? scaleLog().base(2).domain(x).range([ml, w - mr]) : scaleLinear().domain(x).range([ml, w - mr]);
  const sx = (v: number) => sxS(v);
  const syS = scaleLinear().domain(y).range([H - mb, mt]);
  const sy = (v: number) => syS(v);
  const box = { l: ml, r: w - mr, t: mt, b: H - mb };
  const path = (pts: number[][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join("");
  const vx = vline ? sx(vline.x) : 0;
  const vRight = vx > (ml + w - mr) / 2; // put the vline label on the side with more room
  return (
    <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
      <svg viewBox={`0 0 ${w} ${H}`} width="100%" role="img" aria-label={aria} style={{ display: "block", fontSize: 10.5 }}>
        <rect x={ml} y={mt} width={w - mr - ml} height={H - mb - mt} fill="none" stroke="var(--border)" />
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={ml} x2={w - mr} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{yFmt(v)}</text>
          </g>
        ))}
        {xTicks.map((v) => (
          <g key={v}>
            <text x={sx(v)} y={H - mb + 13} textAnchor="middle" fill="var(--muted)">{xFmt ? xFmt(v) : v}</text>
            {xSub && <text x={sx(v)} y={H - mb + 25} textAnchor="middle" fill="var(--muted)" opacity={0.8} fontSize={9.5}>{xSub(v)}</text>}
          </g>
        ))}
        <text x={w - mr} y={H - 3} textAnchor="end" fill="var(--muted)">{xLabel}</text>
        {under?.(sx, sy, box)}
        {hline && (
          <g>
            <line x1={ml} x2={w - mr} y1={sy(hline.y)} y2={sy(hline.y)} stroke={hline.color ?? "var(--muted)"} strokeDasharray="5 3" strokeWidth={1.3} />
            {hline.label && (
              <text x={w - mr - 4} y={sy(hline.y) - 4} textAnchor="end" fill={hline.color ?? "var(--muted)"} fontWeight={600}
                stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{hline.label}</text>
            )}
          </g>
        )}
        {vline && (
          <g style={{ transform: `translateX(${vx}px)`, transition: tr }}>
            <line x1={0} x2={0} y1={mt} y2={H - mb} stroke="var(--text)" strokeWidth={1} opacity={0.45} strokeDasharray="3 3" />
            {vline.label && (
              <text x={vRight ? -4 : 4} y={mt + 11} textAnchor={vRight ? "end" : "start"} fill="var(--text)" fontWeight={600}
                stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{vline.label}</text>
            )}
          </g>
        )}
        {series.map((s, i) => (
          <path key={i} d={path(s.pts)} fill="none" stroke={s.color} strokeWidth={s.width} strokeDasharray={s.dash} strokeLinejoin="round"
            strokeLinecap="round" opacity={s.opacity ?? 1} style={{ transition: tr ? "opacity .25s ease" : undefined }} />
        ))}
        {over?.(sx, sy, box)}
        {marks.map((m, i) => (
          <circle key={i} r={4.2} fill="var(--surface)" stroke={m.color} strokeWidth={2.2}
            style={{ transform: `translate(${sx(m.x)}px, ${sy(m.y)}px)`, transition: tr }} />
        ))}
      </svg>
    </div>
  );
}

/** Guided-tour box: step buttons, prev/next and the caption. */
export function Tour({ t, keys, tour, go, caption }: {
  t: Record<string, string>; keys: string[]; tour: number | null; go: (i: number) => void; caption: string;
}) {
  return (
    <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
      <div className="controls" style={{ margin: "0 0 6px" }}>
        <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
            onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
          <span className="seg" role="group" aria-label={t["tour"]}>
            {keys.map((k, i) => (
              <button key={k} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${k}`]}
                aria-label={fmt(t["step_of"], { i: i + 1, n: keys.length, name: t[`step.${k}`] })}>{i + 1}</button>
            ))}
          </span>
          <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === keys.length - 1}
            onClick={() => go(tour === null ? 0 : Math.min(keys.length - 1, tour + 1))}>▶</button>
        </span>
      </div>
      <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "6.2em" }} aria-live="polite">
        <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${keys[tour]}`]}.`}</strong> {caption}
      </p>
    </div>
  );
}

export function Badge({ children }: { children: ReactNode }) {
  return (
    <span style={{
      display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)",
      border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8,
    }}>{children}</span>
  );
}

export function Range({ label, value, aria, min, max, step, pos, on }: {
  label: string; value: string; aria: string; min: number; max: number; step: number; pos: number; on: (v: number) => void;
}) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: "2px 8px", flexWrap: "wrap", fontSize: 13, margin: "2px 0 4px", minWidth: 0 }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <strong style={{ minWidth: 42, fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input type="range" min={min} max={max} step={step} value={pos} onChange={(e) => on(+e.target.value)} aria-label={aria}
        style={{ flex: "1 1 120px", minWidth: 0 }} />
    </label>
  );
}

export function Swatch({ color, dash, width = 2.4 }: { color: string; dash?: string; width?: number }) {
  return (
    <svg width={20} height={8} aria-hidden="true" style={{ verticalAlign: "middle", flex: "none" }}>
      <line x1={1} x2={19} y1={4} y2={4} stroke={color} strokeWidth={width} strokeDasharray={dash} strokeLinecap="round" />
    </svg>
  );
}

/** Reads ?step=N (1-based) once; returns the index if it is in range. */
export function stepFromUrl(n: number): number | null {
  if (typeof location === "undefined") return null;
  const v = Number(new URLSearchParams(location.search).get("step"));
  return Number.isInteger(v) && v >= 1 && v <= n ? v - 1 : null;
}
