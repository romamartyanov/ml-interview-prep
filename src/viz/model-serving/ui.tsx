// Small helpers shared by ServingLab and RolloutSim. The tour box, sliders, badge and legend swatch come from the
// reasoning-models viz, so every guided tour on the site looks the same.
import { scaleLinear } from "d3-scale";
import type { CSSProperties, ReactNode } from "react";
export { Badge, Range, Swatch, Tour, n0, pct, usd } from "../reasoning-models/ui";

/**
 * Reads a 1-based step from the URL once: the first of `names` that is present wins (e.g. ["rstep", "step"], so
 * ?rstep=N opens only the second chart on the page while ?step=N opens both). Returns a 0-based index or null.
 */
export function stepFrom(names: string[], n: number): number | null {
  if (typeof location === "undefined") return null;
  const q = new URLSearchParams(location.search);
  for (const k of names) {
    const raw = q.get(k);
    if (raw === null) continue;
    const v = Number(raw);
    return Number.isInteger(v) && v >= 1 && v <= n ? v - 1 : null;
  }
  return null;
}

/** Milliseconds: 4.26 → "4.3", 87.4 → "87", 12345 → "12.3 s", 125000 → "125 s". */
export const ms = (v: number) => {
  if (!Number.isFinite(v)) return "∞";
  if (v >= 100000) return `${Math.round(v / 1000)} s`;
  if (v >= 10000) return `${(v / 1000).toFixed(1)} s`;
  if (v < 10) return v.toFixed(1);
  return String(Math.round(v));
};
/** "ms" unit unless the value is shown in seconds. */
export const msu = (v: number, unit: string) => (Number.isFinite(v) && v >= 10000 ? ms(v) : `${ms(v)} ${unit}`);
/** Requests per second: 31.25 → "31", 4.6 → "4.6", 2580 → "2 580". */
export const rps = (v: number) => (v < 10 ? (Math.round(v * 10) / 10).toString() : Math.round(v).toLocaleString("en-US").replace(/,/g, " "));
/** A round upper bound for an axis (d3's nice()). */
export const niceMax = (v: number) => scaleLinear().domain([0, v > 0 ? v : 1]).nice(5).domain()[1];

/** Card for one chart. */
export function Panel({ title, sub, children, style }: { title: ReactNode; sub?: ReactNode; children: ReactNode; style?: CSSProperties }) {
  return (
    <figure style={{ margin: "10px 0 0", padding: "10px 10px 8px", border: "1px solid var(--border)", borderRadius: 8, minWidth: 0, ...style }}>
      <figcaption style={{ fontSize: 13.5, fontWeight: 650, marginBottom: 4 }}>
        {title}
        {sub && <span style={{ fontWeight: 400, color: "var(--muted)", fontSize: 12.5 }}> · {sub}</span>}
      </figcaption>
      {children}
    </figure>
  );
}

/** One labelled choice group (segmented buttons). */
export function Seg<T extends string | number>({ label, value, options, on, name }: {
  label: string; value: T | null; options: readonly T[]; on: (v: T) => void; name: (v: T) => string;
}) {
  return (
    <div className="controls" style={{ margin: "2px 0 4px", gap: "4px 8px" }}>
      <span style={{ color: "var(--muted)", fontSize: 13 }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {options.map((o) => <button key={String(o)} aria-pressed={value === o} onClick={() => on(o)}>{name(o)}</button>)}
      </span>
    </div>
  );
}

/** Index of the value in a list of slider stops that is closest to v. */
export const nearest = (stops: readonly number[], v: number) =>
  stops.reduce((best, s, i) => (Math.abs(s - v) < Math.abs(stops[best] - v) ? i : best), 0);
