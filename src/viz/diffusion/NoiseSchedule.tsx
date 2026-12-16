import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { noise, noiseImage, schedule, snr, tinyImage, type ScheduleName } from "./logic";

const T = 1000;
const NAMES: ScheduleName[] = ["linear", "cosine", "scaled"];
const COLOR: Record<ScheduleName, string> = { linear: "var(--accent)", cosine: "var(--ok)", scaled: "var(--warn)" };
const W = 440, H = 220, L = 46, B = 30, TOP = 10, RIGHT = 22;
const PW = W - L - RIGHT, PH = H - TOP - B;
const PX = 32;
const IMG = tinyImage(PX);
const NOISE = (() => { const flat = noise((PX * PX) / 2, 5).flat(); return IMG.map((r, y) => r.map((_, x) => flat[y * PX + x])); })();
const LOG_MIN = -5, LOG_MAX = 4; // log10 SNR axis range

type Axis = "ab" | "snr";
const gray = (v: number) => { const g = Math.round(Math.max(0, Math.min(1, (v + 1) / 2)) * 255); return `rgb(${g},${g},${g})`; };
const num = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 0.01 ? v.toFixed(3) : v.toExponential(1));

/** t = strings from src/i18n/viz/diffusion.yaml under "sched." */
export default function NoiseSchedule({ t }: { t: Record<string, string> }) {
  const [axis, setAxis] = useState<Axis>("ab");
  const [ts, setTs] = useState(500);
  const abs = useMemo(() => Object.fromEntries(NAMES.map((n) => [n, schedule(n, T)])) as Record<ScheduleName, number[]>, []);

  const xOf = (i: number) => L + (i / (T - 1)) * PW;
  const yOf = (ab: number) => {
    if (axis === "ab") return TOP + (1 - ab) * PH;
    const l = Math.max(LOG_MIN, Math.min(LOG_MAX, Math.log10(snr(ab))));
    return TOP + ((LOG_MAX - l) / (LOG_MAX - LOG_MIN)) * PH;
  };
  const path = (n: ScheduleName) => abs[n].filter((_, i) => i % 5 === 0 || i === T - 1)
    .map((ab, j, arr) => { const i = j === arr.length - 1 ? T - 1 : j * 5; return `${j ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(ab).toFixed(1)}`; }).join("");
  const ticks = axis === "ab" ? [0, 0.25, 0.5, 0.75, 1] : [-4, -2, 0, 2, 4];
  const i = ts - 1;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["axis_aria"]}>
          <button aria-pressed={axis === "ab"} onClick={() => setAxis("ab")}>{t["axis.ab"]}</button>
          <button aria-pressed={axis === "snr"} onClick={() => setAxis("snr")}>{t["axis.snr"]}</button>
        </span>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 240px" }}>
          t <strong style={{ minWidth: 40, fontVariantNumeric: "tabular-nums" }}>{ts}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={1} max={T} step={1} value={ts} onChange={(e) => setTs(+e.target.value)} aria-label={t["t_aria"]} />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: 560, display: "block" }} role="img"
        aria-label={fmt(t["plot_aria"], { t: ts, lin: num(abs.linear[i]), cos: num(abs.cosine[i]) })}>
        {ticks.map((v) => {
          const y = axis === "ab" ? TOP + (1 - v) * PH : TOP + ((LOG_MAX - v) / (LOG_MAX - LOG_MIN)) * PH;
          return (
            <g key={v}>
              <line x1={L} x2={W - RIGHT} y1={y} y2={y} stroke="var(--border)" strokeWidth={1} />
              <text x={L - 6} y={y + 4} fontSize={11} textAnchor="end" fill="var(--muted)">{axis === "ab" ? v : `10${sup(v)}`}</text>
            </g>
          );
        })}
        {[0, 250, 500, 750, 1000].map((v) => (
          <text key={v} x={xOf(Math.max(0, v - 1))} y={H - 10} fontSize={11} textAnchor="middle" fill="var(--muted)">{v}</text>
        ))}
                {NAMES.map((n) => <path key={n} d={path(n)} fill="none" stroke={COLOR[n]} strokeWidth={2.5} />)}
        <line x1={xOf(i)} x2={xOf(i)} y1={TOP} y2={TOP + PH} stroke="var(--text)" strokeDasharray="4 3" strokeWidth={1.2} />
        {NAMES.map((n) => <circle key={n} cx={xOf(i)} cy={yOf(abs[n][i])} r={4.5} fill={COLOR[n]} />)}
      </svg>
      <p className="viz-sub" style={{ margin: "2px 0 10px" }}>{axis === "ab" ? t["axis.ab_note"] : t["axis.snr_note"]}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
        <Pane label={t["clean"]} img={IMG} color="var(--border)" stats={t["clean_note"]} />
        {NAMES.map((n) => (
          <Pane key={n} label={t[`name.${n}`]} color={COLOR[n]} img={noiseImage(IMG, abs[n][i], NOISE)}
            stats={fmt(t["pane"], { ab: num(abs[n][i]), snr: num(snr(abs[n][i])) })} />
        ))}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}

function sup(v: number) {
  const map: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵" };
  return String(v).split("").map((c) => map[c] ?? c).join("");
}

function Pane({ label, img, color, stats }: { label: string; img: number[][]; color: string; stats: string }) {
  const n = img.length;
  return (
    <figure style={{ margin: 0, flex: "1 1 110px", minWidth: 90, maxWidth: 170 }}>
      <svg viewBox={`0 0 ${n} ${n}`} width="100%" style={{ display: "block", borderRadius: 6, border: `3px solid ${color}`, imageRendering: "pixelated" }} shapeRendering="crispEdges" aria-hidden="true">
        {img.map((row, y) => row.map((v, x) => <rect key={`${x}-${y}`} x={x} y={y} width={1.02} height={1.02} fill={gray(v)} />))}
      </svg>
      <figcaption style={{ fontSize: 12.5, marginTop: 4 }}>
        <strong>{label}</strong><br /><span style={{ color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{stats}</span>
      </figcaption>
    </figure>
  );
}
