import { motion, useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { errorCurve, noiseLike, rankApprox, sub, svd, syntheticUpdate, type Mat } from "./logic";

const N = 24;
const STRENGTHS = [6, 4, 2.5, 1.5, 0.8]; // five hidden directions with falling strength
const NOISE = { low: 0.01, mid: 0.025, high: 0.05 } as const;
type Noise = keyof typeof NOISE;

// error-vs-rank chart
const CW = 400, CH = 210, ml = 44, mr = 12, mt = 12, mb = 40;
const cx = (r: number) => ml + (r / N) * (CW - ml - mr);
const cy = (e: number) => mt + (1 - e) * (CH - mt - mb);
const path = (e: number[]) => e.map((v, r) => `${r ? "L" : "M"}${cx(r).toFixed(1)},${cy(v).toFixed(1)}`).join(" ");

/** t = strings from src/i18n/viz/lora.yaml under "svd." */
export default function LowRankSvd({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [r, setR] = useState(2);
  const [noise, setNoise] = useState<Noise>("mid");

  const { M, dec, curve, ref } = useMemo(() => {
    const M = syntheticUpdate(N, STRENGTHS, NOISE[noise]);
    const dec = svd(M);
    return { M, dec, curve: errorCurve(dec.S), ref: errorCurve(svd(noiseLike(M)).S) };
  }, [noise]);
  const approx = useMemo(() => rankApprox(dec, r), [dec, r]);
  const resid = useMemo(() => sub(M, approx), [M, approx]);
  // colour saturates at 2.5 × the RMS entry, so typical entries are clearly visible (a few outliers clip)
  const maxAbs = 2.5 * Math.sqrt(M.flat().reduce((t, x) => t + x * x, 0) / (N * N));
  const err = curve[r];
  const tr = reduce ? { duration: 0 } : { duration: 0.35 };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 240px", minWidth: 0 }}>
          <span>{t["r"]}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{r}</strong></span>
          <input style={{ width: "100%" }} type="range" min={0} max={N} step={1} value={r} onChange={(e) => setR(+e.target.value)} aria-label={t["r"]} />
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span style={{ color: "var(--muted)" }}>{t["noise"]}</span>
          <span className="seg" role="group" aria-label={t["noise"]}>
            {(Object.keys(NOISE) as Noise[]).map((k) => <button key={k} aria-pressed={noise === k} onClick={() => setNoise(k)}>{t[`noise.${k}`]}</button>)}
          </span>
        </label>
      </div>

      <div style={{ display: "flex", gap: 10, margin: "6px 0 4px" }}>
        <Grid m={M} maxAbs={maxAbs} title={t["map.target"]} reduce={!!reduce} />
        <Grid m={approx} maxAbs={maxAbs} title={fmt(t["map.approx"], { r })} reduce={!!reduce} />
        <Grid m={resid} maxAbs={maxAbs} title={t["map.resid"]} reduce={!!reduce} />
      </div>
      <p className="viz-sub" style={{ margin: "4px 0 10px", fontSize: 12.5 }}>{t["map.legend"]}</p>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.err"]}</div><div className="v" style={{ color: "var(--accent)" }}>{(err * 100).toFixed(1)}%</div></div>
        <div className="stat"><div className="k">{t["stat.ref"]}</div><div className="v">{(ref[r] * 100).toFixed(1)}%</div></div>
        <div className="stat"><div className="k">{t["stat.params"]}</div><div className="v">{fmt(t["stat.params_v"], { a: r * 2 * N, b: N * N })}</div></div>
      </div>

      <svg viewBox={`0 0 ${CW} ${CH}`} width="100%" style={{ display: "block", maxWidth: 560, marginTop: 12, fontSize: 13 }} role="img" aria-label={t["chart_aria"]}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={ml} x2={CW - mr} y1={cy(v)} y2={cy(v)} stroke="var(--border)" strokeDasharray={v === 0 ? undefined : "2 4"} />
            <text x={ml - 5} y={cy(v) + 4} textAnchor="end" fill="var(--muted)">{`${v * 100}%`}</text>
          </g>
        ))}
        {[0, 4, 8, 12, 16, 20, 24].map((x) => (
          <text key={x} x={cx(x)} y={CH - mb + 17} textAnchor="middle" fill="var(--muted)">{x}</text>
        ))}
        <text x={(ml + CW - mr) / 2} y={CH - 4} textAnchor="middle" fill="var(--muted)">{t["x"]}</text>
        <path d={path(ref)} fill="none" stroke="var(--muted)" strokeWidth={1.4} strokeDasharray="5 4" />
        <motion.path d={path(curve)} initial={false} animate={{ d: path(curve) }} transition={tr} fill="none" stroke="var(--accent)" strokeWidth={2.4} />
        <motion.line initial={false} animate={{ x1: cx(r), x2: cx(r) }} transition={tr} y1={mt} y2={CH - mb} stroke="var(--accent)" strokeWidth={1} opacity={0.5} />
        <motion.circle initial={false} animate={{ cx: cx(r), cy: cy(err) }} transition={tr} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
      </svg>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 8px" }}>
        <span><span style={{ display: "inline-block", width: 18, height: 3, background: "var(--accent)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.cur"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 0, borderTop: "2px dashed var(--muted)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.ref"]}</span>
      </div>

      <p className="viz-sub" style={{ marginTop: 6 }} aria-live="polite">{t[r === 0 ? "note.zero" : r < 5 ? "note.low" : r === 5 ? "note.five" : "note.high"]}</p>
      <p className="viz-sub" style={{ marginTop: 6, marginBottom: 0 }}>{t["honest"]}</p>
    </div>
  );
}

/** A 24 × 24 heatmap drawn as SVG rects; colour transitions in CSS (motion can't animate CSS-variable fills). */
function Grid({ m, maxAbs, title, reduce }: { m: Mat; maxAbs: number; title: string; reduce: boolean }) {
  const n = m.length, c = 10;
  return (
    <figure style={{ margin: 0, flex: "1 1 0", minWidth: 0, maxWidth: 210, display: "flex", flexDirection: "column" }}>
      <figcaption style={{ fontSize: 12.5, color: "var(--muted)", marginBottom: 4, flex: 1 }}>{title}</figcaption>
      <svg viewBox={`0 0 ${n * c} ${n * c}`} width="100%" style={{ display: "block", borderRadius: 4 }} role="img" aria-label={title}>
        {m.map((row, i) => row.map((v, j) => {
          const p = Math.round(Math.min(1, Math.abs(v) / maxAbs) * 92);
          return (
            <rect key={`${i}-${j}`} x={j * c} y={i * c} width={c} height={c}
              style={{ fill: `color-mix(in oklab, ${v >= 0 ? "var(--pos)" : "var(--neg)"} ${p}%, var(--surface))`, transition: reduce ? "none" : "fill .3s" }} />
          );
        }))}
      </svg>
    </figure>
  );
}
