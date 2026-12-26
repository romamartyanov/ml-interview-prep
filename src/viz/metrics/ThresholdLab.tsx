import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { binormalAuc, expectedCounts, normPdf, operatingPoint, prCurve, rocCurve, stepAp } from "./logic";

const PREVS = [0.5, 0.1, 0.01, 0.001];
const N = 10000;
const X0 = -4, X1 = 8;
const DW = 360, DH = 120, DM = 14;
const CW = 200, CM = 30;

const pct = (v: number) => (v < 0.001 ? "<0.1%" : v < 0.1 || v > 0.9 ? `${Math.min(v * 100, v < 1 ? 99.9 : 100).toFixed(1)}%` : `${Math.round(v * 100)}%`);
const prevLabel = (p: number) => `${+(p * 100).toFixed(1)}%`;
const n0 = (v: number) => v.toLocaleString("en-US").replace(/,/g, " ");

function Slider({ label, value, shown, min, max, step, aria, onChange }: {
  label: string; value: number; shown: string; min: number; max: number; step: number; aria: string; onChange: (v: number) => void;
}) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
      <span style={{ width: 92, flex: "none" }}>{label}</span>
      <strong style={{ width: 42, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      <input style={{ flex: 1, minWidth: 0 }} type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(+e.target.value)} aria-label={aria} />
    </label>
  );
}

const STAT = { flex: "1 1 110px" };

function Curve({ pts, op, title, xLabel, yLabel, base, baseLabel, aria, tr }: {
  pts: [number, number][]; op: [number, number]; title: string; xLabel: string; yLabel: string;
  base: [number, number, number, number]; baseLabel: string; aria: string; tr?: string;
}) {
  const P = CW - CM - 8;
  const sx = (v: number) => CM + v * P, sy = (v: number) => 8 + (1 - v) * P;
  const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");
  return (
    <figure style={{ flex: "1 1 200px", maxWidth: 300, margin: 0 }}>
      <figcaption style={{ fontSize: 13, fontWeight: 600, marginBottom: 2 }}>{title}</figcaption>
      <svg viewBox={`0 0 ${CW} ${CW}`} width="100%" style={{ display: "block", fontSize: 10 }} role="img" aria-label={aria}>
        <rect x={CM} y={8} width={P} height={P} fill="none" stroke="var(--border)" />
        {[0.25, 0.5, 0.75].map((v) => (
          <g key={v}>
            <line x1={sx(v)} x2={sx(v)} y1={8} y2={8 + P} stroke="var(--border)" strokeDasharray="2 4" />
            <line x1={CM} x2={CM + P} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
          </g>
        ))}
        <line x1={sx(base[0])} y1={sy(base[1])} x2={sx(base[2])} y2={sy(base[3])} stroke="var(--muted)" strokeDasharray="4 3" />
        <text x={base[3] > 0.9 ? CM + P - 2 : CM + 4} y={base[3] > 0.9 ? sy(0) - 4 : sy(base[3]) - 4} textAnchor={base[3] > 0.9 ? "end" : "start"} fill="var(--muted)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{baseLabel}</text>
        <path d={d} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <circle cx={sx(op[0])} cy={sy(op[1])} r={4.5} fill="var(--pos)" stroke="var(--surface)" strokeWidth={1.5} style={{ transition: tr }} />
        <text x={CM} y={CW - 6} fill="var(--muted)">0</text>
        <text x={CM + P} y={CW - 6} textAnchor="end" fill="var(--muted)">1</text>
        <text x={CM + P / 2} y={CW - 6} textAnchor="middle" fill="var(--muted)">{xLabel}</text>
        <text x={CM - 4} y={12} textAnchor="end" fill="var(--muted)">1</text>
        <text x={10} y={8 + P / 2} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 10 ${8 + P / 2})`}>{yLabel}</text>
      </svg>
    </figure>
  );
}

/** t = strings from src/i18n/viz/metrics.yaml under "thr." */
export default function ThresholdLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const tr = reduce ? undefined : "cx .2s ease, cy .2s ease";
  const [thr, setThr] = useState(1);
  const [d, setD] = useState(1.5);
  const [prev, setPrev] = useState(0.1);

  const o = operatingPoint(thr, d, prev);
  const c = expectedCounts(thr, d, prev, N);
  const roc = useMemo(() => rocCurve(d), [d]);
  const pr = useMemo(() => prCurve(d, prev), [d, prev]);
  const ap = useMemo(() => stepAp(pr), [pr]);
  const auc = binormalAuc(d);

  const sx = (x: number) => DM + ((x - X0) / (X1 - X0)) * (DW - 2 * DM);
  const peak = normPdf(0);
  const sy = (v: number) => DH - 18 - (v / peak) * (DH - 30);
  const xs = Array.from({ length: 241 }, (_, i) => X0 + ((X1 - X0) * i) / 240);
  const line = (mu: number) => xs.map((x, i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(normPdf(x - mu)).toFixed(1)}`).join("");
  const tail = (mu: number) => {
    const r = xs.filter((x) => x >= thr);
    if (!r.length) return "";
    return `M${sx(thr).toFixed(1)},${sy(0)}` + [thr, ...r].map((x) => `L${sx(x).toFixed(1)},${sy(normPdf(x - mu)).toFixed(1)}`).join("") + `L${sx(X1)},${sy(0)}Z`;
  };

  const cell = (k: string, v: number, color: string) => (
    <div style={{ padding: "6px 8px", borderRadius: 6, background: "var(--surface-2)", borderLeft: `3px solid ${color}` }}>
      <div style={{ fontSize: 12, color: "var(--muted)" }}>{t[`cm.${k}`]}</div>
      <div style={{ fontWeight: 650, fontVariantNumeric: "tabular-nums" }}>{n0(v)}</div>
    </div>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))", gap: "8px 24px", fontSize: 14, margin: "8px 0" }}>
        <Slider label={t["threshold"]} value={thr} shown={thr.toFixed(2)} min={-3} max={6} step={0.05} aria={t["threshold_aria"]} onChange={setThr} />
        <Slider label={t["separation"]} value={d} shown={d.toFixed(1)} min={0} max={4} step={0.1} aria={t["separation_aria"]} onChange={setD} />
      </div>
      <div className="controls">
        <span>{t["prevalence"]}</span>
        <span className="seg" role="group" aria-label={t["prevalence_aria"]}>
          {PREVS.map((p) => <button key={p} aria-pressed={p === prev} onClick={() => setPrev(p)}>{prevLabel(p)}</button>)}
        </span>
      </div>

      <svg viewBox={`0 0 ${DW} ${DH}`} width="100%" style={{ display: "block", maxWidth: 640, fontSize: 10 }} role="img"
        aria-label={fmt(t["dist_aria"], { d: d.toFixed(1), t: thr.toFixed(2) })}>
        <path d={tail(0)} fill="var(--neg)" opacity={0.22} />
        <path d={tail(d)} fill="var(--pos)" opacity={0.28} />
        <path d={line(0)} fill="none" stroke="var(--neg)" strokeWidth={1.8} />
        <path d={line(d)} fill="none" stroke="var(--pos)" strokeWidth={1.8} />
        <line x1={DM} x2={DW - DM} y1={sy(0)} y2={sy(0)} stroke="var(--border)" />
        <line x1={sx(thr)} x2={sx(thr)} y1={6} y2={sy(0)} stroke="var(--text)" strokeWidth={1.5} />
        <text x={sx(thr) + 4} y={14} fill="var(--text)" stroke="var(--surface)" strokeWidth={4} paintOrder="stroke">{t["threshold"]}</text>
        <text x={DW - DM} y={DH - 4} textAnchor="end" fill="var(--muted)">{t["score_axis"]}</text>
      </svg>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "2px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 14, height: 3, background: "var(--neg)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.neg"]}</span>
        <span><span style={{ display: "inline-block", width: 14, height: 3, background: "var(--pos)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.pos"]}</span>
        <span>{t["legend.shade"]}</span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 220px", maxWidth: 320 }}>
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>{fmt(t["cm.title"], { n: n0(N) })}</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            {cell("tp", c.tp, "var(--ok)")}
            {cell("fp", c.fp, "var(--bad)")}
            {cell("fn", c.fn, "var(--warn)")}
            {cell("tn", c.tn, "var(--border)")}
          </div>
          <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 4 }}>{t["cm.note"]}</div>
        </div>
        <Curve pts={roc} op={[o.fpr, o.tpr]} title={fmt(t["roc.title"], { auc: auc.toFixed(3) })} xLabel={t["roc.x"]} yLabel={t["roc.y"]}
          base={[0, 0, 1, 1]} baseLabel={t["roc.base"]} aria={fmt(t["roc.aria"], { auc: auc.toFixed(3) })} tr={tr} />
        <Curve pts={pr} op={[o.recall, o.precision]} title={fmt(t["pr.title"], { ap: ap.toFixed(3) })} xLabel={t["pr.x"]} yLabel={t["pr.y"]}
          base={[0, prev, 1, prev]} baseLabel={fmt(t["pr.base"], { p: prevLabel(prev) })} aria={fmt(t["pr.aria"], { ap: ap.toFixed(3), p: prevLabel(prev) })} tr={tr} />
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat" style={STAT}><div className="k">{t["stat.acc"]}</div><div className="v">{pct(o.accuracy)}</div></div>
        <div className="stat" style={STAT}><div className="k">{t["stat.prec"]}</div><div className="v">{pct(o.precision)}</div></div>
        <div className="stat" style={STAT}><div className="k">{t["stat.rec"]}</div><div className="v">{pct(o.recall)}</div></div>
        <div className="stat" style={STAT}><div className="k">{t["stat.fpr"]}</div><div className="v">{pct(o.fpr)}</div></div>
        <div className="stat" style={STAT}><div className="k">{t["stat.f1"]}</div><div className="v">{o.f1.toFixed(2)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
