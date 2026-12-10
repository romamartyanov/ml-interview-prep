import { motion, useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { gradientProfile, sup, verdict, type DeepAct, type Init } from "./logic";

const W = 400, H = 236, ml = 44, mr = 10, mt = 16, mb = 44;
const LO = -28, HI = 12; // log10 range of the y axis
const DEPTH = 30;

const xs = (i: number) => ml + (i / (DEPTH - 1)) * (W - ml - mr);
const ys = (v: number) => {
  const k = Math.min(HI, Math.max(LO, Math.log10(Math.max(v, 1e-300))));
  return mt + ((HI - k) / (HI - LO)) * (H - mt - mb);
};
const line = (p: number[]) => p.map((v, i) => `${i ? "L" : "M"}${xs(i).toFixed(1)},${ys(v).toFixed(1)}`).join(" ");
const sci = (x: number) => {
  if (x >= 0.01 && x < 100) return x.toFixed(2);
  const k = Math.floor(Math.log10(x));
  return `${(x / 10 ** k).toFixed(1)} × 10${sup(k)}`;
};

/** t = strings from src/i18n/viz/backprop.yaml under "flow." */
export default function GradientFlow({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [act, setAct] = useState<DeepAct>("sigmoid");
  const [init, setInit] = useState<Init>("standard");
  const [residual, setResidual] = useState(false);
  const prof = useMemo(() => gradientProfile({ act, init, residual, depth: DEPTH }), [act, init, residual]);
  const ref = useMemo(() => gradientProfile({ act: "relu", init: "standard", residual: false, depth: DEPTH }), []);
  const vd = verdict(prof);
  const clipped = prof.some((v) => Math.log10(v) < LO || Math.log10(v) > HI);
  const color = vd.kind === "ok" ? "var(--ok)" : vd.kind === "vanish" ? "var(--neg)" : "var(--bad)";

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["act_aria"]}>
          {(["sigmoid", "tanh", "relu"] as const).map((a) => (
            <button key={a} aria-pressed={act === a} onClick={() => setAct(a)}>{a === "relu" ? "ReLU" : a}</button>
          ))}
        </span>
        <span className="seg" role="group" aria-label={t["init_aria"]}>
          {(["small", "standard", "large"] as const).map((k) => (
            <button key={k} aria-pressed={init === k} onClick={() => setInit(k)}>{t[`init.${k}`]}</button>
          ))}
        </span>
        <label><input type="checkbox" checked={residual} onChange={(e) => setResidual(e.target.checked)} /> {t["residual"]}</label>
      </div>
      <p className="viz-sub" style={{ margin: "0 0 6px" }}>{t[`init_note.${act}`]}</p>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 620, fontSize: 11 }} role="img" aria-label={t["chart_aria"]}>
        {[-24, -16, -8, 0, 8].map((k) => (
          <g key={k}>
            <line x1={ml} x2={W - mr} y1={ys(10 ** k)} y2={ys(10 ** k)} stroke="var(--border)" strokeDasharray={k === 0 ? undefined : "2 4"} />
            <text x={ml - 5} y={ys(10 ** k) + 4} textAnchor="end" fill="var(--muted)">{k === 0 ? "1" : `10${sup(k)}`}</text>
          </g>
        ))}
        <path d={line(ref)} fill="none" stroke="var(--muted)" strokeWidth={1.4} strokeDasharray="5 4" opacity={0.8} />
        <motion.path d={line(prof)} animate={{ d: line(prof) }} transition={reduce ? { duration: 0 } : { duration: 0.45 }} fill="none" stroke={color} strokeWidth={2.4} />
        {prof.map((v, i) => (
          <motion.circle key={i} cx={xs(i)} r={2.4} fill={color} animate={{ cy: ys(v) }} initial={false} transition={reduce ? { duration: 0 } : { duration: 0.45 }} />
        ))}
        <text x={ml} y={H - 26} fill="var(--muted)">{t["x.first"]}</text>
        <text x={W - mr} y={H - 26} textAnchor="end" fill="var(--muted)">{fmt(t["x.last"], { n: DEPTH })}</text>
        <text x={(ml + W - mr) / 2} y={H - 8} textAnchor="middle" fill="var(--muted)">{t["x.flow"]}</text>
      </svg>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 18, height: 3, background: color, verticalAlign: "middle", marginRight: 6 }} />{t["legend.cur"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 0, borderTop: "2px dashed var(--muted)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.ref"]}</span>
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{fmt(t["stat.ratio"], { n: DEPTH })}</div><div className="v">{sci(vd.ratio)}</div></div>
        <div className="stat"><div className="k">{t["stat.verdict"]}</div><div className="v" style={{ color }}>{t[`verdict.${vd.kind}`]}</div></div>
      </div>
      {clipped && <p className="viz-sub" style={{ marginTop: 8 }}>{t["clipped"]}</p>}
      <p className="viz-sub" style={{ marginTop: 10 }}>{t[`note.${residual ? "res" : vd.kind}`]}</p>
    </div>
  );
}
