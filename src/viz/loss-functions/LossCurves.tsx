import { scaleLinear } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { ce, dCe, dFocal, dHuber, dMae, dMse, dSmoothedCe, focal, huber, mae, mse, sample, smoothTarget, smoothedCe } from "./logic";

const K = 10;
const W = 340, ml = 34, mr = 10, mt = 10, PH = 200, H = mt + PH + 30;
const PW = W - ml - mr;

type Mode = "cls" | "reg";
type Curve = { key: string; color: string; dash?: string; f: (x: number) => number; d: (x: number) => number };

/** t = strings from src/i18n/viz/loss-functions.yaml under "loss." */
export default function LossCurves({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const tr = reduce ? undefined : "cx .15s ease, cy .15s ease, x1 .15s ease, x2 .15s ease";
  const [mode, setMode] = useState<Mode>("cls");
  const [gamma, setGamma] = useState(2);
  const [eps, setEps] = useState(0.1);
  const [delta, setDelta] = useState(1);
  const [p, setP] = useState(0.9);
  const [e, setE] = useState(2);
  const svgRef = useRef<SVGSVGElement>(null);

  const cls = mode === "cls";
  const [x0, x1] = cls ? [0.01, 1] : [-3, 3];
  const yMax = cls ? 4.7 : 5;
  const sx = scaleLinear().domain([x0, x1]).range([ml, ml + PW]);
  const sy = scaleLinear().domain([0, yMax]).range([mt + PH, mt]);
  const xTicks = cls ? [0.25, 0.5, 0.75, 1] : [-3, -2, -1, 0, 1, 2, 3];
  const yTicks = cls ? [1, 2, 3, 4] : [1, 2, 3, 4, 5];

  const curves: Curve[] = cls
    ? [
        { key: "ce", color: "var(--accent)", f: ce, d: dCe },
        { key: "focal", color: "var(--pos)", dash: "6 3", f: (x) => focal(x, gamma), d: (x) => dFocal(x, gamma) },
        { key: "ls", color: "var(--neg)", dash: "2 3", f: (x) => smoothedCe(x, eps, K), d: (x) => dSmoothedCe(x, eps, K) },
      ]
    : [
        { key: "mse", color: "var(--accent)", f: mse, d: dMse },
        { key: "mae", color: "var(--pos)", dash: "6 3", f: mae, d: dMae },
        { key: "huber", color: "var(--neg)", dash: "2 3", f: (x) => huber(x, delta), d: (x) => dHuber(x, delta) },
      ];

  const xm = cls ? p : e;
  const path = (f: (x: number) => number) =>
    "M" + sample(f, x0, cls ? 0.999 : x1, 240).map(([x, y]) => `${sx(x).toFixed(1)},${sy(Math.min(y, yMax * 1.5)).toFixed(1)}`).join("L");

  // drag on the chart to move the marker
  const moveTo = (clientX: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    const vx = ((clientX - r.left) / r.width) * W;
    const v = sx.invert(vx);
    if (cls) setP(Math.round(Math.min(0.99, Math.max(0.01, v)) * 100) / 100);
    else setE(Math.round(Math.min(3, Math.max(-3, v)) * 20) / 20);
  };

  const pmin = smoothTarget(eps, K);
  const caption = cls
    ? gamma === 0
      ? fmt(t["cap.cls_g0"], { p: p.toFixed(2), pmin: pmin.toFixed(2) })
      : fmt(t["cap.cls"], { g: gamma.toFixed(1), p: p.toFixed(2), r: fmtRatio(ce(p) / focal(p, gamma)), pmin: pmin.toFixed(2) })
    : Math.abs(e) <= delta
      ? fmt(t["cap.reg_in"], { e: e.toFixed(2), d: delta.toFixed(2) })
      : fmt(t["cap.reg_out"], { e: e.toFixed(2), d: delta.toFixed(2), r: fmtRatio(mse(e) / huber(e, delta)) });

  const slider = (label: string, aria: string, v: number, set: (n: number) => void, min: number, max: number, step: number, digits: number) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
      <span style={{ flex: "none", minWidth: 64 }}>{label}</span>
      <strong style={{ width: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{v.toFixed(digits)}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={min} max={max} step={step} value={v}
        onChange={(ev) => set(+ev.target.value)} aria-label={aria} />
    </label>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{cls ? t["sub.cls"] : t["sub.reg"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          <button aria-pressed={cls} onClick={() => setMode("cls")}>{t["mode.cls"]}</button>
          <button aria-pressed={!cls} onClick={() => setMode("reg")}>{t["mode.reg"]}</button>
        </span>
      </div>

      {cls ? (
        <>
          {slider(t["gamma"], t["gamma_aria"], gamma, setGamma, 0, 5, 0.1, 1)}
          {slider(t["eps"], t["eps_aria"], eps, setEps, 0, 0.3, 0.01, 2)}
          {slider(t["p"], t["p_aria"], p, setP, 0.01, 0.99, 0.01, 2)}
        </>
      ) : (
        <>
          {slider(t["delta"], t["delta_aria"], delta, setDelta, 0.25, 2, 0.05, 2)}
          {slider(t["e"], t["e_aria"], e, setE, -3, 3, 0.05, 2)}
        </>
      )}

      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
        style={{ display: "block", maxWidth: 520, fontSize: 10, touchAction: "none", cursor: "ew-resize" }}
        aria-label={fmt(cls ? t["chart_aria.cls"] : t["chart_aria.reg"], { x: xm.toFixed(2) })}
        onPointerDown={(ev) => { (ev.currentTarget as Element).setPointerCapture(ev.pointerId); moveTo(ev.clientX); }}
        onPointerMove={(ev) => { if (ev.buttons) moveTo(ev.clientX); }}>
        <defs>
          <clipPath id="loss-clip"><rect x={ml} y={mt} width={PW} height={PH} /></clipPath>
        </defs>
        <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
        {yTicks.map((v) => (
          <g key={`y${v}`}>
            <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        {xTicks.map((v) => (
          <text key={`x${v}`} x={sx(v)} y={mt + PH + 12} textAnchor="middle" fill="var(--muted)">{v}</text>
        ))}
        <text x={ml + PW / 2} y={mt + PH + 25} textAnchor="middle" fill="var(--muted)">{cls ? t["x.cls"] : t["x.reg"]}</text>
        <text x={9} y={mt + PH / 2} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 9 ${mt + PH / 2})`}>{t["y"]}</text>

        {!cls && (
          <rect x={sx(-delta)} y={mt} width={sx(delta) - sx(-delta)} height={PH} fill="var(--accent-soft)" opacity={0.5} />
        )}
        {cls && eps > 0 && (
          <line x1={sx(pmin)} x2={sx(pmin)} y1={mt} y2={mt + PH} stroke="var(--neg)" strokeDasharray="1 3" />
        )}
        <g clipPath="url(#loss-clip)">
          {curves.map((c) => (
            <path key={c.key} d={path(c.f)} fill="none" stroke={c.color} strokeWidth={2} strokeDasharray={c.dash} />
          ))}
        </g>
        <line x1={sx(xm)} x2={sx(xm)} y1={mt} y2={mt + PH} stroke="var(--text)" strokeWidth={1} opacity={0.5} style={{ transition: tr }} />
        {curves.map((c) => {
          const y = c.f(xm);
          return y <= yMax ? (
            <circle key={c.key} cx={sx(xm)} cy={sy(y)} r={4} fill="var(--surface)" stroke={c.color} strokeWidth={2} style={{ transition: tr }} />
          ) : null;
        })}
      </svg>

      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        {curves.map((c) => (
          <span key={c.key}>
            <svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true">
              <line x1={0} x2={22} y1={4} y2={4} stroke={c.color} strokeWidth={2.5} strokeDasharray={c.dash} />
            </svg>
            {fmt(t[`legend.${c.key}`], { g: gamma.toFixed(1), eps: eps.toFixed(2), k: K, d: delta.toFixed(2) })}
          </span>
        ))}
      </div>

      <div className="stat-row">
        {curves.map((c) => (
          <div key={c.key} className="stat" style={{ flex: "1 1 100px" }}>
            <div className="k">{t[`stat.${c.key}`]}</div>
            <div className="v">{c.f(xm).toFixed(3)}</div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["slope"], { v: c.d(xm).toFixed(2) })}</div>
          </div>
        ))}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }} aria-live="polite">{caption}</p>
    </div>
  );
}

function fmtRatio(r: number): string {
  if (!isFinite(r)) return "∞";
  return r >= 100 ? r.toFixed(0) : r >= 10 ? r.toFixed(1) : r.toFixed(2);
}
