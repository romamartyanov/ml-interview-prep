import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { DEPTH_MAX, DEPTH_MIN, HBATCH, INITS, INIT_STD, WIDTH, health, spread, type Act, type HealthCfg, type Init } from "./logic";

const W = 250, H = 184, ml = 42, mr = 8, mt = 10, mb = 30;
const PW = W - ml - mr, PH = H - mt - mb;

const SUP: Record<string, string> = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const sup = (k: number) => String(k).split("").map((c) => SUP[c] ?? c).join("");
/** 0.000123 → "1.2 × 10⁻⁴"; values between 0.01 and 1000 stay plain. */
const sci = (x: number) => {
  if (!Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  if (x >= 0.01 && x < 1000) return x >= 10 ? x.toFixed(0) : x.toFixed(2);
  const k = Math.floor(Math.log10(x));
  return `${(x / 10 ** k).toFixed(1)} × 10${sup(k)}`;
};

interface Line { values: number[]; color: string; dash?: string; label: string }

/** A small chart over layers 1..depth. `log`: log10 y-axis with decade ticks; otherwise 0–100 %. */
function LayerChart({ title, lines, log, depth, xLabel, aria }: { title: string; lines: Line[]; log: boolean; depth: number; xLabel: string; aria: string }) {
  const all = lines.flatMap((l) => l.values).filter((v) => Number.isFinite(v) && (!log || v > 0));
  let lo = 0, hi = 1;
  if (log) {
    lo = Math.floor(Math.log10(Math.min(...all)));
    hi = Math.ceil(Math.log10(Math.max(...all)));
    if (hi - lo < 2) { lo -= 1; hi += 1; }
  }
  const sx = (l: number) => ml + (depth === 1 ? 0 : ((l - 1) / (depth - 1)) * PW);
  const sy = (v: number) => {
    const k = log ? (Math.log10(Math.max(v, 1e-300)) - lo) / (hi - lo) : v;
    return mt + (1 - Math.min(1, Math.max(0, k))) * PH;
  };
  const step = log ? Math.max(1, Math.ceil((hi - lo) / 5)) : 1;
  const yTicks = log ? Array.from({ length: Math.floor((hi - lo) / step) + 1 }, (_, i) => lo + i * step) : [0, 0.25, 0.5, 0.75, 1];
  const xTicks = Array.from(new Set([1, Math.round(depth / 2), depth]));
  return (
    <figure style={{ margin: 0, minWidth: 0, padding: "8px 8px 4px", borderRadius: 8, border: "1px solid var(--border)", background: "var(--surface)" }}>
      <figcaption style={{ fontSize: 13, fontWeight: 600, lineHeight: 1.35 }}>{title}</figcaption>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "2px 12px", fontSize: 12, color: "var(--muted)", margin: "2px 0" }}>
        {lines.length > 1 && lines.map((l) => (
          <span key={l.label} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={20} height={8} aria-hidden="true"><line x1={0} x2={20} y1={4} y2={4} stroke={l.color} strokeWidth={2} strokeDasharray={l.dash} /></svg>{l.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={aria} style={{ display: "block", fontSize: 10.5 }}>
        <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
        {yTicks.map((k) => {
          const v = log ? 10 ** k : k;
          return (
            <g key={k}>
              <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray={log && k === 0 ? undefined : "2 4"} />
              <text x={ml - 4} y={sy(v) + 3} textAnchor="end" fill="var(--muted)">{log ? (k === 0 ? "1" : `10${sup(k)}`) : `${Math.round(k * 100)}%`}</text>
            </g>
          );
        })}
        {xTicks.map((l) => <text key={l} x={sx(l)} y={mt + PH + 12} textAnchor={l === depth ? "end" : l === 1 ? "start" : "middle"} fill="var(--muted)">{l}</text>)}
        <text x={ml + PW / 2} y={H - 3} textAnchor="middle" fill="var(--muted)">{xLabel}</text>
        {lines.map((l) => (
          <g key={l.label}>
            <path d={l.values.map((v, i) => `${i ? "L" : "M"}${sx(i + 1).toFixed(1)},${sy(v).toFixed(1)}`).join("")} fill="none" stroke={l.color} strokeWidth={2} strokeDasharray={l.dash} strokeLinejoin="round" />
            {depth <= 12 && l.values.map((v, i) => <circle key={i} cx={sx(i + 1)} cy={sy(v)} r={2.4} fill={l.color} />)}
          </g>
        ))}
      </svg>
    </figure>
  );
}

/** t = strings from src/i18n/viz/debugging-training.yaml under "health." */
export default function HealthMonitor({ t }: { t: Record<string, string> }) {
  const [depth, setDepth] = useState(20);
  const [init, setInit] = useState<Init>("he");
  const [act, setAct] = useState<Act>("relu");
  const [residual, setResidual] = useState(false);
  const [norm, setNorm] = useState(false);
  const [seed, setSeed] = useState(3);

  // ?init=small&act=tanh&depth=30&residual=1&norm=1 deep-links a state, e.g. for screenshots.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const i = q.get("init") as Init | null, a = q.get("act"), d = Number(q.get("depth"));
    if (i && INITS.includes(i)) setInit(i);
    if (a === "tanh" || a === "relu") setAct(a);
    if (Number.isInteger(d) && d >= DEPTH_MIN && d <= DEPTH_MAX) setDepth(d);
    if (q.get("residual") === "1") setResidual(true);
    if (q.get("norm") === "1") setNorm(true);
  }, []);

  const cfg: HealthCfg = { depth, init, act, residual, norm, seed };
  const h = useMemo(() => health(cfg), [depth, init, act, residual, norm, seed]); // eslint-disable-line react-hooks/exhaustive-deps
  const last = depth - 1;
  const deadLike = act === "relu" ? h.dead : h.saturated;
  const backRel = h.gradH.map((v) => v / h.gradH[depth - 1]); // the signal sent back, relative to the last layer
  const maxDead = Math.max(...deadLike);

  // Verdict: what a monitoring dashboard would flag.
  const flags: string[] = [];
  const aRatio = h.actStd[last] / h.actStd[0];
  if (aRatio < 0.01) flags.push(fmt(t["flag.act_vanish"], { r: sci(1 / aRatio) }));
  if (aRatio > 100) flags.push(fmt(t["flag.act_explode"], { r: sci(aRatio) }));
  const gSpread = spread(h.gradW);
  if (gSpread > 100) flags.push(fmt(t["flag.grad_spread"], { r: sci(gSpread) }));
  if (Math.max(...h.gradW) < 1e-6) flags.push(fmt(t["flag.grad_tiny"], { v: sci(Math.max(...h.gradW)) }));
  if (Math.max(...h.gradW) > 1e3) flags.push(fmt(t["flag.grad_huge"], { v: sci(Math.max(...h.gradW)) }));
  if (act === "relu" && maxDead >= 0.1) flags.push(fmt(t["flag.dead"], { p: Math.round(maxDead * 100), l: deadLike.indexOf(maxDead) + 1 }));
  if (act === "tanh" && maxDead >= 0.2) flags.push(fmt(t["flag.sat"], { p: Math.round(maxDead * 100) }));
  const vars = {
    a0: sci(h.actStd[0]), aL: sci(h.actStd[last]), g0: sci(h.gradW[0]), gL: sci(h.gradW[last]),
    b0: sci(backRel[0]), depth,
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { width: WIDTH, batch: HBATCH })}</p>

      <div className="controls">
        <span style={{ color: "var(--muted)" }}>{t["init"]}</span>
        <span className="seg" role="group" aria-label={t["init_aria"]}>
          {INITS.map((k) => <button key={k} aria-pressed={init === k} onClick={() => setInit(k)}>{fmt(t[`init.${k}`], { std: INIT_STD[k].toFixed(3) })}</button>)}
        </span>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["act_aria"]}>
          {(["relu", "tanh"] as const).map((a) => <button key={a} aria-pressed={act === a} onClick={() => setAct(a)}>{a === "relu" ? "ReLU" : "tanh"}</button>)}
        </span>
        <label><input type="checkbox" checked={residual} onChange={(e) => setResidual(e.target.checked)} /> {t["residual"]}</label>
        <label><input type="checkbox" checked={norm} onChange={(e) => setNorm(e.target.checked)} /> {t["norm"]}</label>
        <button className="btn" onClick={() => setSeed((v) => v + 1)}>{t["redraw"]}</button>
      </div>
      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "4px 0 10px", minWidth: 0 }}>
        <span style={{ flex: "none" }}>{t["depth"]}</span>
        <strong style={{ minWidth: 24, flex: "none", fontVariantNumeric: "tabular-nums" }}>{depth}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={DEPTH_MIN} max={DEPTH_MAX} step={1} value={depth}
          onChange={(e) => setDepth(+e.target.value)} aria-label={t["depth_aria"]} />
      </label>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 210px), 1fr))", gap: 10 }}>
        <LayerChart title={t["c.act"]} log depth={depth} xLabel={t["layer"]}
          aria={fmt(t["c.act_aria"], { a0: vars.a0, aL: vars.aL })}
          lines={[{ values: h.actStd, color: "var(--accent)", label: t["c.act"] }]} />
        <LayerChart title={t["c.grad"]} log depth={depth} xLabel={t["layer"]}
          aria={fmt(t["c.grad_aria"], vars)}
          lines={[
            { values: h.gradW, color: "var(--pos)", label: t["c.grad_w"] },
            { values: backRel, color: "var(--neg)", dash: "5 3", label: t["c.grad_h"] },
          ]} />
        <LayerChart title={t[act === "relu" ? "c.dead" : "c.sat"]} log={false} depth={depth} xLabel={t["layer"]}
          aria={fmt(t["c.dead_aria"], { p: Math.round(maxDead * 100) })}
          lines={[{ values: deadLike, color: "var(--bad)", label: t[act === "relu" ? "c.dead" : "c.sat"] }]} />
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.act"]}</div><div className="v" style={{ fontSize: 15.5 }}>{vars.a0} → {vars.aL}</div></div>
        <div className="stat"><div className="k">{t["stat.grad"]}</div><div className="v" style={{ fontSize: 15.5 }}>{vars.g0} … {vars.gL}</div></div>
        <div className="stat"><div className="k">{t[act === "relu" ? "stat.dead" : "stat.sat"]}</div><div className="v" style={{ fontSize: 15.5 }}>{Math.round(maxDead * 100)}%</div></div>
      </div>

      <div className="viz-sub" style={{ marginTop: 12, color: "var(--text)" }} aria-live="polite">
        {flags.length === 0
          ? <p style={{ margin: 0 }}><strong style={{ color: "var(--ok)" }}>{t["verdict.ok"]}</strong> {fmt(t["verdict.ok_body"], vars)}</p>
          : (
            <>
              <p style={{ margin: "0 0 4px" }}><strong style={{ color: "var(--bad)" }}>{t["verdict.bad"]}</strong></p>
              <ul style={{ margin: 0, paddingLeft: 20 }}>{flags.map((f) => <li key={f}>{f}</li>)}</ul>
            </>
          )}
      </div>
      <p className="viz-sub" style={{ marginTop: 8 }}>
        {/* the per-init text describes a plain stack; residual and LayerNorm have their own explanations */}
        {[!residual && !norm ? t[`why.${act}.${init}`] : "", residual ? t[norm ? "why.res_ln" : "why.res"] : "", norm && !residual ? t["why.ln"] : "", t["note"]].filter(Boolean).join(" ")}
      </p>
    </div>
  );
}
