import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { evalOut, leftover, simulate, trainOut, windowStats, type SimStep } from "./logic";

const MU = 3, SIGMA = 2, X = MU + SIGMA; // test input: one std above the mean, so the ideal output is 1
const STEPS = 200, WIN = 50;
const BATCHES = [2, 4, 8, 16, 32, 128];
const MOMENTA = [0.01, 0.03, 0.1, 0.3, 0.9];

const W = 360, PH = 112, GAP = 32, ml = 30, mr = 8, mt = 18;
const H = mt + 2 * PH + GAP + 26;
const xs = (k: number) => ml + ((k - 1) / (STEPS - 1)) * (W - ml - mr);

function Panel({ y0, lo, hi, ticks, title, dots, line, ideal, k }: {
  y0: number; lo: number; hi: number; ticks: number[]; title: string; dots: number[]; line: number[]; ideal: number; k: number;
}) {
  const ys = (v: number) => y0 + PH - ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * PH;
  const path = line.slice(0, k).map((v, i) => `${i ? "L" : "M"}${xs(i + 1).toFixed(1)},${ys(v).toFixed(1)}`).join(" ");
  return (
    <g>
      <text x={ml} y={y0 - 6} fill="var(--text)" fontWeight={600}>{title}</text>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={ml} x2={W - mr} y1={ys(v)} y2={ys(v)} stroke="var(--border)" strokeDasharray="2 4" />
          <text x={ml - 5} y={ys(v) + 4} textAnchor="end" fill="var(--muted)">{v}</text>
        </g>
      ))}
      <line x1={ml} x2={W - mr} y1={ys(ideal)} y2={ys(ideal)} stroke="var(--muted)" strokeWidth={1.4} strokeDasharray="6 4" />
      {dots.slice(0, k).map((v, i) => (
        <circle key={i} cx={xs(i + 1)} cy={ys(v)} r={1.9} fill="var(--pos)" opacity={0.55} />
      ))}
      <path d={path} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
      <line x1={xs(k)} x2={xs(k)} y1={y0} y2={y0 + PH} stroke="var(--text)" strokeWidth={1} opacity={0.35} />
    </g>
  );
}

/** t = strings from src/i18n/viz/normalization.yaml under "bn." */
export default function BnTrainEval({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [bi, setBi] = useState(1); // batch 4
  const [mi, setMi] = useState(2); // momentum 0.1
  const [k, setK] = useState(STEPS);
  const [playing, setPlaying] = useState(false);
  const B = BATCHES[bi], M = MOMENTA[mi];

  // ?step=N jumps to training step N, e.g. for screenshots
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1) setK(Math.min(STEPS, Math.round(n)));
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (k >= STEPS) { setPlaying(false); return; }
    const id = setTimeout(() => setK(Math.min(STEPS, k + 2)), 40);
    return () => clearTimeout(id);
  }, [playing, k]);

  const sim: SimStep[] = useMemo(() => simulate({ batch: B, momentum: M, steps: STEPS, mu: MU, sigma: SIGMA }), [B, M]);
  const s = sim[k - 1];
  const tr = trainOut(X, s), ev = evalOut(X, s);
  const w = windowStats(sim, k, X, WIN);
  const left = leftover(M, k);
  const f2 = (v: number) => v.toFixed(2);

  const play = () => {
    if (reduce) { setK(STEPS); return; }
    if (k >= STEPS) setK(1);
    setPlaying(!playing);
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { mu: MU, sigma: SIGMA, x: X })}</p>

      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          {t["batch"]} <strong style={{ minWidth: 30, fontVariantNumeric: "tabular-nums" }}>{B}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={BATCHES.length - 1} step={1} value={bi} onChange={(e) => setBi(+e.target.value)} aria-label={t["batch_aria"]} />
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          {t["momentum"]} <strong style={{ minWidth: 36, fontVariantNumeric: "tabular-nums" }}>{M}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={MOMENTA.length - 1} step={1} value={mi} onChange={(e) => setMi(+e.target.value)} aria-label={t["momentum_aria"]} />
        </label>
      </div>
      <div className="controls">
        <button className="btn primary" onClick={play}>{playing ? t["pause"] : k >= STEPS ? t["replay"] : t["play"]}</button>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px" }}>
          <span style={{ fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>{fmt(t["step_of"], { i: k, n: STEPS })}</span>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={1} max={STEPS} step={1} value={k} onChange={(e) => { setPlaying(false); setK(+e.target.value); }} aria-label={t["step_aria"]} />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 560, fontSize: 12 }} role="img" aria-label={t["chart_aria"]}>
        <Panel y0={mt} lo={-1} hi={6} ticks={[0, 3, 6]} title={t["p1"]} dots={sim.map((x) => x.bMean)} line={sim.map((x) => x.rMean)} ideal={MU} k={k} />
        <Panel y0={mt + PH + GAP} lo={-1} hi={6} ticks={[1, 3, 5]} title={fmt(t["p2"], { x: X })} dots={sim.map((x) => trainOut(X, x))} line={sim.map((x) => evalOut(X, x))} ideal={1} k={k} />
        <text x={ml} y={H - 6} fill="var(--muted)">{t["x.first"]}</text>
        <text x={W - mr} y={H - 6} textAnchor="end" fill="var(--muted)">{fmt(t["x.last"], { n: STEPS })}</text>
      </svg>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: "var(--pos)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.batch"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 3, background: "var(--accent)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.running"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 0, borderTop: "2px dashed var(--muted)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.true"]}</span>
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{fmt(t["stat.train"], { i: k })}</div><div className="v" style={{ color: "var(--pos)" }}>{f2(tr)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.eval"], { i: k })}</div><div className="v" style={{ color: "var(--accent)" }}>{f2(ev)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.jitter"], { w: Math.min(WIN, k) })}</div><div className="v">± {f2(w.trainStd)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.gap"], { w: Math.min(WIN, k) })}</div><div className="v" style={{ color: w.gap > 0.3 ? "var(--bad)" : w.gap > 0.1 ? "var(--warn)" : "var(--ok)" }}>{f2(w.gap)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>
        {left < 0.001 ? fmt(t["warm_done"], { m: M, k }) : fmt(t["warm"], { m: M, k, left: left.toFixed(3) })}{" "}
        {B <= 4 ? fmt(t["note.small"], { b: B, r: f2((B - 1) / B) }) : B >= 32 ? t["note.large"] : t["note.mid"]}
      </p>
    </div>
  );
}
