import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { COEFFS, DEMO_SV, demoGradient, newtonSchulz, orthoError, phi, singularValues, type CoeffId } from "./logic";

const MAX_STEP = 8, MUON_STEPS = 5;
const BAND: [number, number] = [0.68, 1.135]; // where Muon's quintic keeps singular values (see logic.test.ts)
const W = 360, ml = 34, mr = 10, mt = 20, PH = 118, GAP = 46;
const PW = W - ml - mr;
const Y_MAX = 1.3;
const H = mt + PH + GAP + PH + 36;
const X2_MAX = 1.25, Y2_MAX = 1.6;

const n2 = (v: number) => v.toFixed(2);
const n3 = (v: number) => (v < 0.01 ? v.toFixed(4) : v.toFixed(3));

/** t = strings from src/i18n/viz/new-optimizers-fp8.yaml under "muon." */
export default function MuonOrthogonalize({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [coef, setCoef] = useState<CoeffId>("muon");
  const [step, setStep] = useState(0);

  // ?step=N opens the chart at iteration N
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    if (q.has("step")) setStep(Math.min(MAX_STEP, Math.max(0, Math.round(Number(q.get("step")) || 0))));
  }, []);

  const G = useMemo(() => demoGradient(), []);
  const runs = useMemo(() => {
    const out = {} as Record<CoeffId, { sv: number[][]; err: number[] }>;
    for (const id of Object.keys(COEFFS) as CoeffId[]) {
      const its = newtonSchulz(G, MAX_STEP, COEFFS[id]);
      out[id] = { sv: its.map(singularValues), err: its.map((X) => orthoError(X, G)) };
    }
    return out;
  }, [G]);
  const k = COEFFS[coef];
  const sv = runs[coef].sv[step], sv0 = runs[coef].sv[0];
  const cond = sv[0] / sv[sv.length - 1];
  const err = runs[coef].err[step];

  // panel 1: singular-value bars
  const nb = sv.length, slot = PW / nb, bw = slot * 0.58;
  const y1 = (v: number) => mt + PH - (Math.min(v, Y_MAX) / Y_MAX) * PH;
  const bx = (i: number) => ml + i * slot + (slot - bw) / 2;
  // panel 2: phi on [0, X2_MAX]
  const y0b = mt + PH + GAP;
  const x2 = (v: number) => ml + (v / X2_MAX) * PW;
  const y2 = (v: number) => y0b + PH - (Math.max(0, Math.min(v, Y2_MAX)) / Y2_MAX) * PH;
  const curve = Array.from({ length: 121 }, (_, i) => (i / 120) * X2_MAX)
    .map((x, i) => `${i ? "L" : "M"}${x2(x).toFixed(1)},${y2(phi(x, k)).toFixed(1)}`).join("");
  const tr = reduce ? { duration: 0 } : { duration: 0.4 };

  const note = step === 0 ? t["note.start"] : coef === "baseline" ? t["note.baseline"] : step < MUON_STEPS ? t["note.early"] : step === MUON_STEPS ? t["note.five"] : t["note.more"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { s: DEMO_SV.join(", ") })}</p>

      <div className="controls">
        <div className="seg" role="group" aria-label={t["coef_aria"]}>
          {(Object.keys(COEFFS) as CoeffId[]).map((id) => (
            <button key={id} aria-pressed={id === coef} onClick={() => setCoef(id)}>{t[`coef.${id}`]}</button>
          ))}
        </div>
      </div>
      <div className="controls">
        <button className="btn" onClick={() => setStep(Math.max(0, step - 1))} disabled={step === 0} aria-label={t["prev"]}>◀</button>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          <span style={{ whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step"], { i: step, n: MAX_STEP })}</span>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={MAX_STEP} step={1} value={step} onChange={(e) => setStep(+e.target.value)} aria-label={t["step_aria"]} />
        </label>
        <button className="btn" onClick={() => setStep(Math.min(MAX_STEP, step + 1))} disabled={step === MAX_STEP} aria-label={t["next"]}>▶</button>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 620, fontSize: 11.5 }} role="img" aria-label={fmt(t["chart_aria"], { i: step })}>
        <text x={ml} y={mt - 7} fill="var(--text)" fontWeight={600}>{t["p1"]}</text>
        {coef === "muon" && (
          <rect x={ml} y={y1(BAND[1])} width={PW} height={y1(BAND[0]) - y1(BAND[1])} fill="var(--accent-soft)" />
        )}
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={ml} x2={W - mr} y1={y1(v)} y2={y1(v)} stroke={v === 1 ? "var(--text)" : "var(--border)"} strokeDasharray={v === 1 ? "4 3" : "2 4"} opacity={v === 1 ? 0.55 : 1} />
            <text x={ml - 4} y={y1(v) + 4} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        {sv.map((v, i) => (
          <g key={i}>
            <rect x={bx(i)} y={y1(sv0[i])} width={bw} height={mt + PH - y1(sv0[i])} fill="none" stroke="var(--muted)" strokeDasharray="2 2" />
            <motion.rect x={bx(i)} width={bw} initial={false} animate={{ y: y1(v), height: mt + PH - y1(v) }} transition={tr} fill="var(--accent)" opacity={0.85} />
            <text x={bx(i) + bw / 2} y={Math.min(y1(v), y1(sv0[i])) - 3} textAnchor="middle" fill="var(--text)" fontSize={10.5}>{n2(v)}</text>
            <text x={bx(i) + bw / 2} y={mt + PH + 13} textAnchor="middle" fill="var(--muted)">{`σ${"₁₂₃₄₅₆"[i]}`}</text>
          </g>
        ))}

        <text x={ml} y={y0b - 7} fill="var(--text)" fontWeight={600}>{fmt(t["p2"], { a: k.a, b: `− ${Math.abs(k.b)}`, c: k.c })}</text>
        {[0, 0.5, 1, 1.5].map((v) => (
          <g key={v}>
            <line x1={ml} x2={W - mr} y1={y2(v)} y2={y2(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={y2(v) + 4} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        {[0.5, 1].map((v) => <text key={v} x={x2(v)} y={y0b + PH + 13} textAnchor="middle" fill="var(--muted)">{v}</text>)}
        <line x1={x2(0)} y1={y2(0)} x2={x2(X2_MAX)} y2={y2(X2_MAX)} stroke="var(--muted)" strokeDasharray="4 3" />
        <line x1={x2(1)} x2={x2(1)} y1={y0b} y2={y0b + PH} stroke="var(--border)" />
        <path d={curve} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        {sv.map((v, i) => (
          <motion.circle key={i} r={3.6} fill="var(--pos)" stroke="var(--surface)" strokeWidth={1} initial={false}
            animate={{ cx: x2(Math.min(v, X2_MAX)), cy: y2(phi(v, k)) }} transition={tr} />
        ))}
        <text x={x2(1) - 4} y={y2(1) - 8} textAnchor="end" fill="var(--muted)">y = x</text>
        <text x={ml + PW / 2} y={H - 3} textAnchor="middle" fill="var(--muted)">{t["x2"]}</text>
      </svg>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 12, height: 10, background: "var(--accent)", verticalAlign: "middle", marginRight: 6 }} />{fmt(t["legend.now"], { i: step })}</span>
        <span><span style={{ display: "inline-block", width: 12, height: 10, border: "1px dashed var(--muted)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.start"]}</span>
        {coef === "muon" && <span><span style={{ display: "inline-block", width: 12, height: 10, background: "var(--accent-soft)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.band"]}</span>}
        <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: "var(--pos)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.dots"]}</span>
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.cond"]}</div><div className="v">{cond < 100 ? cond.toFixed(2) : Math.round(cond)}</div></div>
        <div className="stat"><div className="k">{t["stat.min"]}</div><div className="v">{n3(sv[sv.length - 1])}</div></div>
        <div className="stat"><div className="k">{t["stat.err"]}</div><div className="v" style={{ color: err < 0.3 ? "var(--ok)" : undefined }}>{n3(err)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{note}</p>
    </div>
  );
}
