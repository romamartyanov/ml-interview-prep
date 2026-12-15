import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { dpo, lossCurve, sigmoid, type DpoInput } from "./logic";

// Presets: keys are i18n ids (fine-tuning.yaml dpo.preset.<key>). Log-probs are of whole responses (sums over tokens).
const PRESETS: Record<string, DpoInput> = {
  start: { piChosen: -30, refChosen: -30, piRejected: -30, refRejected: -30, beta: 0.1 },
  learning: { piChosen: -25, refChosen: -30, piRejected: -35, refRejected: -30, beta: 0.1 },
  bothdown: { piChosen: -33, refChosen: -30, piRejected: -45, refRejected: -30, beta: 0.1 },
  wrong: { piChosen: -35, refChosen: -30, piRejected: -25, refRejected: -30, beta: 0.1 },
  overfit: { piChosen: -20, refChosen: -30, piRejected: -70, refRejected: -30, beta: 0.1 },
};
const LP = { min: -80, max: -5 };
const same = (a: DpoInput, b: DpoInput) =>
  a.piChosen === b.piChosen && a.refChosen === b.refChosen && a.piRejected === b.piRejected && a.refRejected === b.refRejected && a.beta === b.beta;
const f2 = (v: number) => (Math.abs(v) < 0.005 ? "0.00" : v.toFixed(2));
const f3 = (v: number) => v.toFixed(3);

function Slider({ label, value, min, max, step, onChange }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void }) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
      <span style={{ flex: "0 0 128px", fontSize: 13.5 }}>{label}</span>
      <strong style={{ width: 48, flex: "none", fontVariantNumeric: "tabular-nums", textAlign: "right" }}>{step < 1 ? value.toFixed(2) : value.toFixed(1)}</strong>
      <input style={{ flex: 1, minWidth: 0 }} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} aria-label={label} />
    </label>
  );
}

/** t = strings from src/i18n/viz/fine-tuning.yaml under "dpo." */
export default function DpoPlayground({ t }: { t: Record<string, string> }) {
  const [p, setP] = useState<DpoInput>(PRESETS.learning);
  const d = useMemo(() => dpo(p), [p]);
  const set = (patch: Partial<DpoInput>) => setP({ ...p, ...patch });

  // ---- number lines: log-prob axis ----
  const W = 600, X0 = 92, X1 = 584;
  const x = (lp: number) => X0 + ((lp - LP.min) / (LP.max - LP.min)) * (X1 - X0);
  const rows = [
    { key: "chosen", y: 48, pi: p.piChosen, ref: p.refChosen, r: d.rewardChosen, good: p.piChosen >= p.refChosen },
    { key: "rejected", y: 118, pi: p.piRejected, ref: p.refRejected, r: d.rewardRejected, good: p.piRejected <= p.refRejected },
  ];
  const ticks = [-80, -60, -40, -20, -5];

  // ---- loss curve ----
  const M = 4, YMAX = 4.2, PX0 = 44, PX1 = 584, PY0 = 16, PY1 = 176;
  const cx = (m: number) => PX0 + ((m + M) / (2 * M)) * (PX1 - PX0);
  const cy = (v: number) => PY1 - (Math.min(v, YMAX) / YMAX) * (PY1 - PY0);
  const curve = lossCurve(-M, M, 121).map(([m, l]) => `${cx(m).toFixed(1)},${cy(l).toFixed(1)}`).join(" ");
  const wcurve = lossCurve(-M, M, 121).map(([m]) => `${cx(m).toFixed(1)},${cy(sigmoid(-m)).toFixed(1)}`).join(" ");
  const mc = Math.max(-M, Math.min(M, d.margin));
  const clipped = mc !== d.margin;

  const note = d.margin < 0 ? t["note.wrong"]
    : d.weight < 0.02 ? t["note.overfit"]
    : d.rewardChosen < 0 && d.margin > 0 ? t["note.bothdown"]
    : d.margin === 0 ? t["note.start"] : t["note.learning"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {Object.entries(PRESETS).map(([k, v]) => (
            <button key={k} aria-pressed={same(p, v)} onClick={() => setP(v)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(270px, 1fr))", gap: "6px 24px", margin: "10px 0 12px" }}>
        <Slider label={t["s.pi_w"]} value={p.piChosen} min={LP.min} max={LP.max} step={0.5} onChange={(v) => set({ piChosen: v })} />
        <Slider label={t["s.pi_l"]} value={p.piRejected} min={LP.min} max={LP.max} step={0.5} onChange={(v) => set({ piRejected: v })} />
        <Slider label={t["s.ref_w"]} value={p.refChosen} min={LP.min} max={LP.max} step={0.5} onChange={(v) => set({ refChosen: v })} />
        <Slider label={t["s.ref_l"]} value={p.refRejected} min={LP.min} max={LP.max} step={0.5} onChange={(v) => set({ refRejected: v })} />
        <Slider label={t["s.beta"]} value={p.beta} min={0.01} max={1} step={0.01} onChange={(v) => set({ beta: v })} />
      </div>

      <svg viewBox={`0 0 ${W} 160`} width="100%" role="img" aria-label={fmt(t["lines_aria"], { rw: f2(d.rewardChosen), rl: f2(d.rewardRejected) })} style={{ display: "block", fontFamily: "var(--font)" }}>
        <defs>
          <marker id="dpo-arrow-ok" viewBox="0 0 10 10" refX="10" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style={{ fill: "var(--ok)" }} /></marker>
          <marker id="dpo-arrow-bad" viewBox="0 0 10 10" refX="10" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style={{ fill: "var(--bad)" }} /></marker>
        </defs>
        {rows.map((row) => {
          const col = row.good ? "var(--ok)" : "var(--bad)";
          const moved = Math.abs(row.pi - row.ref) > 0.4;
          return (
            <g key={row.key}>
              <text x={4} y={row.y + 4} style={{ fill: "var(--text)", fontSize: 14, fontWeight: 600 }}>{t[`row.${row.key}`]}</text>
              <line x1={X0} x2={X1} y1={row.y} y2={row.y} style={{ stroke: "var(--border)", strokeWidth: 2 }} />
              {ticks.map((v) => <line key={v} x1={x(v)} x2={x(v)} y1={row.y - 4} y2={row.y + 4} style={{ stroke: "var(--border)" }} />)}
              {moved && <line x1={x(row.ref)} x2={x(row.pi) - Math.sign(row.pi - row.ref) * 6} y1={row.y} y2={row.y} markerEnd={`url(#dpo-arrow-${row.good ? "ok" : "bad"})`} style={{ stroke: col, strokeWidth: 3 }} />}
              <circle cx={x(row.ref)} cy={row.y} r={7} style={{ fill: "var(--surface)", stroke: "var(--muted)", strokeWidth: 2 }} />
              <circle cx={x(row.pi)} cy={row.y} r={5} style={{ fill: row.key === "chosen" ? "var(--neg)" : "var(--pos)" }} />
              <text x={Math.min(Math.max(x((row.pi + row.ref) / 2), X0 + 70), X1 - 70)} y={row.y - 14} textAnchor="middle" style={{ fill: col, fontSize: 13, fontWeight: 600 }}>
                {fmt(t["reward_label"], { r: f2(row.r) })}
              </text>
            </g>
          );
        })}
        {ticks.map((v) => <text key={v} x={x(v)} y={152} textAnchor="middle" style={{ fill: "var(--muted)", fontSize: 11 }}>{v}</text>)}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", margin: "2px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 11, height: 11, borderRadius: 6, border: "2px solid var(--muted)", verticalAlign: -1, marginRight: 4 }} />{t["legend.ref"]}</span>
        <span><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 5, background: "var(--neg)", verticalAlign: -1, marginRight: 4 }} />{t["legend.pi"]}</span>
        <span>{t["legend.axis"]}</span>
      </div>

      <svg viewBox={`0 0 ${W} 200`} width="100%" role="img" aria-label={fmt(t["curve_aria"], { m: f2(d.margin), loss: f3(d.loss) })} style={{ display: "block", fontFamily: "var(--font)" }}>
        <line x1={PX0} x2={PX1} y1={PY1} y2={PY1} style={{ stroke: "var(--border)" }} />
        <line x1={cx(0)} x2={cx(0)} y1={PY0} y2={PY1} style={{ stroke: "var(--border)", strokeDasharray: "3 3" }} />
        {[0, 1, 2, 3, 4].map((v) => <text key={v} x={PX0 - 8} y={cy(v) + 4} textAnchor="end" style={{ fill: "var(--muted)", fontSize: 11 }}>{v}</text>)}
        {[-4, -3, -2, -1, 0, 1, 2, 3, 4].map((v) => <text key={v} x={cx(v)} y={PY1 + 16} textAnchor="middle" style={{ fill: "var(--muted)", fontSize: 11 }}>{v}</text>)}
        <polyline points={wcurve} style={{ fill: "none", stroke: "var(--warn)", strokeWidth: 2, strokeDasharray: "6 4" }} />
        <polyline points={curve} style={{ fill: "none", stroke: "var(--accent)", strokeWidth: 2.5 }} />
        <circle cx={cx(mc)} cy={cy(d.weight)} r={4.5} style={{ fill: "var(--warn)" }} />
        <circle cx={cx(mc)} cy={cy(d.loss)} r={6} style={{ fill: "var(--accent)", stroke: "var(--surface)", strokeWidth: 2 }} />
        <text x={cx(0) + 6} y={cy(Math.log(2)) - 8} style={{ fill: "var(--muted)", fontSize: 11 }}>log 2 ≈ 0.693</text>
        {clipped && <text x={cx(mc) + (mc > 0 ? -8 : 8)} y={PY0 + 10} textAnchor={mc > 0 ? "end" : "start"} style={{ fill: "var(--muted)", fontSize: 11 }}>{fmt(t["clipped"], { m: f2(d.margin) })}</text>}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 18, height: 3, background: "var(--accent)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.loss"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 0, borderTop: "2px dashed var(--warn)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.weight"]}</span>
        <span>{t["legend.margin"]}</span>
      </div>

      <div className="stat-row dpo-stats">
        <div className="stat" style={{ flexBasis: 108 }}><div className="k">{t["stat.rw"]}</div><div className="v">{f2(d.rewardChosen)}</div></div>
        <div className="stat" style={{ flexBasis: 108 }}><div className="k">{t["stat.rl"]}</div><div className="v">{f2(d.rewardRejected)}</div></div>
        <div className="stat" style={{ flexBasis: 108 }}><div className="k">{t["stat.margin"]}</div><div className="v">{f2(d.margin)}</div></div>
        <div className="stat" style={{ flexBasis: 108 }}><div className="k">{t["stat.loss"]}</div><div className="v">{f3(d.loss)}</div></div>
        <div className="stat" style={{ flexBasis: 108 }}><div className="k">{t["stat.weight"]}</div><div className="v">{f3(d.weight)}</div></div>
      </div>
      <p style={{ fontSize: 14, margin: "12px 0 4px" }} aria-live="polite">
        {fmt(t["push"], { g: f3(p.beta * d.weight), b: p.beta.toFixed(2), w: f3(d.weight) })}
      </p>
      <p style={{ fontSize: 14, margin: "0 0 4px", color: "var(--muted)" }}>{note}</p>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["foot"]}</p>
    </div>
  );
}
