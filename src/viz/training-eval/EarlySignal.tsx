import { scaleLinear } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { CHANCE, SCALES, Z95, biggestJump, firstDetectable, leadingAtChance, seAccuracy, simulateEarly, type EarlyPoint } from "./logic";

const Q_MIN = 50, Q_MAX = 2000;
const W = 300, ml = 40, mr = 12, mt = 12, PH = 140, H = mt + PH + 32;
const PW = W - ml - mr;
const sx = scaleLinear().domain([SCALES[0], SCALES[SCALES.length - 1]]).range([ml + 8, ml + PW - 8]);
const X_TICKS = [0, 1, 2, 3, 4];
const tickX = (d: number) => (d === 0 ? "1×" : d === 1 ? "10×" : d === 2 ? "100×" : `10${["", "", "", "³", "⁴"][d]}×`);
const pp = (v: number, digits = 1) => (v * 100).toFixed(digits);
const lp = (v: number) => (v < 0 ? `−${Math.abs(v).toFixed(2)}` : v.toFixed(2));
/** Round Q from the log slider to two significant digits: 50, 51, …, 1 000, 1 100, …, 2 000. */
const roundQ = (q: number) => Math.min(Q_MAX, Math.max(Q_MIN, Number(q.toPrecision(2))));

type Metric = "acc" | "lp";

function Chart({ pts, metric, flat, det, t, tr }: {
  pts: EarlyPoint[]; metric: Metric; flat: number; det: number; t: Record<string, string>; tr?: string;
}) {
  const acc = metric === "acc";
  const sy = scaleLinear().domain(acc ? [0, 1] : [-2.8, 0]).range([mt + PH, mt]);
  const yTicks = acc ? [0, 0.25, 0.5, 0.75, 1] : [-2.5, -2, -1.5, -1, -0.5, 0];
  const color = acc ? "var(--pos)" : "var(--accent)";
  const v = (p: EarlyPoint) => (acc ? p.acc : p.lp);
  const lo = (p: EarlyPoint) => (acc ? p.accLo : p.lpLo);
  const hi = (p: EarlyPoint) => (acc ? p.accHi : p.lpHi);
  const cy = (y: number) => sy(Math.min(sy.domain()[1], Math.max(sy.domain()[0], y)));
  const line = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.logC).toFixed(1)},${cy(v(p)).toFixed(1)}`).join("");
  const band = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.logC).toFixed(1)},${cy(hi(p)).toFixed(1)}`).join("")
    + [...pts].reverse().map((p) => `L${sx(p.logC).toFixed(1)},${cy(lo(p)).toFixed(1)}`).join("") + "Z";
  // shaded zone: the models accuracy cannot tell apart from the smallest one
  const zoneEnd = flat > 0 ? (flat >= pts.length ? sx(pts[pts.length - 1].logC) + 6 : (sx(pts[flat - 1].logC) + sx(pts[flat].logC)) / 2) : null;
  const title = t[`chart.${metric}`];
  const aria = fmt(t[`chart.${metric}_aria`], {
    list: pts.map((p, i) => `${i + 1}: ${acc ? `${pp(p.acc, 0)}%` : lp(p.lp)}`).join(", "),
  });

  return (
    <figure style={{ margin: 0, minWidth: 0, padding: "8px 8px 4px", borderRadius: 8, border: "1px solid var(--border)" }}>
      <figcaption style={{ fontSize: 13, fontWeight: 600, marginBottom: 2 }}>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={aria} style={{ display: "block", fontSize: 10 }}>
        {zoneEnd !== null && <rect x={ml} y={mt} width={zoneEnd - ml} height={PH} fill="var(--surface-2)" />}
        <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
        {yTicks.map((y) => (
          <g key={y}>
            <line x1={ml} x2={ml + PW} y1={sy(y)} y2={sy(y)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(y) + 3} textAnchor="end" fill="var(--muted)">{acc ? `${Math.round(y * 100)}%` : lp(y).replace(/0$/, "")}</text>
          </g>
        ))}
        {X_TICKS.map((d) => (
          <text key={d} x={sx(d)} y={mt + PH + 12} textAnchor="middle" fill="var(--muted)">{tickX(d)}</text>
        ))}
        <text x={ml + PW} y={H - 3} textAnchor="end" fill="var(--muted)">{t["x"]}</text>
        {zoneEnd !== null && zoneEnd - ml > 50 && (
          <text x={ml + 4} y={acc ? sy(0.06) : sy(-0.18)} fill="var(--muted)" fontSize={9.5}>{t["zone"]}</text>
        )}
        {acc && (
          <>
            <line x1={ml} x2={ml + PW} y1={sy(CHANCE)} y2={sy(CHANCE)} stroke="var(--muted)" strokeWidth={1.2} strokeDasharray="5 3" />
            <text x={ml + PW - 3} y={sy(CHANCE) + 12} textAnchor="end" fill="var(--muted)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{t["chance"]}</text>
          </>
        )}
        <path d={band} fill={color} opacity={0.18} />
        <path d={line} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" />
        {pts.map((p, i) => (
          <g key={i} style={{ transform: `translate(${sx(p.logC)}px, ${cy(v(p))}px)`, transition: tr }}>
            <circle r={i === det ? 5 : 3.4} fill={i === det ? color : "var(--surface)"} stroke={color} strokeWidth={2} />
          </g>
        ))}
        {det > 0 && (
          <text x={sx(pts[det].logC) + (det > pts.length - 3 ? -7 : 7)} y={cy(v(pts[det])) + (acc ? -8 : 14)}
            textAnchor={det > pts.length - 3 ? "end" : "start"} fill={color} fontWeight={600} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
            {fmt(t["first"], { m: det + 1 })}
          </text>
        )}
      </svg>
    </figure>
  );
}

/** t = strings from src/i18n/viz/training-eval.yaml under "early." */
export default function EarlySignal({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const tr = reduce ? undefined : "transform .3s ease";
  const [Q, setQ] = useState(200);
  const [seed, setSeed] = useState(1);
  const pts = useMemo(() => simulateEarly(Q, seed), [Q, seed]);

  const detAcc = firstDetectable(pts, "acc"), detLp = firstDetectable(pts, "lp");
  const flat = detAcc < 0 ? pts.length : detAcc; // models 1..flat are not measurably apart on accuracy
  const atChance = leadingAtChance(pts, Q);
  const hw = Z95 * seAccuracy(CHANCE, Q);
  // Caption range: the leading models that are within noise of chance (and of model 1). If model 1 itself is off
  // chance on this question set, use the models accuracy cannot tell apart from model 1 instead.
  const useChance = atChance >= 2;
  const n = Math.max(1, useChance ? Math.min(flat, atChance) : flat);
  const accs = pts.slice(0, n).map((p) => p.acc);
  const j = biggestJump(pts);
  const vars = {
    Q: Q.toLocaleString("en-US").replace(/,/g, " "), n, hw: pp(hw),
    lo: pp(Math.min(...accs)), hi: pp(Math.max(...accs)),
    lp0: lp(pts[0].lp), lpn: lp(pts[n - 1].lp), lphw: (Z95 * pts[0].lpSe).toFixed(2),
    a: j, accA: pp(pts[j - 1].acc, 0), b: j + 1, accB: pp(pts[j].acc, 0),
    detA: detAcc + 1, detL: detLp + 1, range: "",
  };
  vars.range = vars.lo === vars.hi ? `${vars.lo}%` : `${vars.lo}–${vars.hi}%`;
  const head = useChance ? "cap.flat_chance" : flat >= 2 ? "cap.flat" : "cap.noflat";
  const caption = [
    fmt(t[head], vars),
    detLp > 0 && (detAcc < 0 || detLp < detAcc) ? fmt(t["cap.lp_early"], vars) : fmt(t["cap.lp_same"], vars),
    fmt(t["cap.jump"], vars),
  ].join(" ");

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 280px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["q"]}</span>
          <strong style={{ minWidth: 44, flex: "none", fontVariantNumeric: "tabular-nums" }}>{vars.Q}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={Math.log10(Q_MIN)} max={Math.log10(Q_MAX)} step={0.01}
            value={Math.log10(Q)} onChange={(e) => setQ(roundQ(10 ** +e.target.value))} aria-label={t["q_aria"]} aria-valuetext={String(Q)} />
        </label>
        <button className="btn" onClick={() => setSeed((s) => s + 1)}>{t["redraw"]}</button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 280px), 1fr))", gap: 10 }}>
        <Chart pts={pts} metric="acc" flat={flat} det={detAcc} t={t} tr={tr} />
        <Chart pts={pts} metric="lp" flat={flat} det={detLp} t={t} tr={tr} />
      </div>
      <div style={{ display: "flex", gap: "4px 16px", flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>
        <span><span style={{ display: "inline-block", width: 14, height: 10, background: "var(--muted)", opacity: 0.25, verticalAlign: "middle", marginRight: 5 }} />{t["legend.band"]}</span>
        <span><span style={{ display: "inline-block", width: 14, height: 10, background: "var(--surface-2)", border: "1px solid var(--border)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.zone"]}</span>
        <span><svg width={12} height={12} style={{ verticalAlign: "middle", marginRight: 5 }} aria-hidden="true"><circle cx={6} cy={6} r={4.5} fill="var(--muted)" /></svg>{t["legend.first"]}</span>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{fmt(t["stat.acc"], { n })}</div><div className="v">{vars.range}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.lp"], { n })}</div><div className="v">{vars.lp0} → {vars.lpn}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.hw"], { Q: vars.Q })}</div><div className="v">±{vars.hw} {t["pp"]}</div></div>
        <div className="stat"><div className="k">{t["stat.first"]}</div><div className="v">
          {detAcc > 0 ? `#${detAcc + 1}` : "—"} · {detLp > 0 ? `#${detLp + 1}` : "—"}</div></div>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, color: "var(--text)" }} aria-live="polite">{caption}</p>
      <p className="viz-sub" style={{ marginTop: 6 }}>{t["note"]}</p>
    </div>
  );
}
