import { scaleLinear } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useEffect, useState, type ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import {
  binom, inputAtStep, passAtK, passAtKTrue, passCurves, passHatK, passHatKTrue, stepsBelow, successCurve, taskSuccess, tokenCurve,
  totalInputTokens,
} from "./logic";

interface Cfg { p: number; q: number; k: number; n: number; S: number; c: number; d: number }
type Panel = "a" | "b" | "c";
const BASE: Cfg = { p: 0.95, q: 0.8, k: 5, n: 30, S: 2000, c: 500, d: 0.1 };
// Guided tour: each step is a full setting of the controls and the panel it is about. Captions are computed from logic.
const STEPS: { key: string; cfg: Cfg; panel: Panel }[] = [
  { key: "compound", cfg: BASE, panel: "a" },
  { key: "better", cfg: { ...BASE, p: 0.99 }, panel: "a" },
  { key: "passk", cfg: { ...BASE, p: 0.99 }, panel: "b" },
  { key: "cost", cfg: { ...BASE, p: 0.99 }, panel: "c" },
];
const N_MAX = 50; // x range of the step and cost charts
const MARKS = [5, 10, 20, 50];
const K_MAX = 10;
const LOG_RUNS = 10; // the "from logs" example: n runs of one task
const P_FAIL = [0.001, 0.2]; // per-step failure 1 − p from 0.1% to 20%, on a log slider

/** 35.85 → "36", 7.7 → "7.7", 99.968 → "99.97". */
const pct = (x: number) => {
  const v = x * 100;
  if (x < 1 && v >= 99.995) return ">99.99";
  if (v > 99) return String(Number(v.toFixed(2)));
  if (v > 0 && v < 0.1) return "<0.1";
  if (v < 10) return v.toFixed(1);
  return String(Math.round(v));
};
const n0 = (v: number) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");
const ratio = (v: number) => v.toFixed(1);
const nearInt = (v: number) => (Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1));
const pStr = (p: number) => String(Number(p.toFixed(3)));
const kTok = (v: number) => (v >= 1e6 ? `${Number((v / 1e6).toFixed(1))}M` : v >= 1e3 ? `${Math.round(v / 1e3)}k` : String(v));
const pToPos = (p: number) => Math.round((1000 * Math.log((1 - p) / P_FAIL[1])) / Math.log(P_FAIL[0] / P_FAIL[1]));
const posToP = (pos: number) => Number((1 - P_FAIL[1] * Math.pow(P_FAIL[0] / P_FAIL[1], pos / 1000)).toFixed(3));

/** t = strings from src/i18n/viz/agents.yaml under "rel." */
export default function AgentReliability({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  // Animate marker moves only after the reader changes something (not on load, when the width is measured and ?step= applies).
  const [touched, setTouched] = useState(false);

  // ?step=N (1-based) opens a guided-tour step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); setTouched(true); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); setTouched(true); };
  const { p, q, k, n, S, c, d } = cfg;
  const focus = tour === null ? null : STEPS[tour].panel;
  const tr = reduce || !touched ? undefined : "transform .3s ease";

  // ---------- numbers ----------
  const at = passAtKTrue(q, k), hat = passHatKTrue(q, k);
  const none = totalInputTokens(n, S, c), cached = totalInputTokens(n, S, c, d);
  const half = stepsBelow(p);
  const logC = Math.round(LOG_RUNS * q);
  const kLog = Math.min(k, LOG_RUNS);

  const caption = (() => {
    const key = tour === null ? null : STEPS[tour].key;
    if (key === "compound") return fmt(t["cap.compound"], { p: pStr(p), n: 20, s: pct(taskSuccess(p, 20)), half });
    if (key === "better") {
      const p0 = STEPS[0].cfg.p;
      return fmt(t["cap.better"], {
        p: pStr(p), n: 20, s: pct(taskSuccess(p, 20)), prev: pct(taskSuccess(p0, 20)), pprev: pStr(p0), x: nearInt((1 - p0) / (1 - p)),
        nl: 50, sl: pct(taskSuccess(p, 50)),
      });
    }
    if (key === "passk") return fmt(t["cap.passk"], { q: String(q), k, at: pct(at), hat: pct(hat) });
    if (key === "cost") {
      return fmt(t["cap.cost"], {
        n, S: n0(S), c: n0(c), none: n0(none), cached: n0(cached), d: Math.round(d * 100), x: ratio(none / cached), last: n0(inputAtStep(n, S, c)),
      });
    }
    return fmt(t["cap.free"], {
      p: pStr(p), s20: pct(taskSuccess(p, 20)), q: String(q), k, at: pct(at), hat: pct(hat), n, none: n0(none), cached: n0(cached), x: ratio(none / cached),
    });
  })();

  const fig = (panel: Panel, title: string, children: ReactNode, extra?: ReactNode) => (
    <figure style={{
      margin: 0, minWidth: 0, padding: "10px 10px 8px", borderRadius: 8, border: "1px solid var(--border)",
      outline: focus === panel ? "2px solid var(--accent)" : "none", outlineOffset: -1, gridColumn: panel === "c" ? "1 / -1" : undefined,
    }}>
      <figcaption style={{ fontSize: 13.5, fontWeight: 650, marginBottom: 6 }}>{title}{extra}</figcaption>
      {children}
    </figure>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["badge"]}
        </span>
        {t["sub"]}
      </p>

      {/* guided tour */}
      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {STEPS.map((s, i) => (
                <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${s.key}`]}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: t[`step.${s.key}`] })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEPS.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(STEPS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 290px), 1fr))", gap: 12, marginTop: 12, alignItems: "start" }}>
        {/* (a) p^n */}
        {fig("a", t["a.title"], (
          <>
            <Range label={t["a.p"]} value={pStr(p)} aria={t["a.p_aria"]} min={0} max={1000} step={1} pos={pToPos(p)} on={(v) => set({ p: posToP(v) })} />
            <Chart x={[0, N_MAX]} y={[0, 1]} xTicks={[0, 10, 20, 30, 40, 50]} yTicks={[0, 0.25, 0.5, 0.75, 1]} yFmt={(v) => `${Math.round(v * 100)}%`}
              xLabel={t["a.x"]} hline={0.5} tr={tr}
              aria={fmt(t["a.aria"], { p: pStr(p), s5: pct(taskSuccess(p, 5)), s10: pct(taskSuccess(p, 10)), s20: pct(taskSuccess(p, 20)), s50: pct(taskSuccess(p, 50)) })}
              series={[{ pts: successCurve(p, N_MAX).map((o) => [o.n, o.s]), color: "var(--accent)", width: 2.2 }]}
              marks={MARKS.map((m) => ({ x: m, y: taskSuccess(p, m), color: "var(--accent)" }))} />
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 4, marginTop: 4 }}>
              {MARKS.map((m) => (
                <div key={m} style={{ background: "var(--surface-2)", borderRadius: 6, padding: "3px 6px", minWidth: 0 }}>
                  <div style={{ fontSize: 11, color: "var(--muted)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{fmt(t["a.steps"], { n: m })}</div>
                  <div style={{ fontSize: 15, fontWeight: 650, fontVariantNumeric: "tabular-nums" }}>{pct(taskSuccess(p, m))}%</div>
                </div>
              ))}
            </div>
            <p style={{ margin: "6px 0 0", fontSize: 13 }}>{fmt(t[half > N_MAX ? "a.half_far" : "a.half"], { n: half })}</p>
          </>
        ))}

        {/* (b) pass@k vs pass^k */}
        {fig("b", t["b.title"], (
          <>
            <Range label={t["b.q"]} value={q.toFixed(2)} aria={t["b.q_aria"]} min={50} max={99} step={1} pos={Math.round(q * 100)} on={(v) => set({ q: v / 100 })} />
            <Range label={t["b.k"]} value={String(k)} aria={t["b.k_aria"]} min={1} max={K_MAX} step={1} pos={k} on={(v) => set({ k: v })} />
            <Chart x={[0.5, K_MAX + 0.5]} y={[0, 1]} xTicks={Array.from({ length: K_MAX }, (_, i) => i + 1)} yTicks={[0, 0.25, 0.5, 0.75, 1]}
              yFmt={(v) => `${Math.round(v * 100)}%`} xLabel={t["b.x"]} vline={k} tr={tr}
              aria={fmt(t["b.aria"], { q: q.toFixed(2), k, at: pct(at), hat: pct(hat) })}
              series={[
                { pts: passCurves(q, K_MAX).map((o) => [o.k, o.at]), color: "var(--neg)", width: 2, dots: true },
                { pts: passCurves(q, K_MAX).map((o) => [o.k, o.hat]), color: "var(--pos)", width: 2, dots: true, dash: "5 3" },
              ]}
              marks={[{ x: k, y: at, color: "var(--neg)" }, { x: k, y: hat, color: "var(--pos)" }]} />
            <div style={{ display: "grid", gap: 2, fontSize: 13, marginTop: 4 }}>
              <span><Swatch color="var(--neg)" /> {t["b.at"]}: <strong style={{ fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>1 − (1 − {q.toFixed(2)})^{k} = {pct(at)}%</strong></span>
              <span><Swatch color="var(--pos)" dash /> {t["b.hat"]}: <strong style={{ fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>{q.toFixed(2)}^{k} = {pct(hat)}%</strong></span>
            </div>
            <p style={{ margin: "6px 0 0", fontSize: 12, color: "var(--muted)", fontFamily: "var(--mono)", overflowWrap: "anywhere", lineHeight: 1.5 }}>
              {fmt(t["b.logs"], {
                n: LOG_RUNS, c: logC, k: kLog, nc: LOG_RUNS - logC, hnum: binom(logC, kLog), anum: binom(LOG_RUNS - logC, kLog), den: binom(LOG_RUNS, kLog),
                hv: pct(passHatK(LOG_RUNS, logC, kLog)), av: pct(passAtK(LOG_RUNS, logC, kLog)),
              })}
            </p>
          </>
        ))}

        {/* (c) cost */}
        {fig("c", t["c.title"], (
          <>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 230px), 1fr))", gap: "2px 16px" }}>
              <Range label={t["c.n"]} value={String(n)} aria={t["c.n_aria"]} min={5} max={N_MAX} step={1} pos={n} on={(v) => set({ n: v })} />
              <Range label={t["c.c"]} value={n0(c)} aria={t["c.c_aria"]} min={100} max={3000} step={100} pos={c} on={(v) => set({ c: v })} />
              <Range label={t["c.S"]} value={n0(S)} aria={t["c.S_aria"]} min={500} max={20000} step={500} pos={S} on={(v) => set({ S: v })} />
              <Range label={t["c.d"]} value={`${Math.round(d * 100)}%`} aria={t["c.d_aria"]} min={0} max={100} step={5} pos={Math.round(d * 100)} on={(v) => set({ d: v / 100 })} />
            </div>
            <CostChart cfg={cfg} t={t} tr={tr} none={none} cached={cached} />
            <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
              <span><Swatch color="var(--bad)" /> {t["c.none"]}</span>
              <span><Swatch color="var(--ok)" dash /> {t["c.cached"]}</span>
            </div>
            <p style={{ margin: "6px 0 0", fontSize: 13 }}>
              {fmt(t["c.readout"], { n, none: n0(none), cached: n0(cached), x: ratio(none / cached), last: n0(inputAtStep(n, S, c)) })}
            </p>
          </>
        ), <span style={{ fontWeight: 400, color: "var(--muted)", fontSize: 12.5 }}> · {t["c.illustrative"]}</span>)}
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function CostChart({ cfg, t, tr, none, cached }: { cfg: Cfg; t: Record<string, string>; tr?: string; none: number; cached: number }) {
  const { n, S, c, d } = cfg;
  const curve = tokenCurve(N_MAX, S, c, d);
  const yMax = scaleLinear().domain([0, curve[N_MAX].none]).nice(4).domain()[1];
  const yTicks = scaleLinear().domain([0, yMax]).ticks(4);
  return (
    <Chart x={[0, N_MAX]} y={[0, yMax]} xTicks={[0, 10, 20, 30, 40, 50]} yTicks={yTicks} yFmt={kTok} xLabel={t["c.x"]} vline={n} tr={tr} height={180}
      aria={fmt(t["c.aria"], { n, none: n0(none), cached: n0(cached) })}
      series={[
        { pts: curve.map((o) => [o.n, o.none]), color: "var(--bad)", width: 2.2 },
        { pts: curve.map((o) => [o.n, o.cached]), color: "var(--ok)", width: 2.2, dash: "6 3" },
      ]}
      marks={[{ x: n, y: none, color: "var(--bad)" }, { x: n, y: cached, color: "var(--ok)" }]} />
  );
}

interface Series { pts: number[][]; color: string; width: number; dash?: string; dots?: boolean }
interface Mark { x: number; y: number; color: string }

/** Small line chart drawn at its real pixel width (1 SVG unit = 1 CSS pixel), so text keeps its size on any screen. */
function Chart({ x, y, xTicks, yTicks, yFmt, xLabel, series, marks, hline, vline, aria, tr, height = 168 }: {
  x: [number, number]; y: [number, number]; xTicks: number[]; yTicks: number[]; yFmt: (v: number) => string; xLabel: string;
  series: Series[]; marks: Mark[]; hline?: number; vline?: number; aria: string; tr?: string; height?: number;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(320, 200);
  const ml = 38, mr = 8, mt = 8, mb = 30, H = height;
  const sx = scaleLinear().domain(x).range([ml, w - mr]);
  const sy = scaleLinear().domain(y).range([H - mb, mt]);
  const path = (pts: number[][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${sx(a).toFixed(1)},${sy(b).toFixed(1)}`).join("");
  return (
    <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
      <svg viewBox={`0 0 ${w} ${H}`} width="100%" role="img" aria-label={aria} style={{ display: "block", fontSize: 10.5 }}>
        <rect x={ml} y={mt} width={w - mr - ml} height={H - mb - mt} fill="none" stroke="var(--border)" />
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={ml} x2={w - mr} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{yFmt(v)}</text>
          </g>
        ))}
        {xTicks.map((v) => <text key={v} x={sx(v)} y={H - mb + 13} textAnchor="middle" fill="var(--muted)">{v}</text>)}
        <text x={w - mr} y={H - 3} textAnchor="end" fill="var(--muted)">{xLabel}</text>
        {hline !== undefined && <line x1={ml} x2={w - mr} y1={sy(hline)} y2={sy(hline)} stroke="var(--muted)" strokeDasharray="5 3" strokeWidth={1.2} />}
        {vline !== undefined && (
          <line x1={0} x2={0} y1={mt} y2={H - mb} stroke="var(--text)" strokeWidth={1} opacity={0.5}
            style={{ transform: `translateX(${sx(vline)}px)`, transition: tr }} />
        )}
        {series.map((s, i) => (
          <g key={i}>
            <path d={path(s.pts)} fill="none" stroke={s.color} strokeWidth={s.width} strokeDasharray={s.dash} strokeLinejoin="round" />
            {s.dots && s.pts.map(([a, b]) => <circle key={a} cx={sx(a)} cy={sy(b)} r={2.6} fill={s.color} />)}
          </g>
        ))}
        {marks.map((m, i) => (
          <circle key={i} r={4.5} fill="var(--surface)" stroke={m.color} strokeWidth={2.2}
            style={{ transform: `translate(${sx(m.x)}px, ${sy(m.y)}px)`, transition: tr }} />
        ))}
      </svg>
    </div>
  );
}

function Range({ label, value, aria, min, max, step, pos, on }: {
  label: string; value: string; aria: string; min: number; max: number; step: number; pos: number; on: (v: number) => void;
}) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: "2px 8px", flexWrap: "wrap", fontSize: 13, margin: "2px 0 4px", minWidth: 0 }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <strong style={{ minWidth: 40, fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input type="range" min={min} max={max} step={step} value={pos} onChange={(e) => on(+e.target.value)} aria-label={aria}
        style={{ flex: "1 1 120px", minWidth: 0 }} />
    </label>
  );
}

function Swatch({ color, dash }: { color: string; dash?: boolean }) {
  return (
    <svg width={18} height={8} aria-hidden="true" style={{ verticalAlign: "middle" }}>
      <line x1={0} x2={18} y1={4} y2={4} stroke={color} strokeWidth={2.4} strokeDasharray={dash ? "5 3" : undefined} />
    </svg>
  );
}
