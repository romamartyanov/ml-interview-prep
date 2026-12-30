import { scaleLinear } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  DIFF_DUP_MAX, SCENARIOS, SFT_GENERAL_TOL, STAGES, firstBelow, runStats, seriesOf, simulateRun,
  type Panel, type Role, type Run, type Stage, type XUnit,
} from "./logic";

// One small chart per signal. Same viewBox for all, so the grid lines up.
const W = 300, ml = 40, mr = 10, mt = 12, PH = 118, H = mt + PH + 30;
const PW = W - ml - mr;

const STYLE: Record<Role, { color: string; dash?: string; width: number }> = {
  train: { color: "var(--neg)", dash: "5 3", width: 1.8 },
  heldout: { color: "var(--pos)", width: 2.2 },
  aux: { color: "var(--muted)", dash: "2 3", width: 1.6 },
  chosen: { color: "var(--ok)", width: 2 },
  rejected: { color: "var(--bad)", width: 2 },
  raw: { color: "var(--muted)", width: 1.2 },
};

const X_TICKS: Record<XUnit, number[]> = { epoch: [0, 1, 2, 3, 4], step: [0, 250, 500, 750, 1000], kstep: [50, 100, 150, 200] };
const fmtX = (u: XUnit, x: number) => (u === "epoch" ? x.toFixed(1) : u === "kstep" ? `${Math.round(x)}k` : String(Math.round(x)));
const fmtTickX = (u: XUnit, x: number) => (u === "kstep" ? `${x}k` : String(x));
const num = (v: number, digits: number) => {
  const s = v.toFixed(digits);
  return s.startsWith("-") ? `−${s.slice(1)}` : s;
};
/** A value with its unit, e.g. "72%" or "0.95". */
const val = (p: Panel, v: number) => `${num(v, p.digits)}${p.unit === "pct" ? "%" : ""}`;

function Swatch({ role }: { role: Role }) {
  const s = STYLE[role];
  return (
    <svg width={20} height={8} style={{ verticalAlign: "middle", marginRight: 5, flex: "none" }} aria-hidden="true">
      <line x1={0} x2={20} y1={4} y2={4} stroke={s.color} strokeWidth={s.width + 0.4} strokeDasharray={s.dash} />
    </svg>
  );
}

function Chart({ run, panel, cur, onPick, t, tr }: {
  run: Run; panel: Panel; cur: number; onPick: (i: number) => void; t: Record<string, string>; tr?: string;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const { x, xUnit } = run;
  const sx = scaleLinear().domain([x[0], x[x.length - 1]]).range([ml, ml + PW]);
  const sy = scaleLinear().domain(panel.domain).range([mt + PH, mt]);
  const yTicks = sy.ticks(4);
  const tickDigits = Math.max(0, -Math.floor(Math.log10((yTicks[1] ?? 1) - (yTicks[0] ?? 0)) + 1e-9));
  const clip = `te-clip-${run.stage}-${panel.key}`;
  const watched = run.watch.includes(panel.key);
  const line = (v: number[]) => v.map((y, i) => `${i ? "L" : "M"}${sx(x[i]).toFixed(1)},${sy(y).toFixed(1)}`).join("");

  let band: string | null = null, bandLabel: { x: number; y: number } | null = null;
  if (panel.band) {
    const up = panel.series.find((s) => s.key === panel.band!.upper)!.values;
    const lo = panel.series.find((s) => s.key === panel.band!.lower)!.values;
    band = line(up) + lo.map((_, i) => i).reverse().map((i) => `L${sx(x[i]).toFixed(1)},${sy(lo[i]).toFixed(1)}`).join("") + "Z";
    const k = Math.round(x.length * 0.8);
    bandLabel = { x: sx(x[k]), y: sy((up[k] + lo[k]) / 2) };
  }

  const pick = (clientX: number) => {
    const svg = ref.current;
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    const vx = ((clientX - r.left) / r.width) * W;
    const xv = sx.invert(vx);
    let best = 0;
    x.forEach((v, i) => { if (Math.abs(v - xv) < Math.abs(x[best] - xv)) best = i; });
    onPick(best);
  };

  const title = t[`panel.${run.stage}.${panel.key}`];
  const aria = fmt(t["chart_aria"], {
    title,
    list: panel.series.map((s) => `${t[`series.${s.key}`]} ${val(panel, s.values[0])} → ${val(panel, s.values[s.values.length - 1])}`).join("; "),
    best: fmtX(xUnit, x[run.best]),
  });

  return (
    <figure style={{
      margin: 0, minWidth: 0, padding: "8px 8px 4px", borderRadius: 8,
      border: `1px solid ${watched ? "var(--accent)" : "var(--border)"}`, background: "var(--surface)",
    }}>
      <figcaption style={{ fontSize: 13, lineHeight: 1.35, marginBottom: 2 }}>
        <span style={{ fontWeight: 600 }}>{title}</span>
        {watched && (
          <span style={{ marginLeft: 6, fontSize: 11.5, fontWeight: 600, color: "var(--accent)", background: "var(--accent-soft)", borderRadius: 4, padding: "1px 6px", whiteSpace: "nowrap" }}>
            {t["watch"]}
          </span>
        )}
      </figcaption>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "2px 12px", fontSize: 12, color: "var(--muted)", marginBottom: 2 }}>
        {panel.series.map((s) => (
          <span key={s.key} style={{ display: "inline-flex", alignItems: "center" }}><Swatch role={s.role} />{t[`series.${s.key}`]}</span>
        ))}
        {panel.band && (
          <span style={{ display: "inline-flex", alignItems: "center" }}>
            <span style={{ display: "inline-block", width: 14, height: 9, background: "var(--accent)", opacity: 0.18, marginRight: 5 }} />{t[`series.${panel.band.key}`]}
          </span>
        )}
      </div>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={aria}
        style={{ display: "block", fontSize: 10, touchAction: "pan-y", cursor: "ew-resize" }}
        onPointerDown={(e) => { (e.currentTarget as Element).setPointerCapture(e.pointerId); pick(e.clientX); }}
        onPointerMove={(e) => { if (e.buttons) pick(e.clientX); }}>
        <defs><clipPath id={clip}><rect x={ml} y={mt} width={PW} height={PH} /></clipPath></defs>
        <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
        {yTicks.map((v) => (
          <g key={`y${v}`}>
            <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3} textAnchor="end" fill="var(--muted)">{num(v, tickDigits)}</text>
          </g>
        ))}
        {X_TICKS[xUnit].map((v) => {
          const lastTick = v === x[x.length - 1]; // keep the rightmost label inside the chart
          return <text key={`x${v}`} x={sx(v) + (lastTick ? 3 : 0)} y={mt + PH + 12} textAnchor={lastTick ? "end" : "middle"} fill="var(--muted)">{fmtTickX(xUnit, v)}</text>;
        })}
        <text x={ml + PW} y={H - 3} textAnchor="end" fill="var(--muted)">{t[`x.${xUnit}`]}</text>

        {/* best checkpoint */}
        <line x1={sx(x[run.best])} x2={sx(x[run.best])} y1={mt} y2={mt + PH} stroke="var(--ok)" strokeWidth={1.5} strokeDasharray="4 3" />
        <text x={sx(x[run.best]) + (run.best > x.length * 0.8 ? -3 : 3)} y={mt + 9} textAnchor={run.best > x.length * 0.8 ? "end" : "start"}
          fill="var(--ok)" fontWeight={600} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{t["best"]}</text>

        <g clipPath={`url(#${clip})`}>
          {band && <path d={band} fill="var(--accent)" opacity={0.14} />}
          {panel.series.map((s) => {
            const st = STYLE[s.role];
            return <path key={s.key} d={line(s.values)} fill="none" stroke={st.color} strokeWidth={st.width} strokeDasharray={st.dash} strokeLinejoin="round" />;
          })}
        </g>
        {bandLabel && (
          <text x={bandLabel.x} y={bandLabel.y + 3} textAnchor="middle" fill="var(--accent)" fontWeight={600} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
            {t[`series.${panel.band!.key}`]}
          </text>
        )}

        {/* current-step marker */}
        <g style={{ transform: `translateX(${sx(x[cur])}px)`, transition: tr }}>
          <line x1={0} x2={0} y1={mt} y2={mt + PH} stroke="var(--text)" strokeWidth={1} opacity={0.55} />
        </g>
        {panel.series.map((s) => {
          const y = Math.min(panel.domain[1], Math.max(panel.domain[0], s.values[cur]));
          return (
            <g key={s.key} style={{ transform: `translate(${sx(x[cur])}px, ${sy(y)}px)`, transition: tr }}>
              <circle r={3.6} fill="var(--surface)" stroke={STYLE[s.role].color} strokeWidth={2} />
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

/** t = strings from src/i18n/viz/training-eval.yaml under "ts." */
export default function TrainingSignals({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const tr = reduce ? undefined : "transform .2s ease";
  const [stage, setStage] = useState<Stage>("sft");
  const [scenario, setScenario] = useState("overfit");
  const [seed, setSeed] = useState(1);
  const run = useMemo(() => simulateRun(stage, scenario, seed), [stage, scenario, seed]);
  const [curRaw, setCur] = useState<number | null>(null); // null = last checkpoint
  const last = run.x.length - 1;
  const cur = curRaw === null ? last : Math.min(curRaw, last);
  const stats = useMemo(() => runStats(run), [run]);

  const chooseStage = (s: Stage) => {
    if (s === stage) return;
    // keep "healthy" if it is on; otherwise show the first failure mode of the new stage
    setScenario(scenario === "healthy" ? "healthy" : SCENARIOS[s][1]);
    setStage(s);
    setCur(null);
  };

  // Caption numbers: every series' first / last / max / min (and where), and its value at the best checkpoint.
  const digitsOf = (key: string) => run.panels.find((p) => p.series.some((s) => s.key === key) || p.band?.key === key)!.digits;
  const vars: Record<string, string | number> = {
    best_x: fmtX(run.xUnit, run.x[run.best]), x_end: fmtX(run.xUnit, run.x[last]),
    tol: SFT_GENERAL_TOL, dupTol: DIFF_DUP_MAX,
  };
  for (const [k, s] of Object.entries(stats)) {
    const d = digitsOf(k), v = seriesOf(run, k);
    Object.assign(vars, {
      [`${k}_0`]: num(s.first, d), [`${k}_end`]: num(s.last, d), [`${k}_max`]: num(s.max, d), [`${k}_min`]: num(s.min, d),
      [`${k}_maxx`]: fmtX(run.xUnit, run.x[s.maxAt]), [`${k}_minx`]: fmtX(run.xUnit, run.x[s.minAt]), [`${k}_best`]: num(v[run.best], d),
    });
  }
  if (stage === "rlvr") {
    const i = firstBelow(seriesOf(run, "entropy"), 0.1);
    vars.collapse_x = i >= 0 ? fmtX(run.xUnit, run.x[i]) : "—";
  }
  let caption = fmt(t[`cap.${stage}.${scenario}`], vars);
  if (stage === "sft" && scenario === "overfit" && stats.win_rate.maxAt > stats.val_loss.minAt) caption += " " + fmt(t["cap.sft.overfit_later"], vars);

  const goalPanel = run.panels.find((p) => p.series.some((s) => s.key === run.goal.series))!;
  const goal = seriesOf(run, run.goal.series);
  const at = (i: number) => fmt(t[`at.${run.xUnit}`], { x: fmtX(run.xUnit, run.x[i]) });
  const nowText = cur === run.best
    ? fmt(t["now_best"], { x: at(cur), goal: t[`goal.${stage}`], v: val(goalPanel, goal[cur]) })
    : fmt(t["now"], { x: at(cur), goal: t[`goal.${stage}`], v: val(goalPanel, goal[cur]), bx: at(run.best), bv: val(goalPanel, goal[run.best]) });

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["illustrative"]}
        </span>
        {t["sub"]}
      </p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["stage_aria"]}>
          {STAGES.map((s) => <button key={s} aria-pressed={s === stage} onClick={() => chooseStage(s)}>{t[`stage.${s}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        <span style={{ color: "var(--muted)" }}>{t["scenario"]}</span>
        <span className="seg" role="group" aria-label={t["scenario_aria"]}>
          {SCENARIOS[stage].map((s) => (
            <button key={s} aria-pressed={s === scenario} onClick={() => { setScenario(s); setCur(null); }}>{t[`sc.${stage}.${s}`]}</button>
          ))}
        </span>
        <button className="btn" onClick={() => setSeed((v) => v + 1)}>{t["redraw"]}</button>
      </div>
      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0 10px", minWidth: 0 }}>
        <span style={{ flex: "none" }}>{t[`marker.${run.xUnit}`]}</span>
        <strong style={{ minWidth: 44, flex: "none", fontVariantNumeric: "tabular-nums" }}>{fmtX(run.xUnit, run.x[cur])}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 520 }} type="range" min={0} max={last} step={1} value={cur}
          onChange={(e) => setCur(+e.target.value)} aria-label={t["marker_aria"]} aria-valuetext={fmtX(run.xUnit, run.x[cur])} />
      </label>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 280px), 1fr))", gap: 10 }}>
        {run.panels.map((p) => <Chart key={`${stage}-${p.key}`} run={run} panel={p} cur={cur} onPick={setCur} t={t} tr={tr} />)}
      </div>

      <div style={{ display: "flex", gap: "4px 16px", flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>
        <span><svg width={18} height={10} style={{ verticalAlign: "middle", marginRight: 5 }} aria-hidden="true"><line x1={9} x2={9} y1={0} y2={10} stroke="var(--ok)" strokeWidth={2} strokeDasharray="3 2" /></svg>{t["legend.best"]}</span>
        <span><svg width={18} height={10} style={{ verticalAlign: "middle", marginRight: 5 }} aria-hidden="true"><line x1={9} x2={9} y1={0} y2={10} stroke="var(--text)" strokeWidth={1.5} opacity={0.6} /></svg>{t["legend.marker"]}</span>
        <span><span style={{ display: "inline-block", width: 10, height: 10, border: "1.5px solid var(--accent)", borderRadius: 2, verticalAlign: "middle", marginRight: 5 }} />{t["legend.watch"]}</span>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {run.panels.map((p) => (
          <div key={p.key} className="stat" style={{ flex: "1 1 130px" }}>
            <div className="k">{t[`short.${stage}.${p.key}`]}</div>
            <div style={{ fontSize: 14.5, fontWeight: 600, fontVariantNumeric: "tabular-nums", lineHeight: 1.45 }}>
              {p.series.filter((s, i, a) => a.findIndex((o) => o.key === s.key) === i).map((s) => (
                <div key={s.key} style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                  <span style={{ fontWeight: 500, color: "var(--muted)", fontSize: 12.5 }}>{p.series.length > 1 ? t[`series.${s.key}`] : ""}</span>
                  <span style={{ color: STYLE[s.role].color === "var(--muted)" ? "var(--text)" : STYLE[s.role].color }}>{val(p, s.values[cur])}</span>
                </div>
              ))}
              {p.band && (
                <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                  <span style={{ fontWeight: 500, color: "var(--muted)", fontSize: 12.5 }}>{t[`series.${p.band.key}`]}</span>
                  <span style={{ color: "var(--accent)" }}>{val(p, seriesOf(run, p.band.key)[cur])}</span>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      <p className="viz-sub" style={{ marginTop: 12, color: "var(--text)" }} aria-live="polite">
        <strong>{nowText}</strong> {caption}
      </p>
      <p className="viz-sub" style={{ marginTop: 6 }}>{t[`rule.${stage}`]} {t["note"]}</p>
    </div>
  );
}
