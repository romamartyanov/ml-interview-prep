// Drift monitor lab: an 84-day toy stream with four scenarios (weekly pattern only, gradual covariate drift, an
// upstream bug, concept drift). Daily PSI and KS against a 4-week reference, and rolling accuracy whose labels arrive
// k days late. All numbers come from logic.ts (seeded, deterministic).
import { scaleLinear } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { Chart, Range, Swatch, Tour, type Series } from "../reasoning-models/ui";
import { Panel, Seg, nearest, niceMax, stepFrom } from "../model-serving/ui";
import { SCENARIOS, STREAM, boundary, makeStream, runMonitor, type MonitorCfg, type Scenario } from "./logic";

const WINDOWS = [1, 3, 7, 14];
const BINS = [5, 10, 20, 50];
const THRESHOLDS = [0.05, 0.1, 0.2, 0.25];
const DELAYS = [0, 3, 7, 14, 28];
const DEFAULT: MonitorCfg = { window: 7, bins: 10, threshold: 0.1, delay: 7 };
const C_PSI = "var(--accent)", C_KS = "var(--lead)", C_ACC = "var(--pos)", C_BAD = "var(--bad)";
const X: [number, number] = [1, STREAM.days];
const X_TICKS = [1, 15, 29, 43, 57, 71, 84];

const same = (a: MonitorCfg, b: MonitorCfg) => a.window === b.window && a.bins === b.bins && a.threshold === b.threshold && a.delay === b.delay;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);

/** t = strings from src/i18n/viz/monitoring-drift.yaml under "drift." */
export default function DriftMonitorLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [scenario, setScenario] = useState<Scenario>("seasonal");
  const [cfg, setCfg] = useState<MonitorCfg>(DEFAULT);
  const [tour, setTour] = useState<number | null>(0);
  useEffect(() => {
    const i = stepFrom(["step"], SCENARIOS.length);
    if (i !== null) { setScenario(SCENARIOS[i]); setCfg(DEFAULT); setTour(i); }
  }, []);
  const go = (i: number) => { setTour(i); setScenario(SCENARIOS[i]); setCfg(DEFAULT); };
  const pick = (s: Scenario) => { setScenario(s); setTour(same(cfg, DEFAULT) ? SCENARIOS.indexOf(s) : null); };
  const set = (c: Partial<MonitorCfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const res = useMemo(() => runMonitor(scenario, cfg), [scenario, cfg.window, cfg.bins, cfg.threshold, cfg.delay]);
  const stream = makeStream(scenario);
  const short1 = useMemo(() => (scenario === "seasonal" ? runMonitor("seasonal", { ...cfg, window: 1 }) : null), [scenario, cfg.bins, cfg.threshold, cfg.delay]);
  const tr = reduce ? undefined : "transform .3s ease";
  const ev = res.event;
  const D = STREAM.days;
  const nMon = res.days.length;

  // ---------- phrases ----------
  const det = (d: number | null) => {
    if (d === null) return t["never"];
    if (d > D) return fmt(t["det_late"], { d });
    if (ev === null) return fmt(t["det_day"], { d });
    return d === ev ? fmt(t["det_same"], { d }) : fmt(t["det_after"], { d, l: d - ev });
  };
  const accMin = Math.min(...res.acc);
  const accLast = res.acc[res.acc.length - 1];
  const psiMax = Math.max(...res.psi);

  const caption = (() => {
    const base = { W: cfg.window, B: cfg.bins, thr: cfg.threshold, k: cfg.delay, a0: f2(res.refAcc), amin: f2(accMin), alast: f2(accLast) };
    if (scenario === "seasonal") {
      const whole = cfg.window % 7 === 0;
      const main = fmt(t["cap.seasonal"], { ...base, ws: STREAM.weekendShift, pf: res.psiFalse, kf: res.ksFalse, n: nMon, R: STREAM.refDays });
      const why = t[whole ? "cap.seasonal_whole" : "cap.seasonal_part"];
      const one = short1 && cfg.window !== 1 ? " " + fmt(t["cap.seasonal_one"], { pf: short1.psiFalse, kf: short1.ksFalse, n: nMon }) : "";
      return `${main} ${why}${one}`;
    }
    if (scenario === "covariate") {
      return fmt(t["cap.covariate"], { ...base, ev: ev!, to: STREAM.driftTo, ks: det(res.ksDetect), ps: det(res.psiDetect), acc: det(res.accDetect) });
    }
    if (scenario === "bug") {
      const gain = res.accDetect !== null && res.ksDetect !== null ? res.accDetect - res.ksDetect : null;
      return fmt(t["cap.bug"], {
        ...base, ev: ev!, share: Math.round(STREAM.bugShare * 100), v: STREAM.bugValue, ks: det(res.ksDetect), ps: det(res.psiDetect),
        low: res.accLowDay ?? "—", acc: det(res.accDetect),
      }) + (gain !== null && gain > 0 ? " " + fmt(t["cap.bug_gain"], { g: gain }) : "");
    }
    return fmt(t["cap.concept"], {
      ...base, ev: ev!, to: STREAM.conceptTo, full: STREAM.conceptFullDay, pmax: f3(psiMax), ks: det(res.ksDetect), ps: det(res.psiDetect),
      low: res.accLowDay ?? "—", acc: det(res.accDetect),
    });
  })();

  // ---------- chart data ----------
  const pts = (ys: number[]) => res.days.map((d, i) => [d, ys[i]]);
  const meanPts = stream.mean.map((m, i) => [i + 1, m]);
  const meanY = niceMax(Math.max(...stream.mean, scenario === "concept" ? STREAM.conceptTo : 0) + 0.1);
  const bPts = Array.from({ length: D }, (_, i) => [i + 1, boundary(scenario, i + 1)]);
  const psiY = niceMax(Math.max(psiMax, cfg.threshold * 1.5));
  const ksY = niceMax(Math.max(...res.ks, res.ksCrit * 1.5));
  const accLo = Math.floor(Math.min(accMin, res.accLine) * 20 - 0.5) / 20, accHi = Math.ceil(Math.max(...res.acc, res.refAcc) * 20 + 0.3) / 20;
  const known = res.labelledTo;
  const accKnown = pts(res.acc).filter(([d]) => d <= known);
  const accLate = pts(res.acc).filter(([d]) => d >= known);
  const ticks = (hi: number, n = 4) => scaleLinear().domain([0, hi]).ticks(n);

  const refBand = (sx: (v: number) => number, _sy: (v: number) => number, box: { t: number; b: number }) => (
    <g>
      <rect x={sx(1)} y={box.t} width={sx(STREAM.refDays + 0.5) - sx(1)} height={box.b - box.t} fill="var(--accent-soft)" opacity={0.55} />
      <text x={sx(1) + 4} y={box.t + 12} fill="var(--muted)" fontSize={10}>{t["ref_band"]}</text>
    </g>
  );
  const alertTicks = (flags: boolean[]) => (sx: (v: number) => number, _sy: (v: number) => number, box: { b: number }) => (
    <g>
      {res.days.map((d, i) => (flags[i] ? <rect key={d} x={sx(d) - 2} y={box.b - 8} width={4} height={7} fill={C_BAD} rx={1} /> : null))}
    </g>
  );
  const evLine = ev === null ? undefined : { x: ev, label: t[`ev.${scenario}`] };
  const hit = (d: number | null, ys: number[]) => {
    if (d === null || d > D) return [];
    const i = res.days.indexOf(d);
    return i < 0 ? [] : [{ x: d, y: ys[i], color: C_BAD }];
  };

  const rows: { k: string; color: string; first: number | null; false_: number }[] = [
    { k: "psi", color: C_PSI, first: res.psiDetect, false_: res.psiFalse },
    { k: "ks", color: C_KS, first: res.ksDetect, false_: res.ksFalse },
    { k: "acc", color: C_ACC, first: res.accDetect, false_: res.accFalse },
  ];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { D, n: STREAM.perDay, R: STREAM.refDays, a: STREAM.ksAlpha, m: STREAM.accMargin })}</p>

      <Tour t={t} keys={SCENARIOS} tour={tour} go={go} caption={caption} />

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 250px), 1fr))", gap: "2px 18px", marginTop: 12 }}>
        <div style={{ gridColumn: "1 / -1" }}>
          <Seg label={t["scenario"]} value={scenario} options={SCENARIOS} name={(s) => t[`s.${s}`]} on={pick} />
        </div>
        <Range label={t["window"]} value={fmt(t["days_n"], { n: cfg.window })} aria={t["window_aria"]} min={0} max={WINDOWS.length - 1} step={1}
          pos={nearest(WINDOWS, cfg.window)} on={(v) => set({ window: WINDOWS[v] })} />
        <Range label={t["bins"]} value={String(cfg.bins)} aria={t["bins_aria"]} min={0} max={BINS.length - 1} step={1}
          pos={nearest(BINS, cfg.bins)} on={(v) => set({ bins: BINS[v] })} />
        <Range label={t["threshold"]} value={String(cfg.threshold)} aria={t["threshold_aria"]} min={0} max={THRESHOLDS.length - 1} step={1}
          pos={nearest(THRESHOLDS, cfg.threshold)} on={(v) => set({ threshold: THRESHOLDS[v] })} />
        <Range label={t["delay"]} value={fmt(t["days_n"], { n: cfg.delay })} aria={t["delay_aria"]} min={0} max={DELAYS.length - 1} step={1}
          pos={nearest(DELAYS, cfg.delay)} on={(v) => set({ delay: DELAYS[v] })} />
      </div>

      <Panel title={t["p.input"]} sub={t[scenario === "concept" ? "p.input_sub_concept" : "p.input_sub"]}>
        <Chart x={X} y={[-0.2, meanY]} xTicks={X_TICKS} yTicks={ticks(meanY, 3)} yFmt={(v) => v.toFixed(1)}
          xLabel={t["day_axis"]} height={170} tr={tr} vline={evLine}
          aria={fmt(t["p.input_aria"], { s: t[`s.${scenario}`] })}
          hline={{ y: 0, label: t["model_rule"], color: "var(--muted)" }}
          under={refBand}
          series={[
            { pts: meanPts, color: C_PSI, width: 1.8 },
            ...(scenario === "concept" ? [{ pts: bPts, color: C_BAD, width: 2, dash: "5 3" } as Series] : []),
          ]} />
        <Legend items={[
          { color: C_PSI, label: t["leg.mean"] },
          ...(scenario === "concept" ? [{ color: C_BAD, dash: "5 3", label: t["leg.boundary"] }] : []),
        ]} />
      </Panel>

      <Panel title={t["p.psi"]} sub={fmt(t["p.psi_sub"], { B: cfg.bins, noise: f3(res.noise) })}>
        <Chart x={X} y={[0, psiY]} xTicks={X_TICKS} yTicks={ticks(psiY)} yFmt={(v) => String(v)} xLabel={t["day_axis"]} height={170} tr={tr}
          vline={evLine} aria={fmt(t["p.psi_aria"], { first: det(res.psiDetect), f: res.psiFalse })}
          hline={{ y: cfg.threshold, label: fmt(t["thr_label"], { v: cfg.threshold }), color: C_BAD }}
          under={refBand} over={alertTicks(res.psiAlert)} marks={hit(res.psiDetect, res.psi)}
          series={[{ pts: pts(res.psi), color: C_PSI, width: 2 }]} />
      </Panel>

      <Panel title={t["p.ks"]} sub={fmt(t["p.ks_sub"], { a: STREAM.ksAlpha, d: f3(res.ksCrit), n: STREAM.refDays * STREAM.perDay, m: cfg.window * STREAM.perDay })}>
        <Chart x={X} y={[0, ksY]} xTicks={X_TICKS} yTicks={ticks(ksY)} yFmt={(v) => String(v)} xLabel={t["day_axis"]} height={170} tr={tr}
          vline={evLine} aria={fmt(t["p.ks_aria"], { first: det(res.ksDetect), f: res.ksFalse })}
          hline={{ y: res.ksCrit, label: fmt(t["ks_label"], { a: STREAM.ksAlpha }), color: C_BAD }}
          under={refBand} over={alertTicks(res.ksAlert)} marks={hit(res.ksDetect, res.ks)}
          series={[{ pts: pts(res.ks), color: C_KS, width: 2 }]} />
      </Panel>

      <Panel title={t["p.acc"]} sub={fmt(t["p.acc_sub"], { W: cfg.window, k: cfg.delay, known })}>
        <Chart x={X} y={[accLo, accHi]} xTicks={X_TICKS} yTicks={Array.from({ length: Math.round((accHi - accLo) / 0.05) + 1 }, (_, i) => Number((accLo + i * 0.05).toFixed(2)))}
          yFmt={(v) => v.toFixed(2)} xLabel={t["day_axis"]} height={190} tr={tr} vline={evLine}
          aria={fmt(t["p.acc_aria"], { a0: f2(res.refAcc), amin: f2(accMin), first: det(res.accDetect) })}
          hline={{ y: res.accLine, label: fmt(t["acc_label"], { v: f2(res.accLine) }), color: C_BAD }}
          under={(sx, sy, box) => (
            <g>
              {refBand(sx, sy, box)}
              {known < D && (
                <g>
                  <rect x={sx(Math.max(known, res.first))} y={box.t} width={box.r - sx(Math.max(known, res.first))} height={box.b - box.t} fill="var(--surface-2)" />
                  <text x={box.r - 4} y={box.b - 5} textAnchor="end" fill="var(--muted)" fontSize={10}>{t["late_band"]}</text>
                </g>
              )}
            </g>
          )}
          over={(sx, sy, box) => {
            if (res.accLowDay === null) return null;
            const i = res.days.indexOf(res.accLowDay);
            const x0 = sx(res.accLowDay), y0 = sy(res.acc[i]);
            const kd = res.accDetect!;
            return (
              <g>
                <circle cx={x0} cy={y0} r={4} fill={C_BAD} />
                {kd <= D && kd !== res.accLowDay && (
                  <g>
                    <line x1={x0} x2={sx(kd)} y1={box.t + 14} y2={box.t + 14} stroke={C_BAD} strokeWidth={1.4} />
                    <line x1={sx(kd)} x2={sx(kd)} y1={box.t + 9} y2={box.t + 19} stroke={C_BAD} strokeWidth={1.6} />
                  </g>
                )}
                <text x={Math.min(x0, box.r - 120)} y={box.t + 10} fill={C_BAD} fontWeight={600} fontSize={10.5}
                  stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
                  {kd <= D ? fmt(t["known_on"], { d: kd }) : fmt(t["det_late"], { d: kd })}
                </text>
              </g>
            );
          }}
          series={[
            { pts: accLate, color: C_ACC, width: 1.6, dash: "3 3", opacity: 0.55 },
            { pts: accKnown, color: C_ACC, width: 2.2 },
          ]} />
        <Legend items={[
          { color: C_ACC, label: t["leg.acc_known"] },
          { color: C_ACC, dash: "3 3", label: fmt(t["leg.acc_late"], { k: cfg.delay }) },
        ]} />
      </Panel>

      <Panel title={t["tbl.title"]} sub={ev === null ? t["tbl.sub_none"] : fmt(t["tbl.sub"], { ev })}>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13, fontVariantNumeric: "tabular-nums" }}>
            <thead>
              <tr style={{ color: "var(--muted)", textAlign: "left" }}>
                <th style={{ padding: "3px 6px", fontWeight: 500 }}>{t["tbl.monitor"]}</th>
                <th style={{ padding: "3px 6px", fontWeight: 500 }}>{t["tbl.first"]}</th>
                <th style={{ padding: "3px 6px", fontWeight: 500 }}>{t[ev === null ? "tbl.false_all" : "tbl.false"]}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.k} style={{ borderTop: "1px solid var(--border)" }}>
                  <td style={{ padding: "4px 6px", whiteSpace: "nowrap" }}><Swatch color={r.color} /> {t[`tbl.${r.k}`]}</td>
                  <td style={{ padding: "4px 6px" }}>{ev === null ? "—" : det(r.first)}</td>
                  <td style={{ padding: "4px 6px", color: r.false_ > 0 ? C_BAD : undefined }}>{r.false_}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>
        {fmt(t["note"], { s: STREAM.slope, eps: STREAM.eps, seed: STREAM.seed })}
      </p>
    </div>
  );
}

function Legend({ items }: { items: { color: string; dash?: string; label: string }[] }) {
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "2px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
      {items.map((it) => (
        <span key={it.label} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}><Swatch color={it.color} dash={it.dash} />{it.label}</span>
      ))}
    </div>
  );
}

