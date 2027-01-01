import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { COL, COL_CFG, COL_MODES, COL_SEEDS, collapseData, project2, runCollapse, varianceShares, type ColSnap, type CollapseMode } from "./logic";
import { CLUSTER_STYLE, TOY_BADGE, clusterFill, numFmt } from "./format";
import { useWidth } from "./useWidth";

// One cached set of runs per seed: all five objectives on the same data, so the faint comparison lines are honest.
const cache = new Map<number, Record<CollapseMode, ColSnap[]>>();
function runsFor(seed: number) {
  let r = cache.get(seed);
  if (!r) {
    const data = collapseData();
    r = Object.fromEntries(COL_MODES.map((m) => [m, runCollapse(m, seed, data)])) as Record<CollapseMode, ColSnap[]>;
    cache.set(seed, r);
  }
  return r;
}
const LABELS = collapseData().label;
const LAST = COL.steps / COL.every;

/** t = strings from src/i18n/viz/self-supervised-vision.yaml under "col." */
export default function CollapseLab({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const f2 = (v: number) => nf.fixed(v, 2);
  const [mode, setMode] = useState<CollapseMode>("pos");
  const [seed, setSeed] = useState<number>(1);
  const [frame, setFrame] = useState<number>(LAST);
  const [tour, setTour] = useState<number | null>(0);
  const [playing, setPlaying] = useState(false);
  const [ref, w] = useWidth<HTMLDivElement>(680);
  const reduce = useReducedMotion();

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= COL_MODES.length) { setMode(COL_MODES[n - 1]); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setMode(COL_MODES[i]); setFrame(LAST); setPlaying(false); };

  // play: step through the snapshots, ~40 frames per second
  const timer = useRef<number | null>(null);
  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(() => {
      setFrame((f) => {
        if (f >= LAST) { setPlaying(false); return LAST; }
        return f + 1;
      });
    }, 45);
    return () => { if (timer.current) window.clearInterval(timer.current); };
  }, [playing]);

  const runs = useMemo(() => runsFor(seed), [seed]);
  const run = runs[mode], snap = run[Math.min(frame, LAST)];
  const pts = useMemo(() => project2(snap.Z), [snap]);
  const shares = useMemo(() => varianceShares(snap.Z), [snap]);
  // one scale for every frame and objective of this seed, so shrinking and stretching are visible
  const lim = useMemo(() => {
    let m = 0;
    for (const r of Object.values(runs)) for (const s of r) for (const [x, y] of project2(s.Z)) m = Math.max(m, Math.abs(x), Math.abs(y));
    return Math.min(8, Math.max(2, m * 1.05));
  }, [runs]);

  const first = run[0], end = run[LAST];
  const vars = {
    step: snap.step, std: f2(snap.std), rank: f2(snap.rank), std0: f2(first.std), rank0: f2(first.rank),
    stdEnd: f2(end.std), rankEnd: f2(end.rank), d: COL.d, lr: COL_CFG[mode].lr,
    lam: COL_CFG[mode].lam, mu: COL_CFG[mode].mu, nu: COL_CFG[mode].nu, s1: nf.pct(shares[0]),
  };
  const caption = fmt(t[tour === null ? "cap.free" : `cap.${COL_MODES[tour]}`], vars);

  // ---------- geometry ----------
  const W = Math.max(280, w);
  const side = Math.min(340, W);
  const sx = (v: number) => side / 2 + (v / lim) * (side / 2 - 10);
  const sy = (v: number) => side / 2 - (v / lim) * (side / 2 - 10);
  const cw = W >= 640 ? W - side - 18 : W; // charts to the right of the scatter on wide screens, below on narrow ones
  const chartW = Math.max(240, cw);
  const ch = 96, padL = 34, padR = 8, padT = 8, padB = 20;
  const cx = (step: number) => padL + (step / COL.steps) * (chartW - padL - padR);
  const stdMax = Math.max(1.5, ...Object.values(runs).flatMap((r) => r.map((s) => s.std))) * 1.05;
  const chart = (key: "std" | "rank", lo: number, hi: number, ticks: number[], ref?: number) => {
    const cy = (v: number) => padT + (ch - padT - padB) * (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo));
    const path = (r: ColSnap[]) => r.map((s, i) => `${i ? "L" : "M"}${cx(s.step).toFixed(1)},${cy(s[key]).toFixed(1)}`).join("");
    return (
      <svg viewBox={`0 0 ${chartW} ${ch}`} width={chartW} height={ch} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
        role="img" aria-label={fmt(t[`chart.${key}.aria`], { v: f2(snap[key]), step: snap.step })}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={padL - 3} x2={chartW - padR} y1={cy(v)} y2={cy(v)} stroke="var(--border)" strokeDasharray={v === lo ? undefined : "2 3"} />
            <text x={padL - 6} y={cy(v) + 3.5} textAnchor="end" fill="var(--muted)">{nf.fixed(v, v % 1 ? 1 : 0)}</text>
          </g>
        ))}
        {ref !== undefined && <line x1={padL} x2={chartW - padR} y1={cy(ref)} y2={cy(ref)} stroke="var(--warn)" strokeDasharray="4 3" opacity={0.8} />}
        {COL_MODES.filter((m) => m !== mode).map((m) => <path key={m} d={path(runs[m])} fill="none" stroke="var(--muted)" strokeWidth={1} opacity={0.35} />)}
        <path d={path(run)} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        <line x1={cx(snap.step)} x2={cx(snap.step)} y1={padT} y2={ch - padB} stroke="var(--text)" opacity={0.45} />
        <circle cx={cx(snap.step)} cy={cy(snap[key])} r={3.5} fill="var(--accent)" />
        <text x={chartW - padR} y={ch - 5} textAnchor="end" fill="var(--muted)">{fmt(t["chart.x"], { n: COL.steps })}</text>
      </svg>
    );
  };

  return (
    <div className="viz card ssl-viz" ref={ref}>
      <style>{CLUSTER_STYLE}</style>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub"><span style={TOY_BADGE}>{t["toy"]}</span>{fmt(t["sub"], { n: COL.n, D: COL.D, d: COL.d, k: COL.clusters, steps: COL.steps })}</p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {COL_MODES.map((m, i) => (
                <button key={m} aria-pressed={tour === i} onClick={() => go(i)} title={t[`mode.${m}`]}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: COL_MODES.length, name: t[`mode.${m}`] })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === COL_MODES.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(COL_MODES.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`mode.${COL_MODES[tour]}`]}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 10 }}>
        <span>{t["objective"]}</span>
        <span className="seg" role="group" aria-label={t["objective"]}>
          {COL_MODES.map((m) => (
            <button key={m} aria-pressed={mode === m} onClick={() => { setMode(m); setTour(null); setFrame(LAST); setPlaying(false); }}>{t[`mode.${m}`]}</button>
          ))}
        </span>
      </div>
      <div className="controls">
        <span>{t["seed"]}</span>
        <span className="seg" role="group" aria-label={t["seed"]}>
          {COL_SEEDS.map((s) => <button key={s} aria-pressed={seed === s} onClick={() => { setSeed(s); setFrame(LAST); }}>{s}</button>)}
        </span>
        <button className="btn" style={{ padding: "2px 12px" }} onClick={() => { if (reduce) { setFrame(LAST); return; } if (frame >= LAST) setFrame(0); setPlaying((p) => !p); }}>
          {playing ? t["pause"] : t["play"]}
        </button>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["step"]}</span>
          <strong style={{ minWidth: 30, flex: "none", fontVariantNumeric: "tabular-nums" }}>{snap.step}</strong>
          <input style={{ flex: 1, minWidth: 0, maxWidth: 320 }} type="range" min={0} max={LAST} step={1} value={frame}
            onChange={(e) => { setFrame(+e.target.value); setPlaying(false); }} aria-label={t["step_aria"]} />
        </label>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 18, alignItems: "flex-start" }}>
        <div style={{ flex: "none", maxWidth: "100%" }}>
          <svg viewBox={`0 0 ${side} ${side}`} width={side} height={side} style={{ display: "block", maxWidth: "100%", borderRadius: 8, border: "1px solid var(--border)", background: "var(--surface)" }}
            role="img" aria-label={fmt(t["scatter.aria"], { step: snap.step, std: f2(snap.std), rank: f2(snap.rank) })}>
            <line x1={sx(-lim)} x2={sx(lim)} y1={sy(0)} y2={sy(0)} stroke="var(--border)" />
            <line x1={sx(0)} x2={sx(0)} y1={sy(-lim)} y2={sy(lim)} stroke="var(--border)" />
            {[-1, 1].map((v) => (
              <g key={v}>
                <circle cx={sx(0)} cy={sy(0)} r={Math.abs(sx(v) - sx(0))} fill="none" stroke="var(--border)" strokeDasharray="2 3" />
              </g>
            ))}
            {pts.map(([x, y], i) => <Mark key={i} x={sx(x)} y={sy(y)} c={LABELS[i]} />)}
          </svg>
          <p style={{ fontSize: 12, color: "var(--muted)", margin: "4px 0 0", maxWidth: side }}>{fmt(t["scatter.note"], { s1: nf.pct(shares[0]), s2: nf.pct(shares[1]) })}</p>
        </div>
        <div style={{ flex: "1 1 260px", minWidth: 0 }}>
          <div className="stat-row" style={{ marginTop: 0 }}>
            <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}><div className="k">{t["stat.std"]}</div><div className="v">{f2(snap.std)}</div></div>
            <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}><div className="k">{fmt(t["stat.rank"], { d: COL.d })}</div><div className="v">{f2(snap.rank)}</div></div>
          </div>
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "10px 0 2px" }}>{t["chart.std"]}</p>
          {chart("std", 0, stdMax, [0, 1], 1)}
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "8px 0 2px" }}>{fmt(t["chart.rank"], { d: COL.d })}</p>
          {chart("rank", 1, COL.d, [1, 2, 3, 4])}
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
            <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--accent)" strokeWidth={2.2} /></svg> {t["legend.this"]}</span>
            <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--muted)" opacity={0.5} /></svg> {t["legend.others"]}</span>
            <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--warn)" strokeDasharray="4 3" /></svg> {t["legend.gamma"]}</span>
          </div>
        </div>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 8 }}>
        {Array.from({ length: COL.clusters }, (_, c) => (
          <span key={c} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={12} height={12} aria-hidden="true"><Mark x={6} y={6} c={c} /></svg>{fmt(t["legend.cluster"], { c: c + 1 })}
          </span>
        ))}
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

/** One point; colour and shape both show its cluster. */
function Mark({ x, y, c }: { x: number; y: number; c: number }) {
  const s = 4, fill = clusterFill(c), st = { stroke: "var(--text)", strokeWidth: 0.7, strokeOpacity: 0.7 };
  if (c === 0) return <circle cx={x} cy={y} r={s} fill={fill} {...st} />;
  if (c === 1) return <rect x={x - s * 0.85} y={y - s * 0.85} width={s * 1.7} height={s * 1.7} fill={fill} {...st} />;
  if (c === 2) return <path d={`M${x},${y - s * 1.1} L${x + s},${y + s * 0.75} L${x - s},${y + s * 0.75} Z`} fill={fill} {...st} />;
  return <path d={`M${x},${y - s * 1.15} L${x + s * 1.05},${y} L${x},${y + s * 1.15} L${x - s * 1.05},${y} Z`} fill={fill} {...st} />;
}
