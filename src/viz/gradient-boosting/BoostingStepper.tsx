import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  CLS1_SEED, CLS1_TEST, CLS1_TRAIN, CLS_LAMBDA, DEPTHS, LRS, MAX_TREES, REG_NOISE, REG_SEED, REG_TEST, REG_TRAIN, type Mode,
  type RNode, boost, clsTruth, lossCurve, make1D, predictReg, regTruth, residuals, scoreAt, sigmoid,
} from "./logic";

const W = 340, ml = 34, mr = 8, mt = 8, PW = W - ml - mr;
const H1 = 160, H2 = 110, H3 = 120;
const NG = 241;
const GRID = Array.from({ length: NG }, (_, i) => i / (NG - 1));

const f3 = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));

/** Step function of a 1D tree over [0, 1] as an SVG path. */
function stepPath(t: RNode, sx: (x: number) => number, sy: (y: number) => number, scale = 1): string {
  return "M" + GRID.map((x) => `${sx(x).toFixed(1)},${sy(scale * predictReg(t, x)).toFixed(1)}`).join("L");
}

/** t = strings from src/i18n/viz/gradient-boosting.yaml under "boost." */
export default function BoostingStepper({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [mode, setMode] = useState<Mode>("reg");
  const [li, setLi] = useState(2); // η = 0.3
  const [depth, setDepth] = useState(2);
  const [m, setM] = useState(1);
  const [playing, setPlaying] = useState(false);
  const lr = LRS[li];

  // ?step=N deep-links the number of trees; ?mode=cls, ?lr=0.1, ?depth=1 set the other controls.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const n = Number(q.get("step"));
    if (q.has("step") && Number.isInteger(n) && n >= 0 && n <= MAX_TREES) setM(n);
    if (q.get("mode") === "cls") setMode("cls");
    const l = LRS.indexOf(Number(q.get("lr")));
    if (l >= 0) setLi(l);
    const d = Number(q.get("depth"));
    if (DEPTHS.includes(d)) setDepth(d);
  }, []);

  const tr = useMemo(() => make1D(mode, mode === "reg" ? REG_SEED : CLS1_SEED, mode === "reg" ? REG_TRAIN : CLS1_TRAIN), [mode]);
  const te = useMemo(() => make1D(mode, (mode === "reg" ? REG_SEED : CLS1_SEED) + 100, mode === "reg" ? REG_TEST : CLS1_TEST), [mode]);
  const run = useMemo(() => boost(tr.x, tr.y, MAX_TREES, lr, depth, mode), [tr, lr, depth, mode]);
  const curve = useMemo(() => lossCurve(run, tr, te), [run, tr, te]);

  useEffect(() => {
    if (!playing) return;
    if (m >= MAX_TREES) { setPlaying(false); return; }
    const id = setTimeout(() => setM((v) => Math.min(MAX_TREES, v + 1)), reduce ? 500 : 220);
    return () => clearTimeout(id);
  }, [playing, m, reduce]);

  const F = tr.x.map((x) => scoreAt(run, m, x));
  const r = residuals(tr.y, F, mode);
  const next = m < MAX_TREES ? run.fitTrees[m] : null; // the tree that fits these residuals
  const best = curve.reduce((a, b) => (b.test < a.test ? b : a));
  const cls = mode === "cls";
  const out = (f: number) => (cls ? sigmoid(f) : f);

  // ---- panel 1: data and current model
  const [Y_LO, Y_HI] = cls ? [-0.08, 1.08] : [-1.6, 2.1];
  const sx = (x: number) => ml + x * PW;
  const sy1 = (y: number) => mt + ((Y_HI - Math.max(Y_LO, Math.min(Y_HI, y))) / (Y_HI - Y_LO)) * H1;
  const truth = "M" + GRID.map((x) => `${sx(x).toFixed(1)},${sy1(cls ? clsTruth(x) : regTruth(x)).toFixed(1)}`).join("L");
  const model = "M" + GRID.map((x) => `${sx(x).toFixed(1)},${sy1(out(scoreAt(run, m, x))).toFixed(1)}`).join("L");

  // ---- panel 2: residuals and the next tree
  const rMax = Math.max(cls ? 0.3 : 0.4, ...r.map(Math.abs)) * 1.1;
  const sy2 = (y: number) => mt + ((rMax - Math.max(-rMax, Math.min(rMax, y))) / (2 * rMax)) * H2;

  // ---- panel 3: loss vs trees
  const top = Math.min(Math.max(...curve.map((c) => Math.max(c.train, c.test))), 1.25 * Math.max(curve[0].train, curve[0].test));
  const lx = (k: number) => ml + (k / MAX_TREES) * PW;
  const ly = (v: number) => mt + ((top - Math.min(top, v)) / top) * H3;
  const lpath = (k: "train" | "test") => "M" + curve.map((c) => `${lx(c.m).toFixed(1)},${ly(c[k]).toFixed(1)}`).join("L");

  const go = (n: number) => { setPlaying(false); setM(Math.max(0, Math.min(MAX_TREES, n))); };
  const lossName = t[`loss.${mode}`];
  const stat = (key: string, v: string) => (
    <div className="stat" style={{ flex: "1 1 92px" }}><div className="k">{fmt(t[`stat.${key}`], { loss: lossName })}</div><div className="v">{v}</div></div>
  );
  const sw = (color: string, dash?: string, w = 2.5) => (
    <svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true">
      <line x1={0} x2={22} y1={4} y2={4} stroke={color} strokeWidth={w} strokeDasharray={dash} />
    </svg>
  );
  const pathStyle = reduce ? undefined : { transition: "d 0.25s ease" };

  const say = m === 0
    ? fmt(t[`say.start.${mode}`], { f0: f3(run.f0), p: f3(sigmoid(run.f0)) })
    : fmt(t[`say.step.${mode}`], {
      m, k: m + 1, lr, leaves: countLeaves(run.trees[m - 1]),
      move: f3(lr * Math.max(...tr.x.map((x) => Math.abs(predictReg(run.trees[m - 1], x))))),
      loss: f3(curve[m].train), prev: f3(curve[m - 1].train),
    });

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t[`sub.${mode}`], { n: tr.x.length, m: te.x.length, s: REG_NOISE, lam: CLS_LAMBDA })}</p>

      <div className="controls">
        <span>{t["mode"]}</span>
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          {(["reg", "cls"] as const).map((x) => <button key={x} aria-pressed={x === mode} onClick={() => setMode(x)}>{t[`mode.${x}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        <span>{t["lr"]}</span>
        <span className="seg" role="group" aria-label={t["lr_aria"]}>
          {LRS.map((v, i) => <button key={v} aria-pressed={i === li} onClick={() => setLi(i)}>{v}</button>)}
        </span>
        <span>{t["depth"]}</span>
        <span className="seg" role="group" aria-label={t["depth_aria"]}>
          {DEPTHS.map((d) => <button key={d} aria-pressed={d === depth} onClick={() => setDepth(d)}>{d}</button>)}
        </span>
      </div>
      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
        <span style={{ flex: "none", minWidth: 92 }}>{t["trees"]}</span>
        <strong style={{ width: 36, flex: "none", fontVariantNumeric: "tabular-nums" }}>{m}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={0} max={MAX_TREES} step={1} value={m}
          onChange={(e) => go(+e.target.value)} aria-label={t["trees_aria"]} />
      </label>
      <div className="controls">
        <button className="btn" onClick={() => go(m - 1)} disabled={m === 0}>{t["prev"]}</button>
        <button className="btn" onClick={() => go(m + 1)} disabled={m === MAX_TREES}>{t["next"]}</button>
        <button className="btn" onClick={() => go(m + 10)} disabled={m === MAX_TREES}>{t["next10"]}</button>
        <button className="btn" onClick={() => setPlaying((p) => !p)}>{playing ? t["pause"] : t["play"]}</button>
        <button className="btn" onClick={() => go(0)}>{t["reset"]}</button>
      </div>
      <p aria-live="polite" style={{ margin: "6px 0 10px", fontSize: 14 }}>{say}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 14 }}>
        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t[`p1.title.${mode}`], { m })}</figcaption>
          <svg viewBox={`0 0 ${W} ${mt + H1 + 20}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["p1.aria"], { m, loss: lossName, train: f3(curve[m].train), test: f3(curve[m].test) })}>
            <rect x={ml} y={mt} width={PW} height={H1} fill="none" stroke="var(--border)" />
            {(cls ? [0, 0.5, 1] : [-1, 0, 1, 2]).map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={sy1(v)} y2={sy1(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={sy1(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            {[0, 0.5, 1].map((v) => <text key={v} x={sx(v)} y={mt + H1 + 12} textAnchor="middle" fill="var(--muted)">{v}</text>)}
            {tr.x.map((x, i) => (
              <line key={i} x1={sx(x)} x2={sx(x)} y1={sy1(tr.y[i])} y2={sy1(out(F[i]))} stroke="var(--warn)" strokeWidth={1.2} opacity={0.85} />
            ))}
            <path d={truth} fill="none" stroke="var(--text)" strokeWidth={1.4} strokeDasharray="5 4" />
            <path d={model} fill="none" stroke="var(--accent)" strokeWidth={2.4} style={pathStyle} />
            {tr.x.map((x, i) => (
              <circle key={i} cx={sx(x)} cy={sy1(tr.y[i])} r={2.7} fill="var(--surface)" stroke="var(--text)" strokeWidth={1.2} />
            ))}
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span>{sw("var(--text)", "5 4", 1.6)}{t[`legend.truth.${mode}`]}</span>
            <span>{sw("var(--accent)")}{t[`legend.model.${mode}`]}</span>
            <span>{sw("var(--warn)", undefined, 1.4)}{t["legend.resid"]}</span>
          </div>
        </figure>

        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t[`p2.title.${mode}`], { k: m + 1 })}</figcaption>
          <svg viewBox={`0 0 ${W} ${mt + H2 + 20}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["p2.aria"], { k: m + 1 })}>
            <rect x={ml} y={mt} width={PW} height={H2} fill="none" stroke="var(--border)" />
            <line x1={ml} x2={ml + PW} y1={sy2(0)} y2={sy2(0)} stroke="var(--muted)" strokeWidth={1} />
            <text x={ml - 4} y={sy2(0) + 3} textAnchor="end" fill="var(--muted)">0</text>
            {[rMax / 1.1, -rMax / 1.1].map((v) => (
              <text key={v} x={ml - 4} y={sy2(v) + 3} textAnchor="end" fill="var(--muted)">{v.toFixed(2)}</text>
            ))}
            {[0, 0.5, 1].map((v) => <text key={v} x={sx(v)} y={mt + H2 + 12} textAnchor="middle" fill="var(--muted)">{v}</text>)}
            {tr.x.map((x, i) => (
              <line key={i} x1={sx(x)} x2={sx(x)} y1={sy2(0)} y2={sy2(r[i])} stroke="var(--warn)" strokeWidth={1.2} opacity={0.6} />
            ))}
            {tr.x.map((x, i) => <circle key={i} cx={sx(x)} cy={sy2(r[i])} r={2.4} fill="var(--warn)" />)}
            {next && <path d={stepPath(next, sx, sy2)} fill="none" stroke="var(--text)" strokeWidth={2.2} style={pathStyle} />}
            {next && !cls && <path d={stepPath(next, sx, sy2, lr)} fill="none" stroke="var(--text)" strokeWidth={1.3} strokeDasharray="4 3" style={pathStyle} />}
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={5} cy={5} r={3} fill="var(--warn)" /></svg>{t[`legend.r.${mode}`]}</span>
            <span>{sw("var(--text)")}{t["legend.next"]}</span>
            {!cls && <span>{sw("var(--text)", "4 3", 1.3)}{fmt(t["legend.scaled"], { lr })}</span>}
          </div>
        </figure>
      </div>

      <figure style={{ margin: "12px 0 0", maxWidth: 440 }}>
        <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t["p3.title"], { loss: lossName })}</figcaption>
        <svg viewBox={`0 0 ${W} ${mt + H3 + 26}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
          aria-label={fmt(t["p3.aria"], { loss: lossName, best: best.m, e: f3(best.test) })}>
          <rect x={ml} y={mt} width={PW} height={H3} fill="none" stroke="var(--border)" />
          {[0, 0.25, 0.5, 0.75, 1].map((f) => (
            <g key={f}>
              <line x1={ml} x2={ml + PW} y1={ly(f * top)} y2={ly(f * top)} stroke="var(--border)" strokeDasharray="2 4" />
              <text x={ml - 4} y={ly(f * top) + 3} textAnchor="end" fill="var(--muted)">{(f * top).toFixed(2)}</text>
            </g>
          ))}
          {[0, 50, 100, 150, 200].map((v) => <text key={v} x={lx(v)} y={mt + H3 + 12} textAnchor="middle" fill="var(--muted)">{v}</text>)}
          <text x={ml + PW / 2} y={mt + H3 + 23} textAnchor="middle" fill="var(--muted)">{t["p3.x"]}</text>
          <line x1={lx(m)} x2={lx(m)} y1={mt} y2={mt + H3} stroke="var(--text)" opacity={0.35} />
          <path d={lpath("train")} fill="none" stroke="var(--neg)" strokeWidth={2} />
          <path d={lpath("test")} fill="none" stroke="var(--pos)" strokeWidth={2.4} />
          <circle cx={lx(best.m)} cy={ly(best.test)} r={4} fill="var(--pos)" />
          <circle cx={lx(m)} cy={ly(curve[m].test)} r={3.5} fill="var(--surface)" stroke="var(--pos)" strokeWidth={2} />
          <circle cx={lx(m)} cy={ly(curve[m].train)} r={3.5} fill="var(--surface)" stroke="var(--neg)" strokeWidth={2} />
        </svg>
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
          <span>{sw("var(--neg)")}{t["legend.train"]}</span>
          <span>{sw("var(--pos)")}{t["legend.test"]}</span>
          <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={5} cy={5} r={4} fill="var(--pos)" /></svg>{t["legend.best"]}</span>
        </div>
      </figure>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {stat("trees", String(m))}
        {stat("train", f3(curve[m].train))}
        {stat("test", f3(curve[m].test))}
        {stat("best", `${f3(best.test)} @ ${best.m}`)}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t[`note.${mode}`]}</p>
    </div>
  );
}

function countLeaves(t: RNode): number {
  return t.thr === undefined ? 1 : countLeaves(t.left!) + countLeaves(t.right!);
}
