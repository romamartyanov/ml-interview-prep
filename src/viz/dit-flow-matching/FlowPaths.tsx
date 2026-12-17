import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { MODES, REF_STEPS, curvature, dataMean, dist, euler, noiseSamples, reflowLine, rk4, type PathKind, type Vec } from "./logic";

const N_SAMPLES = 18;
const R = 3; // the plot shows [−R, R] on both axes
const QUICK = [1, 2, 4, 8, 50];
const STARTS = noiseSamples(N_SAMPLES, 11);

const sx = (v: number) => v;
const sy = (v: number) => -v; // y up
const line = (pts: Vec[]) => pts.map((p) => `${sx(p[0]).toFixed(3)},${sy(p[1]).toFixed(3)}`).join(" ");

type Panel = { ref: Vec[][]; eul: Vec[][]; err: number; bend: number };

function Plot({ p, title, aria, anim, showRef }: { p: Panel; title: string; aria: string; anim: boolean; showRef: boolean }) {
  const mean = dataMean();
  const tr = anim ? "opacity .25s" : undefined;
  return (
    <figure style={{ margin: 0, flex: "1 1 260px", minWidth: 0, maxWidth: 420 }}>
      <figcaption style={{ fontSize: 13.5, fontWeight: 600, marginBottom: 4 }}>{title}</figcaption>
      <svg viewBox={`${-R} ${-R} ${2 * R} ${2 * R}`} width="100%" role="img" aria-label={aria}
        style={{ display: "block", background: "var(--surface-2)", borderRadius: 8 }}>
        {/* axes */}
        <line x1={-R} y1={0} x2={R} y2={0} style={{ stroke: "var(--border)", strokeWidth: 0.015 }} />
        <line x1={0} y1={-R} x2={0} y2={R} style={{ stroke: "var(--border)", strokeWidth: 0.015 }} />
        {/* data blobs: ±2 standard deviations */}
        {MODES.map((m, k) => (
          <circle key={k} cx={sx(m.mu[0])} cy={sy(m.mu[1])} r={2 * m.s}
            style={{ fill: "color-mix(in oklab, var(--ok) 28%, transparent)", stroke: "var(--ok)", strokeWidth: 0.02 }} />
        ))}
        {/* data mean: where one Euler step of the first flow sends every sample */}
        <g style={{ stroke: "var(--muted)", strokeWidth: 0.03 }}>
          <line x1={mean[0] - 0.08} y1={sy(mean[1]) - 0.08} x2={mean[0] + 0.08} y2={sy(mean[1]) + 0.08} />
          <line x1={mean[0] - 0.08} y1={sy(mean[1]) + 0.08} x2={mean[0] + 0.08} y2={sy(mean[1]) - 0.08} />
        </g>
        {/* exact trajectories */}
        {showRef && p.ref.map((r, i) => (
          <polyline key={`r${i}`} points={line(r.filter((_, j) => j % 8 === 0 || j === r.length - 1))} fill="none"
            style={{ stroke: "var(--muted)", strokeWidth: 0.025, opacity: 0.7 }} />
        ))}
        {/* Euler trajectories */}
        {p.eul.map((e, i) => (
          <g key={`e${i}`} style={{ transition: tr }}>
            <polyline points={line(e)} fill="none" style={{ stroke: "var(--accent)", strokeWidth: 0.035, strokeLinejoin: "round" }} />
            {e.length <= 12 && e.slice(1, -1).map((q, j) => (
              <circle key={j} cx={sx(q[0])} cy={sy(q[1])} r={0.035} style={{ fill: "var(--accent)" }} />
            ))}
          </g>
        ))}
        {/* start (noise) and end points */}
        {p.eul.map((e, i) => (
          <g key={`p${i}`}>
            <circle cx={sx(e[0][0])} cy={sy(e[0][1])} r={0.06} style={{ fill: "var(--surface)", stroke: "var(--muted)", strokeWidth: 0.025 }} />
            <circle cx={sx(e[e.length - 1][0])} cy={sy(e[e.length - 1][1])} r={0.075} style={{ fill: "var(--accent)", stroke: "var(--surface)", strokeWidth: 0.02 }} />
          </g>
        ))}
      </svg>
    </figure>
  );
}

/** t = strings from src/i18n/viz/dit-flow-matching.yaml under "paths." */
export default function FlowPaths({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [n, setN] = useState(4);
  const [sched, setSched] = useState<Exclude<PathKind, "rf">>("ddpm");
  const [reflow, setReflow] = useState(false);
  const [showRef, setShowRef] = useState(true);
  const [anim, setAnim] = useState(false);

  // ?step=N sets the number of Euler steps (1–50), e.g. for screenshots.
  useEffect(() => {
    const k = Number(new URLSearchParams(location.search).get("step"));
    if (k >= 1 && k <= 50) setN(Math.round(k));
  }, []);

  const refs = useMemo(() => ({
    rf: STARTS.map((x) => rk4(x, REF_STEPS, "rf")),
    ddpm: STARTS.map((x) => rk4(x, REF_STEPS, "ddpm")),
    cos: STARTS.map((x) => rk4(x, REF_STEPS, "cos")),
  }), []);

  const panel = (kind: PathKind): Panel => {
    const ref = refs[kind];
    const eul = STARTS.map((x) => euler(x, n, kind));
    const err = eul.reduce((s, e, i) => s + dist(e[n], ref[i][REF_STEPS]), 0) / N_SAMPLES;
    const bend = ref.reduce((s, r) => s + curvature(r), 0) / N_SAMPLES;
    return { ref, eul, err, bend };
  };
  const left = useMemo(() => panel(sched), [n, sched, refs]); // eslint-disable-line react-hooks/exhaustive-deps
  const right = useMemo<Panel>(() => {
    if (!reflow) return panel("rf");
    const ref = refs.rf.map((r) => reflowLine(r[0], r[REF_STEPS], 1));
    return { ref, eul: refs.rf.map((r) => reflowLine(r[0], r[REF_STEPS], n)), err: 0, bend: 1 };
  }, [n, reflow, refs]); // eslint-disable-line react-hooks/exhaustive-deps

  const change = (f: () => void) => { setAnim(!reduce); f(); };
  const errTxt = (e: number) => (e < 0.0005 ? "0" : e.toFixed(e < 0.1 ? 3 : 2));
  const say = n === 1 ? t["say.one"] : n === 2 ? t["say.two"] : n <= 4 ? t["say.few"] : n <= 12 ? t["say.mid"] : t["say.many"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", margin: "10px 0 4px", fontSize: 14 }}>
        <span style={{ flex: "none" }}>{t["steps"]}</span>
        <strong style={{ width: 28, flex: "none", fontVariantNumeric: "tabular-nums" }}>{n}</strong>
        <input style={{ flex: "1 1 160px", minWidth: 0 }} type="range" min={1} max={50} step={1} value={n}
          onChange={(e) => change(() => setN(+e.target.value))} aria-label={t["steps_aria"]} />
        <span className="seg" role="group" aria-label={t["quick_aria"]}>
          {QUICK.map((q) => <button key={q} aria-pressed={n === q} onClick={() => change(() => setN(q))}>{q}</button>)}
        </span>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["sched_aria"]}>
          {(["ddpm", "cos"] as const).map((k) => <button key={k} aria-pressed={sched === k} onClick={() => change(() => setSched(k))}>{t[`sched.${k}`]}</button>)}
        </span>
        <span className="seg" role="group" aria-label={t["rf_aria"]}>
          <button aria-pressed={!reflow} onClick={() => change(() => setReflow(false))}>{t["rf.first"]}</button>
          <button aria-pressed={reflow} onClick={() => change(() => setReflow(true))}>{t["rf.reflow"]}</button>
        </span>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13.5 }}>
          <input type="checkbox" checked={showRef} onChange={(e) => setShowRef(e.target.checked)} />{t["show_ref"]}
        </label>
      </div>

      <p style={{ margin: "6px 0 10px", minHeight: "2.6em", fontSize: 14 }} aria-live="polite">{fmt(say, { n })}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16 }}>
        <div style={{ flex: "1 1 260px", minWidth: 0, maxWidth: 420 }}>
          <Plot p={left} anim={anim} showRef={showRef} title={t[`left.${sched}`]} aria={fmt(t["plot_aria"], { title: t[`left.${sched}`], n })} />
          <div className="stat-row" style={{ marginTop: 8 }}>
            <div className="stat"><div className="k">{t["stat.err"]}</div><div className="v">{errTxt(left.err)}</div></div>
            <div className="stat"><div className="k">{t["stat.bend"]}</div><div className="v">{left.bend.toFixed(2)}</div></div>
          </div>
        </div>
        <div style={{ flex: "1 1 260px", minWidth: 0, maxWidth: 420 }}>
          <Plot p={right} anim={anim} showRef={showRef} title={t[reflow ? "right.reflow" : "right.rf"]} aria={fmt(t["plot_aria"], { title: t[reflow ? "right.reflow" : "right.rf"], n })} />
          <div className="stat-row" style={{ marginTop: 8 }}>
            <div className="stat"><div className="k">{t["stat.err"]}</div><div className="v">{errTxt(right.err)}</div></div>
            <div className="stat"><div className="k">{t["stat.bend"]}</div><div className="v">{right.bend.toFixed(2)}</div></div>
          </div>
        </div>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", marginTop: 10 }}>
        <span><svg width="14" height="10" style={{ verticalAlign: "middle", marginRight: 5 }}><circle cx="7" cy="5" r="4" style={{ fill: "var(--surface)", stroke: "var(--muted)" }} /></svg>{t["legend.noise"]}</span>
        <span><svg width="14" height="10" style={{ verticalAlign: "middle", marginRight: 5 }}><circle cx="7" cy="5" r="4" style={{ fill: "var(--accent)" }} /></svg>{t["legend.end"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 3, background: "var(--accent)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.euler"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 2, background: "var(--muted)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.exact"]}</span>
        <span><span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 6, border: "1px solid var(--ok)", background: "color-mix(in oklab, var(--ok) 28%, transparent)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.data"]}</span>
        <span>× {t["legend.mean"]}</span>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t["note"]}</p>
    </div>
  );
}
