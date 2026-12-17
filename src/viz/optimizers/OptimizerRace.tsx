import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { OPTS, SURFACE, SURFACES, contour, run, type OptId, type SurfaceId } from "./logic";

const STEPS = 400;
const MULTS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5];
const COLOR: Record<OptId, string> = {
  sgd: "var(--bad)", momentum: "var(--warn)", rmsprop: "var(--ok)", adam: "var(--accent)", adamw: "var(--lead)",
};
const W = 360, H = 250, ml = 6, mr = 6, mt = 6, mb = 6;
const PW = W - ml - mr, PH = H - mt - mb;

const lrText = (v: number) => (v >= 0.01 ? v.toFixed(v >= 0.1 ? 2 : 3) : v.toExponential(1));
const gapText = (v: number) => (v < 1e-9 ? "< 1e-9" : v >= 0.01 ? v.toFixed(3) : v.toExponential(1));

/** t = strings from src/i18n/viz/optimizers.yaml under "race." */
export default function OptimizerRace({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [sid, setSid] = useState<SurfaceId>("ravine");
  const [mi, setMi] = useState(5);
  const [on, setOn] = useState<Record<OptId, boolean>>({ sgd: true, momentum: true, rmsprop: true, adam: true, adamw: true });
  const [k, setK] = useState(STEPS);
  const [playing, setPlaying] = useState(false);
  const sf = SURFACE[sid], mult = MULTS[mi];

  // ?step=N shows the first N steps, e.g. for screenshots
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 0 && new URLSearchParams(location.search).has("step")) setK(Math.min(STEPS, Math.round(n)));
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (k >= STEPS) { setPlaying(false); return; }
    const id = setTimeout(() => setK(Math.min(STEPS, k + 3)), 30);
    return () => clearTimeout(id);
  }, [playing, k]);

  const sx = (x: number) => ml + ((x - sf.xr[0]) / (sf.xr[1] - sf.xr[0])) * PW;
  const sy = (y: number) => mt + PH - ((y - sf.yr[0]) / (sf.yr[1] - sf.yr[0])) * PH;

  const contours = useMemo(() => sf.levels.map((lv) =>
    contour(sf.f, sf.xr, sf.yr, 72, 52, sf.fmin + lv)
      .map(([a, b, c, d]) => `M${sx(a).toFixed(1)},${sy(b).toFixed(1)}L${sx(c).toFixed(1)},${sy(d).toFixed(1)}`).join("")),
  // eslint-disable-next-line react-hooks/exhaustive-deps
  [sid]);

  const runs = useMemo(() => {
    const out = {} as Record<OptId, ReturnType<typeof run> & { lr: number }>;
    for (const o of OPTS) { const lr = sf.base[o] * mult; out[o] = { ...run(sf, o, lr, STEPS), lr }; }
    return out;
  }, [sf, mult]);

  const play = () => {
    if (reduce) { setK(STEPS); return; }
    if (k >= STEPS) setK(0);
    setPlaying(!playing);
  };

  const status = (o: OptId) => {
    const r = runs[o];
    if (r.reachedAt !== null && r.reachedAt <= k) return { text: fmt(t["st.reached"], { n: r.reachedAt }), color: "var(--ok)" };
    if (r.divergedAt !== null && r.divergedAt <= k) return { text: fmt(t["st.diverged"], { n: r.divergedAt }), color: "var(--bad)" };
    return { text: k >= STEPS ? fmt(t["st.no"], { n: STEPS }) : t["st.notyet"], color: "var(--muted)" };
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <div className="seg" role="group" aria-label={t["surface_aria"]}>
          {SURFACES.map((s) => (
            <button key={s} aria-pressed={s === sid} onClick={() => { setSid(s); setPlaying(false); }}>{t[`surface.${s}`]}</button>
          ))}
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          {t["lr"]} <strong style={{ minWidth: 40, fontVariantNumeric: "tabular-nums" }}>×{mult}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={MULTS.length - 1} step={1} value={mi} onChange={(e) => setMi(+e.target.value)} aria-label={t["lr_aria"]} />
        </label>
      </div>
      <div className="controls" role="group" aria-label={t["opts_aria"]}>
        {OPTS.map((o) => (
          <button key={o} className="btn" aria-pressed={on[o]} onClick={() => setOn({ ...on, [o]: !on[o] })}
            style={{ opacity: on[o] ? 1 : 0.5, display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ display: "inline-block", width: 14, height: 4, borderRadius: 2, background: COLOR[o] }} />
            {t[`opt.${o}`]}
          </button>
        ))}
      </div>
      <div className="controls">
        <button className="btn primary" onClick={play}>{playing ? t["pause"] : k >= STEPS ? t["replay"] : t["play"]}</button>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px" }}>
          <span style={{ fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>{fmt(t["step_of"], { i: k, n: STEPS })}</span>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={STEPS} step={1} value={k} onChange={(e) => { setPlaying(false); setK(+e.target.value); }} aria-label={t["step_aria"]} />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 620, fontSize: 12 }} role="img" aria-label={fmt(t["chart_aria"], { surface: t[`surface.${sid}`] })}>
        <defs><clipPath id="opt-race-clip"><rect x={ml} y={mt} width={PW} height={PH} /></clipPath></defs>
        <rect x={ml} y={mt} width={PW} height={PH} fill="var(--surface-2)" stroke="var(--border)" />
        <g clipPath="url(#opt-race-clip)">
          {contours.map((d, i) => (
            <path key={i} d={d} fill="none" stroke="var(--muted)" strokeWidth={0.8} opacity={0.25 + (0.35 * (contours.length - i)) / contours.length} />
          ))}
          {sf.minima.map(([x, y], i) => (
            <g key={i} stroke="var(--text)" strokeWidth={1.6}>
              <line x1={sx(x) - 5} x2={sx(x) + 5} y1={sy(y) - 5} y2={sy(y) + 5} />
              <line x1={sx(x) - 5} x2={sx(x) + 5} y1={sy(y) + 5} y2={sy(y) - 5} />
            </g>
          ))}
          {OPTS.filter((o) => on[o]).map((o) => {
            const r = runs[o];
            const pts = r.path.slice(0, k + 1);
            const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");
            const [ex, ey] = pts[pts.length - 1];
            const dead = r.divergedAt !== null && r.divergedAt <= k;
            return (
              <g key={o}>
                <path d={d} fill="none" stroke={COLOR[o]} strokeWidth={1.8} strokeLinejoin="round" opacity={0.9} />
                {dead
                  ? <text x={Math.min(W - mr - 8, Math.max(ml + 8, sx(ex)))} y={Math.min(H - mb - 4, Math.max(mt + 12, sy(ey)))} fill={COLOR[o]} fontSize={16} fontWeight={700} textAnchor="middle">✕</text>
                  : <circle cx={sx(ex)} cy={sy(ey)} r={4} fill={COLOR[o]} stroke="var(--surface)" strokeWidth={1.2} />}
              </g>
            );
          })}
          <circle cx={sx(sf.start[0])} cy={sy(sf.start[1])} r={5} fill="var(--surface)" stroke="var(--text)" strokeWidth={1.6} />
        </g>
      </svg>
      <p className="viz-sub" style={{ margin: "4px 0 10px", fontSize: 13 }}>{t["legend"]}</p>

      <div className="table-wrap">
        <table style={{ fontSize: 13.5 }}>
          <thead>
            <tr><th style={{ textAlign: "left" }}>{t["col.opt"]}</th><th style={{ textAlign: "right" }}>{t["col.lr"]}</th><th style={{ textAlign: "left" }}>{fmt(t["col.status"], { tol: sf.tol })}</th><th style={{ textAlign: "right" }}>{fmt(t["col.gap"], { i: k })}</th></tr>
          </thead>
          <tbody>
            {OPTS.map((o) => {
              const r = runs[o], st = status(o);
              const idx = Math.min(k, r.gap.length - 1);
              const dead = r.divergedAt !== null && r.divergedAt <= k;
              return (
                <tr key={o} style={{ opacity: on[o] ? 1 : 0.5 }}>
                  <td><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 5, background: COLOR[o], marginRight: 6, verticalAlign: "middle" }} />{t[`opt.${o}`]}</td>
                  <td style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{lrText(r.lr)}</td>
                  <td style={{ color: st.color, fontWeight: 600 }}>{st.text}</td>
                  <td style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{dead ? "∞" : gapText(r.gap[idx])}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t[`note.${sid}`]}</p>
    </div>
  );
}
