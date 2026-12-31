import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { KL_PRESETS, V, discGauss, fitKL, forwardKL, massWhereTeacherLow, mixture, moments, reverseKL, teacherMassCovered, type Fit } from "./logic";
import { numFmt } from "./format";
import { useWidth } from "./useWidth";

const PRESETS = Object.keys(KL_PRESETS);
interface Cfg { preset: string; mu: number; sigma: number }
const BASE: Cfg = { preset: "apart", mu: 30, sigma: 6 };
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "forward", cfg: BASE },
  { key: "reverse", cfg: { ...BASE, mu: 19, sigma: 2.5 } },
  { key: "close", cfg: { ...BASE, preset: "close", mu: 30, sigma: 5 } },
  { key: "three", cfg: { ...BASE, preset: "three", mu: 14, sigma: 2 } },
];
const fitCache = new Map<string, { p: number[]; fwd: Fit; rev: Fit }>();
function fitsFor(preset: string) {
  let f = fitCache.get(preset);
  if (!f) {
    const p = mixture(KL_PRESETS[preset]);
    f = { p, fwd: fitKL(p, "forward"), rev: fitKL(p, "reverse") };
    fitCache.set(preset, f);
  }
  return f;
}

/** The teacher mode whose centre is closest to mu (the mode a reverse-KL fit sits on). */
const nearestMode = (preset: string, mu: number) =>
  KL_PRESETS[preset].reduce((a, b) => (Math.abs(b.mu - mu) < Math.abs(a.mu - mu) ? b : a));

/** t = strings from src/i18n/viz/distillation.yaml under "kl." */
export default function KlFit({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const f1 = (v: number) => nf.fixed(v, 1), f2 = (v: number) => nf.fixed(v, 2), f3 = (v: number) => nf.fixed(v, 3), pc = (v: number) => nf.pct(v, 0);
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [ref, w] = useWidth<HTMLDivElement>(640);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const { p, fwd, rev } = useMemo(() => fitsFor(cfg.preset), [cfg.preset]);
  const qF = useMemo(() => discGauss(fwd.mu, fwd.sigma), [fwd]);
  const qR = useMemo(() => discGauss(rev.mu, rev.sigma), [rev]);
  const qU = useMemo(() => discGauss(cfg.mu, cfg.sigma), [cfg.mu, cfg.sigma]);
  const m = moments(p);
  const rows = [
    { k: "fwd", fit: fwd, q: qF, color: "var(--accent)", dash: undefined as string | undefined },
    { k: "rev", fit: rev, q: qR, color: "var(--pos)", dash: undefined as string | undefined },
    { k: "you", fit: { mu: cfg.mu, sigma: cfg.sigma, value: NaN }, q: qU, color: "var(--text)", dash: "4 3" },
  ].map((r) => ({
    ...r, F: forwardKL(p, r.q), R: reverseKL(p, r.q), valley: massWhereTeacherLow(p, r.q), cover: teacherMassCovered(p, r.fit),
  }));
  const [F, R, U] = rows;

  const caption = (() => {
    const base = {
      mean: f1(m.mean), std: f1(m.std),
      fmu: f1(F.fit.mu), fs: f1(F.fit.sigma), fF: f3(F.F), fR: f3(F.R), fv: pc(F.valley), fc: pc(F.cover),
      rmu: f1(R.fit.mu), rs: f1(R.fit.sigma), rF: f2(R.F), rR: f3(R.R), rv: pc(R.valley), rc: pc(R.cover), rw: f2(nearestMode(cfg.preset, R.fit.mu).w),
      umu: f1(cfg.mu), us: f1(cfg.sigma), uF: f3(U.F), uR: f3(U.R), uv: pc(U.valley), uc: pc(U.cover),
    };
    return fmt(t[tour === null ? "cap.free" : `cap.${STEPS[tour].key}`], base);
  })();

  // geometry (1 SVG unit = 1 CSS px)
  const W = Math.max(300, w), padL = 34, padR = 8, top = 12, H = 190, bot = 28;
  const ymax = Math.max(...p, ...qF, ...qR, ...qU) * 1.08;
  const bw = (W - padL - padR) / V;
  const x = (i: number) => padL + (i + 0.5) * bw;
  const y = (v: number) => top + H * (1 - v / ymax);
  const line = (q: number[]) => q.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const ticks = [0, 0.05, 0.1, 0.15, 0.2, 0.25].filter((v) => v <= ymax);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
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

      <div className="controls" style={{ marginTop: 10 }}>
        <span>{t["teacher"]}</span>
        <span className="seg" role="group" aria-label={t["teacher"]}>
          {PRESETS.map((k) => <button key={k} aria-pressed={cfg.preset === k} onClick={() => set({ preset: k })}>{t[`preset.${k}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        {([["mu", 0, V - 1, 0.5], ["sigma", 0.5, 20, 0.5]] as const).map(([k, lo, hi, st]) => (
          <label key={k} style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
            <span style={{ flex: "none" }}>{t[`you.${k}`]}</span>
            <strong style={{ minWidth: 34, flex: "none", fontVariantNumeric: "tabular-nums" }}>{f1(cfg[k])}</strong>
            <input style={{ flex: 1, minWidth: 0, maxWidth: 320 }} type="range" min={lo} max={hi} step={st} value={cfg[k]}
              onChange={(e) => set({ [k]: +e.target.value })} aria-label={t[`you.${k}_aria`]} />
          </label>
        ))}
      </div>

      <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
        <svg viewBox={`0 0 ${W} ${top + H + bot}`} width={W} height={top + H + bot} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
          role="img" aria-label={fmt(t["aria"], { fmu: f1(fwd.mu), fs: f1(fwd.sigma), rmu: f1(rev.mu), rs: f1(rev.sigma) })}>
          {ticks.map((v) => (
            <g key={v}>
              <line x1={padL - 4} x2={W - padR} y1={y(v)} y2={y(v)} stroke="var(--border)" strokeDasharray={v === 0 ? undefined : "2 3"} />
              <text x={padL - 7} y={y(v) + 3.5} textAnchor="end" fill="var(--muted)">{nf.fixed(v, 2)}</text>
            </g>
          ))}
          {p.map((v, i) => (
            <rect key={i} x={padL + i * bw + 0.5} y={y(v)} width={Math.max(1, bw - 1)} height={Math.max(0, y(0) - y(v))} fill="var(--muted)" opacity={0.45}>
              <title>{fmt(t["tip"], { i, p: nf.fixed(v, 4), f: nf.fixed(qF[i], 4), r: nf.fixed(qR[i], 4), u: nf.fixed(qU[i], 4) })}</title>
            </rect>
          ))}
          {rows.map((r) => <path key={r.k} d={line(r.q)} fill="none" stroke={r.color} strokeWidth={r.k === "you" ? 1.6 : 2.4} strokeDasharray={r.dash} />)}
          {[0, 10, 20, 30, 40, 50, V - 1].map((i) => <text key={i} x={x(i)} y={top + H + 15} textAnchor="middle" fill="var(--muted)">{i}</text>)}
          <text x={W - padR} y={top + H + 26} textAnchor="end" fill="var(--muted)">{t["axis"]}</text>
        </svg>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
        <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--muted)" opacity={0.45} /></svg> {t["legend.teacher"]}</span>
        {rows.map((r) => (
          <span key={r.k}><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke={r.color} strokeWidth={2.2} strokeDasharray={r.dash} /></svg> {t[`legend.${r.k}`]}</span>
        ))}
      </div>

      <div style={{ overflowX: "auto", marginTop: 10 }}>
        <table style={{ fontSize: 13, borderCollapse: "collapse", minWidth: 0, width: "100%" }}>
          <thead>
            <tr>{["", "mu", "sigma", "F", "R", "valley"].map((h) => <th key={h} style={{ textAlign: h ? "right" : "left", padding: "3px 6px", fontWeight: 600 }}>{h ? t[`col.${h}`] : ""}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.k} style={{ borderTop: "1px solid var(--border)" }}>
                <td style={{ padding: "3px 6px", color: r.color === "var(--text)" ? undefined : r.color, fontWeight: 600 }}>{t[`row.${r.k}`]}</td>
                {[f1(r.fit.mu), f1(r.fit.sigma), f3(r.F), f3(r.R), `${pc(r.valley)}%`].map((v, j) => (
                  <td key={j} style={{ padding: "3px 6px", textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
