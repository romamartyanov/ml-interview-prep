import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { GRID, LAMBDAS, MAX_DEGREE, N_SETS, N_TRAIN, NOISE_SD, biasVariance, degreeCurve, makeSets, truth } from "./logic";

const FIRST_SEED = 7;
const SHOWN = 12; // how many of the fits to draw
const W = 340, ml = 34, mr = 10, mt = 8;
const PH = 180, H1 = mt + PH + 22;
const EH = 170, H2 = mt + EH + 30;
const PW = W - ml - mr;
const Y_LO = -2, Y_HI = 2;
const E_LO = 0.0005, E_HI = 500;

const lamLabel = (l: number) => (l === 0 ? "0" : l >= 1 ? String(l) : `1e${Math.round(Math.log10(l))}`);
const num = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(3));

/** t = strings from src/i18n/viz/classic-ml.yaml under "bv." */
export default function BiasVariance({ t }: { t: Record<string, string> }) {
  const [d, setD] = useState(3);
  const [li, setLi] = useState(0);
  const [seed, setSeed] = useState(FIRST_SEED);
  const lam = LAMBDAS[li];

  // ?degree=12&lambda=0.1 deep-links a state, e.g. for screenshots.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const dq = Number(q.get("degree")), lq = q.get("lambda");
    if (Number.isInteger(dq) && dq >= 0 && dq <= MAX_DEGREE && q.has("degree")) setD(dq);
    const idx = lq === null ? -1 : LAMBDAS.indexOf(Number(lq));
    if (idx >= 0) setLi(idx);
  }, []);

  const sets = useMemo(() => makeSets(seed), [seed]);
  const bv = useMemo(() => biasVariance(sets, d, lam), [sets, d, lam]);
  const curve = useMemo(() => degreeCurve(sets, lam), [sets, lam]);

  // --- chart 1: fits
  const sx = (x: number) => ml + x * PW;
  const sy = (y: number) => mt + ((Y_HI - Math.max(Y_LO - 1, Math.min(Y_HI + 1, y))) / (Y_HI - Y_LO)) * PH;
  const line = (ys: number[]) => "M" + GRID.map((x, g) => `${sx(x).toFixed(1)},${sy(ys[g]).toFixed(1)}`).join("L");
  const truthPath = line(GRID.map(truth));

  // --- chart 2: errors vs degree (log y)
  const ex = (deg: number) => ml + (deg / MAX_DEGREE) * PW;
  const ey = (v: number) => {
    const c = Math.min(E_HI, Math.max(E_LO, v));
    return mt + ((Math.log10(E_HI) - Math.log10(c)) / (Math.log10(E_HI) - Math.log10(E_LO))) * EH;
  };
  const series = [
    { key: "test", color: "var(--pos)", dash: undefined, w: 2.4 },
    { key: "train", color: "var(--neg)", dash: undefined, w: 2 },
    { key: "bias2", color: "var(--accent)", dash: "6 3", w: 1.8 },
    { key: "variance", color: "var(--warn)", dash: "2 3", w: 1.8 },
  ] as const;
  const ePath = (k: (typeof series)[number]["key"]) => "M" + curve.map((c) => `${ex(c.d).toFixed(1)},${ey(c[k]).toFixed(1)}`).join("L");
  const best = curve.reduce((a, c) => (c.test < a.test ? c : a));

  const slider = (label: string, aria: string, shown: string, v: number, set: (n: number) => void, min: number, max: number) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
      <span style={{ flex: "none", minWidth: 92 }}>{label}</span>
      <strong style={{ width: 44, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={min} max={max} step={1} value={v}
        onChange={(e) => set(+e.target.value)} aria-label={aria} />
    </label>
  );
  const stat = (k: string, v: number, hint?: string) => (
    <div className="stat" style={{ flex: "1 1 92px" }}>
      <div className="k">{t[`stat.${k}`]}</div>
      <div className="v">{num(v)}</div>
      {hint && <div style={{ fontSize: 12, color: "var(--muted)" }}>{hint}</div>}
    </div>
  );
  const swatch = (color: string, dash?: string) => (
    <svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true">
      <line x1={0} x2={22} y1={4} y2={4} stroke={color} strokeWidth={2.5} strokeDasharray={dash} />
    </svg>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { n: N_TRAIN, R: N_SETS, s: NOISE_SD })}</p>

      {slider(t["degree"], t["degree_aria"], String(d), d, setD, 0, MAX_DEGREE)}
      {slider(t["lambda"], t["lambda_aria"], lamLabel(lam), li, setLi, 0, LAMBDAS.length - 1)}
      <div className="controls">
        <button className="btn" onClick={() => setSeed((s) => s + 1)}>{t["resample"]}</button>
        {seed !== FIRST_SEED && <button className="btn" onClick={() => setSeed(FIRST_SEED)}>{t["first"]}</button>}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 14 }}>
        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t["fits.title"], { k: SHOWN, R: N_SETS })}</figcaption>
          <svg viewBox={`0 0 ${W} ${H1}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["fits.aria"], { d, lam: lamLabel(lam), b: num(bv.bias2), v: num(bv.variance) })}>
            <defs><clipPath id="bv-clip"><rect x={ml} y={mt} width={PW} height={PH} /></clipPath></defs>
            <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
            {[-1, 0, 1].map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={sy(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            {[0, 0.5, 1].map((v) => (
              <text key={v} x={sx(v)} y={mt + PH + 12} textAnchor="middle" fill="var(--muted)">{v}</text>
            ))}
            <text x={ml + PW / 2} y={mt + PH + 21} textAnchor="middle" fill="var(--muted)">x</text>
            <g clipPath="url(#bv-clip)">
              {bv.fits.slice(0, SHOWN).map((f, i) => (
                <path key={i} d={line(f)} fill="none" stroke="var(--accent)" strokeWidth={1} opacity={0.35} />
              ))}
              <path d={truthPath} fill="none" stroke="var(--text)" strokeWidth={1.6} strokeDasharray="5 4" />
              <path d={line(bv.mean)} fill="none" stroke="var(--pos)" strokeWidth={2.6} />
              {sets[0].x.map((x, i) => (
                <circle key={i} cx={sx(x)} cy={sy(sets[0].y[i])} r={2.6} fill="var(--surface)" stroke="var(--text)" strokeWidth={1.2} />
              ))}
            </g>
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span>{swatch("var(--text)", "5 4")}{t["legend.truth"]}</span>
            <span>{swatch("var(--accent)")}{t["legend.fits"]}</span>
            <span>{swatch("var(--pos)")}{t["legend.mean"]}</span>
            <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={5} cy={5} r={3} fill="var(--surface)" stroke="var(--text)" /></svg>{t["legend.points"]}</span>
          </div>
        </figure>

        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t["err.title"], { lam: lamLabel(lam) })}</figcaption>
          <svg viewBox={`0 0 ${W} ${H2}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["err.aria"], { lam: lamLabel(lam), best: best.d, e: num(best.test) })}>
            <rect x={ml} y={mt} width={PW} height={EH} fill="none" stroke="var(--border)" />
            {[0.001, 0.01, 0.1, 1, 10, 100].map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={ey(v)} y2={ey(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={ey(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            <line x1={ml} x2={ml + PW} y1={ey(NOISE_SD ** 2)} y2={ey(NOISE_SD ** 2)} stroke="var(--muted)" strokeWidth={1.2} strokeDasharray="1 3" />
            <text x={ml + PW - 3} y={ey(NOISE_SD ** 2) + 11} textAnchor="end" fill="var(--muted)">{t["err.noise"]}</text>
            {Array.from({ length: MAX_DEGREE + 1 }, (_, k) => (
              <text key={k} x={ex(k)} y={mt + EH + 12} textAnchor="middle" fill={k === d ? "var(--text)" : "var(--muted)"} fontWeight={k === d ? 700 : 400}>{k}</text>
            ))}
            <text x={ml + PW / 2} y={mt + EH + 25} textAnchor="middle" fill="var(--muted)">{t["err.x"]}</text>
            <line x1={ex(d)} x2={ex(d)} y1={mt} y2={mt + EH} stroke="var(--text)" opacity={0.35} />
            {series.map((s) => (
              <path key={s.key} d={ePath(s.key)} fill="none" stroke={s.color} strokeWidth={s.w} strokeDasharray={s.dash} />
            ))}
            {series.map((s) => (
              <circle key={s.key} cx={ex(d)} cy={ey(curve[d][s.key])} r={3.5} fill="var(--surface)" stroke={s.color} strokeWidth={2} />
            ))}
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            {series.map((s) => <span key={s.key}>{swatch(s.color, s.dash)}{t[`legend.${s.key}`]}</span>)}
          </div>
        </figure>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {stat("bias2", bv.bias2)}
        {stat("variance", bv.variance)}
        {stat("noise", bv.noise)}
        {stat("test", bv.test, t["stat.test_hint"])}
        {stat("train", bv.train)}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
