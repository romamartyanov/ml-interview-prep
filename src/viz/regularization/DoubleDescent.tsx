import { useEffect, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { DD_DIM, DD_N, DD_NOISE, DD_NOISES, DD_PS, DD_SEEDS, DD_TEST, ddCurve, type DDPoint } from "./logic";

const W = 340, ml = 38, mr = 10, mt = 8;
const PH = 190, H1 = mt + PH + 26;
const NH = 110, H2 = mt + NH + 26;
const PW = W - ml - mr;
const P_MAX = DD_PS[DD_PS.length - 1];
const E_LO = 0.01, E_HI = 100;
const N_LO = 1, N_HI = 1000;

interface Step { key: string; p: number; noise: number; ridge: boolean }
const STEPS: Step[] = [
  { key: "classic", p: 10, noise: DD_NOISE, ridge: false },
  { key: "peak", p: DD_N, noise: DD_NOISE, ridge: false },
  { key: "second", p: 5 * DD_N, noise: DD_NOISE, ridge: false },
  { key: "ridge", p: DD_N, noise: DD_NOISE, ridge: true },
  { key: "clean", p: DD_N, noise: 0, ridge: true },
];

const num = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v.toFixed(3));
const tiny = (v: number) => (v < 1e-6 ? "≈ 0" : num(v));

/** t = strings from src/i18n/viz/regularization.yaml under "dd." */
export default function DoubleDescent({ t }: { t: Record<string, string> }) {
  const [noise, setNoise] = useState<number>(DD_NOISE);
  const [pi, setPi] = useState(DD_PS.indexOf(10));
  const [ridge, setRidge] = useState(false);
  const [tour, setTour] = useState<number | null>(0);
  const [curve, setCurve] = useState<{ noise: number; pts: DDPoint[] } | null>(null);
  const cache = useRef(new Map<number, DDPoint[]>());

  useEffect(() => {
    const n = Number(new URLSearchParams(window.location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) go(n - 1);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // The sweep takes about half a second, so it runs after the first paint and is cached per noise level.
  useEffect(() => {
    const hit = cache.current.get(noise);
    if (hit) { setCurve({ noise, pts: hit }); return; }
    const id = setTimeout(() => {
      const pts = ddCurve(DD_N, noise);
      cache.current.set(noise, pts);
      setCurve({ noise, pts });
    }, 20);
    return () => clearTimeout(id);
  }, [noise]);

  function go(i: number) {
    const s = STEPS[i];
    setTour(i); setNoise(s.noise); setRidge(s.ridge); setPi(DD_PS.indexOf(s.p));
  }
  const pts = curve && curve.noise === noise ? curve.pts : null;
  const p = DD_PS[pi];
  const cur = pts ? pts[pi] : null;

  const sx = (v: number) => ml + (v / P_MAX) * PW;
  const ey = (v: number) => {
    const c = Math.min(E_HI, Math.max(E_LO, v));
    return mt + ((Math.log10(E_HI) - Math.log10(c)) / (Math.log10(E_HI) - Math.log10(E_LO))) * PH;
  };
  const ny = (v: number) => {
    const c = Math.min(N_HI, Math.max(N_LO, v));
    return mt + ((Math.log10(N_HI) - Math.log10(c)) / (Math.log10(N_HI) - Math.log10(N_LO))) * NH;
  };
  const path = (f: (d: DDPoint) => number, y: (v: number) => number) =>
    pts ? "M" + pts.map((d) => `${sx(d.p).toFixed(1)},${y(f(d)).toFixed(1)}`).join("L") : "";
  const swatch = (color: string, dash?: string, w = 2.5) => (
    <svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true">
      <line x1={0} x2={22} y1={4} y2={4} stroke={color} strokeWidth={w} strokeDasharray={dash} />
    </svg>
  );

  const peak = pts ? pts.reduce((a, d) => (d.minNorm > a.minNorm ? d : a)) : null;
  const at = (q: number) => pts?.find((d) => d.p === q);
  const vars = pts && cur && peak ? {
    p, n: DD_N, test: num(cur.minNorm), ridge: num(cur.ridge), train: tiny(cur.trainMinNorm), norm: num(cur.normMinNorm),
    peak_p: peak.p, peak: num(peak.minNorm), p10: num(at(10)!.minNorm), p200: num(at(5 * DD_N)!.minNorm),
    r10: num(at(10)!.ridge), r40: num(at(DD_N)!.ridge), r200: num(at(5 * DD_N)!.ridge), floor: (noise ** 2).toFixed(2),
    ratio: Math.round(at(DD_N)!.minNorm / at(DD_N)!.ridge),
  } : null;
  const caption = !vars ? t["computing"] : tour === null ? fmt(t["cap.yours"], vars) : fmt(t[`cap.${STEPS[tour].key}`], vars);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {fmt(t["sub"], { n: DD_N, d: DD_DIM, seeds: DD_SEEDS, test: DD_TEST, pmax: P_MAX })}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span className="seg" role="group" aria-label={t["tour"]}>
            {STEPS.map((s, i) => (
              <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${s.key}`]}
                aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: t[`step.${s.key}`] })}>{i + 1}</button>
            ))}
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "10px 0 4px", minWidth: 0 }}>
        <span style={{ flex: "none" }}>{t["p"]}</span>
        <strong style={{ width: 34, flex: "none", fontVariantNumeric: "tabular-nums" }}>{p}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 460 }} type="range" min={0} max={DD_PS.length - 1} step={1} value={pi}
          onChange={(e) => { setPi(+e.target.value); setTour(null); }} aria-label={t["p_aria"]} />
      </label>
      <div className="controls">
        <span>{t["noise"]}</span>
        <span className="seg" role="group" aria-label={t["noise"]}>
          {DD_NOISES.map((v) => (
            <button key={v} aria-pressed={noise === v} onClick={() => { setNoise(v); setTour(null); }}>{v}</button>
          ))}
        </span>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <input type="checkbox" checked={ridge} onChange={(e) => { setRidge(e.target.checked); setTour(null); }} />
          {t["show_ridge"]}
        </label>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 14 }}>
        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["err.title"]}</figcaption>
          <svg viewBox={`0 0 ${W} ${H1}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["err.aria"], { peak_p: peak?.p ?? "…", peak: peak ? num(peak.minNorm) : "…" })}>
            <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
            {[0.01, 0.1, 1, 10, 100].map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={ey(v)} y2={ey(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={ey(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            {[0, 40, 80, 120, 160, 200].map((v) => (
              <text key={v} x={sx(v)} y={mt + PH + 12} textAnchor={v === 200 ? "end" : "middle"} fill="var(--muted)">{v}</text>
            ))}
            <text x={ml + PW / 2} y={mt + PH + 23} textAnchor="middle" fill="var(--muted)">{t["x"]}</text>
            <line x1={sx(DD_N)} x2={sx(DD_N)} y1={mt} y2={mt + PH} stroke="var(--warn)" strokeWidth={1.4} strokeDasharray="4 3" />
            <text x={sx(DD_N) + 4} y={mt + 11} fill="var(--warn)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{fmt(t["threshold"], { n: DD_N })}</text>
            {noise > 0 && (
              <>
                <line x1={ml} x2={ml + PW} y1={ey(noise ** 2)} y2={ey(noise ** 2)} stroke="var(--muted)" strokeDasharray="1 3" strokeWidth={1.2} />
                <text x={ml + PW - 3} y={ey(noise ** 2) + 11} textAnchor="end" fill="var(--muted)">{fmt(t["floor"], { v: (noise ** 2).toFixed(2) })}</text>
              </>
            )}
            {pts && <path d={path((d) => d.trainMinNorm, ey)} fill="none" stroke="var(--neg)" strokeWidth={1.6} strokeDasharray="5 3" />}
            {pts && <path d={path((d) => d.minNorm, ey)} fill="none" stroke="var(--accent)" strokeWidth={2.4} />}
            {pts && ridge && <path d={path((d) => d.ridge, ey)} fill="none" stroke="var(--pos)" strokeWidth={2.4} />}
            <line x1={sx(p)} x2={sx(p)} y1={mt} y2={mt + PH} stroke="var(--text)" opacity={0.35} />
            {cur && <circle cx={sx(p)} cy={ey(cur.minNorm)} r={3.8} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2} />}
            {cur && ridge && <circle cx={sx(p)} cy={ey(cur.ridge)} r={3.8} fill="var(--surface)" stroke="var(--pos)" strokeWidth={2} />}
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span>{swatch("var(--accent)")}{t["leg.minnorm"]}</span>
            {ridge && <span>{swatch("var(--pos)")}{t["leg.ridge"]}</span>}
            <span>{swatch("var(--neg)", "5 3", 1.6)}{t["leg.train"]}</span>
          </div>
        </figure>

        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["norm.title"]}</figcaption>
          <svg viewBox={`0 0 ${W} ${H2}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["norm.aria"], { p, norm: cur ? num(cur.normMinNorm) : "…" })}>
            <rect x={ml} y={mt} width={PW} height={NH} fill="none" stroke="var(--border)" />
            {[1, 10, 100, 1000].map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={ny(v)} y2={ny(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={ny(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            {[0, 40, 80, 120, 160, 200].map((v) => (
              <text key={v} x={sx(v)} y={mt + NH + 12} textAnchor={v === 200 ? "end" : "middle"} fill="var(--muted)">{v}</text>
            ))}
            <text x={ml + PW / 2} y={mt + NH + 23} textAnchor="middle" fill="var(--muted)">{t["x"]}</text>
            <line x1={sx(DD_N)} x2={sx(DD_N)} y1={mt} y2={mt + NH} stroke="var(--warn)" strokeWidth={1.4} strokeDasharray="4 3" />
            {pts && <path d={path((d) => d.normMinNorm, ny)} fill="none" stroke="var(--accent)" strokeWidth={2.2} />}
            <line x1={sx(p)} x2={sx(p)} y1={mt} y2={mt + NH} stroke="var(--text)" opacity={0.35} />
            {cur && <circle cx={sx(p)} cy={ny(cur.normMinNorm)} r={3.5} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2} />}
          </svg>
          <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "2px 0 0" }}>{t["norm.note"]}</p>
        </figure>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{fmt(t["stat.test"], { p })}</div><div className="v">{cur ? num(cur.minNorm) : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.train"]}</div><div className="v">{cur ? tiny(cur.trainMinNorm) : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.ridge"]}</div><div className="v">{cur ? num(cur.ridge) : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.lam"]}</div><div className="v">{cur ? cur.lam.toPrecision(2) : "…"}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
