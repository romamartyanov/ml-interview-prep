import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  TOY_MAX_DEPTH, TOY_WIDTH, cumulative, pathGradNormsMemo, pathStats, quantileK, shares, toyRunMemo, type ToyAct,
} from "./logic";
import { n0, pct, sci, sciLog10, sig, sup } from "./format";
import { useWidth } from "./useWidth";

type SMode = "inv" | "0.1" | "0.5" | "1";
const SMODES: SMode[] = ["inv", "0.1", "0.5", "1"];
const sOf = (m: SMode, L: number) => (m === "inv" ? 1 / Math.sqrt(L) : +m);

interface Cfg { L: number; g: number; act: ToyAct; s: SMode; view: "grad" | "act"; pv: "per" | "cum" }
const BASE: Cfg = { L: 50, g: 0.85, act: "relu", s: "inv", view: "grad", pv: "per" };

// Guided tour (steps numbered after nothing else: this chart reads ?step=1…4 like the block lab reads 1…5).
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "plain", cfg: BASE },
  { key: "res", cfg: BASE },
  { key: "s1", cfg: { ...BASE, g: 1, s: "1" } },
  { key: "paths", cfg: { ...BASE, g: 1 } },
];

const Q = 0.9; // the gradient quantile shown in panel B

/** t = strings from src/i18n/viz/cnn-architectures.yaml under "res." */
export default function ResidualFlow({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [hover, setHover] = useState<number | null>(null);
  const [wrapA, wA] = useWidth<HTMLDivElement>(640);
  const [wrapB, wB] = useWidth<HTMLDivElement>(640);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const { L, g, act } = cfg;
  const s = sOf(cfg.s, L);
  const base = { depth: L, initScale: g, act, resScale: s };
  const plain = useMemo(() => toyRunMemo({ ...base, residual: false }), [L, g, act, s]); // eslint-disable-line react-hooks/exhaustive-deps
  const resid = useMemo(() => toyRunMemo({ ...base, residual: true }), [L, g, act, s]); // eslint-disable-line react-hooks/exhaustive-deps
  const pathG = useMemo(() => shares(pathGradNormsMemo({ ...base, residual: true })), [L, g, act, s]); // eslint-disable-line react-hooks/exhaustive-deps
  const ps = useMemo(() => pathStats(L), [L]);
  const k90 = quantileK(pathG, Q);
  const cumP = useMemo(() => cumulative(ps.pmf), [ps]);
  const cumG = useMemo(() => cumulative(pathG), [pathG]);
  const tiny = (x: number) => (x > 0.9995 ? "> 99.9" : x * 100 >= 0.01 ? pct(x) : sci(x * 100));
  const sTxt = cfg.s === "inv" ? `1/√${L} = ${s.toFixed(3)}` : String(s);

  // ---------- captions ----------
  const caption = useMemo(() => {
    const key = tour === null ? "free" : STEPS[tour].key;
    const run = (o: Partial<{ g: number; residual: boolean; s: number }>) =>
      toyRunMemo({ depth: L, initScale: o.g ?? g, act, residual: o.residual ?? false, resScale: o.s ?? s });
    if (key === "plain") {
      const up = run({ g: 1.15 }), one = run({ g: 1 });
      return fmt(t["cap.plain"], {
        L, g: g.toFixed(2), pred: sci(g ** L), ratio: sci(plain.ratio), predUp: sci(1.15 ** L), ratioUp: sci(up.ratio), ratio1: sci(one.ratio),
      });
    }
    if (key === "res") {
      const up = run({ g: 1.15, residual: true });
      return fmt(t["cap.res"], {
        L, s: s.toFixed(3), g: g.toFixed(2), ratio: sci(resid.ratio), pred: sig(resid.predictedGain ** L), ratioUp: sci(up.ratio), plain: sci(plain.ratio),
      });
    }
    if (key === "s1") {
      return fmt(t["cap.s1"], {
        L, g: g.toFixed(2), gain2: sig(1 + s * s * g * g), ratio: sci(resid.ratio), pred: sci(resid.predictedGain ** L), act: sci(resid.actRatio),
        inv: sci(run({ residual: true, s: 1 / Math.sqrt(L) }).ratio), sInv: (1 / Math.sqrt(L)).toFixed(3),
      });
    }
    if (key === "paths") {
      const g1 = shares(pathGradNormsMemo({ depth: L, initScale: g, act, residual: true, resScale: 1 }));
      return fmt(t["cap.paths"], {
        n: L, count: sciLog10(ps.log10Count), lo: ps.lo, hi: ps.hi, band: pct(ps.inBand), k: k90, share: tiny(cumP[k90]), s: s.toFixed(3),
        k1: quantileK(g1, 0.5), q: Math.round(Q * 100),
      });
    }
    return fmt(t["cap.free"], {
      L, g: g.toFixed(2), act: t[`act.${act}`], s: sTxt, p: sci(plain.ratio), r: sci(resid.ratio), pp: sci(g ** L), rp: sci(resid.predictedGain ** L),
    });
  }, [tour, L, g, act, s, plain, resid, ps, k90, cumP, sTxt, t]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- panel A: per-layer RMS, log y ----------
  const series = (r: typeof plain) => (cfg.view === "grad" ? r.gradRms.map((v) => v / r.gradRms[L]) : r.actRms.map((v) => v / r.actRms[0]));
  const sp = series(plain), sr = series(resid);
  const lg = (v: number) => Math.log10(Math.max(v, 1e-300));
  const CL = 32; // clip the y axis at 10^±32 (a note says so when anything is clipped)
  const all = [...sp, ...sr].map(lg);
  // a little headroom so the end labels do not sit on the axis
  let lo = Math.max(-CL, Math.floor(Math.min(0, ...all) - 0.35)), hi = Math.min(CL, Math.ceil(Math.max(0, ...all) + 0.35));
  if (hi - lo < 2) { lo -= 1; hi += 1; }
  const tickStep = [1, 2, 3, 5, 10].find((st) => (hi - lo) / st <= 6) ?? 10;
  const clipped = all.some((v) => v < -CL || v > CL);
  const ml = 46, mr = 12, mt = 10, plotH = 190, mb = 22;
  const HA = mt + plotH + mb;
  const PW = wA - ml - mr;
  const xA = (i: number) => ml + (i / L) * PW;
  const yA = (v: number) => mt + ((hi - Math.min(hi, Math.max(lo, lg(v)))) / (hi - lo)) * plotH;
  const path = (a: number[]) => a.map((v, i) => `${i ? "L" : "M"}${xA(i).toFixed(1)},${yA(v).toFixed(1)}`).join("");
  const yTicks: number[] = [];
  for (let k = Math.ceil(lo / tickStep) * tickStep; k <= hi; k += tickStep) yTicks.push(k);
  const xTicks = [0, Math.round(L / 4), Math.round(L / 2), Math.round((3 * L) / 4), L].filter((v, i, a) => a.indexOf(v) === i);
  const endI = cfg.view === "grad" ? 0 : L; // where the reader looks: the input end for gradients, the output end for activations
  // labels sit just off their line: the upper line's label above it, the lower line's label below it
  const pUpper = yA(sp[endI]) <= yA(sr[endI]);
  let yLp = yA(sp[endI]) + (pUpper ? -10 : 14), yLr = yA(sr[endI]) + (pUpper ? 14 : -10);
  // keep both labels inside the plot, and keep them 15 px apart after clamping
  const clampY = (y: number) => Math.min(mt + plotH - 6, Math.max(mt + 8, y));
  yLp = clampY(yLp); yLr = clampY(yLr);
  if (Math.abs(yLp - yLr) < 15) { if (yLp <= yLr) yLr = yLp + 15; else yLp = yLr + 15; }
  const labelAnchor = cfg.view === "grad" ? "start" : "end";
  const lx = cfg.view === "grad" ? xA(0) + 2 : xA(L) - 2;
  const tr = reduce ? undefined : "d .3s ease";
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * wA;
    const i = Math.round(((x - ml) / PW) * L);
    setHover(i >= 0 && i <= L ? i : null);
  };

  // ---------- panel B: path lengths ----------
  const bl = 40, br = 12, bt = 10, bH = 150, bb = 36;
  const HB = bt + bH + bb;
  const BWp = wB - bl - br;
  const xB = (k: number) => bl + ((k + 0.5) / (L + 1)) * BWp;
  const barW = Math.max(1, BWp / (L + 1) - (L > 60 ? 0.6 : 1.5));
  const perMax = Math.max(...ps.pmf, ...pathG);
  const yMaxB = cfg.pv === "per" ? Math.min(1, Math.ceil(perMax * 10 + 0.0001) / 10) : 1;
  const yB = (v: number) => bt + bH - (v / yMaxB) * bH;
  const bTicks = [0, yMaxB / 2, yMaxB];
  const gLine = (a: number[]) => a.map((v, k) => `${k ? "L" : "M"}${xB(k).toFixed(1)},${yB(v).toFixed(1)}`).join("");
  const kTicks = [0, Math.round(L / 4), Math.round(L / 2), Math.round((3 * L) / 4), L].filter((v, i, a) => a.indexOf(v) === i);

  const range = (label: string, value: string, v: number, min: number, max: number, step: number, on: (v: number) => void, aria: string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px", minWidth: 0 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 34, flex: "none", fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 280 }} type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );
  const hv = hover !== null && hover <= L ? hover : null;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {fmt(t["sub"], { N: TOY_WIDTH })}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {STEPS.map((st, i) => (
                <button key={st.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${st.key}`]}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: t[`step.${st.key}`] })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEPS.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(STEPS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "6.2em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      {/* ---------- controls ---------- */}
      <div className="controls" style={{ marginTop: 12 }}>
        {range(t["L"], String(L), L, 2, TOY_MAX_DEPTH, 1, (v) => set({ L: v }), t["L_aria"])}
        {range(t["g"], g.toFixed(2), g, 0.5, 1.5, 0.05, (v) => set({ g: Math.round(v * 100) / 100 }), t["g_aria"])}
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["act_aria"]}>
          {(["relu", "linear"] as const).map((a) => <button key={a} aria-pressed={act === a} onClick={() => set({ act: a })}>{t[`act.${a}`]}</button>)}
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span>{t["s"]}</span>
          <span className="seg" role="group" aria-label={t["s_aria"]}>
            {SMODES.map((m) => <button key={m} aria-pressed={cfg.s === m} onClick={() => set({ s: m })}>{m === "inv" ? "1/√L" : m}</button>)}
          </span>
        </span>
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "0 0 8px" }}>
        {fmt(t[`init_note.${act}`], { N: TOY_WIDTH, g: g.toFixed(2) })} {fmt(t["s_note"], { s: sTxt })}
      </p>

      {/* ---------- panel A ---------- */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "4px 12px", marginTop: 4 }}>
        <p style={{ margin: 0, fontWeight: 650, fontSize: 14 }}>{t[`a.title.${cfg.view}`]}</p>
        <span className="seg" role="group" aria-label={t["view_aria"]}>
          {(["grad", "act"] as const).map((v) => <button key={v} aria-pressed={cfg.view === v} onClick={() => setCfg((o) => ({ ...o, view: v }))}>{t[`view.${v}`]}</button>)}
        </span>
      </div>
      <div ref={wrapA} style={{ width: "100%", minWidth: 0, marginTop: 6 }}>
        <svg viewBox={`0 0 ${wA} ${HA}`} width="100%" style={{ display: "block", fontSize: 11, touchAction: "pan-y" }} role="img"
          aria-label={fmt(t["a.aria"], { L, p: sci(plain.ratio), r: sci(resid.ratio) })} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          {yTicks.map((k) => (
            <g key={k}>
              <line x1={ml} x2={ml + PW} y1={yA(10 ** k)} y2={yA(10 ** k)} stroke="var(--border)" strokeDasharray={k === 0 ? undefined : "2 4"} />
              <text x={ml - 5} y={yA(10 ** k) + 3.5} textAnchor="end" fill="var(--muted)" fontSize={10}>{k === 0 ? "1" : `10${sup(k)}`}</text>
            </g>
          ))}
          {xTicks.map((v) => (
            <text key={v} x={xA(v)} y={mt + plotH + 14} textAnchor={v === 0 ? "start" : v === L ? "end" : "middle"} fill="var(--muted)" fontSize={10}>{v}</text>
          ))}
          <path d={path(sp)} fill="none" stroke="var(--neg)" strokeWidth={2} strokeLinejoin="round" style={{ transition: tr }} />
          <path d={path(sr)} fill="none" stroke="var(--pos)" strokeWidth={2} strokeLinejoin="round" style={{ transition: tr }} />
          <circle cx={xA(endI)} cy={yA(sp[endI])} r={4} fill="var(--neg)" stroke="var(--surface)" strokeWidth={2} />
          <circle cx={xA(endI)} cy={yA(sr[endI])} r={4} fill="var(--pos)" stroke="var(--surface)" strokeWidth={2} />
          <text x={lx} y={yLp} textAnchor={labelAnchor} fill="var(--text)" fontWeight={650} fontSize={11}
            stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{`${t["plain"]} ×${sci(sp[endI])}`}</text>
          <text x={lx} y={yLr} textAnchor={labelAnchor} fill="var(--text)" fontWeight={650} fontSize={11}
            stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{`${t["residual"]} ×${sci(sr[endI])}`}</text>
          {hv !== null && (() => {
            const x = xA(hv), right = x > ml + PW * 0.55;
            const tw = 150, tx = right ? x - tw - 8 : x + 8;
            return (
              <g pointerEvents="none">
                <line x1={x} x2={x} y1={mt} y2={mt + plotH} stroke="var(--muted)" strokeWidth={1} />
                <circle cx={x} cy={yA(sp[hv])} r={3.5} fill="var(--neg)" />
                <circle cx={x} cy={yA(sr[hv])} r={3.5} fill="var(--pos)" />
                <rect x={tx} y={mt + 4} width={tw} height={50} rx={6} fill="var(--surface)" stroke="var(--border)" />
                <text x={tx + 8} y={mt + 19} fill="var(--text)" fontWeight={650}>{fmt(t["a.tip"], { i: hv })}</text>
                <text x={tx + 8} y={mt + 33} fill="var(--text)">{`${t["plain"]}: ×${sci(sp[hv])}`}</text>
                <text x={tx + 8} y={mt + 47} fill="var(--text)">{`${t["residual"]}: ×${sci(sr[hv])}`}</text>
              </g>
            );
          })()}
        </svg>
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "0 0 4px", textAlign: "center" }}>{t[`a.x.${cfg.view}`]}</p>
      {clipped && <p style={{ fontSize: 12.5, color: "var(--warn)", margin: "0 0 4px", textAlign: "center" }}>{fmt(t["clipped"], { k: CL })}</p>}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
        <Ln c="var(--neg)" label={t["leg.plain"]} />
        <Ln c="var(--pos)" label={fmt(t["leg.res"], { s: sTxt })} />
      </div>
      <div className="stat-row" style={{ marginTop: 10 }}>
        <div className="stat" style={{ flex: "1 1 140px", minWidth: 0 }}><div className="k">{t["stat.plain"]}</div><div className="v">×{sci(plain.ratio)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.pred_plain"], { g: g.toFixed(2), L, v: sci(g ** L) })}</div></div>
        <div className="stat" style={{ flex: "1 1 140px", minWidth: 0 }}><div className="k">{t["stat.res"]}</div><div className="v">×{sci(resid.ratio)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.pred_res"], { L, v: sci(resid.predictedGain ** L) })}</div></div>
        <div className="stat" style={{ flex: "1 1 140px", minWidth: 0 }}><div className="k">{t["stat.act"]}</div><div className="v" style={{ fontSize: 15 }}>{`×${sci(plain.actRatio)} / ×${sci(resid.actRatio)}`}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{t["stat.act_sub"]}</div></div>
      </div>

      {/* ---------- panel B ---------- */}
      <div style={{ border: `1px solid ${tour === 3 ? "var(--accent)" : "var(--border)"}`, borderRadius: 8, padding: "8px 10px", marginTop: 14, background: "var(--surface-2)" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "4px 12px" }}>
          <p style={{ margin: 0, fontWeight: 650, fontSize: 14 }}>{fmt(t["b.title"], { n: L })}</p>
          <span className="seg" role="group" aria-label={t["pv_aria"]}>
            {(["per", "cum"] as const).map((v) => <button key={v} aria-pressed={cfg.pv === v} onClick={() => setCfg((o) => ({ ...o, pv: v }))}>{t[`pv.${v}`]}</button>)}
          </span>
        </div>
        <p style={{ margin: "4px 0 6px", fontSize: 13, color: "var(--muted)" }}>{fmt(t["b.sub"], { n: L })}</p>
        <div ref={wrapB} style={{ width: "100%", minWidth: 0 }}>
          <svg viewBox={`0 0 ${wB} ${HB}`} width="100%" style={{ display: "block", fontSize: 10.5 }} role="img"
            aria-label={fmt(t["b.aria"], { n: L, k: k90, share: tiny(cumP[k90]), q: Math.round(Q * 100) })}>
            {bTicks.map((v) => (
              <g key={v}>
                <line x1={bl} x2={bl + BWp} y1={yB(v)} y2={yB(v)} stroke="var(--border)" strokeDasharray={v === 0 ? undefined : "2 4"} />
                <text x={bl - 5} y={yB(v) + 3.5} textAnchor="end" fill="var(--muted)" fontSize={10}>{`${Math.round(v * 100)}%`}</text>
              </g>
            ))}
            {kTicks.map((k) => (
              <text key={k} x={xB(k)} y={bt + bH + 14} textAnchor="middle" fill="var(--muted)" fontSize={10}>{k}</text>
            ))}
            <text x={bl + BWp / 2} y={bt + bH + 30} textAnchor="middle" fill="var(--muted)" fontSize={10.5}>{t["b.x"]}</text>
            {cfg.pv === "per" ? (
              <g>
                {ps.pmf.map((v, k) => (
                  <rect key={k} x={xB(k) - barW / 2} y={yB(v)} width={barW} height={Math.max(0, bt + bH - yB(v))} fill="var(--muted)" opacity={0.55}>
                    <title>{fmt(t["b.tip"], { k, p: tiny(v), g: tiny(pathG[k]) })}</title>
                  </rect>
                ))}
                <path d={gLine(pathG)} fill="none" stroke="var(--pos)" strokeWidth={2} strokeLinejoin="round" />
                {L <= 60 && pathG.map((v, k) => <circle key={k} cx={xB(k)} cy={yB(v)} r={2.4} fill="var(--pos)" />)}
              </g>
            ) : (
              <g>
                <line x1={bl} x2={bl + BWp} y1={yB(Q)} y2={yB(Q)} stroke="var(--muted)" strokeDasharray="4 3" />
                <path d={gLine(cumP)} fill="none" stroke="var(--muted)" strokeWidth={2} strokeLinejoin="round" />
                <path d={gLine(cumG)} fill="none" stroke="var(--pos)" strokeWidth={2} strokeLinejoin="round" />
              </g>
            )}
            {(() => {
              const x = xB(k90), right = x > bl + BWp * 0.6;
              return (
                <g>
                  <line x1={x} x2={x} y1={bt} y2={bt + bH} stroke="var(--pos)" strokeDasharray="3 3" strokeWidth={1.3} />
                  <text x={x + (right ? -5 : 5)} y={bt + 11} textAnchor={right ? "end" : "start"} fill="var(--text)" fontWeight={650}
                    stroke="var(--surface-2)" strokeWidth={3} paintOrder="stroke">{fmt(t["b.k90"], { k: k90, q: Math.round(Q * 100) })}</text>
                </g>
              );
            })()}
          </svg>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={12} height={12} aria-hidden="true"><rect width={12} height={12} rx={2} fill="var(--muted)" opacity={0.55} /></svg>{t["leg.paths"]}
          </span>
          <Ln c="var(--pos)" label={t["leg.grad"]} />
        </div>
        <div className="stat-row" style={{ marginTop: 8 }}>
          <div className="stat" style={{ flex: "1 1 130px", minWidth: 0, background: "var(--surface)" }}><div className="k">{t["stat.count"]}</div>
            <div className="v" style={{ fontSize: 15 }}>{`2${sup(L)} ≈ ${sciLog10(ps.log10Count)}`}</div></div>
          <div className="stat" style={{ flex: "1 1 130px", minWidth: 0, background: "var(--surface)" }}><div className="k">{t["stat.band"]}</div>
            <div className="v" style={{ fontSize: 15 }}>{`${ps.lo}–${ps.hi}: ${pct(ps.inBand)}%`}</div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.band_sub"], { mean: sig(ps.mean), std: sig(ps.std) })}</div></div>
          <div className="stat" style={{ flex: "1 1 130px", minWidth: 0, background: "var(--surface)" }}><div className="k">{fmt(t["stat.k90"], { q: Math.round(Q * 100) })}</div>
            <div className="v" style={{ fontSize: 15 }}>{`≤ ${k90}`}</div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.k90_sub"], { share: tiny(cumP[k90]) })}</div></div>
        </div>
        <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>{fmt(t["b.note"], { n: n0(L) })}</p>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Ln({ c, label }: { c: string; label: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <svg width={18} height={10} aria-hidden="true"><line x1={0} x2={18} y1={5} y2={5} stroke={c} strokeWidth={2.2} /></svg>{label}
    </span>
  );
}
