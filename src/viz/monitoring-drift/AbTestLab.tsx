// A/B test lab: a sample-size planner (conversion or mean, relative or absolute MDE, α, power, traffic, CUPED ρ),
// an A/A simulation of fixed-horizon reading vs daily peeking, and a sample-ratio-mismatch check. Maths in logic.ts.
import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { Chart, Range, Swatch, Tour, n0 } from "../reasoning-models/ui";
import { Panel, Seg, nearest, niceMax, stepFrom } from "../model-serving/ui";
import { AA_SIMS, binomialBand, cupedFactor, daysNeeded, nMeans, nProportions, simulateAA, srm } from "./logic";

type Metric = "conv" | "mean";
type Mode = "rel" | "abs";
interface Cfg {
  metric: Metric; p: number; sigma: number; mode: Mode; rel: number; abs: number; alpha: number; power: number; perDay: number; rho: number;
  nA: number; nB: number; share: number;
}
const MEAN = 10; // the mean metric: sessions per user, mean 10 (made up)
const PS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3];
const SIGMAS = [2, 5, 10, 20, 40];
const RELS = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2];
const ABS_CONV = [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02];
const ABS_MEAN = [0.05, 0.1, 0.2, 0.5, 1, 2];
const ALPHAS = [0.1, 0.05, 0.01] as const;
const POWERS = [0.8, 0.9] as const;
const TRAFFIC = [1000, 2000, 5000, 10000, 20000, 50000, 100000];
const RHOS = [0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9];
const SHARES = [0.5, 0.8, 0.9] as const;
const MAX_LOOKS = 60;
const BASE: Cfg = {
  metric: "conv", p: 0.05, sigma: 10, mode: "rel", rel: 0.05, abs: 0.0025, alpha: 0.05, power: 0.8, perDay: 20000, rho: 0,
  nA: 50000, nB: 50000, share: 0.5,
};
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "plan", cfg: BASE },
  { key: "cuped", cfg: { ...BASE, rho: 0.7 } },
  { key: "peek", cfg: { ...BASE, rel: 0.025 } },
  { key: "srm", cfg: { ...BASE, nA: 50500, nB: 49500 } },
];
const C_PEEK = "var(--bad)", C_FIX = "var(--accent)";

/** 0.0025 → "0.25", 0.05 → "5". */
const pp = (x: number) => String(Number((x * 100).toPrecision(3)));
const pFmt = (p: number) => (p < 1e-6 ? p.toExponential(1) : p < 0.001 ? p.toPrecision(2) : p.toFixed(p < 0.01 ? 4 : 3));
const days = (n: number) => (Number.isFinite(n) ? n0(n) : "∞");

/** t = strings from src/i18n/viz/monitoring-drift.yaml under "ab." */
export default function AbTestLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  useEffect(() => {
    const i = stepFrom(["abstep", "step"], STEPS.length);
    if (i !== null) { setCfg(STEPS[i].cfg); setTour(i); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  // ---------- planner ----------
  const conv = cfg.metric === "conv";
  const base = conv ? cfg.p : MEAN;
  const delta = cfg.mode === "rel" ? cfg.rel * base : cfg.abs;
  const nRaw = conv ? nProportions(cfg.p, delta, cfg.alpha, cfg.power) : nMeans(cfg.sigma, delta, cfg.alpha, cfg.power);
  const n = Number.isFinite(nRaw) ? Math.ceil(nRaw) : Infinity;
  const f = cupedFactor(cfg.rho);
  const nC = Number.isFinite(nRaw) ? Math.ceil(nRaw * f) : Infinity;
  const d = daysNeeded(n, cfg.perDay), dC = daysNeeded(nC, cfg.perDay);
  const weeks = (x: number) => (Number.isFinite(x) ? Math.max(1, Math.ceil(x / 7)) * 7 : Infinity);
  const mdeC = delta * Math.sqrt(f);
  const deltaTxt = (v: number) => (conv ? fmt(t["pp"], { v: pp(v) }) : String(Number(v.toPrecision(3))));
  const relTxt = (v: number) => `${String(Number(((v / base) * 100).toPrecision(3)))}%`;

  // ---------- A/A peeking ----------
  const looks = Number.isFinite(d) ? Math.max(1, Math.min(MAX_LOOKS, d)) : MAX_LOOKS;
  const aa = useMemo(() => simulateAA({ looks, sims: AA_SIMS, alpha: cfg.alpha }), [looks, cfg.alpha]);
  const peekEnd = aa.peek[aa.peek.length - 1];
  const band = binomialBand(cfg.alpha, AA_SIMS);
  const aaY = niceMax(Math.max(peekEnd, cfg.alpha * 2) * 1.1);

  // ---------- SRM ----------
  const s = srm(cfg.nA, cfg.nB, cfg.share);
  const verdict = !Number.isFinite(s.p) ? "bad_input" : s.p < 0.001 ? "srm" : s.p < 0.01 ? "suspect" : "ok";
  const vColor = verdict === "srm" ? "var(--bad)" : verdict === "suspect" ? "var(--warn)" : verdict === "ok" ? "var(--ok)" : "var(--muted)";

  const key = tour === null ? null : STEPS[tour].key;
  const caption = (() => {
    const common = {
      base: conv ? `${pp(cfg.p)}%` : String(MEAN), d: deltaTxt(delta), r: relTxt(delta), n: days(n), N: n0(cfg.perDay), days: days(d), wk: days(weeks(d)),
      a: cfg.alpha, pw: Math.round(cfg.power * 100),
    };
    if (key === "cuped") {
      return fmt(t["cap.cuped"], { ...common, rho: cfg.rho, f: f.toFixed(2), nc: days(nC), dc: days(dC), mc: deltaTxt(mdeC), sq: Math.sqrt(f).toFixed(2) });
    }
    if (key === "peek") {
      return fmt(t["cap.peek"], { ...common, L: looks, pk: pp(peekEnd), fx: pp(aa.fixed), x: (peekEnd / cfg.alpha).toFixed(1), sims: n0(AA_SIMS) });
    }
    if (key === "srm") {
      return fmt(t["cap.srm"], { A: n0(cfg.nA), B: n0(cfg.nB), chi: s.chi2.toFixed(1), p: pFmt(s.p), one: n0(Math.round(1 / s.p)) });
    }
    return fmt(t[conv ? "cap.plan" : "cap.plan_mean"], { ...common, sigma: cfg.sigma });
  })();

  const absStops = conv ? ABS_CONV : ABS_MEAN;
  const numInput = (v: number, on: (x: number) => void, aria: string) => (
    <input type="number" inputMode="numeric" min={0} step={100} value={v} aria-label={aria}
      onChange={(e) => { const x = Math.max(0, Math.round(+e.target.value || 0)); on(x); }}
      style={{ width: 110, font: "inherit", padding: "3px 6px", border: "1px solid var(--border)", borderRadius: 6, background: "var(--surface)", color: "var(--text)" }} />
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <Tour t={t} keys={STEPS.map((x) => x.key)} tour={tour} go={go} caption={caption} />

      <Panel title={t["p.plan"]} sub={t["p.plan_sub"]}>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 250px), 1fr))", gap: "2px 18px" }}>
          <Seg label={t["metric"]} value={cfg.metric} options={["conv", "mean"] as const} name={(m) => t[`metric.${m}`]} on={(metric) => set({ metric, abs: metric === "conv" ? 0.0025 : 0.5 })} />
          {conv ? (
            <Range label={t["baseline"]} value={`${pp(cfg.p)}%`} aria={t["baseline_aria"]} min={0} max={PS.length - 1} step={1}
              pos={nearest(PS, cfg.p)} on={(v) => set({ p: PS[v] })} />
          ) : (
            <Range label={fmt(t["sigma"], { m: MEAN })} value={String(cfg.sigma)} aria={t["sigma_aria"]} min={0} max={SIGMAS.length - 1} step={1}
              pos={nearest(SIGMAS, cfg.sigma)} on={(v) => set({ sigma: SIGMAS[v] })} />
          )}
          <Seg label={t["mode"]} value={cfg.mode} options={["rel", "abs"] as const} name={(m) => t[`mode.${m}`]} on={(mode) => set({ mode })} />
          {cfg.mode === "rel" ? (
            <Range label={t["mde"]} value={`${pp(cfg.rel)}%`} aria={t["mde_aria"]} min={0} max={RELS.length - 1} step={1}
              pos={nearest(RELS, cfg.rel)} on={(v) => set({ rel: RELS[v] })} />
          ) : (
            <Range label={t["mde"]} value={deltaTxt(cfg.abs)} aria={t["mde_aria"]} min={0} max={absStops.length - 1} step={1}
              pos={nearest(absStops, cfg.abs)} on={(v) => set({ abs: absStops[v] })} />
          )}
          <Seg label={t["alpha"]} value={cfg.alpha} options={ALPHAS} name={(a) => String(a)} on={(alpha) => set({ alpha })} />
          <Seg label={t["power"]} value={cfg.power} options={POWERS} name={(p) => `${Math.round(p * 100)}%`} on={(power) => set({ power })} />
          <Range label={t["traffic"]} value={n0(cfg.perDay)} aria={t["traffic_aria"]} min={0} max={TRAFFIC.length - 1} step={1}
            pos={nearest(TRAFFIC, cfg.perDay)} on={(v) => set({ perDay: TRAFFIC[v] })} />
          <Range label={t["rho"]} value={String(cfg.rho)} aria={t["rho_aria"]} min={0} max={RHOS.length - 1} step={1}
            pos={nearest(RHOS, cfg.rho)} on={(v) => set({ rho: RHOS[v] })} />
        </div>
        <div className="stat-row" style={{ marginTop: 8 }}>
          <div className="stat"><div className="k">{t["st.effect"]}</div><div className="v">{deltaTxt(delta)}</div>
            <div className="k">{fmt(t["st.effect_sub"], { r: relTxt(delta) })}</div></div>
          <div className="stat"><div className="k">{t["st.n"]}</div><div className="v">{days(n)}</div>
            <div className="k">{fmt(t["st.total"], { v: Number.isFinite(n) ? n0(2 * n) : "∞" })}</div></div>
          <div className="stat"><div className="k">{t["st.days"]}</div><div className="v">{days(d)}</div>
            <div className="k">{fmt(t["st.weeks"], { v: days(weeks(d)) })}</div></div>
          <div className="stat"><div className="k">{fmt(t["st.cuped"], { rho: cfg.rho })}</div><div className="v">{days(nC)}</div>
            <div className="k">{fmt(t["st.cuped_sub"], { d: days(dC), m: deltaTxt(mdeC) })}</div></div>
        </div>
        {!Number.isFinite(n) && <p style={{ margin: "6px 0 0", fontSize: 13, color: "var(--bad)" }}>{t["invalid"]}</p>}
      </Panel>

      <Panel title={t["p.aa"]} sub={fmt(t["p.aa_sub"], { sims: n0(AA_SIMS), L: looks, max: MAX_LOOKS })}>
        <Chart x={[1, Math.max(2, looks)]} y={[0, aaY]} xTicks={lookTicks(looks)} yTicks={[0, aaY / 4, aaY / 2, (3 * aaY) / 4, aaY].map((v) => Number(v.toPrecision(3)))}
          yFmt={(v) => `${pp(v)}%`} xLabel={t["looks_axis"]} height={210} tr={reduce ? undefined : "transform .3s ease"}
          aria={fmt(t["p.aa_aria"], { L: looks, pk: pp(peekEnd), fx: pp(aa.fixed), a: pp(cfg.alpha) })}
          hline={{ y: cfg.alpha, label: fmt(t["alpha_line"], { a: pp(cfg.alpha) }), color: C_FIX }}
          under={(sx, sy, box) => (
            <rect x={box.l} width={box.r - box.l} y={sy(Math.min(aaY, band[1]))} height={Math.max(0, sy(Math.max(0, band[0])) - sy(Math.min(aaY, band[1])))}
              fill="var(--accent-soft)" opacity={0.7} />
          )}
          marks={[{ x: Math.max(1, looks), y: aa.fixed, color: C_FIX }, { x: Math.max(1, looks), y: peekEnd, color: C_PEEK }]}
          series={[{ pts: (looks === 1 ? [aa.peek[0], aa.peek[0]] : aa.peek).map((v, i) => [i + 1, v]), color: C_PEEK, width: 2.2 }]} />
        <div style={{ display: "flex", flexWrap: "wrap", gap: "2px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}><Swatch color={C_PEEK} />{t["leg.peek"]}</span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}><Swatch color={C_FIX} dash="5 3" />{t["leg.alpha"]}</span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={12} height={12} aria-hidden="true"><circle cx={6} cy={6} r={4} fill="var(--surface)" stroke={C_FIX} strokeWidth={2} /></svg>{t["leg.fixed"]}
          </span>
        </div>
        <div className="stat-row" style={{ marginTop: 8 }}>
          <div className="stat"><div className="k">{fmt(t["st.fixed"], { L: looks })}</div><div className="v">{pp(aa.fixed)}%</div></div>
          <div className="stat"><div className="k">{fmt(t["st.peek"], { L: looks })}</div><div className="v" style={{ color: C_PEEK }}>{pp(peekEnd)}%</div></div>
        </div>
      </Panel>

      <Panel title={t["p.srm"]} sub={t["p.srm_sub"]}>
        <div className="controls" style={{ gap: "6px 14px", margin: "2px 0 6px" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13 }}>
            <span style={{ color: "var(--muted)" }}>{t["users_a"]}</span>{numInput(cfg.nA, (nA) => set({ nA }), t["users_a"])}
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13 }}>
            <span style={{ color: "var(--muted)" }}>{t["users_b"]}</span>{numInput(cfg.nB, (nB) => set({ nB }), t["users_b"])}
          </label>
        </div>
        <Seg label={t["planned"]} value={cfg.share} options={SHARES} name={(x) => `${Math.round(x * 100)}/${Math.round((1 - x) * 100)}`} on={(share) => set({ share })} />
        <div className="stat-row" style={{ marginTop: 8 }}>
          <div className="stat"><div className="k">{t["st.share"]}</div><div className="v">{Number.isFinite(s.ratio) ? `${(s.ratio * 100).toFixed(2)}%` : "—"}</div></div>
          <div className="stat"><div className="k">χ²</div><div className="v">{Number.isFinite(s.chi2) ? s.chi2.toFixed(2) : "—"}</div></div>
          <div className="stat"><div className="k">p</div><div className="v">{Number.isFinite(s.p) ? pFmt(s.p) : "—"}</div></div>
        </div>
        <p style={{ margin: "8px 0 0", fontSize: 14, fontWeight: 600, color: vColor }} aria-live="polite">{t[`verdict.${verdict}`]}</p>
      </Panel>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{fmt(t["note"], { m: MEAN })}</p>
    </div>
  );
}

function lookTicks(L: number): number[] {
  if (L <= 1) return [1];
  const step = L <= 8 ? 1 : L <= 16 ? 2 : L <= 35 ? 5 : 10;
  const out = [1];
  for (let v = step; v < L; v += step) if (v > 1) out.push(v);
  if (out[out.length - 1] !== L) out.push(L);
  if (out.length > 2 && L - out[out.length - 2] < step / 2) out.splice(out.length - 2, 1);
  return out;
}
