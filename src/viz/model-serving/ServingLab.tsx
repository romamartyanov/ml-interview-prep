import { scaleLinear, scaleLog } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useEffect, useId, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import {
  SIGMA, SIM_N, WARM, capacity, costPer1k, fanoutSlow, mm1Factor, mmc, shareAbove, simulate, sweep, type Noise, type ServeCfg, type ServeResult,
} from "./logic";
import { Badge, Panel, Range, Seg, Swatch, Tour, msu, ms, n0, nearest, niceMax, pct, rps, stepFrom, usd } from "./ui";

interface Cfg {
  overhead: number; perItem: number; noise: Noise; lambda: number; c: number; B: number; T: number; slo: number; price: number;
}
type Preset = "cpu" | "gpu";
const PRESETS: Record<Preset, Pick<Cfg, "overhead" | "perItem" | "price">> = {
  cpu: { overhead: 1, perItem: 9, price: 0.2 },
  gpu: { overhead: 30, perItem: 2, price: 2.5 },
};
const GPU_BASE: Cfg = { ...PRESETS.gpu, noise: "lognormal", lambda: 200, c: 2, B: 8, T: 10, slo: 150 };
// Guided tour: each step is a full setting of the controls. Captions are computed from logic for these settings.
const STEPS: { key: string; cfg: Cfg; fan?: { n: number; p: number } }[] = [
  { key: "util", cfg: { ...PRESETS.cpu, noise: "exp", lambda: 80, c: 1, B: 1, T: 0, slo: 100 } },
  { key: "batch", cfg: { ...PRESETS.gpu, noise: "lognormal", lambda: 5, c: 1, B: 16, T: 20, slo: 150 } },
  { key: "timeout", cfg: { ...PRESETS.gpu, noise: "lognormal", lambda: 500, c: 4, B: 16, T: 5, slo: 150 } },
  { key: "scale", cfg: GPU_BASE },
  { key: "fanout", cfg: { ...GPU_BASE, slo: 100 }, fan: { n: 100, p: 0.01 } },
];
const LAMBDAS = [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000];
const CS = [1, 2, 3, 4, 6, 8];
const BS = [1, 2, 4, 8, 16, 32] as const;
const TS = [0, 1, 2, 5, 10, 20, 50, 100];
const OVERHEADS = [0, 1, 2, 5, 10, 20, 30, 50];
const PER_ITEMS = [0.5, 1, 2, 5, 9, 10, 20];
const SLOS = [20, 50, 75, 100, 150, 200, 300, 500, 1000];
const PRICES = [0.1, 0.2, 0.5, 1, 2.5, 4, 8];
const NOISES: Noise[] = ["fixed", "lognormal", "exp"];
const FAN_N = [1, 2, 5, 10, 20, 50, 100, 200];
const FAN_P = [0.001, 0.005, 0.01, 0.02, 0.05];
const T_TRY = [0, 2, 5, 10, 20, 50]; // timeouts compared in the "timeout" step
const LOW_LAMBDA = 50;

const SIM = "var(--accent)";
const REF = "var(--pos)";
const SLO_C = "var(--bad)";

/** t = strings from src/i18n/viz/model-serving.yaml under "lab." */
export default function ServingLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(STEPS[0].cfg);
  const [fan, setFan] = useState({ n: 100, p: 0.01 as number | "sim" });
  const [tour, setTour] = useState<number | null>(0);
  const [touched, setTouched] = useState(false);

  useEffect(() => {
    const i = stepFrom(["step"], STEPS.length);
    if (i !== null) { setCfg(STEPS[i].cfg); setTour(i); if (STEPS[i].fan) setFan(STEPS[i].fan!); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); if (STEPS[i].fan) setFan(STEPS[i].fan!); setTouched(true); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); setTouched(true); };
  const tr = reduce || !touched ? undefined : "transform .3s ease";
  const unit = t["ms"];
  const M = (v: number) => msu(v, unit);

  const sim: ServeCfg = { lambda: cfg.lambda, c: cfg.c, B: cfg.B, T: cfg.T, overhead: cfg.overhead, perItem: cfg.perItem, noise: cfg.noise };
  const r = useMemo(() => simulate(sim), [cfg.lambda, cfg.c, cfg.B, cfg.T, cfg.overhead, cfg.perItem, cfg.noise]);
  const sw = useMemo(() => sweep(sim), [cfg.c, cfg.B, cfg.T, cfg.overhead, cfg.perItem, cfg.noise]);
  const over = shareAbove(r.lat, cfg.slo);
  const served = Math.min(r.throughput, r.capacity);
  const cost = costPer1k(cfg.price, cfg.c, served);
  const s1 = cfg.overhead + cfg.perItem; // one request alone, ms
  const mu1 = 1000 / s1;
  const preset = (Object.keys(PRESETS) as Preset[]).find((k) => PRESETS[k].overhead === cfg.overhead && PRESETS[k].perItem === cfg.perItem) ?? null;
  const key = tour === null ? null : STEPS[tour].key;

  // ---------- caption numbers (all from logic) ----------
  const timeoutRows = useMemo(() => {
    if (key !== "timeout") return null;
    const at = (lambda: number, T: number) => simulate({ ...sim, lambda, T });
    return { busy: T_TRY.map((T) => ({ T, r: at(cfg.lambda, T) })), low: T_TRY.map((T) => ({ T, r: at(LOW_LAMBDA, T) })) };
  }, [key, cfg]);
  const scaleRows = useMemo(() => {
    if (key !== "scale" && key !== "fanout") return null;
    const base = { ...sim, c: 1, B: 8 };
    return [base, { ...base, B: 16 }, { ...base, c: 2 }].map((s) => ({ s, r: simulate(s) }));
  }, [key, cfg]);
  const b1 = useMemo(() => (key === "batch" ? simulate({ ...sim, B: 1 }) : null), [key, cfg]);

  const pSim = over;
  const fanP = fan.p === "sim" ? pSim : fan.p;
  const caption = (() => {
    if (key === "util") {
      const f = mmc(cfg.c, cfg.lambda, mu1);
      const k = (rho: number) => Number(mm1Factor(rho).toFixed(1));
      return fmt(t["cap.util"], {
        s: ms(s1), cap: rps(r.capacity), lambda: cfg.lambda, u: pct(r.util), W: ms(r.mean), Wf: ms(f.mean), p99: ms(r.p99), p99f: ms(f.p99),
        k50: k(0.5), k80: k(0.8), k90: k(0.9), k95: k(0.95), w50: ms(k(0.5) * s1), w90: ms(k(0.9) * s1), w95: ms(k(0.95) * s1),
      });
    }
    if (key === "batch" && b1) {
      const c1 = capacity(cfg.c, 1, cfg.overhead, cfg.perItem);
      return fmt(t["cap.batch"], {
        o: cfg.overhead, p: cfg.perItem, B: cfg.B, cap1: rps(c1), capB: rps(r.capacity), x: (r.capacity / c1).toFixed(1), lambda: cfg.lambda,
        T: cfg.T, mb: r.meanBatch.toFixed(1), bw: ms(r.batchWait), p50: ms(r.p50), p50b1: ms(b1.p50), s1: ms(s1), sB: ms(cfg.overhead + cfg.perItem * cfg.B),
      });
    }
    if (key === "timeout" && timeoutRows) {
      const best = (rows: { T: number; r: ServeResult }[]) => rows.reduce((a, b) => (b.r.p99 < a.r.p99 ? b : a));
      const b = best(timeoutRows.busy), l = best(timeoutRows.low);
      const row = (rows: { T: number; r: ServeResult }[], T: number) => rows.find((x) => x.T === T)!.r;
      const last = T_TRY[T_TRY.length - 1];
      return fmt(t["cap.timeout"], {
        c: cfg.c, lambda: cfg.lambda, b0: row(timeoutRows.busy, 0).meanBatch.toFixed(1), p0: ms(row(timeoutRows.busy, 0).p99),
        Tb: b.T, bb: b.r.meanBatch.toFixed(1), pb: ms(b.r.p99), list: T_TRY.join(", "), Tl: last,
        bl: row(timeoutRows.busy, last).meanBatch.toFixed(1), pl: ms(row(timeoutRows.busy, last).p99), o: cfg.overhead,
        low: LOW_LAMBDA, Tlow: l.T, plow: ms(l.r.p99), plowl: ms(row(timeoutRows.low, last).p99),
      });
    }
    if (key === "scale" && scaleRows) {
      const [a, bb, cc] = scaleRows;
      const ok = (x: ServeResult) => x.stable && x.p99 <= cfg.slo;
      const verdict = ok(bb.r) && ok(cc.r) ? "both" : ok(cc.r) ? "replicas" : ok(bb.r) ? "batch" : "neither";
      const c = (x: { s: ServeCfg; r: ServeResult }) => costPer1k(cfg.price, x.s.c, Math.min(x.r.throughput, x.r.capacity));
      return fmt(t["cap.scale"], {
        lambda: cfg.lambda, cap0: rps(a.r.capacity), capB: rps(bb.r.capacity), pB: ms(bb.r.p99), cB: usd(c(bb)), capC: rps(cc.r.capacity),
        pC: ms(cc.r.p99), cC: usd(c(cc)), x: (c(cc) / c(bb)).toFixed(1), price: cfg.price, slo: cfg.slo, verdict: t[`verdict.${verdict}`],
        mbB: bb.r.meanBatch.toFixed(1), mbC: cc.r.meanBatch.toFixed(1),
      });
    }
    if (key === "fanout") {
      const p = 0.01, n = 100;
      const each = 1 - Math.pow(1 - p, 1 / n);
      return fmt(t["cap.fanout"], {
        n, p: pct(p), k: (1 - p).toFixed(2), P: pct(fanoutSlow(p, n)), P10: pct(fanoutSlow(p, 10)), q: (each * 100).toFixed(3),
        ps: pct(pSim), slo: cfg.slo, Ps: pct(fanoutSlow(pSim, n)),
      });
    }
    if (!r.stable) return fmt(t["cap.free_over"], { lambda: cfg.lambda, cap: rps(r.capacity) });
    return fmt(t["cap.free"], {
      lambda: cfg.lambda, c: cfg.c, B: cfg.B, T: cfg.T, load: pct(r.load), p99: ms(r.p99), over: pct(over), slo: cfg.slo, cost: usd(cost),
    });
  })();

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub"><Badge>{t["badge"]}</Badge>{fmt(t["sub"], { n: n0(SIM_N) })}</p>

      <Tour t={t} keys={STEPS.map((s) => s.key)} tour={tour} go={go} caption={caption} />

      {/* controls */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 250px), 1fr))", gap: "2px 18px", marginTop: 12 }}>
        <Seg label={t["preset"]} value={preset} options={["cpu", "gpu"] as Preset[]} name={(p) => t[`preset.${p}`]}
          on={(p) => set({ ...PRESETS[p], ...(p === "cpu" ? { B: 1, T: 0, slo: 100, lambda: 60, c: 1 } : { B: 8, T: 10, slo: 150, lambda: 200, c: 2 }) })} />
        <Seg label={t["noise"]} value={cfg.noise} options={NOISES} name={(n) => t[`noise.${n}`]} on={(noise) => set({ noise })} />
        <Range label={t["lambda"]} value={fmt(t["per_s"], { v: cfg.lambda })} aria={t["lambda_aria"]} min={0} max={LAMBDAS.length - 1} step={1}
          pos={nearest(LAMBDAS, cfg.lambda)} on={(v) => set({ lambda: LAMBDAS[v] })} />
        <Range label={t["c"]} value={String(cfg.c)} aria={t["c_aria"]} min={0} max={CS.length - 1} step={1}
          pos={nearest(CS, cfg.c)} on={(v) => set({ c: CS[v] })} />
        <Range label={t["B"]} value={String(cfg.B)} aria={t["B_aria"]} min={0} max={BS.length - 1} step={1}
          pos={nearest(BS, cfg.B)} on={(v) => set({ B: BS[v] })} />
        <Range label={t["T"]} value={`${cfg.T} ${unit}`} aria={t["T_aria"]} min={0} max={TS.length - 1} step={1}
          pos={nearest(TS, cfg.T)} on={(v) => set({ T: TS[v] })} />
        <Range label={t["overhead"]} value={`${cfg.overhead} ${unit}`} aria={t["overhead_aria"]} min={0} max={OVERHEADS.length - 1} step={1}
          pos={nearest(OVERHEADS, cfg.overhead)} on={(v) => set({ overhead: OVERHEADS[v] })} />
        <Range label={t["per_item"]} value={`${cfg.perItem} ${unit}`} aria={t["per_item_aria"]} min={0} max={PER_ITEMS.length - 1} step={1}
          pos={nearest(PER_ITEMS, cfg.perItem)} on={(v) => set({ perItem: PER_ITEMS[v] })} />
        <Range label={t["slo"]} value={`${cfg.slo} ${unit}`} aria={t["slo_aria"]} min={0} max={SLOS.length - 1} step={1}
          pos={nearest(SLOS, cfg.slo)} on={(v) => set({ slo: SLOS[v] })} />
        <Range label={t["price"]} value={`$${cfg.price}`} aria={t["price_aria"]} min={0} max={PRICES.length - 1} step={1}
          pos={nearest(PRICES, cfg.price)} on={(v) => set({ price: PRICES[v] })} />
      </div>
      <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "var(--muted)" }}>
        {fmt(t["batch_hint"], { o: cfg.overhead, p: cfg.perItem, B: cfg.B, sB: ms(cfg.overhead + cfg.perItem * cfg.B), cap: rps(r.capacity), c: cfg.c })}
      </p>

      {!r.stable && (
        <p role="status" style={{ margin: "10px 0 0", padding: "6px 10px", borderRadius: 8, border: `1px solid ${SLO_C}`, color: SLO_C, fontSize: 13.5 }}>
          {fmt(t["overloaded"], { lambda: cfg.lambda, cap: rps(r.capacity) })}
        </p>
      )}

      {/* stat row */}
      <div className="stat-row" style={{ marginTop: 12, display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(max(140px, 30%), 1fr))" }}>
        <Stat k={t["stat.thr"]} v={fmt(t["per_s"], { v: rps(served) })} sub={fmt(t["stat.thr_sub"], { cap: rps(r.capacity), load: pct(r.load) })} />
        <Stat k={t["stat.util"]} v={`${pct(Math.min(1, r.util))}%`} sub={fmt(t["stat.util_sub"], { mb: r.meanBatch.toFixed(1), B: cfg.B })} />
        <Stat k={t["stat.L"]} v={r.L < 10 ? r.L.toFixed(2) : r.L.toFixed(1)}
          sub={fmt(t["stat.L_sub"], { lambda: cfg.lambda, W: ms(r.mean), lw: r.lambdaW < 10 ? r.lambdaW.toFixed(2) : r.lambdaW.toFixed(1) })} />
        <Stat k={t["stat.lat"]} v={M(r.mean)} sub={fmt(t["stat.lat_sub"], { q: ms(r.queueWait), b: ms(r.batchWait), c: ms(r.compute) })} />
        <Stat k={fmt(t["stat.over"], { slo: cfg.slo })} v={`${pct(over)}%`} color={r.p99 <= cfg.slo && r.stable ? "var(--ok)" : SLO_C}
          sub={fmt(t["stat.over_sub"], { p50: ms(r.p50), p95: ms(r.p95), p99: ms(r.p99) })} />
        <Stat k={t["stat.cost"]} v={usd(cost)} sub={fmt(t["stat.cost_sub"], { c: cfg.c, price: cfg.price, thr: rps(served) })} />
      </div>

      <Panel title={t["hist"]} sub={fmt(t["hist_sub"], { n: n0(r.lat.length) })}>
        <Histogram r={r} slo={cfg.slo} t={t} />
      </Panel>

      <Panel title={t["curve"]} sub={t["curve_sub"]}>
        <LoadCurve t={t} cfg={cfg} r={r} sw={sw} mu1={mu1} tr={tr} />
      </Panel>

      <Panel title={t["fan"]} sub={t["fan_sub"]}>
        <FanOut t={t} n={fan.n} p={fanP} pSim={pSim} slo={cfg.slo} isSim={fan.p === "sim"}
          setN={(n) => setFan((f) => ({ ...f, n }))} setP={(p) => setFan((f) => ({ ...f, p }))} />
      </Panel>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{fmt(t["note"], { sigma: SIGMA, warm: Math.round(WARM * 100) })}</p>
    </div>
  );
}

function Stat({ k, v, sub, color }: { k: string; v: string; sub: string; color?: string }) {
  return (
    <div className="stat" style={{ minWidth: 0 }}>
      <div className="k">{k}</div>
      <div className="v" style={color ? { color } : undefined}>{v}</div>
      <div style={{ fontSize: 11.5, color: "var(--muted)", lineHeight: 1.35, marginTop: 2 }}>{sub}</div>
    </div>
  );
}

// ---------- (a) latency histogram with p50 / p95 / p99 and the SLO ----------
function Histogram({ r, slo, t }: { r: ServeResult; slo: number; t: Record<string, string> }) {
  const [ref, w] = useWidth<HTMLDivElement>(640, 260);
  const clip = useId().replace(/:/g, "");
  const BINS = 40;
  const ml = 40, mr = 10, mt = 54, mb = 30, H = 230;
  const xMax = niceMax(Math.max(r.p99 * 1.25, slo * 1.12));
  const bw = xMax / BINS;
  const counts = new Array(BINS).fill(0);
  let overflow = 0;
  for (const l of r.lat) {
    if (l >= xMax) overflow++;
    counts[Math.min(BINS - 1, Math.floor(l / bw))]++;
  }
  const n = r.lat.length;
  const yTop = niceMax(Math.max(...counts) / n);
  const sx = scaleLinear().domain([0, xMax]).range([ml, w - mr]);
  const sy = scaleLinear().domain([0, yTop]).range([H - mb, mt]);
  const yTicks = sy.ticks(3);
  const xTicks = sx.ticks(Math.max(3, Math.floor((w - ml - mr) / 70)));
  const marks = [
    { k: "p50", v: r.p50, color: "var(--text)" },
    { k: "p95", v: r.p95, color: "var(--text)" },
    { k: "p99", v: r.p99, color: "var(--text)" },
    { k: "SLO", v: slo, color: SLO_C },
  ].sort((a, b) => a.v - b.v);
  const unit = t["ms"];
  return (
    <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
      <svg viewBox={`0 0 ${w} ${H}`} width="100%" role="img" style={{ display: "block", fontSize: 10.5 }}
        aria-label={fmt(t["hist_aria"], { p50: ms(r.p50), p95: ms(r.p95), p99: ms(r.p99), slo, over: pct(shareAbove(r.lat, slo)) })}>
        <defs><clipPath id={clip}><rect x={ml} y={mt} width={w - ml - mr} height={H - mb - mt} /></clipPath></defs>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={ml} x2={w - mr} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{`${Math.round(v * 1000) / 10}%`}</text>
          </g>
        ))}
        <g clipPath={`url(#${clip})`}>
          {counts.map((cnt, i) => {
            const x0 = sx(i * bw), x1 = sx((i + 1) * bw);
            const bad = (i + 0.5) * bw > slo;
            return <rect key={i} x={x0 + 0.5} width={Math.max(0.5, x1 - x0 - 1)} y={sy(cnt / n)} height={sy(0) - sy(cnt / n)}
              fill={bad ? SLO_C : SIM} opacity={bad ? 0.55 : 0.6} />;
          })}
        </g>
        <line x1={ml} x2={w - mr} y1={sy(0)} y2={sy(0)} stroke="var(--border)" />
        {xTicks.map((v) => <text key={v} x={sx(v)} y={H - mb + 13} textAnchor="middle" fill="var(--muted)">{v}</text>)}
        <text x={w - mr} y={H - 3} textAnchor="end" fill="var(--muted)">{fmt(t["hist_x"], { unit })}</text>
        {overflow > 0 && (
          <text x={w - mr - 2} y={sy(counts[BINS - 1] / n) - 4} textAnchor="end" fill="var(--muted)" fontSize={9.5}>
            {fmt(t["hist_over"], { n: pct(overflow / n) })}
          </text>
        )}
        {marks.map((m, i) => {
          const x = sx(Math.min(m.v, xMax));
          const y = 11 + i * 12.5;
          const label = m.k === "SLO" ? `SLO ${m.v} ${unit}` : `${m.k} ${ms(m.v)} ${unit}`;
          const right = x + 4 + label.length * 5.9 < w - mr;
          return (
            <g key={m.k}>
              <line x1={x} x2={x} y1={y + 2} y2={H - mb} stroke={m.color} strokeWidth={m.k === "SLO" ? 1.6 : 1.1}
                strokeDasharray={m.k === "SLO" ? "5 3" : "3 3"} opacity={m.k === "SLO" ? 1 : 0.7} />
              <text x={right ? x + 4 : x - 4} y={y + 6} textAnchor={right ? "start" : "end"} fill={m.color} fontWeight={600}
                stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{label}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------- (b) latency vs load: the simulation and the M/M/c formula ----------
function LoadCurve({ t, cfg, r, sw, mu1, tr }: {
  t: Record<string, string>; cfg: Cfg; r: ServeResult; sw: ReturnType<typeof sweep>; mu1: number; tr?: string;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(640, 260);
  const clip = useId().replace(/:/g, "");
  const ml = 44, mr = 12, mt = 26, mb = 32, H = 260;
  const unit = t["ms"];
  const cap = r.capacity;
  const capRef = cfg.c * mu1; // the same pool without batching
  const xMax = niceMax(Math.max(cap, cfg.lambda) * 1.04);
  const at80 = sw.find((p) => p.rho >= 0.8) ?? sw[sw.length - 1];
  const yMax = niceMax(Math.max(cfg.slo * 1.3, at80.p99 * 1.5, r.stable ? r.p99 * 1.15 : 0, sw[0].p99 * 2));
  const sx = scaleLinear().domain([0, xMax]).range([ml, w - mr]);
  const sy = scaleLinear().domain([0, yMax]).range([H - mb, mt]);
  const cy = (v: number) => sy(Math.min(v, yMax * 4));
  const path = (pts: [number, number][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${sx(a).toFixed(1)},${cy(b).toFixed(1)}`).join("");
  // formula curve: dense near the wall
  const refPts = useMemo(() => {
    const out: { l: number; mean: number; p99: number }[] = [];
    for (let i = 1; i <= 120; i++) {
      const rho = 1 - Math.pow(1 - i / 121, 1.6);
      const l = rho * capRef;
      if (l > xMax) break;
      const f = mmc(cfg.c, l, mu1);
      out.push({ l, mean: f.mean, p99: f.p99 });
    }
    return out;
  }, [cfg.c, mu1, capRef, xMax]);
  const simP99 = sw.map((p) => [p.lambda, p.p99] as [number, number]);
  const simMean = sw.map((p) => [p.lambda, p.mean] as [number, number]);
  const xTicks = sx.ticks(Math.max(3, Math.floor((w - ml - mr) / 70)));
  const yTicks = sy.ticks(4);
  const lx = sx(Math.min(cfg.lambda, xMax));
  const lRight = lx > (ml + w - mr) / 2;
  const sameWall = Math.abs(capRef - cap) / cap < 0.02;
  const pts = r.stable ? [{ v: r.p99, dash: false }, { v: r.mean, dash: true }] : [];
  return (
    <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
      <svg viewBox={`0 0 ${w} ${H}`} width="100%" role="img" style={{ display: "block", fontSize: 10.5 }}
        aria-label={fmt(t["curve_aria"], { cap: rps(cap), capRef: rps(capRef), lambda: cfg.lambda, p99: ms(r.p99), mean: ms(r.mean) })}>
        <defs><clipPath id={clip}><rect x={ml} y={mt} width={w - ml - mr} height={H - mb - mt} /></clipPath></defs>
        <rect x={ml} y={mt} width={w - mr - ml} height={H - mb - mt} fill="none" stroke="var(--border)" />
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={ml} x2={w - mr} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        {xTicks.map((v) => <text key={v} x={sx(v)} y={H - mb + 13} textAnchor="middle" fill="var(--muted)">{v}</text>)}
        <text x={w - mr} y={H - 3} textAnchor="end" fill="var(--muted)">{t["curve_x"]}</text>
        <text x={ml} y={mt - 6} fill="var(--muted)">{fmt(t["curve_y"], { unit })}</text>
        {/* SLO */}
        {cfg.slo < yMax && (
          <g>
            <line x1={ml} x2={w - mr} y1={sy(cfg.slo)} y2={sy(cfg.slo)} stroke={SLO_C} strokeDasharray="5 3" strokeWidth={1.3} />
            <text x={w - mr - 4} y={sy(cfg.slo) - 4} textAnchor="end" fill={SLO_C} fontWeight={600} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
              {`SLO ${cfg.slo} ${unit}`}
            </text>
          </g>
        )}
        {/* capacity walls */}
        <Wall x={sx(cap)} top={mt} bottom={H - mb} label={fmt(t["wall"], { v: rps(cap) })} color="var(--text)" row={0} maxX={w - mr} />
        {!sameWall && capRef < xMax && (
          <Wall x={sx(capRef)} top={mt} bottom={H - mb} label={fmt(t["wall_ref"], { v: rps(capRef) })} color={REF} row={1} maxX={w - mr} />
        )}
        <g clipPath={`url(#${clip})`}>
          <path d={path(refPts.map((p) => [p.l, p.mean]))} fill="none" stroke={REF} strokeWidth={1.5} strokeDasharray="6 4" opacity={0.9} />
          <path d={path(refPts.map((p) => [p.l, p.p99]))} fill="none" stroke={REF} strokeWidth={1.6} opacity={0.9} />
          <path d={path(simMean)} fill="none" stroke={SIM} strokeWidth={2} strokeDasharray="6 4" strokeLinejoin="round" />
          <path d={path(simP99)} fill="none" stroke={SIM} strokeWidth={2.6} strokeLinejoin="round" />
        </g>
        {/* operating point */}
        <g style={{ transform: `translateX(${lx}px)`, transition: tr }}>
          <line x1={0} x2={0} y1={mt} y2={H - mb} stroke="var(--text)" opacity={0.45} strokeDasharray="3 3" />
          <text x={lRight ? -4 : 4} y={H - mb - 6} textAnchor={lRight ? "end" : "start"} fill="var(--text)" fontWeight={600}
            stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{`λ = ${cfg.lambda}`}</text>
        </g>
        {pts.map((p, i) => p.v <= yMax ? (
          <circle key={i} r={4.2} fill="var(--surface)" stroke={SIM} strokeWidth={2.2} strokeDasharray={p.dash ? "2 1.5" : undefined}
            style={{ transform: `translate(${lx}px, ${sy(p.v)}px)`, transition: tr }} />
        ) : (
          <text key={i} x={lx + (lRight ? -6 : 6)} y={mt + 12} textAnchor={lRight ? "end" : "start"} fill={SIM} fontWeight={600}>
            {`p99 ${ms(p.v)} ${unit} ↑`}
          </text>
        ))}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, marginTop: 4 }}>
        <span><Swatch color={SIM} width={2.6} /> {t["leg.sim_p99"]}</span>
        <span><Swatch color={SIM} dash="6 4" width={2} /> {t["leg.sim_mean"]}</span>
        <span><Swatch color={REF} width={1.6} /> {t["leg.ref_p99"]}</span>
        <span><Swatch color={REF} dash="6 4" width={1.5} /> {t["leg.ref_mean"]}</span>
      </div>
      <p style={{ margin: "4px 0 0", fontSize: 12.5, color: "var(--muted)" }}>{fmt(t["ref_hint"], { s: ms(1000 / mu1), c: cfg.c })}</p>
    </div>
  );
}

function Wall({ x, top, bottom, label, color, row, maxX }: { x: number; top: number; bottom: number; label: string; color: string; row: number; maxX: number }) {
  const right = x + 6 + label.length * 6 < maxX; // put the label on the empty side (past the wall) when it fits
  return (
    <g>
      <line x1={x} x2={x} y1={top} y2={bottom} stroke={color} strokeWidth={1.2} opacity={0.6} />
      <text x={right ? x + 4 : x - 4} y={top + 12 + row * 13} textAnchor={right ? "start" : "end"} fill={color} fontWeight={600}
        stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{label}</text>
    </g>
  );
}

// ---------- (c) tail at scale ----------
function FanOut({ t, n, p, pSim, slo, isSim, setN, setP }: {
  t: Record<string, string>; n: number; p: number; pSim: number; slo: number; isSim: boolean;
  setN: (n: number) => void; setP: (p: number | "sim") => void;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(640, 260);
  const P = fanoutSlow(p, n);
  const each = 1 - Math.pow(1 - p, 1 / n);
  const ml = 40, mr = 12, mt = 10, mb = 30, H = 150;
  const sx = scaleLog().domain([1, 200]).range([ml, w - mr]);
  const sy = scaleLinear().domain([0, 1]).range([H - mb, mt]);
  const curve = Array.from({ length: 80 }, (_, i) => Math.pow(200, i / 79)).map((k) => `${sx(k).toFixed(1)},${sy(fanoutSlow(p, k)).toFixed(1)}`);
  return (
    <div ref={ref} style={{ minWidth: 0 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 250px), 1fr))", gap: "2px 18px" }}>
        <Range label={t["fan_n"]} value={String(n)} aria={t["fan_n_aria"]} min={0} max={FAN_N.length - 1} step={1}
          pos={nearest(FAN_N, n)} on={(v) => setN(FAN_N[v])} />
        <div className="controls" style={{ margin: "2px 0 4px", gap: "4px 8px" }}>
          <span style={{ color: "var(--muted)", fontSize: 13 }}>{t["fan_p"]}</span>
          <span className="seg" role="group" aria-label={t["fan_p"]}>
            {FAN_P.map((v) => <button key={v} aria-pressed={!isSim && p === v} onClick={() => setP(v)}>{`${v * 100}%`}</button>)}
            <button aria-pressed={isSim} onClick={() => setP("sim")} title={fmt(t["fan_sim_title"], { slo })}>{fmt(t["fan_sim"], { p: pct(pSim) })}</button>
          </span>
        </div>
      </div>
      <p style={{ margin: "4px 0 6px", fontSize: 14 }}>
        <strong style={{ fontSize: 17, color: P > 0.1 ? SLO_C : "var(--text)" }}>{pct(P)}%</strong>{" "}
        {fmt(t["fan_line"], { n, p: pct(p), P: pct(P), q: each * 100 < 0.1 ? (each * 100).toFixed(3) : (each * 100).toFixed(2) })}
      </p>
      <svg viewBox={`0 0 ${w} ${H}`} width="100%" role="img" style={{ display: "block", fontSize: 10.5 }}
        aria-label={fmt(t["fan_aria"], { n, p: pct(p), P: pct(P) })}>
        <rect x={ml} y={mt} width={w - ml - mr} height={H - mb - mt} fill="none" stroke="var(--border)" />
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={ml} x2={w - mr} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{`${v * 100}%`}</text>
          </g>
        ))}
        {FAN_N.map((k) => <text key={k} x={sx(k)} y={H - mb + 13} textAnchor="middle" fill="var(--muted)">{k}</text>)}
        <text x={w - mr} y={H - 3} textAnchor="end" fill="var(--muted)">{t["fan_x"]}</text>
        <polyline points={curve.join(" ")} fill="none" stroke={SLO_C} strokeWidth={2.2} />
        <circle cx={sx(n)} cy={sy(P)} r={4.2} fill="var(--surface)" stroke={SLO_C} strokeWidth={2.2} />
      </svg>
    </div>
  );
}
