import { useReducedMotion } from "motion/react";
import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { TOY, tailMean, trainRouter, type Balance, type TrainResult } from "./logic";
import { useWidth } from "./useWidth";
import { EXPERT_STYLE, expertFill, ExpertDefs } from "./palette";

const MODES: Balance[] = ["none", "aux", "bias"];
const KS = [1, 2, 3, 4] as const;
const ALPHAS = [0.01, 0.03, 0.1, 0.3, 1] as const;
const GAMMA = 0.05;
const TYPES = "ABCDEFGH";

interface Cfg { experts: number; k: number; cf: number; mode: Balance; alpha: number; step: number }
const BASE: Cfg = { experts: 8, k: 2, cf: 1.25, mode: "none", alpha: 0.3, step: 0 };
// Guided tour. Captions are computed from the training runs for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "route", cfg: BASE },
  { key: "cf", cfg: { ...BASE, cf: 2 } },
  { key: "collapse", cfg: { ...BASE, k: 1, step: TOY.steps } },
  { key: "aux", cfg: { ...BASE, k: 1, mode: "aux", step: TOY.steps } },
  { key: "bias", cfg: { ...BASE, k: 1, mode: "bias", step: TOY.steps } },
];

const pct = (x: number) => (x * 100 < 9.95 ? (x * 100).toFixed(1) : String(Math.round(x * 100)));
const n2 = (x: number) => x.toFixed(2);

const cache = new Map<string, TrainResult>();
function run(c: Pick<Cfg, "experts" | "k" | "cf" | "mode" | "alpha">): TrainResult {
  const key = `${c.experts}|${c.k}|${c.cf}|${c.mode}|${c.mode === "aux" ? c.alpha : 0}`;
  let r = cache.get(key);
  if (!r) {
    r = trainRouter({ experts: c.experts, k: c.k, cf: c.cf, mode: c.mode, alpha: c.alpha, gamma: GAMMA });
    if (cache.size > 40) cache.clear();
    cache.set(key, r);
  }
  return r;
}

/** t = strings from src/i18n/viz/moe.yaml under "router." */
export default function RouterPlayground({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [playing, setPlaying] = useState(false);
  const [gridRef, gw] = useWidth<HTMLDivElement>(640);
  const [lineRef, lw] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);

  const go = (i: number) => { setPlaying(false); setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const k = Math.min(cfg.k, cfg.experts);
  const runCfg = useDeferredValue({ experts: cfg.experts, k, cf: cfg.cf, mode: cfg.mode, alpha: cfg.alpha });
  const res = useMemo(() => run(runCfg), [runCfg.experts, runCfg.k, runCfg.cf, runCfg.mode, runCfg.alpha]); // eslint-disable-line react-hooks/exhaustive-deps
  const step = Math.min(cfg.step, res.steps.length - 1);
  const rec = res.steps[step];
  const N = runCfg.experts, kk = runCfg.k, T = res.toy.X.length;

  // play: advance the training step (jumps straight to the end with reduced motion)
  const timer = useRef<number | null>(null);
  useEffect(() => {
    if (!playing) return;
    if (reduce) { setCfg((o) => ({ ...o, step: TOY.steps })); setPlaying(false); return; }
    timer.current = window.setInterval(() => {
      setCfg((o) => {
        const nxt = Math.min(TOY.steps, o.step + 5);
        if (nxt >= TOY.steps) setPlaying(false);
        return { ...o, step: nxt };
      });
    }, 40);
    return () => { if (timer.current) window.clearInterval(timer.current); };
  }, [playing, reduce]);

  // ---------- numbers for captions ----------
  const mean = (T * kk) / N;
  const dead = rec.load.filter((l) => l === 0).length;
  const dropped = Math.round(rec.dropRate * T * kk);
  const maxLoad = Math.max(...rec.load);
  const slots = N * res.cap;
  const usedReal = rec.load.reduce((a, l) => a + Math.min(l, res.cap), 0); // slots that hold a token
  const caption = (() => {
    const base = {
      N, k: kk, cf: cfg.cf, T, cap: res.cap, mean: n2(mean), max: maxLoad, mm: n2(rec.maxMean), dropped, drop: pct(rec.dropRate),
      dead, H: n2(rec.entropy), aux: n2(rec.aux), loss: rec.taskLoss.toFixed(3), step, steps: TOY.steps, slots, used: usedReal,
      waste: pct(1 - usedReal / slots), types: TOY.types, perType: T / TOY.types, alpha: cfg.alpha, gamma: GAMMA,
    };
    if (tour === null) return fmt(t["cap.free"], base);
    const key = STEPS[tour].key;
    if (key === "cf") {
      const r1 = run({ ...runCfg, cf: 1 }), r125 = run({ ...runCfg, cf: 1.25 });
      return fmt(t["cap.cf"], { ...base, drop1: pct(r1.steps[0].dropRate), cap1: r1.cap, drop125: pct(r125.steps[0].dropRate) });
    }
    if (key === "collapse") {
      return fmt(t["cap.collapse"], { ...base, mm0: n2(res.steps[0].maxMean), mmT: n2(tailMean(res, "maxMean")), dropT: pct(tailMean(res, "dropRate")) });
    }
    if (key === "aux" || key === "bias") {
      const none = run({ ...runCfg, mode: "none" }), weak = run({ ...runCfg, mode: "aux", alpha: 0.01 });
      return fmt(t[`cap.${key}`], {
        ...base, mmT: n2(tailMean(res, "maxMean")), dropT: pct(tailMean(res, "dropRate")), lossT: tailMean(res, "taskLoss").toFixed(3),
        mmNone: n2(tailMean(none, "maxMean")), lossNone: tailMean(none, "taskLoss").toFixed(3), mmWeak: n2(tailMean(weak, "maxMean")),
      });
    }
    return fmt(t[`cap.${key}`], base);
  })();

  // ---------- token grid geometry (1 SVG unit = 1 CSS px) ----------
  const cols = T / TOY.types, rows = TOY.types;
  const gl = 22, gap = 2;
  const cell = Math.max(14, Math.min(40, Math.floor((gw - gl - gap * cols) / cols)));
  const gridW = gl + cols * (cell + gap), gridH = rows * (cell + gap);
  // token t is the (t div types)-th token of type t mod types → row = type, column = t div types
  const cells = rec.idx.map((S, tIdx) => ({ tIdx, row: tIdx % TOY.types, col: Math.floor(tIdx / TOY.types), S, kept: rec.kept[tIdx] }));

  // ---------- load bars ----------
  const barTop = 18, barH = 120, barBottom = 22;
  const bw = Math.max(12, Math.min(44, Math.floor((gw - 34) / N) - 3));
  const barsW = 34 + N * (bw + 3);
  const yMax = Math.max(res.cap, ...rec.load, 1);
  const by = (v: number) => barTop + barH - (v / yMax) * barH;

  // ---------- metric lines ----------
  const series = useMemo(() => ({
    mm: res.steps.map((s) => s.maxMean), drop: res.steps.map((s) => s.dropRate), H: res.steps.map((s) => s.entropy),
  }), [res]);
  const panels = [
    { key: "mm", vals: series.mm, max: Math.max(2, ...series.mm), fmtv: n2, ref: 1 },
    { key: "drop", vals: series.drop, max: Math.max(0.1, ...series.drop), fmtv: (v: number) => `${pct(v)}%`, ref: 0 },
    { key: "H", vals: series.H, max: 1, fmtv: n2, ref: null as number | null },
  ];
  const pW = Math.max(150, Math.min(260, Math.floor((lw - 16) / 3)));
  const pH = 70;
  const perRow = Math.max(1, Math.floor(lw / (pW + 8)));
  const tr = reduce ? undefined : "height .25s ease, y .25s ease";

  const range = (label: string, value: string, min: number, max: number, stepv: number, v: number, on: (v: number) => void, aria: string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 34, flex: "none", fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 320 }} type="range" min={min} max={max} step={stepv} value={v}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );

  return (
    <div className="viz card moe-viz">
      <style>{EXPERT_STYLE}</style>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {fmt(t["sub"], { T, types: TOY.types, dim: TOY.dim, steps: TOY.steps })}
      </p>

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

      <div className="controls" style={{ marginTop: 12 }}>
        <span>{t["mode"]}</span>
        <span className="seg" role="group" aria-label={t["mode"]}>
          {MODES.map((m) => <button key={m} aria-pressed={cfg.mode === m} onClick={() => set({ mode: m })}>{t[`mode.${m}`]}</button>)}
        </span>
        {cfg.mode === "aux" && (
          <>
            <span>α</span>
            <span className="seg" role="group" aria-label={t["alpha_aria"]}>
              {ALPHAS.map((a) => <button key={a} aria-pressed={cfg.alpha === a} onClick={() => set({ alpha: a })}>{a}</button>)}
            </span>
          </>
        )}
      </div>
      <div className="controls">
        <span>{t["k"]}</span>
        <span className="seg" role="group" aria-label={t["k"]}>
          {KS.map((v) => <button key={v} aria-pressed={k === v} disabled={v > cfg.experts} onClick={() => set({ k: v })}>{v}</button>)}
        </span>
        {range(t["experts"], String(cfg.experts), 4, 16, 1, cfg.experts, (v) => set({ experts: v }), t["experts_aria"])}
        {range(t["cf"], cfg.cf.toFixed(2), 0.5, 3, 0.25, cfg.cf, (v) => set({ cf: v }), t["cf_aria"])}
      </div>
      <div className="controls">
        <button className="btn" onClick={() => { if (cfg.step >= TOY.steps) setCfg((o) => ({ ...o, step: 0 })); setTour(null); setPlaying((p) => !p); }}>
          {playing ? t["pause"] : t["play"]}
        </button>
        {range(t["train_step"], String(step), 0, TOY.steps, 1, step, (v) => { setPlaying(false); set({ step: v }); }, t["train_step_aria"])}
      </div>

      {/* ---------- token grid ---------- */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "10px 0 4px" }}>{fmt(t["grid.title"], { k: kk })}</p>
      <div ref={gridRef} style={{ width: "100%", minWidth: 0 }}>
        <svg viewBox={`0 0 ${gridW} ${gridH}`} width={gridW} height={gridH} style={{ display: "block", maxWidth: "100%", fontSize: 10 }}
          role="img" aria-label={fmt(t["grid.aria"], { T, types: TOY.types, dropped })}>
          <ExpertDefs />
          {Array.from({ length: rows }, (_, r) => (
            <text key={r} x={gl - 6} y={r * (cell + gap) + cell / 2 + 4} textAnchor="end" fill="var(--muted)" fontSize={11}>{TYPES[r]}</text>
          ))}
          {cells.map(({ tIdx, row, col, S, kept }) => {
            const x = gl + col * (cell + gap), y = row * (cell + gap), sh = cell / S.length;
            const tip = fmt(t["grid.tip"], {
              type: TYPES[row], n: col + 1,
              experts: S.map((e, j) => `${e + 1}${kept[j] ? "" : ` (${t["grid.dropped"]})`}`).join(", "),
            });
            return (
              <g key={tIdx}>
                <title>{tip}</title>
                {S.map((e, j) => (
                  <g key={j}>
                    <rect x={x} y={y + j * sh} width={cell} height={Math.max(1, sh - (j < S.length - 1 ? 1 : 0))}
                      fill={kept[j] ? expertFill(e) : "var(--surface-2)"} rx={j === 0 ? 3 : 0} />
                    {kept[j] && e >= 8 && <rect x={x} y={y + j * sh} width={cell} height={sh} fill="url(#moe-hatch-light)" />}
                    {!kept[j] && <rect x={x + 0.75} y={y + j * sh + 0.75} width={cell - 1.5} height={Math.max(0.5, sh - 1.5)} fill="url(#moe-drop)" stroke="var(--bad)" strokeWidth={1.5} />}
                  </g>
                ))}
                {cell >= 18 && (
                  <text x={x + cell / 2} y={y + Math.min(cell, sh) / 2 + 3.5} textAnchor="middle" fontSize={cell >= 26 ? 10.5 : 9} fontWeight={650}
                    fill="var(--text)" stroke="var(--surface)" strokeWidth={2.5} paintOrder="stroke">{S[0] + 1}</text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 6 }}>
        <span>{t["legend.cell"]}</span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={14} height={12} aria-hidden="true"><ExpertDefs /><rect x={1} y={1} width={12} height={10} fill="url(#moe-drop)" stroke="var(--bad)" strokeWidth={1.5} /></svg>
          {t["legend.drop"]}
        </span>
        {N > 8 && <span>{t["legend.hatch"]}</span>}
      </div>

      {/* ---------- load per expert ---------- */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{fmt(t["bars.title"], { cap: res.cap })}</p>
      <svg viewBox={`0 0 ${barsW} ${barTop + barH + barBottom}`} width={barsW} height={barTop + barH + barBottom}
        style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }} role="img"
        aria-label={fmt(t["bars.aria"], { loads: rec.load.join(", "), cap: res.cap })}>
        <ExpertDefs />
        <line x1={30} x2={barsW} y1={by(0)} y2={by(0)} stroke="var(--border)" />
        <text x={26} y={by(0) + 4} textAnchor="end" fill="var(--muted)">0</text>
        {Math.abs(by(yMax) - by(res.cap)) > 12 && <text x={26} y={by(yMax) + 4} textAnchor="end" fill="var(--muted)">{yMax}</text>}
        {rec.load.map((l, e) => {
          const x = 34 + e * (bw + 3), keptH = Math.min(l, res.cap), over = Math.max(0, l - res.cap);
          return (
            <g key={e}>
              <title>{fmt(t["bars.tip"], { e: e + 1, l, kept: keptH, over })}</title>
              <rect x={x} y={by(keptH)} width={bw} height={by(0) - by(keptH)} fill={expertFill(e)} rx={2} style={{ transition: tr }} />
              {e >= 8 && keptH > 0 && <rect x={x} y={by(keptH)} width={bw} height={by(0) - by(keptH)} fill="url(#moe-hatch-light)" />}
              {over > 0 && <rect x={x + 0.75} y={by(l)} width={bw - 1.5} height={by(keptH) - by(l) - 1} fill="url(#moe-drop)" stroke="var(--bad)" strokeWidth={1.5} />}
              <text x={x + bw / 2} y={by(0) + 14} textAnchor="middle" fill="var(--muted)">{e + 1}</text>
              {bw >= 18 && <text x={x + bw / 2} y={by(l) - 4} textAnchor="middle" fill="var(--text)" fontSize={10}>{l}</text>}
            </g>
          );
        })}
        <line x1={30} x2={barsW} y1={by(res.cap)} y2={by(res.cap)} stroke="var(--text)" strokeDasharray="4 3" strokeWidth={1.4}>
          <title>{fmt(t["bars.cap"], { cap: res.cap })}</title>
        </line>
        <line x1={30} x2={barsW} y1={by(mean)} y2={by(mean)} stroke="var(--muted)" strokeDasharray="1 3" strokeWidth={1.2} />
        <text x={26} y={by(res.cap) + 4} textAnchor="end" fill="var(--text)" fontWeight={650}>{res.cap}</text>
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
        <span>{t["legend.capline"]}</span><span>{fmt(t["legend.mean"], { mean: n2(mean) })}</span>
      </div>

      {/* ---------- stats ---------- */}
      <div className="stat-row" style={{ marginTop: 12 }}>
        {[
          { k: "mm", v: n2(rec.maxMean) }, { k: "drop", v: `${pct(rec.dropRate)}%` }, { k: "dead", v: String(dead) },
          { k: "H", v: n2(rec.entropy) }, { k: "aux", v: n2(rec.aux) }, { k: "loss", v: rec.taskLoss.toFixed(3) },
        ].map((s) => (
          <div key={s.k} className="stat" style={{ flex: "1 1 96px", minWidth: 0 }}>
            <div className="k">{t[`stat.${s.k}`]}</div><div className="v">{s.v}</div>
          </div>
        ))}
      </div>

      {/* ---------- metrics over training ---------- */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{t["lines.title"]}</p>
      <div ref={lineRef} style={{ display: "flex", flexWrap: "wrap", gap: 8, width: "100%", minWidth: 0 }}>
        {panels.map((p) => {
          const x = (s: number) => 4 + (s / TOY.steps) * (pW - 8);
          const y = (v: number) => 14 + (1 - v / p.max) * (pH - 22);
          const d = p.vals.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
          const w = perRow >= 3 ? pW : Math.min(lw, 320);
          return (
            <svg key={p.key} viewBox={`0 0 ${pW} ${pH}`} width={w} height={(pH * w) / pW} style={{ display: "block", maxWidth: "100%", fontSize: 10.5, background: "var(--surface-2)", borderRadius: 6 }}
              role="img" aria-label={fmt(t["lines.aria"], { name: t[`stat.${p.key}`], v: p.fmtv(p.vals[step]), step })}>
              <text x={6} y={11} fill="var(--muted)">{t[`stat.${p.key}`]}</text>
              <text x={pW - 6} y={11} textAnchor="end" fill="var(--text)" fontWeight={650}>{p.fmtv(p.vals[step])}</text>
              {p.ref !== null && <line x1={4} x2={pW - 4} y1={y(p.ref)} y2={y(p.ref)} stroke="var(--border)" strokeDasharray="2 3" />}
              <path d={d} fill="none" stroke="var(--accent)" strokeWidth={1.8} strokeLinejoin="round" />
              <line x1={x(step)} x2={x(step)} y1={14} y2={pH - 8} stroke="var(--text)" strokeWidth={1} opacity={0.6} />
              <circle cx={x(step)} cy={y(p.vals[step])} r={3} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1.5} />
            </svg>
          );
        })}
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{fmt(t["note"], { gamma: GAMMA, T, types: TOY.types })}</p>
    </div>
  );
}
