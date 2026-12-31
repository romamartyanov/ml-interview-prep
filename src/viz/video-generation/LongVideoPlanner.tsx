import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import { numFmt } from "../vector-search/numfmt";
import { MODELS, PATCHES, VAES, plan, sweep, type PlanCfg } from "./logic";

const RES = { p480: [832, 480], p720: [1280, 720], ltx: [768, 512] } as const;
type ResId = keyof typeof RES;
type VaeId = keyof typeof VAES;
type PatchId = keyof typeof PATCHES;
interface Cfg {
  model: string; res: ResId; fps: number; seconds: number; vae: VaeId; patch: PatchId;
  steps: number; cfg: boolean; chunk: number; context: number; tflops: number;
}
const BASE: Cfg = { model: "wan14", res: "p720", fps: 16, seconds: 5, vae: "std", patch: "p122", steps: 50, cfg: true, chunk: 3, context: 6, tflops: 400 };
const STREAM: Cfg = { ...BASE, model: "wan13", res: "p480", steps: 4, cfg: false, chunk: 3, context: 18 };
// Guided tour. Every number in a caption is computed live from logic.ts for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "one", cfg: BASE },
  { key: "double", cfg: { ...BASE, seconds: 10 } },
  { key: "ltx", cfg: { ...BASE, model: "ltx", res: "ltx", fps: 24, vae: "ltx", patch: "p111", steps: 20 } },
  { key: "stream", cfg: STREAM },
  { key: "minute", cfg: { ...STREAM, seconds: 60 } },
];
const STEPS_OPTS = [4, 8, 20, 50] as const;
const CHUNKS = [1, 3, 5] as const;
const CONTEXTS = [0, 3, 6, 18] as const;
const TFLOPS = [400, 600, 1000] as const;
const SWEEP = Array.from({ length: 60 }, (_, i) => i + 1);

/** t = strings from src/i18n/viz/video-generation.yaml under "plan." */
export default function LongVideoPlanner({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [ref, w] = useWidth<HTMLDivElement>(640);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const m = MODELS.find((x) => x.id === cfg.model) ?? MODELS[0];
  const [W, H] = RES[cfg.res];
  const pc: PlanCfg = {
    width: W, height: H, fps: cfg.fps, seconds: cfg.seconds, vae: VAES[cfg.vae], patch: PATCHES[cfg.patch], model: m,
    steps: cfg.steps, cfg: cfg.cfg, chunk: cfg.chunk, context: cfg.context, tflops: cfg.tflops,
  };
  const p = plan(pc);
  const pts = useMemo(() => sweep(pc, SWEEP), [cfg]); // eslint-disable-line react-hooks/exhaustive-deps
  const p2 = plan({ ...pc, seconds: cfg.seconds * 2 });

  const int = nf.int, f1 = (v: number) => nf.fixed(v, 1), f2 = (v: number) => nf.fixed(v, 2);
  const gpu = (s: number) => (s >= 3600 ? `${f1(s / 3600)} ${t["unit.h"]}` : s >= 60 ? `${f1(s / 60)} ${t["unit.min"]}` : s >= 1 ? `${f1(s)} ${t["unit.s"]}` : `${int(s * 1000)} ${t["unit.ms"]}`);
  const pf = (x: number) => (x >= 1e15 ? `${f1(x / 1e15)} PFLOP` : `${f1(x / 1e12)} TFLOP`);
  const gib = (b: number) => (b >= 2 ** 30 ? `${f2(b / 2 ** 30)} GiB` : `${int(b / 2 ** 20)} MiB`);
  const latStr = cfg.vae === "std" ? "4" : "8";
  const vars: Record<string, string | number> = {
    model: t[`model.${m.id}`], req: cfg.seconds, w: W, h: H, fps: cfg.fps, sec: f2(p.outSeconds), frames: int(p.frames), T: int(p.T), nf: int(p.nf), tokens: int(p.tokens),
    lt: latStr, steps: cfg.steps, calls: p.calls, cfgs: cfg.cfg ? t["cfg.on"] : t["cfg.off"],
    oneF: pf(p.one.flops), oneG: gpu(p.one.gpuSec), oneP: gpu(p.one.perOutSec), oneA: int(100 * p.one.attnShare), perCall: pf(p.one.perCall),
    chF: pf(p.chunked.flops), chG: gpu(p.chunked.gpuSec), chP: gpu(p.chunked.perOutSec), chA: int(100 * p.chunked.attnShare),
    ratio: f1(p.attnRatio), chunk: cfg.chunk, ctx: cfg.context, chunkFr: cfg.chunk * VAES[cfg.vae].t, ctxFr: cfg.context * VAES[cfg.vae].t,
    kv: gib(p.chunked.kvBytes), kvTok: int(p.kvPerToken / 1024), tflops: cfg.tflops,
    grow: f1(p2.one.flops / p.one.flops), growCh: f1(p2.chunked.flops / p.chunked.flops), sec2: f2(p2.outSeconds),
    rt: p.chunked.perOutSec < 1 ? t["rt.yes"] : t["rt.no"],
  };
  const caption = tour === null ? fmt(t["cap.free"], vars) : fmt(t[`cap.${STEPS[tour].key}`], vars);

  // ---------- chart: GPU-seconds vs output seconds, log y ----------
  const CW = Math.max(260, w), CH = 230, padL = 52, padR = 12, padT = 10, padB = 34;
  const yTicks = [1, 10, 60, 600, 3600, 36000, 360000];
  const yLab = ["1 s", "10 s", `1 ${t["unit.min"]}`, `10 ${t["unit.min"]}`, `1 ${t["unit.h"]}`, `10 ${t["unit.h"]}`, `100 ${t["unit.h"]}`];
  const all = pts.flatMap((q) => [q.one, q.chunked]).concat(pts.map((q) => q.s));
  const lo = Math.log10(Math.max(0.1, Math.min(...all) / 1.5)), hi = Math.log10(Math.max(...all) * 1.5);
  const xMax = pts[pts.length - 1].s;
  const X = (s: number) => padL + (s / xMax) * (CW - padL - padR);
  const Y = (v: number) => padT + (1 - (Math.log10(Math.max(v, 1e-3)) - lo) / (hi - lo)) * (CH - padT - padB);
  const path = (k: "one" | "chunked") => pts.map((q, i) => `${i ? "L" : "M"}${X(q.s).toFixed(1)},${Y(q[k]).toFixed(1)}`).join("");
  const rtPath = pts.map((q, i) => `${i ? "L" : "M"}${X(q.s).toFixed(1)},${Y(q.s).toFixed(1)}`).join("");
  const cur = pts.reduce((a, q) => (Math.abs(q.s - p.outSeconds) < Math.abs(a.s - p.outSeconds) ? q : a), pts[0]);
  const ease = reduce ? undefined : "d .3s ease";

  const seg = <T extends string | number>(label: string, opts: readonly T[], val: T, on: (v: T) => void, name: (v: T) => string) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <span>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map((o) => <button key={String(o)} aria-pressed={val === o} onClick={() => on(o)}>{name(o)}</button>)}
      </span>
    </span>
  );

  return (
    <div className="viz card" ref={ref}>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      <div className="controls">
        {seg(t["model"], MODELS.map((x) => x.id), cfg.model, (v) => set({ model: v }), (v) => t[`model.${v}`])}
      </div>
      <div className="controls">
        {seg(t["res"], Object.keys(RES) as ResId[], cfg.res, (v) => set({ res: v }), (v) => `${RES[v][0]}×${RES[v][1]}`)}
        {seg(t["fps"], [16, 24] as const, cfg.fps as 16, (v) => set({ fps: v }), String)}
      </div>
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 240px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["seconds"]}</span>
          <strong style={{ minWidth: 44, flex: "none", fontVariantNumeric: "tabular-nums" }}>{cfg.seconds} {t["unit.s"]}</strong>
          <input style={{ flex: 1, minWidth: 0, maxWidth: 260 }} type="range" min={1} max={60} step={1} value={cfg.seconds}
            onChange={(e) => set({ seconds: +e.target.value })} aria-label={t["seconds_aria"]} />
        </label>
      </div>
      <div className="controls">
        {seg(t["vae"], Object.keys(VAES) as VaeId[], cfg.vae, (v) => set({ vae: v }), (v) => t[`vae.${v}`])}
        {seg(t["patch"], Object.keys(PATCHES) as PatchId[], cfg.patch, (v) => set({ patch: v }), (v) => t[`patch.${v}`])}
      </div>
      <div className="controls">
        {seg(t["steps"], STEPS_OPTS, cfg.steps as 4, (v) => set({ steps: v }), String)}
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <input type="checkbox" checked={cfg.cfg} onChange={(e) => set({ cfg: e.target.checked })} /> {t["cfg"]}
        </label>
        {seg(t["tflops"], TFLOPS, cfg.tflops as 400, (v) => set({ tflops: v }), String)}
      </div>
      <div className="controls">
        {seg(t["chunk"], CHUNKS, cfg.chunk as 3, (v) => set({ chunk: v }), String)}
        {seg(t["context"], CONTEXTS, cfg.context as 6, (v) => set({ context: v }), String)}
        <span style={{ color: "var(--muted)", fontSize: 13 }}>{fmt(t["chunk_note"], vars)}</span>
      </div>

      {/* guided tour */}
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

      {/* token arithmetic */}
      <div style={{ marginTop: 10, padding: "10px 12px", background: "var(--surface-2)", borderRadius: 8, fontSize: 13.5, fontFamily: "var(--mono)", overflowWrap: "anywhere" }}>
        <div>{fmt(t["f.frames"], vars)}</div>
        <div>{fmt(t["f.latent"], vars)}</div>
        <div>{fmt(t["f.perframe"], vars)}</div>
        <div><strong>{fmt(t["f.tokens"], vars)}</strong></div>
        {!p.exact && <div style={{ color: "var(--warn)", fontFamily: "var(--font)", marginTop: 4 }}>{t["not_exact"]}</div>}
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {[
          { k: "tokens", v: int(p.tokens) },
          { k: "one", v: gpu(p.one.gpuSec) },
          { k: "chunked", v: gpu(p.chunked.gpuSec) },
          { k: "per_one", v: gpu(p.one.perOutSec) },
          { k: "per_ch", v: gpu(p.chunked.perOutSec) },
          { k: "attn", v: `${int(100 * p.one.attnShare)}%` },
          { k: "kv", v: gib(p.chunked.kvBytes) },
        ].map((s) => (
          <div key={s.k} className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
            <div className="k">{t[`stat.${s.k}`]}</div><div className="v">{s.v}</div>
          </div>
        ))}
      </div>

      {/* chart */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "12px 0 4px" }}>{fmt(t["chart.title"], vars)}</p>
      <svg viewBox={`0 0 ${CW} ${CH}`} width={CW} height={CH} style={{ display: "block", maxWidth: "100%", fontSize: 11 }}
        role="img" aria-label={fmt(t["chart.aria"], vars)}>
        {yTicks.map((v, i) => {
          const l = Math.log10(v);
          if (l < lo || l > hi) return null;
          return (
            <g key={v}>
              <line x1={padL} x2={CW - padR} y1={Y(v)} y2={Y(v)} stroke="var(--border)" />
              <text x={padL - 6} y={Y(v) + 4} textAnchor="end" fill="var(--muted)">{yLab[i]}</text>
            </g>
          );
        })}
        {[0, 10, 20, 30, 40, 50, 60].map((s) => (
          <text key={s} x={X(Math.min(s, xMax))} y={CH - padB + 14} textAnchor="middle" fill="var(--muted)">{s}</text>
        ))}
        <text x={(padL + CW - padR) / 2} y={CH - 4} textAnchor="middle" fill="var(--muted)">{t["chart.x"]}</text>
        <path d={rtPath} fill="none" stroke="var(--muted)" strokeDasharray="4 4" strokeWidth={1.2} />
        <path d={path("one")} fill="none" stroke="var(--bad)" strokeWidth={2} style={{ transition: ease }} />
        <path d={path("chunked")} fill="none" stroke="var(--accent)" strokeWidth={2} style={{ transition: ease }} />
        <line x1={X(cur.s)} x2={X(cur.s)} y1={padT} y2={CH - padB} stroke="var(--warn)" strokeWidth={1} />
        <circle cx={X(cur.s)} cy={Y(cur.one)} r={4} fill="var(--bad)" />
        <circle cx={X(cur.s)} cy={Y(cur.chunked)} r={4} fill="var(--accent)" />
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
        <span><svg width={14} height={10} aria-hidden="true"><line x1={0} x2={14} y1={5} y2={5} stroke="var(--bad)" strokeWidth={2} /></svg> {t["legend.one"]}</span>
        <span><svg width={14} height={10} aria-hidden="true"><line x1={0} x2={14} y1={5} y2={5} stroke="var(--accent)" strokeWidth={2} /></svg> {t["legend.chunked"]}</span>
        <span><svg width={14} height={10} aria-hidden="true"><line x1={0} x2={14} y1={5} y2={5} stroke="var(--muted)" strokeDasharray="4 3" strokeWidth={1.2} /></svg> {t["legend.rt"]}</span>
      </div>

      <div style={{ marginTop: 10, padding: "8px 10px", borderLeft: "3px solid var(--warn)", background: "var(--surface-2)", borderRadius: 4, fontSize: 13.5 }}>
        <strong>{t["drift.title"]}</strong> {t["drift.body"]}
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>{fmt(t["foot"], vars)}</p>
    </div>
  );
}
