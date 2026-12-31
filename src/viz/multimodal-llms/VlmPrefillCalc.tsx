import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import { numFmt } from "../vector-search/numfmt";
import { CALC_STRATEGIES, PRESETS, VIDEO_STYLES, calcVisual, requestCost, videoItems, type VisualInput } from "./logic";

type Input = "images" | "video";
type VideoStyle = (typeof VIDEO_STYLES)[number]["id"];
interface Cfg {
  model: string;
  input: Input;
  images: number;
  strategy: string;
  video: VideoStyle;
  seconds: number;
  fps: number;
  text: number;
  kvBytes: number;
  tflops: number;
}
const BASE: Cfg = {
  model: "llava", input: "images", images: 1, strategy: "resize", video: "qwen", seconds: 60, fps: 2, text: 200, kvBytes: 2, tflops: 400,
};
// Guided tour. Every number in a caption is computed live from logic.ts for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "one", cfg: BASE },
  { key: "ten", cfg: { ...BASE, images: 10 } },
  { key: "qwen", cfg: { ...BASE, model: "qwen", strategy: "dynamic" } },
  { key: "qwen10", cfg: { ...BASE, model: "qwen", strategy: "dynamic", images: 10 } },
  { key: "cap", cfg: { ...BASE, model: "qwen", strategy: "capped", images: 10 } },
  { key: "video", cfg: { ...BASE, model: "qwen", input: "video", video: "qwen", seconds: 60, fps: 2 } },
];
const FPS = [0.5, 1, 2] as const;
const TFLOPS = [200, 400, 800] as const;

/** t = strings from src/i18n/viz/multimodal-llms.yaml under "calc." */
export default function VlmPrefillCalc({ t }: { t: Record<string, string> }) {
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

  const m = PRESETS.find((p) => p.id === cfg.model) ?? PRESETS[0];
  let items: number, visual: VisualInput, frames = 0;
  if (cfg.input === "images") {
    items = cfg.images;
    visual = calcVisual(cfg.strategy);
  } else {
    const s = VIDEO_STYLES.find((v) => v.id === cfg.video) ?? VIDEO_STYLES[0];
    const v = videoItems(cfg.seconds, cfg.fps, s.temporal);
    items = v.groups; frames = v.frames;
    visual = { tokens: s.tokens, passes: 1, patchesPerPass: s.patchesPerPass };
  }
  const r = requestCost({ llm: m.llm, vit: m.vit, items, visual, textTokens: cfg.text, outputTokens: 0, kvBytes: cfg.kvBytes, tflops: cfg.tflops });
  const share = r.prompt / m.context;
  const fits = r.prompt <= m.context;

  const int = nf.int, f1 = (v: number) => nf.fixed(v, 1), f2 = (v: number) => nf.fixed(v, 2);
  const tf = (x: number) => (x >= 100e12 ? int(x / 1e12) : f1(x / 1e12));
  const bytes = (b: number) => (b >= 1024 ** 3 ? `${f2(b / 1024 ** 3)} GiB` : `${int(b / 1024 ** 2)} MiB`);
  const time = (s: number) => (s >= 1 ? `${f2(s)} ${t["unit.s"]}` : `${int(s * 1000)} ${t["unit.ms"]}`);

  const vars = {
    model: t[`model.${m.id}`], n: items, img: int(r.imageTokens), per: int(visual.tokens), text: int(cfg.text), prompt: int(r.prompt),
    ctx: int(m.context), share: int(100 * share), kvTok: int(r.perToken / 1024), kv: bytes(r.kv), lin: tf(r.linear), attn: tf(r.attn),
    vit: tf(r.vit), all: tf(r.flops), time: time(r.seconds), tflops: cfg.tflops, sec: cfg.seconds, fps: nf.fixed(cfg.fps, cfg.fps % 1 ? 1 : 0),
    frames: int(frames), strat: t[`strat.${cfg.strategy}`], vitShare: int((100 * r.vit) / r.flops), attnShare: int((100 * r.attn) / (r.linear + r.attn)),
  };
  const caption = tour === null ? fmt(t[fits ? "cap.free" : "cap.free.over"], vars) : fmt(t[`cap.${STEPS[tour].key}`], vars);

  // ---------- bars (1 SVG unit = 1 CSS px) ----------
  const BW = Math.max(260, w), padL = 8, padR = 8, barH = 22;
  const span = BW - padL - padR;
  const parts = [
    { key: "lin", v: r.linear, fill: "var(--accent)" },
    { key: "attn", v: r.attn, fill: "var(--pos)" },
    { key: "vit", v: r.vit, fill: "var(--mid)" },
  ];
  let acc = 0;
  const ctxMax = Math.max(r.prompt, m.context);
  const ctxX = (v: number) => padL + (v / ctxMax) * span;
  const tr = { duration: reduce ? 0 : 0.35 };

  const seg = <T extends string | number>(label: string, opts: readonly T[], val: T, on: (v: T) => void, name: (v: T) => string) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <span>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map((o) => <button key={String(o)} aria-pressed={val === o} onClick={() => on(o)}>{name(o)}</button>)}
      </span>
    </span>
  );
  const slider = (label: string, val: number, min: number, max: number, step: number, on: (v: number) => void, shown: string, aria: string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 48, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 260 }} type="range" min={min} max={max} step={step} value={val}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );

  return (
    <div className="viz card" ref={ref}>
      <p className="viz-title">{t["title"]}</p>
      <div className="controls" style={{ marginTop: 4 }}>
        {seg(t["model"], PRESETS.map((p) => p.id), cfg.model, (v) => set({ model: v }), (v) => t[`model.${v}`])}
        {seg(t["input"], ["images", "video"] as Input[], cfg.input, (v) => set({ input: v }), (v) => t[`input.${v}`])}
      </div>
      {cfg.input === "images" ? (
        <>
          <div className="controls">
            {seg(t["strategy"], CALC_STRATEGIES.map((s) => s.id), cfg.strategy, (v) => set({ strategy: v }),
              (v) => `${t[`strat.${v}`]} · ${int(calcVisual(v).tokens)}`)}
          </div>
          <div className="controls">
            {slider(t["images"], cfg.images, 1, 16, 1, (v) => set({ images: v }), String(cfg.images), t["images_aria"])}
          </div>
        </>
      ) : (
        <>
          <div className="controls">
            {seg(t["vstyle"], VIDEO_STYLES.map((s) => s.id), cfg.video, (v) => set({ video: v }), (v) => t[`vstyle.${v}`])}
            {seg(t["fps"], FPS, cfg.fps as 2, (v) => set({ fps: v }), (v) => nf.fixed(v, v % 1 ? 1 : 0))}
          </div>
          <div className="controls">
            {slider(t["seconds"], cfg.seconds, 10, 300, 10, (v) => set({ seconds: v }), `${cfg.seconds} ${t["unit.s"]}`, t["seconds_aria"])}
          </div>
        </>
      )}
      <div className="controls">
        {slider(t["text"], cfg.text, 0, 2000, 50, (v) => set({ text: v }), int(cfg.text), t["text_aria"])}
        {seg(t["kvbytes"], [2, 1] as const, cfg.kvBytes as 2, (v) => set({ kvBytes: v }), (v) => t[`kvbytes.${v}`])}
        {seg(t["tflops"], TFLOPS, cfg.tflops as 400, (v) => set({ tflops: v }), (v) => String(v))}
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

      {/* context bar */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "12px 0 4px" }}>{fmt(t["ctx.title"], vars)}</p>
      <svg viewBox={`0 0 ${BW} ${barH + 18}`} width={BW} height={barH + 18} style={{ display: "block", maxWidth: "100%", fontSize: 11 }}
        role="img" aria-label={fmt(t["ctx.aria"], vars)}>
        <rect x={padL} y={0} width={span} height={barH} fill="var(--surface-2)" stroke="var(--border)" />
        <motion.rect x={padL} y={0} height={barH} fill="var(--accent)" opacity={0.85} initial={false}
          animate={{ width: Math.max(0, ctxX(r.imageTokens) - padL) }} transition={tr} />
        <motion.rect y={0} height={barH} fill="var(--muted)" opacity={0.7} initial={false}
          animate={{ x: ctxX(r.imageTokens), width: Math.max(0, ctxX(r.prompt) - ctxX(r.imageTokens)) }} transition={tr} />
        <line x1={ctxX(m.context)} x2={ctxX(m.context)} y1={-2} y2={barH + 4} stroke={fits ? "var(--text)" : "var(--bad)"} strokeWidth={2} />
        <text x={Math.min(ctxX(m.context), BW - padR)} y={barH + 15} textAnchor="end" fill={fits ? "var(--muted)" : "var(--bad)"}>
          {fmt(t["ctx.limit"], vars)}
        </text>
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
        <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--accent)" /></svg> {t["legend.img"]}</span>
        <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--muted)" /></svg> {t["legend.text"]}</span>
      </div>

      {/* compute bar */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "12px 0 4px" }}>{fmt(t["flops.title"], vars)}</p>
      <svg viewBox={`0 0 ${BW} ${barH}`} width={BW} height={barH} style={{ display: "block", maxWidth: "100%" }}
        role="img" aria-label={fmt(t["flops.aria"], vars)}>
        <rect x={padL} y={0} width={span} height={barH} fill="var(--surface-2)" stroke="var(--border)" />
        {parts.map((p) => {
          const x = padL + (acc / r.flops) * span, wd = (p.v / r.flops) * span;
          acc += p.v;
          return (
            <motion.rect key={p.key} y={0} height={barH} fill={p.fill} initial={false} animate={{ x, width: wd }} transition={tr}>
              <title>{`${t[`legend.${p.key}`]}: ${tf(p.v)} TFLOP`}</title>
            </motion.rect>
          );
        })}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
        {parts.map((p) => (
          <span key={p.key}><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill={p.fill} /></svg> {t[`legend.${p.key}`]} {tf(p.v)}</span>
        ))}
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {[
          { k: "img", v: int(r.imageTokens) },
          { k: "prompt", v: int(r.prompt) },
          { k: "share", v: `${int(100 * share)}%`, bad: !fits },
          { k: "kv", v: bytes(r.kv) },
          { k: "flops", v: `${tf(r.flops)} TFLOP` },
          { k: "time", v: time(r.seconds) },
        ].map((s) => (
          <div key={s.k} className="stat" style={{ flex: "1 1 100px", minWidth: 0 }}>
            <div className="k">{t[`stat.${s.k}`]}</div><div className="v" style={s.bad ? { color: "var(--bad)" } : undefined}>{s.v}</div>
          </div>
        ))}
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>{fmt(t["foot"], vars)}</p>
    </div>
  );
}
