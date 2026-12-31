import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState, type ReactElement } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import { numFmt } from "../vector-search/numfmt";
import { BASE_CFG, countTokens, llavaNextTokens, readability, type Grid, type Strategy, type TokenCfg } from "./logic";

const IMAGES = { a4: [1240, 1754], photo: [1344, 1344], screen: [1920, 1080], receipt: [600, 1800] } as const;
type ImageId = keyof typeof IMAGES;
const STRATEGIES: Strategy[] = ["resize", "tiling", "dynamic", "qformer"];
const GRIDS: Grid[] = ["auto", "1x1", "2x2", "3x3"];
const CONTEXT = 32768; // the context window the share is measured against (Qwen2-VL-7B's max_position_embeddings)

interface Cfg {
  img: ImageId;
  strategy: Strategy;
  size: number;
  tile: number;
  grid: Grid;
  maxTiles: number;
  merge: 1 | 4;
  global: boolean;
  maxTokens: number;
  queries: number;
  letter: number;
}
const BASE: Cfg = {
  img: "a4", strategy: "resize", size: 336, tile: 336, grid: "2x2", maxTiles: 12, merge: 1, global: true, maxTokens: 1280,
  queries: 32, letter: 16,
};
// Guided tour on one A4 page scan with 16-px letters. Every number in a caption is computed live from logic.ts.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "squash", cfg: BASE },
  { key: "anyres", cfg: { ...BASE, strategy: "tiling", tile: 336, grid: "2x2", merge: 1, global: true } },
  { key: "internvl", cfg: { ...BASE, strategy: "tiling", tile: 448, grid: "auto", maxTiles: 12, merge: 4, global: true } },
  { key: "dynamic", cfg: { ...BASE, strategy: "dynamic", maxTokens: 1280 } },
  { key: "native", cfg: { ...BASE, strategy: "dynamic", maxTokens: 16384 } },
  { key: "qformer", cfg: { ...BASE, strategy: "qformer", queries: 32 } },
];

// Deterministic "text line" lengths for the schematic page.
const lineLen = (i: number) => 0.55 + 0.45 * Math.abs(Math.sin(i * 12.9898 + 3.1));

/** t = strings from src/i18n/viz/multimodal-llms.yaml under "tok." */
export default function ImageTokenExplorer({ t }: { t: Record<string, string> }) {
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

  const [W, H] = IMAGES[cfg.img];
  const patch = 14;
  const tc: TokenCfg = {
    ...BASE_CFG, width: W, height: H, strategy: cfg.strategy, patch, size: cfg.size, tile: cfg.tile, grid: cfg.grid,
    maxTiles: cfg.maxTiles, global: cfg.global, merge: cfg.merge, maxTokens: cfg.maxTokens, queries: cfg.queries,
  };
  const r = countTokens(tc);
  const rd = readability(cfg.letter, r.scale, patch);
  const int = nf.int, f1 = (v: number) => nf.fixed(v, 1);

  // ---------- caption ----------
  const vars = {
    w: int(W), h: int(H), img: t[`img.${cfg.img}`], tok: int(r.llm), vis: int(r.visual), passes: int(r.passes), patches: int(r.patches),
    cols: r.cols, rows: r.rows, sw: int(r.seenW), sh: int(r.seenH), letter: cfg.letter, px: f1(rd.px), status: t[`status.${rd.status}`],
    ctx: f1((100 * r.llm) / CONTEXT), ppp: int(r.patchesPerPass), pw: int(r.passW), ph: int(r.passH),
    tokTile: int(r.passes ? r.visual / r.passes : 0), maxTok: int(cfg.maxTokens), q: cfg.queries, g: r.globalView ? t["cap.g"] : "",
    pad: r.padded ? t["cap.pad"] : "",
    // LLaVA-NeXT's count after Hugging Face drops the padding and adds newline tokens (fixed grid, 336-px tiles)
    hf: int(llavaNextTokens(W, H, r.cols, r.rows, cfg.tile, patch).total),
  };
  const caption = tour === null ? fmt(t[`cap.free.${cfg.strategy}`], vars) : fmt(t[`cap.${STEPS[tour].key}`], vars);

  // ---------- geometry: the encoder's canvas (frame) in encoder pixels, and where the image sits in it ----------
  let FW: number, FH: number, ix = 0, iy = 0, iw: number, ih: number, cell: number, tileLines = 0;
  if (cfg.strategy === "resize" || cfg.strategy === "qformer") {
    FW = FH = r.passW;
    iw = W * r.scale; ih = H * r.scale; ix = (FW - iw) / 2; iy = (FH - ih) / 2;
    cell = patch;
  } else if (cfg.strategy === "tiling") {
    FW = r.cols * cfg.tile; FH = r.rows * cfg.tile;
    iw = r.seenW; ih = r.seenH; ix = (FW - iw) / 2; iy = (FH - ih) / 2;
    cell = cfg.merge === 4 ? 2 * patch : patch;
    tileLines = cfg.tile;
  } else {
    FW = r.passW; FH = r.passH; iw = FW; ih = FH;
    cell = 2 * patch; // one LLM token = a 2 × 2 group of 14-px patches
  }
  const side = Math.max(260, w);
  const leftW = side >= 600 ? side - 230 : side;
  const maxW = Math.min(leftW, 400), maxH = 300;
  const ds = Math.min(maxW / FW, maxH / FH);
  const dw = FW * ds, dh = FH * ds;
  const showCells = cell * ds >= 3;
  const nx = Math.round(FW / cell), ny = Math.round(FH / cell);
  const gridKey = `${cfg.strategy}|${FW}|${FH}|${cell}|${cfg.img}`;

  // the page content (drawn in image coordinates, scaled into the image rect)
  const sx = (iw / W) * ds, sy = (ih / H) * ds;
  const content = (() => {
    const els: ReactElement[] = [];
    if (cfg.img === "photo") {
      els.push(<circle key="sun" cx={W * 0.72} cy={H * 0.25} r={W * 0.09} fill="var(--warn)" opacity={0.7} />);
      els.push(<polygon key="m" points={`0,${H} ${W * 0.3},${H * 0.45} ${W * 0.55},${H * 0.78} ${W * 0.75},${H * 0.55} ${W},${H}`} fill="var(--mid)" opacity={0.55} />);
      return els;
    }
    const top = cfg.img === "screen" ? H * 0.1 : H * 0.07;
    if (cfg.img === "screen") els.push(<rect key="bar" x={0} y={0} width={W} height={H * 0.05} fill="var(--accent)" opacity={0.35} />);
    const mx = W * (cfg.img === "receipt" ? 0.1 : 0.08);
    const step = cfg.letter * 2.2;
    const n = Math.floor((H * 0.93 - top) / step);
    for (let i = 0; i < n; i++)
      els.push(<rect key={i} x={mx} y={top + i * step} width={(W - 2 * mx) * (i % 9 === 8 ? 0.35 : lineLen(i))} height={cfg.letter} fill="var(--muted)" opacity={0.5} />);
    return els;
  })();

  // ---------- close-up: one letter against the patch grid ----------
  const CP = 40; // display px per patch in the close-up
  const capPx = (rd.px / patch) * CP; // cap height in display px
  const statusColor = rd.status === "ok" ? "var(--ok)" : rd.status === "risky" ? "var(--warn)" : "var(--bad)";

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
      <div className="controls" style={{ marginTop: 4 }}>
        {seg(t["image"], Object.keys(IMAGES) as ImageId[], cfg.img, (v) => set({ img: v }), (v) => `${t[`img.${v}`]} ${IMAGES[v][0]}×${IMAGES[v][1]}`)}
      </div>
      <div className="controls">
        {seg(t["strategy"], STRATEGIES, cfg.strategy, (v) => set({ strategy: v }), (v) => t[`strat.${v}`])}
      </div>
      <div className="controls">
        {cfg.strategy === "resize" && seg(t["size"], [224, 336, 448] as const, cfg.size as 224, (v) => set({ size: v }), (v) => `${v} px`)}
        {cfg.strategy === "tiling" && (
          <>
            {seg(t["tile"], [336, 448] as const, cfg.tile as 336, (v) => set({ tile: v }), (v) => `${v} px`)}
            {seg(t["grid"], GRIDS, cfg.grid, (v) => set({ grid: v }), (v) => (v === "auto" ? fmt(t["grid.auto"], { n: cfg.maxTiles }) : v.replace("x", "×")))}
            {seg(t["merge"], [1, 4] as const, cfg.merge, (v) => set({ merge: v }), (v) => t[`merge.${v}`])}
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={cfg.global} onChange={(e) => set({ global: e.target.checked })} />
              {t["global"]}
            </label>
          </>
        )}
        {cfg.strategy === "dynamic" && seg(t["maxtok"], [256, 1280, 16384] as const, cfg.maxTokens as 256, (v) => set({ maxTokens: v }), (v) => t[`maxtok.${v}`])}
        {cfg.strategy === "qformer" && seg(t["queries"], [32, 64] as const, cfg.queries as 32, (v) => set({ queries: v }), (v) => String(v))}
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["letter"]}</span>
          <strong style={{ minWidth: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{cfg.letter} px</strong>
          <input style={{ flex: 1, minWidth: 0, maxWidth: 240 }} type="range" min={8} max={32} step={1} value={cfg.letter}
            onChange={(e) => set({ letter: +e.target.value })} aria-label={t["letter_aria"]} />
        </label>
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

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, marginTop: 12, alignItems: "flex-start" }}>
        {/* the encoder's canvas */}
        <div style={{ flex: "1 1 260px", minWidth: 0 }}>
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 4px" }}>{fmt(t["canvas.title"], { fw: int(FW), fh: int(FH) })}</p>
          <svg viewBox={`-1 -1 ${dw + 2} ${dh + 2}`} width={dw + 2} height={dh + 2} style={{ display: "block", maxWidth: "100%", height: "auto" }}
            role="img" aria-label={fmt(t["canvas.aria"], vars)}>
            <rect x={0} y={0} width={dw} height={dh} fill="var(--surface-2)" stroke="var(--border)" />
            <g transform={`translate(${ix * ds},${iy * ds}) scale(${sx},${sy})`}>
              <rect x={0} y={0} width={W} height={H} fill="var(--surface)" />
              {content}
            </g>
            <motion.g key={gridKey} initial={{ opacity: reduce ? 1 : 0 }} animate={{ opacity: 1 }} transition={{ duration: reduce ? 0 : 0.3 }}>
              {showCells && Array.from({ length: nx - 1 }, (_, i) => (
                <line key={`v${i}`} x1={(i + 1) * cell * ds} x2={(i + 1) * cell * ds} y1={0} y2={dh} stroke="var(--accent)" strokeOpacity={0.35} strokeWidth={0.6} />
              ))}
              {showCells && Array.from({ length: ny - 1 }, (_, i) => (
                <line key={`h${i}`} y1={(i + 1) * cell * ds} y2={(i + 1) * cell * ds} x1={0} x2={dw} stroke="var(--accent)" strokeOpacity={0.35} strokeWidth={0.6} />
              ))}
              {tileLines > 0 && Array.from({ length: r.cols - 1 }, (_, i) => (
                <line key={`tv${i}`} x1={(i + 1) * tileLines * ds} x2={(i + 1) * tileLines * ds} y1={0} y2={dh} stroke="var(--pos)" strokeWidth={2} />
              ))}
              {tileLines > 0 && Array.from({ length: r.rows - 1 }, (_, i) => (
                <line key={`th${i}`} y1={(i + 1) * tileLines * ds} y2={(i + 1) * tileLines * ds} x1={0} x2={dw} stroke="var(--pos)" strokeWidth={2} />
              ))}
            </motion.g>
            <rect x={0} y={0} width={dw} height={dh} fill="none" stroke="var(--text)" strokeWidth={1} />
          </svg>
          <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 0" }}>
            {fmt(t[`canvas.legend.${cfg.strategy}`], { cell: cell, show: showCells ? "" : t["canvas.dense"] })}
            {r.globalView ? " " + fmt(t["canvas.global"], { tile: cfg.tile }) : ""}
          </p>
        </div>

        {/* close-up of one letter on the patch grid */}
        <div style={{ flex: "0 1 200px", minWidth: 0 }}>
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 4px" }}>{t["close.title"]}</p>
          <svg viewBox={`-1 -1 ${4 * CP + 2} ${2 * CP + 2}`} width={4 * CP + 2} height={2 * CP + 2} style={{ display: "block", maxWidth: "100%", height: "auto" }}
            role="img" aria-label={fmt(t["close.aria"], vars)}>
            <defs><clipPath id="mm-close"><rect x={0} y={0} width={4 * CP} height={2 * CP} /></clipPath></defs>
            <rect x={0} y={0} width={4 * CP} height={2 * CP} fill="var(--surface)" stroke="var(--border)" />
            <g clipPath="url(#mm-close)">
              <text x={CP * 0.25} y={CP + capPx / 2} fontSize={capPx / 0.72} fill="var(--text)" fontFamily="var(--font)" fontWeight={600}>Ag8</text>
            </g>
            {[1, 2, 3].map((i) => <line key={`v${i}`} x1={i * CP} x2={i * CP} y1={0} y2={2 * CP} stroke="var(--accent)" strokeOpacity={0.6} />)}
            <line x1={0} x2={4 * CP} y1={CP} y2={CP} stroke="var(--accent)" strokeOpacity={0.6} />
            <rect x={0} y={0} width={4 * CP} height={2 * CP} fill="none" stroke="var(--text)" />
          </svg>
          <p style={{ fontSize: 13, margin: "6px 0 0" }}>
            <strong style={{ color: statusColor }}>{t[`status.${rd.status}`]}</strong>{" "}
            <span style={{ color: "var(--muted)" }}>{fmt(t["close.note"], vars)}</span>
          </p>
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {[
          { k: "tok", v: r.markers ? `${int(r.visual)} + ${r.markers}` : int(r.llm) },
          { k: "passes", v: int(r.passes) },
          { k: "patches", v: int(r.patches) },
          { k: "px", v: `${f1(rd.px)} px` },
          { k: "ctx", v: `${f1((100 * r.llm) / CONTEXT)}%` },
        ].map((s) => (
          <div key={s.k} className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
            <div className="k">{t[`stat.${s.k}`]}</div><div className="v">{s.v}</div>
          </div>
        ))}
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>{t["foot"]}</p>
    </div>
  );
}
