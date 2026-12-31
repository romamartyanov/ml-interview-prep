import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import { css, mix, readVars, useThemeTick, type RGB } from "./canvas";
import {
  BAND_D, BF_TOL, BUDGETS, CONTEXT_PX, FACTORS, HN, K4, OVERLAPS, REF_PASS, THIN_W, TILE_SIZES, alphaStats, fourK, lowres,
  overlapFactor, refine, refineOnce, tiles, tree, type Blend, type Method, type Result,
} from "./logic";

type Kind = Method["kind"];
const KINDS: Kind[] = ["lowres", "tiles", "refine", "alpha"];
const REFINE_F = FACTORS.filter((f) => f > 1);

interface Cfg { kind: Kind; f: number; T: number; o: number; blend: Blend; b: number } // b = index into BUDGETS
const BASE: Cfg = { kind: "lowres", f: 8, T: 128, o: 0, blend: "gaussian", b: 6 };
// Guided tour: each step is a full setting. Captions are computed from logic.ts for that setting.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "lowres", cfg: BASE },
  { key: "seams", cfg: { ...BASE, kind: "tiles", T: 128, o: 0 } },
  { key: "overlap", cfg: { ...BASE, kind: "tiles", T: 128, o: 0.5, blend: "gaussian" } },
  { key: "refine", cfg: { ...BASE, kind: "refine", f: 8, b: BUDGETS.indexOf(0.08) } },
  { key: "alpha", cfg: { ...BASE, kind: "alpha" } },
  { key: "plan", cfg: { ...BASE, kind: "refine", f: 4, b: BUDGETS.indexOf(0.05) } },
];
const PLAN_TILES = { T: 256, o: 0.25, blend: "gaussian" as Blend }; // the exact-but-expensive option in the last step

const VARS = ["surface", "surface-2", "border", "text", "muted", "accent", "neg", "pos", "mid", "warn", "bad"] as const;
type Pal = Record<(typeof VARS)[number], RGB>;

/** Table cells: the site-wide table style is roomy and left-aligned; these tables are compact and numeric. */
const TD = { padding: "3px 3px", textAlign: "right", verticalAlign: "middle", borderBottom: "1px solid var(--border)", whiteSpace: "nowrap" } as const;
const TDL = { ...TD, textAlign: "left", whiteSpace: "normal", hyphens: "auto" } as const;
const f3 = (x: number) => x.toFixed(3);
const pct = (x: number) => (x * 100 < 9.95 ? (x * 100).toFixed(1) : String(Math.round(x * 100)));
const grp = (n: number, sep: string) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, sep);
const tone = (x: number) => (x >= 0.95 ? "var(--ok)" : x >= 0.75 ? "var(--text)" : x >= 0.5 ? "var(--warn)" : "var(--bad)");

function methodOf(c: Cfg): Method {
  if (c.kind === "lowres") return { kind: "lowres", f: c.f };
  if (c.kind === "tiles") return { kind: "tiles", T: c.T, o: c.o, blend: c.blend };
  if (c.kind === "refine") return { kind: "refine", f: c.f, share: BUDGETS[c.b] };
  return { kind: "alpha" };
}

/** t = strings from src/i18n/viz/segmentation.yaml under "hires." */
export default function HiResDetail({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [wrap, w] = useWidth<HTMLDivElement>(512, 240);
  const main = useRef<HTMLCanvasElement>(null), zoomA = useRef<HTMLCanvasElement>(null), zoomB = useRef<HTMLCanvasElement>(null);
  const tick = useThemeTick();
  const sep = t["sep"] ?? ",";
  const [dpr, setDpr] = useState(1);
  useEffect(() => setDpr(window.devicePixelRatio || 1), [w]);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const T = tree(), N = T.N, Z = T.zoom;
  const { kind } = cfg;
  const fR = kind === "refine" && cfg.f === 1 ? 2 : cfg.f; // refine needs f ≥ 2
  const share = BUDGETS[cfg.b];
  // the result for the current setting (memoised in logic.ts too, so revisiting a setting is instant)
  const res = useMemo<Result>(() => {
    if (kind === "tiles") return tiles(cfg.T, cfg.o, cfg.blend);
    if (kind === "refine") return refine(fR, share);
    return lowres(kind === "alpha" ? 1 : cfg.f);
  }, [kind, cfg.f, cfg.T, cfg.o, cfg.blend, fR, share]);
  const ev = res.ev;
  const alpha = alphaStats();
  const k4 = fourK(methodOf({ ...cfg, f: kind === "refine" ? fR : cfg.f }));

  // ---------- drawing ----------
  const side = Math.min(512, w);
  useEffect(() => {
    const c = main.current, ctx = c?.getContext("2d", { willReadFrequently: true }); // the zoom inset reads the picture back
    if (!c || !ctx) return;
    const v = readVars(c, VARS) as Pal;
    c.width = N; c.height = N;
    const img = ctx.createImageData(N, N), d = img.data;
    const tn = v["surface-2"], tp = mix(v.text, v.surface, 0.68);
    const accFg = mix(v.accent, v.text, 0.75), accBg = mix(v.accent, v.surface, 0.3);
    const refined = kind === "refine" ? (res as ReturnType<typeof refine>).refined : null;
    for (let k = 0; k < N * N; k++) {
      let col: RGB;
      const g = T.gt[k];
      if (kind === "alpha") {
        const a = T.alpha[k], e = Math.abs(a - g);
        col = e === 0 ? (g ? tp : tn) : mix(g ? v.warn : v.bad, g ? tp : tn, Math.min(1, 0.35 + e * 1.3));
      } else {
        const p = res.mask[k];
        col = g && p ? (refined?.[k] ? accFg : tp) : g ? v.bad : p ? v.warn : refined?.[k] ? accBg : tn;
      }
      const q = 4 * k;
      d[q] = col[0]; d[q + 1] = col[1]; d[q + 2] = col[2]; d[q + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    // tile edges
    if (kind === "tiles") {
      const list = (res as ReturnType<typeof tiles>).tiles;
      ctx.strokeStyle = css(v.accent);
      ctx.globalAlpha = cfg.o > 0 ? 0.35 : 0.8;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (const r of list) ctx.rect(r.x + 0.5, r.y + 0.5, cfg.T - 1, cfg.T - 1);
      ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    // where the zoom inset looks
    ctx.strokeStyle = css(v.accent); ctx.lineWidth = 2;
    ctx.strokeRect(Z.x - 1, Z.y - 1, Z.size + 2, Z.size + 2);

    // zoom inset(s): nearest-neighbour crops of the same picture, or the two composites in the alpha view
    const crop = ctx.getImageData(Z.x, Z.y, Z.size, Z.size);
    const zA = zoomA.current?.getContext("2d"), zB = zoomB.current?.getContext("2d");
    if (zA && zoomA.current) {
      zoomA.current.width = Z.size; zoomA.current.height = Z.size;
      if (kind !== "alpha") zA.putImageData(crop, 0, 0);
      else {
        // composite on a new background: I = α F + (1 − α) B. Left: hard mask (α rounded), right: soft alpha.
        const F = mix(v.mid, v.text, 0.55);
        const comp = (soft: boolean) => {
          const im = new ImageData(Z.size, Z.size);
          for (let y = 0; y < Z.size; y++)
            for (let x = 0; x < Z.size; x++) {
              const k = (Z.y + y) * N + Z.x + x, a = soft ? T.alpha[k] : T.gt[k];
              const B = mix(mix(v.neg, v.surface, 0.45), mix(v.pos, v.surface, 0.45), y / Z.size);
              const c2 = mix(F, B, a), q = 4 * (y * Z.size + x);
              im.data[q] = c2[0]; im.data[q + 1] = c2[1]; im.data[q + 2] = c2[2]; im.data[q + 3] = 255;
            }
          return im;
        };
        zA.putImageData(comp(false), 0, 0);
        if (zB && zoomB.current) { zoomB.current.width = Z.size; zoomB.current.height = Z.size; zB.putImageData(comp(true), 0, 0); }
      }
    }
  }, [res, kind, cfg.o, cfg.T, tick, N, T, Z]);

  // ---------- captions ----------
  const lo8 = lowres(8).ev;
  const r0 = useMemo(() => refine(fR, 0), [fR]);
  const once = useMemo(() => refineOnce(fR, share), [fR, share]);
  const t0 = useMemo(() => tiles(cfg.T, 0, "average"), [cfg.T]);
  const tAvg = useMemo(() => tiles(cfg.T, cfg.o, "average"), [cfg.T, cfg.o]);
  const planT = useMemo(() => tiles(PLAN_TILES.T, PLAN_TILES.o, PLAN_TILES.blend), []);
  const planT4 = fourK({ kind: "tiles", ...PLAN_TILES });
  const rr = kind === "refine" ? (res as ReturnType<typeof refine>) : null;
  const lastStep = rr?.steps[rr.steps.length - 1];
  const tl = kind === "tiles" ? (res as ReturnType<typeof tiles>) : null;
  const vars: Record<string, string | number> = {
    f: cfg.f, n: N / cfg.f, half: String(cfg.f / 2), iou: f3(ev.iou), biou: f3(ev.biou), bf: f3(ev.bf), thin: pct(ev.thinRecall),
    tw: THIN_W, fl: String(+(K4.W / 512).toFixed(2)), fs: String(+(K4.H / 512).toFixed(2)), err: grp(ev.errors, sep),
    fn: grp(ev.fn, sep), fp: grp(ev.fp, sep),
    T: cfg.T, m: CONTEXT_PX, nT: tl?.tiles.length ?? 0, nT0: t0.tiles.length, err0: grp(t0.ev.errors, sep), errAvg: grp(tAvg.ev.errors, sep),
    o: Math.round(cfg.o * 100), ov: Math.round(cfg.T * cfg.o), proc: grp(res.processed, sep), x: (res.processed / (N * N)).toFixed(2),
    of: String(+overlapFactor(cfg.o).toFixed(2)), biou0t: f3(t0.ev.biou),
    fr: fR, nr: N / fR, steps: rr?.steps.length ?? 0, kStep: grp(rr?.steps[0]?.k ?? 0, sep), k: grp(rr?.k ?? 0, sep), share: pct(share),
    procPct: pct(res.processed / (N * N)), b0: f3(r0.ev.biou), thin0: pct(r0.ev.thinRecall), once: f3(once.ev.biou),
    fixed: r0.ev.errors ? pct(1 - ev.errors / r0.ev.errors) : "100", unc: lastStep ? pct(lastStep.uncertain / (N * N)) : "0",
    partial: grp(alpha.partial, sep), pShare: pct(alpha.partialShareOfFg), meanErr: alpha.meanErrPartial.toFixed(2),
    dropped: grp(alpha.dropped, sep), twig: grp(alpha.droppedTwig, sep),
    lo8iou: f3(lo8.iou), k4x: k4.computeX.toFixed(1), tx: planT4.computeX.toFixed(0), tT: PLAN_TILES.T, tO: Math.round(PLAN_TILES.o * 100),
    tBiou: f3(planT.ev.biou), method: t[`kind.${kind}`],
  };
  const caption = tour !== null ? fmt(t[`cap.${STEPS[tour].key}`], vars) : fmt(t[`cap.free_${kind}`], vars);

  // ---------- 4K estimate text ----------
  const mb = (b: number) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(0)} kB`);
  const k4formula = k4.terms.map((x) => `${t[`mem.${x.what}`]} ${x.expr}`).join(" + ") + ` = ${mb(k4.bytes)}`;
  const k4compute = fmt(t["k4.compute"], { px: grp(k4.pixels, sep), ref: grp(REF_PASS, sep), x: k4.computeX.toFixed(1), big: grp(k4.biggestPass, sep) });

  // ---------- comparison table (fixed settings) ----------
  const compare = useMemo(() => {
    const rows: { key: string; vars?: Record<string, string | number>; r: Result; m: Method }[] = [
      { key: "lowres", vars: { f: 8 }, r: lowres(8), m: { kind: "lowres", f: 8 } },
      { key: "tiles0", vars: { T: 128 }, r: tiles(128, 0, "average"), m: { kind: "tiles", T: 128, o: 0, blend: "average" } },
      { key: "tiles50", vars: { T: 128, o: 50 }, r: tiles(128, 0.5, "gaussian"), m: { kind: "tiles", T: 128, o: 0.5, blend: "gaussian" } },
      { key: "refine", vars: { f: 8, s: 8 }, r: refine(8, 0.08), m: { kind: "refine", f: 8, share: 0.08 } },
      { key: "full", r: lowres(1), m: { kind: "alpha" } },
    ];
    return rows.map((x) => ({ ...x, k: fourK(x.m) }));
  }, []);

  const sel = (label: string, opts: readonly (number | string)[], value: number | string, on: (v: never) => void, show: (v: never) => string, disabled = false) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 8, flexWrap: "wrap", opacity: disabled ? 0.5 : 1 }}>
      <span>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map((o) => <button key={o} disabled={disabled} aria-pressed={o === value} onClick={() => on(o as never)}>{show(o as never)}</button>)}
      </span>
    </span>
  );

  const stat = (k: string, v: string, sub?: string, color?: string) => (
    <div className="stat" style={{ minWidth: 0 }}>
      <div className="k">{k}</div>
      <div className="v" style={{ color, transition: reduce ? undefined : "color .3s" }}>{v}</div>
      {sub && <div style={{ fontSize: 11.5, color: "var(--muted)" }}>{sub}</div>}
    </div>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {fmt(t["sub"], { n: HN })}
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
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "6.2em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 12 }}>
        <span className="seg" role="group" aria-label={t["method"]}>
          {KINDS.map((k) => <button key={k} aria-pressed={k === kind} onClick={() => set({ kind: k })}>{t[`kind.${k}`]}</button>)}
        </span>
      </div>
      <div className="controls" style={{ minHeight: 30 }}>
        {kind === "lowres" && sel(t["f"], FACTORS, cfg.f, (f: number) => set({ f }), (f: number) => `${f}×`)}
        {kind === "refine" && sel(t["f"], REFINE_F, fR, (f: number) => set({ f }), (f: number) => `${f}×`)}
        {kind === "refine" && (
          <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
            <span style={{ flex: "none" }}>{t["budget"]}</span>
            <strong style={{ minWidth: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{pct(share)}%</strong>
            <input style={{ flex: 1, minWidth: 0, maxWidth: 260 }} type="range" min={0} max={BUDGETS.length - 1} step={1} value={cfg.b}
              onChange={(e) => set({ b: +e.target.value })} aria-label={t["budget"]} aria-valuetext={`${pct(share)}%`} />
          </label>
        )}
        {kind === "tiles" && sel(t["tile"], TILE_SIZES, cfg.T, (T: number) => set({ T }), (T: number) => String(T))}
        {kind === "tiles" && sel(t["overlap"], OVERLAPS, cfg.o, (o: number) => set({ o }), (o: number) => `${Math.round(o * 100)}%`)}
        {kind === "tiles" && sel(t["blend"], ["average", "gaussian"], cfg.blend, (blend: Blend) => set({ blend }), (b: string) => t[`blend.${b}`], cfg.o === 0)}
        {kind === "alpha" && <span style={{ color: "var(--muted)" }}>{t["alpha_hint"]}</span>}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "14px 22px", alignItems: "flex-start" }}>
        <div ref={wrap} style={{ flex: "1 1 320px", minWidth: 0, maxWidth: 512 }}>
          <canvas ref={main} role="img" aria-label={fmt(t["canvas_aria"], vars)}
            style={{ width: side, maxWidth: "100%", aspectRatio: "1 / 1", height: "auto", display: "block", borderRadius: 6, border: "1px solid var(--border)", imageRendering: side * dpr >= N ? "pixelated" : "auto" }} />
        </div>
        <div style={{ flex: "1 1 220px", minWidth: 0, fontSize: 13 }}>
          <p style={{ margin: "0 0 6px", color: "var(--muted)" }}>{fmt(t[kind === "alpha" ? "zoom_alpha" : "zoom"], { z: Z.size })}</p>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <figure style={{ margin: 0, flex: kind === "alpha" ? "1 1 120px" : "1 1 200px", maxWidth: kind === "alpha" ? 180 : 256 }}>
              <canvas ref={zoomA} role="img" aria-label={t[kind === "alpha" ? "zoom_hard" : "zoom_aria"]}
                style={{ width: "100%", aspectRatio: "1 / 1", display: "block", imageRendering: "pixelated", borderRadius: 6, border: "2px solid var(--accent)" }} />
              {kind === "alpha" && <figcaption style={{ fontSize: 12, color: "var(--muted)", marginTop: 3 }}>{t["zoom_hard"]}</figcaption>}
            </figure>
            <figure style={{ margin: 0, flex: "1 1 120px", maxWidth: 180, display: kind === "alpha" ? "block" : "none" }}>
              <canvas ref={zoomB} role="img" aria-label={t["zoom_soft"]}
                style={{ width: "100%", aspectRatio: "1 / 1", display: "block", imageRendering: "pixelated", borderRadius: 6, border: "2px solid var(--accent)" }} />
              <figcaption style={{ fontSize: 12, color: "var(--muted)", marginTop: 3 }}>{t["zoom_soft"]}</figcaption>
            </figure>
          </div>
          <Legend kind={kind} t={t} />
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 12, display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(max(130px, 30%), 1fr))" }} aria-live="polite">
        {stat(t["stat.iou"], f3(ev.iou), kind === "alpha" ? t["stat.iou_alpha"] : undefined, tone(ev.iou))}
        {kind !== "alpha" ? (
          <>
            {stat(fmt(t["stat.biou"], { d: BAND_D }), f3(ev.biou), undefined, tone(ev.biou))}
            {stat(fmt(t["stat.bf"], { tol: BF_TOL }), f3(ev.bf), fmt(t["stat.bf_sub"], { p: f3(ev.bfP), r: f3(ev.bfR) }), tone(ev.bf))}
            {stat(fmt(t["stat.thin"], { w: THIN_W }), `${pct(ev.thinRecall)}%`, fmt(t["stat.thin_sub"], { n: grp(T.thinCount, sep) }), tone(ev.thinRecall))}
          </>
        ) : (
          <>
            {stat(t["stat.partial"], grp(alpha.partial, sep), fmt(t["stat.partial_sub"], { p: pct(alpha.partialShareOfFg) }))}
            {stat(t["stat.alpha_err"], alpha.meanErrPartial.toFixed(3), fmt(t["stat.sad"], { s: grp(alpha.sad, sep) }), "var(--warn)")}
            {stat(t["stat.dropped"], grp(alpha.dropped, sep), fmt(t["stat.dropped_sub"], { n: grp(alpha.droppedTwig, sep) }), "var(--bad)")}
          </>
        )}
        {stat(t["stat.proc"], grp(res.processed, sep), fmt(t["stat.proc_sub"], { p: pct(res.processed / (N * N)) }))}
        {stat(t["stat.k4"], mb(k4.bytes), fmt(t["stat.k4_sub"], { x: k4.computeX.toFixed(1) }))}
      </div>
      <p style={{ fontSize: 12, color: "var(--muted)", margin: "8px 0 0", fontFamily: "var(--mono)", overflowWrap: "anywhere" }}>
        {fmt(t["k4.head"], { W: K4.W, H: K4.H, C: K4.C })} {k4formula}. {k4compute}
      </p>

      <details style={{ marginTop: 12 }} open>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 13.5 }}>{t["cmp.title"]}</summary>
        <div style={{ overflowX: "auto", marginTop: 6 }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontVariantNumeric: "tabular-nums", minWidth: 280 }}>
            <thead>
              <tr style={{ color: "var(--muted)", textAlign: "right" }}>
                <th style={{ ...TDL, fontWeight: 500, verticalAlign: "bottom" }}>{t["cmp.method"]}</th>
                <th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>{t["cmp.iou"]}</th>
                <th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>{t["cmp.biou"]}</th>
                <th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>{t["cmp.thin"]}</th>
                <th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>{t["cmp.k4"]}</th>
              </tr>
            </thead>
            <tbody>
              {compare.map((row) => (
                <tr key={row.key} style={{ borderTop: "1px solid var(--border)", textAlign: "right" }}>
                  <td style={TDL}>{fmt(t[`cmp.${row.key}`], row.vars)}</td>
                  <td style={{ ...TD, color: tone(row.r.ev.iou) }}>{f3(row.r.ev.iou)}</td>
                  <td style={{ ...TD, color: tone(row.r.ev.biou) }}>{f3(row.r.ev.biou)}</td>
                  <td style={{ ...TD, color: tone(row.r.ev.thinRecall) }}>{pct(row.r.ev.thinRecall)}%</td>
                  <td style={TD}>{row.k.computeX.toFixed(1)}×</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={{ fontSize: 12, color: "var(--muted)", margin: "4px 0 0" }}>{t["cmp.note"]}</p>
      </details>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{fmt(t["note"], { m: CONTEXT_PX, d: BAND_D, tol: BF_TOL, w: THIN_W })}</p>
    </div>
  );
}

function Legend({ kind, t }: { kind: Kind; t: Record<string, string> }) {
  const sw = (c: string, label: string, key: string) => (
    <span key={key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <span aria-hidden="true" style={{ width: 12, height: 12, borderRadius: 2, background: c, border: "1px solid var(--border)", flex: "none" }} />{label}
    </span>
  );
  const items = kind === "alpha"
    ? [sw("var(--bad)", t["legend.dropped"], "d"), sw("var(--warn)", t["legend.added"], "a"), sw("color-mix(in srgb, var(--text) 68%, var(--surface))", t["legend.full"], "f")]
    : [
        sw("color-mix(in srgb, var(--text) 68%, var(--surface))", t["legend.tp"], "tp"), sw("var(--bad)", t["legend.fn"], "fn"), sw("var(--warn)", t["legend.fp"], "fp"),
        ...(kind === "refine" ? [sw("color-mix(in srgb, var(--accent) 75%, var(--text))", t["legend.refined"], "r")] : []),
        ...(kind === "tiles" ? [<span key="t" style={{ color: "var(--accent)" }}>┄ {t["legend.tile"]}</span>] : []),
      ];
  return <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 12px", fontSize: 12.5, color: "var(--muted)", marginTop: 8 }}>{items}</div>;
}
