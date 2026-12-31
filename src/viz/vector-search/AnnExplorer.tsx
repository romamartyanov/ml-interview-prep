import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState, type PointerEvent } from "react";
import { fmt } from "../../i18n/locales";
import {
  buildHnsw, exactTopK, findBorderQuery, findGreedyMiss, hnswAverages, ivfBuild, ivfSearch, kmeans, layerSizes, make2D,
  nearest, nprobeForFullRecall, recallAtK, searchHnsw, voronoiCells, type Hnsw, type Vec,
} from "./logic";
import { useWidth } from "./useWidth";
import { numFmt } from "./numfmt";

type Mode = "exact" | "ivf" | "hnsw";
interface Cfg { mode: Mode; q: Vec; k: number; nlist: number; nprobe: number; M: number; ef: number; hstep: number | null }

const A = 1.5; // the data live in [0, 1.5] × [0, 1]
const N = 400;
const X = make2D(N, 21, A);
const KS = [1, 3, 5, 10];
const Q0: Vec = [0.5, 0.62];
const EFC = 40;
const BASE: Cfg = { mode: "exact", q: Q0, k: 5, nlist: 8, nprobe: 1, M: 5, ef: 8, hstep: null };
const STEP_KEYS = ["exact", "cells", "border", "probe", "top", "down", "layer0", "greedy"] as const;
type StepKey = (typeof STEP_KEYS)[number];

// ---------- cached indexes (built once per parameter value, only when needed) ----------
const ivfCache = new Map<number, { C: Vec[]; lists: number[][]; cells: [number, number][][] }>();
function ivfIndex(nlist: number) {
  let v = ivfCache.get(nlist);
  if (!v) {
    const C = kmeans(X, nlist, 10, 4 + nlist);
    v = { C, lists: ivfBuild(X, C), cells: voronoiCells(C, A, 1) };
    ivfCache.set(nlist, v);
  }
  return v;
}
const borderCache = new Map<number, Vec | null>();
function borderQuery(nlist: number, k: number) {
  const key = nlist * 100 + k;
  if (!borderCache.has(key)) borderCache.set(key, findBorderQuery(X, ivfIndex(nlist).C, k, A));
  return borderCache.get(key)!;
}
const hnswCache = new Map<number, Hnsw>();
function hnswIndex(M: number) {
  let h = hnswCache.get(M);
  if (!h) { h = buildHnsw(X, { M, efC: EFC, seed: 3 }); hnswCache.set(M, h); }
  return h;
}

function stepCfg(key: StepKey): Cfg {
  switch (key) {
    case "exact": return BASE;
    case "cells": return { ...BASE, mode: "ivf" };
    case "border": return { ...BASE, mode: "ivf", q: borderQuery(8, 5) ?? Q0 };
    case "probe": {
      const q = borderQuery(8, 5) ?? Q0, ix = ivfIndex(8);
      return { ...BASE, mode: "ivf", q, nprobe: nprobeForFullRecall(X, ix.C, ix.lists, q, 5) };
    }
    case "top": return { ...BASE, mode: "hnsw", hstep: 1 };
    case "down": return { ...BASE, mode: "hnsw", hstep: hnswIndex(5).maxLevel };
    case "layer0": return { ...BASE, mode: "hnsw", hstep: null };
    case "greedy": return { ...BASE, mode: "hnsw", k: 1, ef: 1, q: findGreedyMiss(hnswIndex(5), A) ?? Q0 };
  }
}


/** t = strings from src/i18n/viz/vector-search.yaml under "ann." */
export default function AnnExplorer({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const r2 = (x: number) => numFmt(t).fixed(x, 2);
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [ref, w] = useWidth<HTMLDivElement>(640);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEP_KEYS.length) { setCfg(stepCfg(STEP_KEYS[n - 1])); setTour(n - 1); }
  }, []);

  const go = (i: number) => { setTour(i); setCfg(stepCfg(STEP_KEYS[i])); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const { mode, q, k } = cfg;
  const nprobe = Math.min(cfg.nprobe, cfg.nlist);
  const exact = useMemo(() => exactTopK(X, q, k, "l2"), [q, k]);
  const ivf = mode === "ivf" ? ivfIndex(cfg.nlist) : null;
  const ivfRes = useMemo(() => (ivf ? ivfSearch(X, ivf.C, ivf.lists, q, k, nprobe) : null), [ivf, q, k, nprobe]);
  const h = mode === "hnsw" ? hnswIndex(cfg.M) : null;
  const efEff = Math.max(cfg.ef, k);
  const trace = useMemo(() => (h ? searchHnsw(h, q, k, cfg.ef) : null), [h, q, k, cfg.ef]);
  const nPhases = trace?.phases.length ?? 0;
  const hstep = cfg.hstep === null ? nPhases : Math.min(Math.max(1, cfg.hstep), nPhases);
  const shownPhases = trace ? trace.phases.slice(0, hstep) : [];
  const viewLayer = shownPhases.length ? shownPhases[shownPhases.length - 1].layer : 0;
  const searchDone = mode !== "hnsw" || hstep === nPhases;

  const found = mode === "exact" ? exact : mode === "ivf" ? ivfRes!.ids : searchDone ? trace!.ids : [];
  const recall = recallAtK(found, exact);
  const ndist = mode === "exact" ? N : mode === "ivf" ? ivfRes!.ndist
    : shownPhases.reduce((s, p) => s + p.evaluated.length, 0);
  const sizes = h ? layerSizes(h) : [];

  // ---------- caption ----------
  const caption = (() => {
    const base: Record<string, string | number> = {
      n: N, k, nlist: cfg.nlist, nprobe, ndist, recall: r2(recall), scanned: ivfRes?.scanned ?? 0, ef: efEff, M: cfg.M,
      Mmax0: 2 * cfg.M, layers: sizes.length, sizes: sizes.map((s, i) => `L${i}: ${s}`).reverse().join(", "),
      top: sizes.length - 1, factor: Math.round(N / Math.max(1, ndist)),
    };
    if (tour === null) return fmt(t[`cap.free.${mode}`], base);
    const key = STEP_KEYS[tour];
    if (key === "greedy" && h) {
      const a1 = hnswAverages(h, 1, 1), a16 = hnswAverages(h, 1, 16);
      return fmt(t["cap.greedy"], { ...base, r1: r2(a1.recall), r16: r2(a16.recall), nd1: Math.round(a1.ndist), nd16: Math.round(a16.ndist) });
    }
    if (key === "border" && ivf) {
      const cell = nearest(ivf.C, X[exact[0]]);
      return fmt(t["cap.border"], { ...base, cell: cell + 1, qcell: (ivfRes!.probed[0] ?? 0) + 1 });
    }
    return fmt(t[`cap.${key}`], base);
  })();

  // ---------- geometry (1 SVG unit = 1 CSS px) ----------
  const W = Math.max(260, w), H = Math.round(W / A);
  const px = (x: number) => (x / A) * W, py = (y: number) => (1 - y) * H;
  const onPick = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * A, y = 1 - (e.clientY - r.top) / r.height;
    set({ q: [Math.min(A - 0.01, Math.max(0.01, x)), Math.min(0.99, Math.max(0.01, y))] });
  };

  const trueSet = new Set(exact), foundSet = new Set(found);
  const probedSet = new Set(ivfRes?.probed ?? []);
  const inProbed = (i: number) => !ivf || probedSet.has(nearest(ivf.C, X[i]));
  // HNSW: nodes and edges on the layer being shown
  const onLayer = (i: number) => !h || h.level[i] >= viewLayer;
  const edges = useMemo(() => {
    if (!h) return [] as [number, number][];
    const out: [number, number][] = [], seen = new Set<number>();
    h.links.forEach((ls, i) => {
      if (h.level[i] < viewLayer) return;
      for (const j of ls[viewLayer] ?? []) {
        const key = Math.min(i, j) * 1000 + Math.max(i, j);
        if (!seen.has(key)) { seen.add(key); out.push([i, j]); }
      }
    });
    return out;
  }, [h, viewLayer]);
  const upperPath: number[] = [];
  shownPhases.forEach((p) => { if (p.layer > 0) for (const v of p.path) if (upperPath[upperPath.length - 1] !== v) upperPath.push(v); });
  const l0 = shownPhases.find((p) => p.layer === 0);
  if (l0 && l0.path.length && upperPath[upperPath.length - 1] !== l0.path[0] && upperPath.length) upperPath.push(l0.path[0]);
  const evaluated0 = new Set(l0?.evaluated ?? []), expanded0 = new Set(l0?.path ?? []);
  const evaluatedUpper = new Set(shownPhases.filter((p) => p.layer > 0).flatMap((p) => p.evaluated));
  const tr = reduce ? undefined : "opacity .2s ease, r .2s ease";

  const range = (label: string, value: string, min: number, max: number, v: number, on: (v: number) => void, aria: string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px", minWidth: 0 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 26, flex: "none", fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 260 }} type="range" min={min} max={max} step={1} value={v}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );

  const stepName = (key: StepKey) => t[`step.${key}`];

  return (
    <div className="viz card vs-viz">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {fmt(t["sub"], { n: N })}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {STEP_KEYS.map((s, i) => (
                <button key={s} aria-pressed={tour === i} onClick={() => go(i)} title={stepName(s)}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: STEP_KEYS.length, name: stepName(s) })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEP_KEYS.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(STEP_KEYS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${stepName(STEP_KEYS[tour])}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 12 }}>
        <span className="seg" role="group" aria-label={t["mode"]}>
          {(["exact", "ivf", "hnsw"] as Mode[]).map((m) => (
            <button key={m} aria-pressed={mode === m} onClick={() => set({ mode: m, hstep: null })}>{t[`mode.${m}`]}</button>
          ))}
        </span>
        <span>{t["k"]}</span>
        <span className="seg" role="group" aria-label={t["k"]}>
          {KS.map((v) => <button key={v} aria-pressed={k === v} onClick={() => set({ k: v })}>{v}</button>)}
        </span>
      </div>
      {mode === "ivf" && (
        <div className="controls">
          {range(t["nlist"], String(cfg.nlist), 2, 24, cfg.nlist, (v) => set({ nlist: v, nprobe: Math.min(cfg.nprobe, v) }), t["nlist_aria"])}
          {range(t["nprobe"], String(nprobe), 1, cfg.nlist, nprobe, (v) => set({ nprobe: v }), t["nprobe_aria"])}
          <button className="btn" onClick={() => { const b = borderQuery(cfg.nlist, k); if (b) set({ q: b, nprobe: 1 }); }}>{t["border_btn"]}</button>
        </div>
      )}
      {mode === "hnsw" && (
        <>
          <div className="controls">
            {range("M", String(cfg.M), 3, 12, cfg.M, (v) => set({ M: v, hstep: null }), t["M_aria"])}
            {range("ef", String(cfg.ef), 1, 64, cfg.ef, (v) => set({ ef: v }), t["ef_aria"])}
          </div>
          <div className="controls">
            <span>{t["search_step"]}</span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={hstep <= 1}
              onClick={() => set({ hstep: hstep - 1 })}>◀</button>
            <span style={{ fontVariantNumeric: "tabular-nums" }}>
              {fmt(t["phase"], { i: hstep, n: nPhases, layer: viewLayer })}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={hstep >= nPhases}
              onClick={() => set({ hstep: hstep + 1 >= nPhases ? null : hstep + 1 })}>▶</button>
            {cfg.ef < k && <span style={{ color: "var(--muted)", fontSize: 13 }}>{fmt(t["ef_note"], { k })}</span>}
          </div>
        </>
      )}

      <div ref={ref} style={{ width: "100%", minWidth: 0, marginTop: 6 }}>
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} onPointerDown={onPick}
          style={{ display: "block", maxWidth: "100%", height: "auto", background: "var(--surface-2)", borderRadius: 8, cursor: "crosshair", touchAction: "manipulation" }}
          role="img" aria-label={fmt(t["aria"], { mode: t[`mode.${mode}`], recall: r2(recall), ndist, n: N })}>
          {/* IVF cells */}
          {ivf && ivf.cells.map((poly, c) => (
            <polygon key={c} points={poly.map((p) => `${px(p[0]).toFixed(1)},${py(p[1]).toFixed(1)}`).join(" ")}
              fill={probedSet.has(c) ? "var(--accent-soft)" : "none"} stroke="var(--muted)" strokeWidth={1} strokeOpacity={0.6} />
          ))}
          {/* HNSW edges on the shown layer */}
          {h && edges.map(([i, j]) => (
            <line key={`${i}-${j}`} x1={px(X[i][0])} y1={py(X[i][1])} x2={px(X[j][0])} y2={py(X[j][1])}
              stroke="var(--muted)" strokeOpacity={viewLayer === 0 ? 0.28 : 0.55} strokeWidth={viewLayer === 0 ? 0.8 : 1.2} />
          ))}
          {/* points */}
          {X.map((p, i) => {
            const faded = (ivf && !inProbed(i)) || (h && !onLayer(i));
            const big = h && h.level[i] >= 1 && onLayer(i) && viewLayer > 0;
            const ev = h && (evaluated0.has(i) || (viewLayer > 0 && evaluatedUpper.has(i)));
            const ex = h && expanded0.has(i);
            return (
              <circle key={i} cx={px(p[0])} cy={py(p[1])} r={big ? 4 : ex ? 3.6 : 2.4}
                fill={ex ? "var(--accent)" : ev ? "var(--accent-soft)" : "var(--text)"}
                stroke={ev && !ex ? "var(--accent)" : "none"} strokeWidth={1.2}
                opacity={faded ? 0.18 : ev || ex ? 1 : 0.55} style={{ transition: tr }} />
            );
          })}
          {/* centroids */}
          {ivf && ivf.C.map((c, i) => (
            <g key={i} transform={`translate(${px(c[0])},${py(c[1])})`}>
              <path d="M-5,-5L5,5M-5,5L5,-5" stroke="var(--surface)" strokeWidth={4} />
              <path d="M-5,-5L5,5M-5,5L5,-5" stroke="var(--text)" strokeWidth={2} />
            </g>
          ))}
          {/* HNSW greedy path through the upper layers */}
          {upperPath.length > 1 && (
            <polyline points={upperPath.map((v) => `${px(X[v][0])},${py(X[v][1])}`).join(" ")} fill="none"
              stroke="var(--warn)" strokeWidth={2.4} strokeLinejoin="round" />
          )}
          {h && trace && (
            <g transform={`translate(${px(X[h.entry][0])},${py(X[h.entry][1])})`}>
              <rect x={-6} y={-6} width={12} height={12} fill="var(--warn)" stroke="var(--surface)" strokeWidth={2} rx={2} />
            </g>
          )}
          {/* lines from the query to the true neighbours */}
          {exact.map((i) => (
            <line key={`l${i}`} x1={px(q[0])} y1={py(q[1])} x2={px(X[i][0])} y2={py(X[i][1])} stroke="var(--text)" strokeOpacity={0.35} strokeDasharray="3 3" />
          ))}
          {/* results: true and found */}
          {searchDone && exact.map((i) => (
            <circle key={`t${i}`} cx={px(X[i][0])} cy={py(X[i][1])} r={7} fill={foundSet.has(i) ? "var(--ok)" : "none"}
              fillOpacity={0.3} stroke={foundSet.has(i) ? "var(--ok)" : "var(--bad)"} strokeWidth={2.2} strokeDasharray={foundSet.has(i) ? undefined : "3 2"} />
          ))}
          {searchDone && found.filter((i) => !trueSet.has(i)).map((i) => (
            <rect key={`f${i}`} x={px(X[i][0]) - 6} y={py(X[i][1]) - 6} width={12} height={12} fill="none" stroke="var(--warn)" strokeWidth={2.2} />
          ))}
          {/* the query */}
          <g transform={`translate(${px(q[0])},${py(q[1])})`}>
            <path d="M0,-9L9,0L0,9L-9,0Z" fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          </g>
        </svg>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 6 }}>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={14} height={14} aria-hidden="true"><path d="M7,1L13,7L7,13L1,7Z" fill="var(--accent)" /></svg>{t["legend.query"]}
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={16} height={16} aria-hidden="true"><circle cx={8} cy={8} r={6} fill="var(--ok)" fillOpacity={0.3} stroke="var(--ok)" strokeWidth={2} /></svg>{t["legend.found"]}
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={16} height={16} aria-hidden="true"><circle cx={8} cy={8} r={6} fill="none" stroke="var(--bad)" strokeWidth={2} strokeDasharray="3 2" /></svg>{t["legend.missed"]}
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={14} height={14} aria-hidden="true"><rect x={1.5} y={1.5} width={11} height={11} fill="none" stroke="var(--warn)" strokeWidth={2} /></svg>{t["legend.wrong"]}
        </span>
        {mode === "ivf" && <span>{t["legend.ivf"]}</span>}
        {mode === "hnsw" && <span>{t["legend.hnsw"]}</span>}
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 0" }}>{t["click"]}</p>

      <div className="stat-row" style={{ marginTop: 10 }}>
        <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
          <div className="k">{fmt(t["stat.recall"], { k })}</div><div className="v">{searchDone ? r2(recall) : "…"}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
          <div className="k">{t["stat.ndist"]}</div><div className="v">{fmt(t["stat.ndist_v"], { a: ndist, n: N })}</div>
        </div>
        {mode === "ivf" && (
          <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
            <div className="k">{t["stat.cells"]}</div><div className="v">{`${nprobe} / ${cfg.nlist}`}</div>
          </div>
        )}
        {mode === "hnsw" && (
          <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
            <div className="k">{t["stat.layers"]}</div><div className="v" style={{ fontSize: 14 }}>{sizes.join(" · ")}</div>
          </div>
        )}
      </div>
    </div>
  );
}
