import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { KERNELS, blob, conv, outSize, pad, taps, unusedCells, type KernelName } from "./logic";

const CELL = 34;
const K = 3;
const SIZES = [5, 6, 7, 8];
const PADS = [0, 1, 2];
const STRIDES = [1, 2, 3];
const DILS = [1, 2];

/** Real minus sign; negatives in brackets inside a product. */
const num = (v: number) => (v < 0 ? `−${-v}` : `${v}`);
const factor = (v: number) => (v < 0 ? `(${num(v)})` : num(v));

function outFill(v: number, maxAbs: number) {
  const pct = Math.round((Math.min(1, Math.abs(v) / (maxAbs || 1))) * 75);
  return {
    fill: `color-mix(in oklab, ${v >= 0 ? "var(--pos)" : "var(--neg)"} ${pct}%, var(--surface))`,
    text: pct > 50 ? "var(--bg)" : "var(--text)",
  };
}

/** t = strings from src/i18n/viz/convolution.yaml under "slide." */
export default function ConvStepper({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [n, setN] = useState(7);
  const [p, setP] = useState(1);
  const [s, setS] = useState(1);
  const [d, setD] = useState(1);
  const [kname, setKname] = useState<KernelName>("edge");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  // Transitions start only after the first interaction, so a ?step=N deep link renders in place.
  const [anim, setAnim] = useState(false);
  const tr = (css: string) => (reduce || !anim ? undefined : css);

  const w = KERNELS[kname];
  const x = useMemo(() => blob(n), [n]);
  const xp = useMemo(() => pad(x, p), [x, p]);
  const o = outSize(n, K, s, p, d);
  const y = useMemo(() => conv(x, w, s, p, d), [x, w, s, p, d]);
  const total = o * o;
  const last = Math.max(0, total - 1);
  const si = Math.min(step, last);
  const r = Math.floor(si / o), c = si % o;
  const tp = taps(r, c, K, s, d);
  const tapAt = new Map(tp.map((q) => [`${q.i},${q.j}`, q]));
  const m = n + 2 * p;
  const span = d * (K - 1) + 1;
  const maxAbs = Math.max(1, ...y.flat().map(Math.abs));
  const unused = unusedCells({ n, k: K, s, p, d });

  // ?step=N (1-based) deep-links an output cell of the default setup, e.g. for screenshots.
  useEffect(() => {
    const k = Number(new URLSearchParams(location.search).get("step"));
    if (k >= 1) setStep(k - 1);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (si >= last) { setPlaying(false); return; }
    const id = setTimeout(() => setStep(si + 1), reduce ? 1200 : 800);
    return () => clearTimeout(id);
  }, [playing, si, last, reduce]);

  const go = (k: number) => { setAnim(true); setPlaying(false); setStep(Math.max(0, Math.min(last, k))); };
  const change = (f: () => void) => { setAnim(true); setPlaying(false); f(); };

  const numer = n + 2 * p - d * (K - 1) - 1;
  const seg = (label: string, vals: number[], cur: number, set: (v: number) => void) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
      {label}
      <span className="seg" role="group" aria-label={label}>
        {vals.map((v) => <button key={v} aria-pressed={cur === v} onClick={() => change(() => set(v))}>{v}</button>)}
      </span>
    </span>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["kernel_aria"]}>
          {(Object.keys(KERNELS) as KernelName[]).map((k) => (
            <button key={k} aria-pressed={kname === k} onClick={() => change(() => setKname(k))}>{t[`kernel.${k}`]}</button>
          ))}
        </span>
        {seg(t["size"], SIZES, n, setN)}
      </div>
      <div className="controls">
        {seg(t["padding"], PADS, p, setP)}
        {seg(t["stride"], STRIDES, s, setS)}
        {seg(t["dilation"], DILS, d, setD)}
      </div>

      <div className="controls">
        <button className="btn" onClick={() => go(si - 1)} disabled={si === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { setAnim(true); if (si === last) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : si === last ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => go(si + 1)} disabled={si === last}>{t["next"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: si + 1, n: total })}</span>
      </div>

      <motion.p key={`${si}-${n}-${p}-${s}-${d}-${kname}`} initial={reduce ? false : { opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2 }}
        style={{ margin: "6px 0 12px", minHeight: "3.2em" }} aria-live="polite">
        {fmt(t["say"], { r, c, s, i0: r * s, j0: c * s, v: num(y[r][c]) })}
        {d > 1 ? " " + fmt(t["say_dil"], { d }) : ""}
      </motion.p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        {/* padded input with the sliding window */}
        <figure style={{ margin: 0, flex: "1 1 230px", maxWidth: 330 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4 }}>{fmt(t["in_caption"], { n, m })}</figcaption>
          <svg viewBox={`-2 -2 ${m * CELL + 4} ${m * CELL + 4}`} width="100%" style={{ display: "block" }} role="img"
            aria-label={fmt(t["in_aria"], { n, p, r, c })}>
            {xp.map((row, i) => row.map((v, j) => {
              const isPad = i < p || j < p || i >= p + n || j >= p + n;
              const q = tapAt.get(`${i},${j}`);
              return (
                <g key={`${i}-${j}`}>
                  <rect x={j * CELL + 1} y={i * CELL + 1} width={CELL - 2} height={CELL - 2} rx={3}
                    style={{
                      fill: q ? "var(--accent-soft)" : isPad ? "var(--surface)" : `color-mix(in oklab, var(--text) ${Math.round((v / 3) * 28)}%, var(--surface))`,
                      stroke: q ? "var(--accent)" : "var(--border)", strokeWidth: q ? 1.6 : 1,
                      strokeDasharray: isPad && !q ? "3 3" : undefined,
                      transition: tr("fill .25s, stroke .25s"),
                    }} />
                  <text x={j * CELL + CELL / 2 - (q ? 3 : 0)} y={i * CELL + CELL / 2 + (q ? 9 : 5)} textAnchor="middle" fontSize={13}
                    style={{ fill: isPad ? "var(--muted)" : "var(--text)", fontWeight: q ? 650 : 400 }}>{v}</text>
                  {q && (
                    <text x={j * CELL + CELL - 4} y={i * CELL + 11} textAnchor="end" fontSize={9} style={{ fill: "var(--accent)", fontWeight: 650 }}>
                      ×{num(w[q.ki][q.kj])}
                    </text>
                  )}
                </g>
              );
            }))}
            <g style={{ transform: `translate(${c * s * CELL}px, ${r * s * CELL}px)`, transition: tr("transform .35s ease") }}>
              <rect x={0} y={0} width={span * CELL} height={span * CELL} rx={4} fill="none" style={{ stroke: "var(--accent)", strokeWidth: 2.5 }} />
            </g>
          </svg>
        </figure>

        {/* the k·k products */}
        <figure style={{ margin: 0, flex: "0 1 auto" }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4 }}>{t["products"]}</figcaption>
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${K}, auto)`, gap: 4, fontSize: 13, fontVariantNumeric: "tabular-nums", fontFamily: "var(--mono)" }}>
            {tp.map((q) => {
              const v = xp[q.i][q.j], wt = w[q.ki][q.kj];
              return (
                <span key={`${q.ki}-${q.kj}`} style={{ padding: "3px 6px", borderRadius: 6, background: "var(--surface-2)", textAlign: "center", color: v * wt === 0 ? "var(--muted)" : "var(--text)" }}>
                  {num(v)}×{factor(wt)}
                </span>
              );
            })}
          </div>
          <p style={{ margin: "8px 0 0", fontSize: 14 }}>
            {t["sum"]} = <strong style={{ fontVariantNumeric: "tabular-nums" }}>{num(y[r][c])}</strong>
          </p>
        </figure>

        {/* output, filled cell by cell */}
        <figure style={{ margin: 0, flex: "1 1 150px", maxWidth: 260 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4 }}>{fmt(t["out_caption"], { o })}</figcaption>
          <svg viewBox={`-2 -2 ${Math.max(o, 3) * CELL + 4} ${o * CELL + 4}`} width="100%" style={{ display: "block" }} role="img" aria-label={fmt(t["out_aria"], { o, k: si + 1 })}>
            {y.map((row, i) => row.map((v, j) => {
              const idx = i * o + j, done = idx <= si, cur = idx === si;
              const col = outFill(v, maxAbs);
              return (
                <g key={`${i}-${j}`}>
                  <rect x={j * CELL + 1} y={i * CELL + 1} width={CELL - 2} height={CELL - 2} rx={3}
                    style={{
                      fill: done ? col.fill : "var(--surface)", stroke: cur ? "var(--accent)" : "var(--border)",
                      strokeWidth: cur ? 2.5 : 1, strokeDasharray: done ? undefined : "3 3",
                      transition: tr("fill .3s"),
                    }} />
                  {done && <text x={j * CELL + CELL / 2} y={i * CELL + CELL / 2 + 5} textAnchor="middle" fontSize={12.5} style={{ fill: col.text, fontWeight: cur ? 700 : 400 }}>{num(v)}</text>}
                </g>
              );
            }))}
          </svg>
        </figure>
      </div>

      <div style={{ marginTop: 14, padding: "10px 12px", background: "var(--surface-2)", borderRadius: 8, fontSize: 14, overflowWrap: "anywhere" }}>
        <div style={{ color: "var(--muted)", fontSize: 12.5, marginBottom: 2 }}>{t["formula_title"]}</div>
        <div style={{ fontFamily: "var(--mono)", fontSize: 13.5 }}>
          H<sub>out</sub> = ⌊(n + 2p − d·(k − 1) − 1) / s⌋ + 1
        </div>
        <div style={{ fontFamily: "var(--mono)", fontSize: 13.5 }}>
          = ⌊({n} + 2·{p} − {d}·({K} − 1) − 1) / {s}⌋ + 1 = ⌊{numer} / {s}⌋ + 1 = {Math.floor(numer / s)} + 1 = <strong>{o}</strong>
        </div>
        <div style={{ marginTop: 6, color: unused > 0 ? "var(--warn)" : "var(--muted)", fontSize: 13 }}>
          {unused > 0 ? fmt(t["unused"], { u: unused }) : t["unused_none"]}
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.out"]}</div><div className="v">{o} × {o}</div></div>
        <div className="stat"><div className="k">{t["stat.per"]}</div><div className="v">{K} · {K} = {K * K}</div></div>
        <div className="stat"><div className="k">{t["stat.total"]}</div><div className="v">{o * o} · {K * K} = {o * o * K * K}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t["note"]}</p>
    </div>
  );
}
