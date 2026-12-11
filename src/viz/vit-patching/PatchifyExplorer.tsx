import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { fmt } from "../../i18n/locales";
import { patchVector, project, randomMatrix, renderScene, sincos2d, tokenCount } from "./logic";

const SIZES = [224, 384, 518] as const;
const PATCHES = [8, 14, 16, 32] as const;
const WIDTHS = [["S", 384], ["B", 768], ["L", 1024]] as const;
const SCALE_SIZES = [224, 448, 896] as const; // doubling the side each time
const N_STEPS = 7;
const START = { u: 0.3, v: 0.42 }; // default patch: the roof of the house
// Channel colours for the flattened pixel vector (R, G, B), theme-aware.
const CH = ["var(--bad)", "var(--ok)", "var(--neg)"];
/** A label and its segmented control wrap together. */
const PAIR = { display: "inline-flex", alignItems: "center", gap: 8, maxWidth: "100%" } as const;

/** A long vector drawn as thin stripes, one per number. */
function Strip({ values, color, label, h = 18 }: { values: ArrayLike<number>; color: (v: number, k: number) => string; label: string; h?: number }) {
  const n = values.length;
  return (
    <svg viewBox={`0 0 ${n} 1`} preserveAspectRatio="none" width="100%" height={h} role="img" aria-label={label}
      style={{ display: "block", borderRadius: 4, background: "var(--surface-2)" }}>
      {Array.from({ length: n }, (_, k) => <rect key={k} x={k} y={0} width={1.05} height={1} fill={color(values[k], k)} />)}
    </svg>
  );
}

const diverging = (maxAbs: number) => (v: number) =>
  `color-mix(in oklab, ${v >= 0 ? "var(--pos)" : "var(--neg)"} ${Math.round(Math.min(1, Math.abs(v) / (maxAbs || 1)) * 100)}%, var(--surface))`;
/** Colour scale for a strip: 2.5 × the RMS, so typical values are clearly visible and outliers saturate. */
const scaleOf = (a: ArrayLike<number>) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * a[k]; return 2.5 * Math.sqrt(s / (a.length || 1)); };
const rgb = (r: number, g: number, b: number) => `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`;

/** t = strings from src/i18n/viz/vit-patching.yaml under "patch." */
export default function PatchifyExplorer({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<number>(224);
  const [p, setP] = useState<number>(16);
  const [d, setD] = useState<number>(768);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [sel, setSel] = useState(START);

  // ?step=N (1-based) deep-links a step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1 && n <= N_STEPS) setStep(n - 1);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (step >= N_STEPS - 1) { setPlaying(false); return; }
    const id = setTimeout(() => setStep((s) => s + 1), 2200);
    return () => clearTimeout(id);
  }, [playing, step]);

  const img = useMemo(() => renderScene(size), [size]);
  useEffect(() => {
    const c = canvas.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    c.width = size; c.height = size;
    const data = ctx.createImageData(size, size);
    for (let k = 0, q = 0; k < img.length; k += 3, q += 4) {
      data.data[q] = img[k] * 255; data.data[q + 1] = img[k + 1] * 255; data.data[q + 2] = img[k + 2] * 255; data.data[q + 3] = 255;
    }
    ctx.putImageData(data, 0, 0);
  }, [img, size]);

  const tc = tokenCount(size, p);
  const g = tc.perSide;
  const row = Math.min(g - 1, Math.floor((sel.v * size) / p));
  const col = Math.min(g - 1, Math.floor((sel.u * size) / p));
  const idx = row * g + col;
  const vecLen = p * p * 3;

  const vec = useMemo(() => patchVector(img, size, 3, p, row, col), [img, size, p, row, col]);
  const W = useMemo(() => randomMatrix(vecLen, d, 1 / Math.sqrt(vecLen), 1234 + p), [vecLen, d, p]);
  const bias = useMemo(() => new Float32Array(d), [d]);
  const emb = useMemo(() => project(vec.map((v) => (v - 0.5) / 0.25), W, bias), [vec, W, bias]);
  const pos = useMemo(() => sincos2d(g, g, d)[idx], [g, d, idx]);
  const sum = useMemo(() => emb.map((v, k) => v + pos[k]), [emb, pos]);
  const embScale = scaleOf(emb), sumScale = scaleOf(sum);

  const sep = t["sep"] ?? ",";
  const grp = (n: number) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, sep);
  const base = tokenCount(224, 16);
  const ratio = tc.attention / base.attention;
  const ratioText = ratio >= 10 ? ratio.toFixed(0) : ratio >= 1 ? ratio.toFixed(1) : ratio.toFixed(2);
  const vars = {
    s: size, p, g, n: grp(tc.patches), N: grp(tc.total), k: grp(vecLen), d, rem: tc.remainder, row, col, idx,
    attn: grp(tc.attention), pix: grp(size * size * 3), params: grp(vecLen * d + d), ratio: ratioText,
  };

  const go = (n: number) => { setPlaying(false); setStep(Math.max(0, Math.min(N_STEPS - 1, n))); };
  const pick = (e: PointerEvent<SVGSVGElement>) => {
    if (step < 2) return;
    const r = e.currentTarget.getBoundingClientRect();
    const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
    if (u * size >= g * p || v * size >= g * p) return; // the dropped strip
    setSel({ u: (Math.floor((u * size) / p) + 0.5) * (p / size), v: (Math.floor((v * size) / p) + 0.5) * (p / size) });
  };

  const numbersEverywhere = g <= 16;
  const fs = p * (g <= 8 ? 0.34 : 0.42);
  const centre = (r: number, q: number) => [(q + 0.5) * p, (r + 0.5) * p] as const;
  const snake = Array.from({ length: Math.min(3, g) }, (_, r) => [centre(r, 0), centre(r, g - 1)]).flat();

  const panel = (() => {
    if (step === 0)
      return (
        <div style={{ fontFamily: "var(--mono)", fontSize: 15, lineHeight: 1.7 }}>
          <div>{size} × {size} × 3 = <strong>{grp(size * size * 3)}</strong></div>
          <div style={{ color: "var(--muted)", fontSize: 13.5 }}>{t["layout"]}</div>
        </div>
      );
    if (step === 1)
      return (
        <div style={{ fontFamily: "var(--mono)", fontSize: 15, lineHeight: 1.7 }}>
          <div>{size} / {p} = {tc.divisible ? g : `${(size / p).toFixed(2)} → ${g}`}</div>
          <div>{g} × {g} = <strong>{grp(tc.patches)}</strong> {t["patches_word"]}</div>
        </div>
      );
    const pixelGrid = (
      <svg viewBox={`0 0 ${p} ${p}`} width={112} height={112} role="img" aria-label={fmt(t["patch_aria"], vars)}
        style={{ flex: "0 0 auto", borderRadius: 6, outline: "2px solid var(--accent)", outlineOffset: 2 }} shapeRendering="crispEdges">
        {Array.from({ length: p * p }, (_, k) => {
          const i = Math.floor(k / p), j = k % p, o = k * 3;
          return <rect key={k} x={j} y={i} width={1.02} height={1.02} fill={rgb(vec[o], vec[o + 1], vec[o + 2])} />;
        })}
      </svg>
    );
    const pixStrip = <Strip values={vec} label={fmt(t["vec_aria"], vars)} color={(v, k) => `color-mix(in oklab, ${CH[k % 3]} ${Math.round(v * 100)}%, var(--surface))`} />;
    const first = Array.from(vec.slice(0, 6), (v) => v.toFixed(2)).join(", ");
    const lbl = (s: string) => <div style={{ fontSize: 13, color: "var(--muted)", margin: "8px 0 3px" }}>{s}</div>;
    if (step === 2)
      return (
        <div>
          <div style={{ display: "flex", gap: 14, alignItems: "center", flexWrap: "wrap" }}>
            {pixelGrid}
            <div style={{ flex: "1 1 160px", minWidth: 0, fontSize: 13.5 }}>
              <div style={{ fontFamily: "var(--mono)" }}>{p} × {p} × 3 = <strong>{grp(vecLen)}</strong></div>
              <div style={{ color: "var(--muted)", fontFamily: "var(--mono)", fontSize: 12.5, overflowWrap: "anywhere" }}>[{first}, …]</div>
            </div>
          </div>
          {lbl(fmt(t["lbl.pixels"], vars))}
          {pixStrip}
        </div>
      );
    const embStrip = <Strip values={emb} label={fmt(t["emb_aria"], vars)} color={diverging(embScale)} />;
    if (step === 3)
      return (
        <div>
          {lbl(fmt(t["lbl.pixels"], vars))}
          {pixStrip}
          <div style={{ fontFamily: "var(--mono)", fontSize: 13.5, margin: "8px 0", textAlign: "center" }}>× W ({grp(vecLen)} × {d}) + b ↓</div>
          {lbl(fmt(t["lbl.emb"], vars))}
          {embStrip}
          <p className="viz-sub" style={{ margin: "8px 0 0" }}>{fmt(t["params"], vars)}</p>
        </div>
      );
    if (step === 4)
      return (
        <div>
          {lbl(fmt(t["lbl.emb"], vars))}
          {embStrip}
          {lbl(fmt(t["lbl.pos"], vars))}
          <Strip values={pos} label={fmt(t["pos_aria"], vars)} color={diverging(1)} />
          {lbl(fmt(t["lbl.sum"], vars))}
          <Strip values={sum} label={fmt(t["sum_aria"], vars)} color={diverging(sumScale)} />
        </div>
      );
    const chips = [-1, 0, 1, 2, ...(idx > 4 ? [null] : []), ...(idx > 2 ? [idx] : []), ...(idx < tc.patches - 2 ? [null] : []), tc.patches - 1]
      .filter((x, k, a) => x === null || a.indexOf(x) === k);
    const chip = (x: number | null, k: number) => {
      if (x === null) return <span key={`e${k}`} style={{ color: "var(--muted)", padding: "0 2px" }}>…</span>;
      const cls = x === -1, hot = x === idx;
      return (
        <span key={x} style={{
          fontFamily: "var(--mono)", fontSize: 12.5, padding: "4px 7px", borderRadius: 6,
          background: cls ? "var(--accent)" : hot ? "var(--accent-soft)" : "var(--surface-2)",
          color: cls ? "white" : hot ? "var(--accent)" : "var(--text)", border: hot ? "1.5px solid var(--accent)" : "1.5px solid transparent",
        }}>{cls ? "[CLS]" : `t${x}`}</span>
      );
    };
    const seq = <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>{chips.map(chip)}</div>;
    if (step === 5)
      return (
        <div>
          {seq}
          <div style={{ fontFamily: "var(--mono)", fontSize: 13.5, marginTop: 10 }}>{fmt(t["seq_shape"], vars)}</div>
        </div>
      );
    const box = (s: string, strong = false) => (
      <span style={{ padding: "6px 10px", borderRadius: 8, border: "1.5px solid var(--border)", background: strong ? "var(--accent-soft)" : "var(--surface)", color: strong ? "var(--accent)" : "var(--text)", fontSize: 13.5 }}>{s}</span>
    );
    return (
      <div>
        {seq}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", marginTop: 12 }}>
          <span style={{ color: "var(--muted)" }}>→</span>{box(t["enc"], true)}
          <span style={{ color: "var(--muted)" }}>→</span>{box(t["cls_out"])}
          <span style={{ color: "var(--muted)" }}>→</span>{box(t["head"])}
        </div>
        <div style={{ fontFamily: "var(--mono)", fontSize: 13.5, marginTop: 10 }}>{fmt(t["attn_shape"], vars)}</div>
      </div>
    );
  })();

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span style={PAIR}>
          {t["size"]}
          <span className="seg" role="group" aria-label={t["size_aria"]}>
            {SIZES.map((s) => <button key={s} aria-pressed={size === s} onClick={() => setSize(s)}>{s}</button>)}
          </span>
        </span>
        <span style={PAIR}>
          {t["psize"]}
          <span className="seg" role="group" aria-label={t["psize_aria"]}>
            {PATCHES.map((s) => <button key={s} aria-pressed={p === s} onClick={() => setP(s)}>{s}</button>)}
          </span>
        </span>
        <span style={PAIR}>
          {t["width"]}
          <span className="seg" role="group" aria-label={t["width_aria"]}>
            {WIDTHS.map(([n, w]) => <button key={w} aria-pressed={d === w} onClick={() => setD(w)}>{n} · {w}</button>)}
          </span>
        </span>
      </div>

      <div className="controls">
        <button className="btn" onClick={() => go(step - 1)} disabled={step === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (step === N_STEPS - 1) setStep(0); setPlaying(!playing); }}>
          {playing ? t["pause"] : step === N_STEPS - 1 ? t["replay"] : t["play"]}
        </button>
        <button className="btn" onClick={() => go(step + 1)} disabled={step === N_STEPS - 1}>{t["next"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: step + 1, n: N_STEPS })}</span>
        <span style={{ display: "flex", gap: 3 }}>
          {Array.from({ length: N_STEPS }, (_, i) => (
            <button key={i} onClick={() => go(i)} aria-label={fmt(t["step_of"], { i: i + 1, n: N_STEPS })}
              style={{ width: 14, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= step ? "var(--accent)" : "var(--border)" }} />
          ))}
        </span>
      </div>

      <motion.p key={step} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
        style={{ margin: "6px 0 12px", minHeight: "3.2em" }} aria-live="polite">
        <strong>{step + 1}. {t[`kind.${step}`]}.</strong> {fmt(t[`say.${step}`], vars)}
      </motion.p>

      {!tc.divisible && (
        <p style={{ margin: "0 0 10px", padding: "6px 10px", borderRadius: 8, fontSize: 14, background: "color-mix(in oklab, var(--warn) 18%, var(--surface))", border: "1px solid var(--warn)" }}>
          {fmt(t["warn_div"], { ...vars, exact: (size / p).toFixed(2), crop: g * p, pad: (g + 1) * p })}
        </p>
      )}

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        <div style={{ position: "relative", flex: "1 1 260px", maxWidth: 400, aspectRatio: "1 / 1" }}>
          <canvas ref={canvas} width={size} height={size} role="img" aria-label={fmt(t["image_aria"], vars)}
            style={{ width: "100%", height: "100%", display: "block", borderRadius: 8, imageRendering: "pixelated" }} />
          <svg viewBox={`0 0 ${size} ${size}`} onPointerDown={pick} aria-hidden="true"
            style={{ position: "absolute", inset: 0, width: "100%", height: "100%", cursor: step >= 2 ? "pointer" : "default", touchAction: "manipulation" }}>
            <defs>
              <pattern id="vit-drop" width={8} height={8} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width={8} height={8} fill="var(--surface)" opacity={0.55} />
                <line x1={0} y1={0} x2={0} y2={8} stroke="var(--bad)" strokeWidth={3} />
              </pattern>
              <marker id="vit-arrow" viewBox="0 0 10 10" refX={8} refY={5} markerWidth={5} markerHeight={5} orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
              </marker>
            </defs>
            {step >= 1 && (
              <g style={{ opacity: 1, transition: reduce ? undefined : "opacity .3s" }}>
                {tc.remainder > 0 && (
                  <>
                    <rect x={g * p} y={0} width={tc.remainder} height={size} fill="url(#vit-drop)" />
                    <rect x={0} y={g * p} width={g * p} height={tc.remainder} fill="url(#vit-drop)" />
                  </>
                )}
                {Array.from({ length: g + 1 }, (_, k) => (
                  <g key={k}>
                    <line x1={k * p} y1={0} x2={k * p} y2={g * p} stroke="var(--text)" strokeOpacity={0.45} vectorEffect="non-scaling-stroke" strokeWidth={1} />
                    <line x1={0} y1={k * p} x2={g * p} y2={k * p} stroke="var(--text)" strokeOpacity={0.45} vectorEffect="non-scaling-stroke" strokeWidth={1} />
                  </g>
                ))}
              </g>
            )}
            {step === 1 && (
              <g style={{ pointerEvents: "none" }}>
                {snake.map(([x, y], k) => {
                  if (k === snake.length - 1) return null;
                  const [x2, y2] = snake[k + 1];
                  const across = k % 2 === 0; // along a row; odd k = jump back to the start of the next row
                  return (
                    <line key={`s${k}`} x1={x} y1={y} x2={x2} y2={y2} stroke="var(--accent)" vectorEffect="non-scaling-stroke"
                      strokeWidth={across ? 2.5 : 1.2} strokeDasharray={across ? undefined : "4 4"} opacity={across ? 0.9 : 0.6}
                      markerEnd={across ? "url(#vit-arrow)" : undefined} />
                  );
                })}
                {Array.from({ length: tc.patches }, (_, n) => {
                  const r = Math.floor(n / g), q = n % g;
                  const show = numbersEverywhere || r === 0 && q < 4 || q === 0 && r < 3 || n === tc.patches - 1;
                  if (!show) return null;
                  const [cx, y] = centre(r, q);
                  const lastBig = !numbersEverywhere && n === tc.patches - 1; // keep a long number inside the image
                  const x = lastBig ? (q + 1) * p - 1 : cx;
                  return (
                    <text key={n} x={x} y={y} fontSize={numbersEverywhere ? fs : p * 0.9} textAnchor={lastBig ? "end" : "middle"} dominantBaseline="central"
                      fill="var(--bg)" stroke="var(--text)" strokeWidth={numbersEverywhere ? fs * 0.16 : p * 0.12} paintOrder="stroke" fontWeight={700}
                      style={{ fontVariantNumeric: "tabular-nums" }}>{n}</text>
                  );
                })}
              </g>
            )}
            {step >= 2 && (
              <rect x={col * p} y={row * p} width={p} height={p} fill="none" stroke="var(--accent)" strokeWidth={3} vectorEffect="non-scaling-stroke"
                style={{ transition: reduce ? undefined : "x .2s, y .2s" }} />
            )}
          </svg>
        </div>
        <div style={{ flex: "1 1 260px", minWidth: 0 }}>
          {panel}
          {step >= 2 && <p className="viz-sub" style={{ margin: "10px 0 0" }}>{fmt(t["click_hint"], vars)}</p>}
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 14 }}>
        <div className="stat"><div className="k">{t["stat.tokens"]}</div><div className="v">{grp(tc.patches)} + 1</div></div>
        <div className="stat"><div className="k">{t["stat.vector"]}</div><div className="v">{grp(vecLen)}</div></div>
        <div className="stat"><div className="k">{t["stat.attn"]}</div><div className="v">{grp(tc.attention)}</div></div>
        <div className="stat"><div className="k">{t["stat.ratio"]}</div><div className="v" style={{ color: ratio > 1.01 ? "var(--bad)" : ratio < 0.99 ? "var(--ok)" : "var(--text)" }}>× {ratioText}</div></div>
      </div>

      <div className="table-wrap" style={{ marginTop: 12 }}>
        <table style={{ fontSize: 13.5, fontVariantNumeric: "tabular-nums", width: "100%" }}>
          <thead>
            <tr><th>{t["tbl.size"]}</th><th>{t["tbl.tokens"]}</th><th>{t["tbl.attn"]}</th><th>{t["tbl.ratio"]}</th></tr>
          </thead>
          <tbody>
            {SCALE_SIZES.map((s) => {
              const c = tokenCount(s, p, false), c0 = tokenCount(SCALE_SIZES[0], p, false);
              return (
                <tr key={s}>
                  <td>{s} × {s}</td>
                  <td>({s}/{p})² = {grp(c.patches)}</td>
                  <td>{grp(c.attention)}</td>
                  <td>× {grp(c.attention / c0.attention)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t["note"]}</p>
    </div>
  );
}
