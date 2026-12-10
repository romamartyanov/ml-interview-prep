import { useReducedMotion } from "motion/react";
import { useMemo, useState, type KeyboardEvent } from "react";
import { fmt } from "../../i18n/locales";
import { similarityTo, sincos2d, sincosRaster } from "./logic";

// Grid presets: patches per side, with the image/patch size that gives them.
const GRIDS = [[7, "224/32"], [14, "224/16"], [16, "224/14"]] as const;
const DIMS = [64, 256, 768] as const;
type Mode = "2d" | "1d";
const CELL = 24;
const PAIR = { display: "inline-flex", alignItems: "center", gap: 8, maxWidth: "100%" } as const;

/** t = strings from src/i18n/viz/vit-patching.yaml under "pos." */
export default function PosEmbedSimilarity({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [g, setG] = useState<number>(14);
  const [dim, setDim] = useState<number>(768);
  const [mode, setMode] = useState<Mode>("2d");
  const [sel, setSel] = useState({ r: 5, c: 4 });

  const r0 = Math.min(sel.r, g - 1), c0 = Math.min(sel.c, g - 1);
  const idx = r0 * g + c0;
  const emb = useMemo(() => (mode === "2d" ? sincos2d(g, g, dim) : sincosRaster(g, g, dim)), [g, dim, mode]);
  const sim = useMemo(() => similarityTo(emb, idx), [emb, idx]);
  const lo = Math.min(...sim);
  const at = (r: number, c: number) => (r >= 0 && r < g && c >= 0 && c < g ? sim[r * g + c] : null);
  // the farthest patch from the selected one (a corner)
  const fr = r0 < g / 2 ? g - 1 : 0, fc = c0 < g / 2 ? g - 1 : 0;
  const nb = { right: at(r0, c0 + 1) ?? at(r0, c0 - 1), below: at(r0 + 1, c0) ?? at(r0 - 1, c0), far: at(fr, fc) };
  const f3 = (v: number | null) => (v === null ? "—" : v.toFixed(3));
  const fill = (v: number) => `color-mix(in oklab, var(--accent) ${Math.round(((v - lo) / (1 - lo || 1)) * 100)}%, var(--surface))`;
  const size = g * CELL;
  const vec = emb[idx];

  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
    if (!d) return;
    e.preventDefault();
    setSel({ r: Math.max(0, Math.min(g - 1, r0 + d[0])), c: Math.max(0, Math.min(g - 1, c0 + d[1])) });
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span style={PAIR}>
          {t["grid"]}
          <span className="seg" role="group" aria-label={t["grid_aria"]}>
            {GRIDS.map(([n, lbl]) => <button key={n} aria-pressed={g === n} onClick={() => setG(n)}>{n}×{n} <span style={{ opacity: 0.7 }}>({lbl})</span></button>)}
          </span>
        </span>
        <span style={PAIR}>
          {t["dim"]}
          <span className="seg" role="group" aria-label={t["dim_aria"]}>
            {DIMS.map((n) => <button key={n} aria-pressed={dim === n} onClick={() => setDim(n)}>{n}</button>)}
          </span>
        </span>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          <button aria-pressed={mode === "2d"} onClick={() => setMode("2d")}>{t["mode.2d"]}</button>
          <button aria-pressed={mode === "1d"} onClick={() => setMode("1d")}>{t["mode.1d"]}</button>
        </span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        <svg viewBox={`-1 -1 ${size + 2} ${size + 2}`} width="100%" tabIndex={0} onKeyDown={onKey}
          role="img" aria-label={fmt(t["grid_label"], { r: r0, c: c0, idx })}
          style={{ maxWidth: 400, flex: "1 1 260px", display: "block", cursor: "pointer", touchAction: "manipulation" }}>
          {sim.map((v, n) => {
            const r = Math.floor(n / g), c = n % g;
            return (
              <rect key={n} x={c * CELL + 1} y={r * CELL + 1} width={CELL - 2} height={CELL - 2} rx={3}
                fill={fill(v)} onClick={() => setSel({ r, c })}
                style={{ transition: reduce ? undefined : "fill .25s" }}>
                <title>{fmt(t["cell_title"], { r, c, n, v: v.toFixed(3) })}</title>
              </rect>
            );
          })}
          <rect x={c0 * CELL} y={r0 * CELL} width={CELL} height={CELL} rx={4} fill="none" stroke="var(--text)" strokeWidth={2.5} pointerEvents="none" />
          {g <= 7 && sim.map((v, n) => (
            <text key={`v${n}`} x={(n % g) * CELL + CELL / 2} y={Math.floor(n / g) * CELL + CELL / 2} fontSize={6.5} textAnchor="middle" dominantBaseline="central"
              fill={(v - lo) / (1 - lo || 1) > 0.55 ? "var(--bg)" : "var(--text)"} pointerEvents="none">{v.toFixed(2)}</text>
          ))}
        </svg>

        <div style={{ flex: "1 1 240px", minWidth: 0, fontSize: 14 }}>
          <p style={{ margin: "0 0 8px" }}>{fmt(t["selected"], { r: r0, c: c0, idx })}</p>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--muted)", marginBottom: 10 }}>
            <span style={{ fontVariantNumeric: "tabular-nums" }}>{lo.toFixed(2)}</span>
            <span style={{ flex: 1, height: 10, borderRadius: 5, background: "linear-gradient(to right, var(--surface), var(--accent))", border: "1px solid var(--border)" }} />
            <span>1.00</span>
          </div>
          <div style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 3px" }}>{fmt(t[mode === "2d" ? "vec_2d" : "vec_1d"], { dim, half: dim / 2 })}</div>
          <svg viewBox={`0 0 ${dim} 1`} preserveAspectRatio="none" width="100%" height={18} role="img" aria-label={t["vec_aria"]}
            style={{ display: "block", borderRadius: 4 }}>
            {Array.from(vec, (v, k) => (
              <rect key={k} x={k} y={0} width={1.05} height={1}
                fill={`color-mix(in oklab, ${v >= 0 ? "var(--pos)" : "var(--neg)"} ${Math.round(Math.abs(v) * 100)}%, var(--surface))`} />
            ))}
            {mode === "2d" && <line x1={dim / 2} y1={0} x2={dim / 2} y2={1} stroke="var(--text)" strokeWidth={Math.max(1, dim / 200)} />}
          </svg>
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 14 }}>
        <div className="stat"><div className="k">{t["stat.right"]}</div><div className="v">{f3(nb.right)}</div></div>
        <div className="stat"><div className="k">{t["stat.below"]}</div><div className="v" style={{ color: mode === "1d" ? "var(--bad)" : "var(--text)" }}>{f3(nb.below)}</div></div>
        <div className="stat"><div className="k">{t["stat.far"]}</div><div className="v">{f3(nb.far)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t[mode === "2d" ? "note_2d" : "note_1d"]}</p>
    </div>
  );
}
