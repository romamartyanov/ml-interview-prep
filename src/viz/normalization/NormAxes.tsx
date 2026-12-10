import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { DIMS, GROUPS, NORMS, defaultGroup, groupKeys, groupOf, groupStats, type Layout, type Norm } from "./logic";

const { N, C, S } = DIMS;
const U = 40; // cell size
const DX = 19, DY = 14; // depth offset per sample (oblique projection)
const X0 = 50, Y0 = 26 + N * DY;
const W = X0 + C * U + N * DX + 78, H = Y0 + S * U + 44;

/** Screen point of lattice corner (c, s, n): c to the right, s down, n into the page. */
const P = (c: number, s: number, n: number) => [X0 + c * U + n * DX, Y0 + s * U - n * DY] as const;
const poly = (pts: (readonly [number, number])[]) => pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

const PALETTE = ["var(--accent)", "var(--pos)", "var(--ok)", "var(--lead)", "var(--warn)", "var(--neg)"];
type Face = "front" | "top" | "right";
const SHADE: Record<Face, number> = { front: 0, top: 12, right: -12 };

/** t = strings from src/i18n/viz/normalization.yaml under "axes." */
export default function NormAxes({ t }: { t: Record<string, string> }) {
  const [norm, setNorm] = useState<Norm>("batch");
  const [layout, setLayout] = useState<Layout>("cnn");
  const [sel, setSel] = useState<number>(defaultGroup("batch", "cnn"));
  const [all, setAll] = useState(false);

  const pick = (nn: Norm, ll: Layout) => { setNorm(nn); setLayout(ll); setSel(defaultGroup(nn, ll)); };
  const keys = useMemo(() => groupKeys(norm, layout), [norm, layout]);
  const st = groupStats(norm, layout);
  const idx = keys.indexOf(sel);
  const hl = norm === "rms" ? "var(--lead)" : "var(--accent)";

  // the three visible faces of the cube, each cell tagged with the voxel it shows
  const cells = useMemo(() => {
    const out: { face: Face; n: number; c: number; s: number; pts: string }[] = [];
    for (let c = 0; c < C; c++) for (let s = 0; s < S; s++)
      out.push({ face: "front", n: 0, c, s, pts: poly([P(c, s, 0), P(c + 1, s, 0), P(c + 1, s + 1, 0), P(c, s + 1, 0)]) });
    for (let c = 0; c < C; c++) for (let n = 0; n < N; n++)
      out.push({ face: "top", n, c, s: 0, pts: poly([P(c, 0, n), P(c + 1, 0, n), P(c + 1, 0, n + 1), P(c, 0, n + 1)]) });
    for (let n = 0; n < N; n++) for (let s = 0; s < S; s++)
      out.push({ face: "right", n, c: C - 1, s, pts: poly([P(C, s, n), P(C, s, n + 1), P(C, s + 1, n + 1), P(C, s + 1, n)]) });
    return out;
  }, []);

  const fill = (face: Face, key: number) => {
    const on = key === sel;
    const base = all ? PALETTE[key % PALETTE.length] : hl;
    const pct = (on ? 78 : all ? 34 : 0) + (on || all ? SHADE[face] : 0);
    if (!on && !all) return face === "front" ? "var(--surface)" : face === "top" ? "var(--surface-2)" : "color-mix(in oklab, var(--border) 60%, var(--surface-2))";
    return `color-mix(in oklab, ${base} ${pct}%, var(--surface))`;
  };

  const sLabel = layout === "cnn" ? t["ax.hw"] : t["ax.t"];
  const cLabel = layout === "cnn" ? t["ax.c"] : t["ax.c_seq"];
  const [bx0, by0] = P(0, S, 0), [bx1] = P(C, S, 0);
  const [nx0, ny0] = P(C, 0, 0), [nx1, ny1] = P(C, 0, N);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["norm_aria"]}>
          {NORMS.map((k) => <button key={k} aria-pressed={norm === k} onClick={() => pick(k, layout)}>{t[`norm.${k}`]}</button>)}
        </span>
        <span className="seg" role="group" aria-label={t["layout_aria"]}>
          {(["cnn", "seq"] as const).map((k) => <button key={k} aria-pressed={layout === k} onClick={() => pick(norm, k)}>{t[`layout.${k}`]}</button>)}
        </span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 18, alignItems: "flex-start" }}>
        <div style={{ flex: "1 1 280px", maxWidth: 430, minWidth: 0 }}>
          <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", fontSize: 12 }} role="img"
            aria-label={fmt(t["cube_aria"], { norm: t[`norm.${norm}`], count: st.count, size: st.size })}>
            {cells.map((x) => {
              const key = groupOf(norm, layout, x.n, x.c, x.s);
              return (
                <polygon key={`${x.face}-${x.n}-${x.c}-${x.s}`} points={x.pts} fill={fill(x.face, key)} stroke="var(--border)" strokeWidth={1}
                  onClick={() => setSel(key)} style={{ cursor: "pointer" }} />
              );
            })}
            {/* outline of the selected group's visible cells */}
            {cells.filter((x) => groupOf(norm, layout, x.n, x.c, x.s) === sel).map((x) => (
              <polygon key={`o-${x.face}-${x.n}-${x.c}-${x.s}`} points={x.pts} fill="none" stroke="var(--text)" strokeWidth={1.3} opacity={0.55} style={{ pointerEvents: "none" }} />
            ))}
            {/* axes */}
            <text x={(bx0 + bx1) / 2} y={by0 + 22} textAnchor="middle" fill="var(--muted)">{cLabel} →</text>
            <text x={X0 - 10} y={Y0 + (S * U) / 2} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 ${X0 - 10} ${Y0 + (S * U) / 2})`}>← {sLabel}</text>
            <text x={nx1 + 10} y={ny1 + 2} fill="var(--muted)">{t["ax.n"]}</text>
            <line x1={nx0 + 6} y1={ny0 - 3} x2={nx1 + 6} y2={ny1 - 3} stroke="var(--muted)" strokeWidth={1} markerEnd="url(#na-arrow)" />
            <defs>
              <marker id="na-arrow" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" fill="var(--muted)" />
              </marker>
            </defs>
          </svg>
          <div className="controls" style={{ marginTop: 4 }}>
            <button className="btn" onClick={() => setSel(keys[(idx + 1) % keys.length])}>{t["next"]}</button>
            <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["group_of"], { i: idx + 1, n: keys.length })}</span>
            <label style={{ fontSize: 13 }}><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} /> {t["all"]}</label>
          </div>
        </div>

        <div style={{ flex: "1 1 260px", minWidth: 0 }}>
          <p style={{ margin: "0 0 6px" }}><strong style={{ color: hl }}>{t[`norm.${norm}`]}.</strong> {t[`over.${norm}.${layout}`]}</p>
          <p style={{ margin: "0 0 10px", fontSize: 14.5 }}>{t[`words.${norm}`]}</p>
          <p style={{ margin: "0 0 10px", fontFamily: "var(--mono)", fontSize: 13, background: "var(--surface-2)", borderRadius: 8, padding: "8px 10px", overflowX: "auto" }}>{t[`formula.${norm}`]}</p>
          <div className="stat-row">
            <div className="stat"><div className="k">{t["stat.count"]}</div><div className="v">{st.count}</div></div>
            <div className="stat"><div className="k">{t["stat.size"]}</div><div className="v">{st.size}</div></div>
          </div>
          <p className="viz-sub" style={{ margin: "10px 0 0" }}>{t[`note.${norm}.${layout}`]}</p>
        </div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{fmt(t["legend"], { n: N, c: C, s: S, g: GROUPS })}</p>
    </div>
  );
}
