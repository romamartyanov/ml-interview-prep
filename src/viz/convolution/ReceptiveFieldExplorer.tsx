import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { lengths, rfStart, rfTable, samePad, trace, type Layer } from "./logic";

const N0 = 32;          // input length
const CW = 12;          // input cell pitch in SVG units
const W = N0 * CW;
const ROW = 58;         // vertical distance between levels
const TOP = 18;
const SQ = 10;          // cell square size
const KS = [1, 3, 5, 7];
const SS = [1, 2];
const DS = [1, 2, 4];

const L = (k: number, s: number, d: number): Layer => ({ k, s, d });
const PRESETS: Record<string, Layer[]> = {
  vgg: [L(3, 1, 1), L(3, 1, 1), L(3, 1, 1)],
  stride: [L(3, 2, 1), L(3, 2, 1), L(3, 2, 1)],
  dilated: [L(3, 1, 1), L(3, 1, 2), L(3, 1, 4)],
  gridding: [L(3, 1, 2), L(3, 1, 2)],
  stem: [L(7, 2, 1), L(3, 2, 1), L(3, 1, 1), L(3, 1, 1)],
};
type PresetName = keyof typeof PRESETS;
const SPARE: Layer[] = [L(3, 1, 1), L(3, 1, 1), L(3, 1, 1), L(3, 1, 1), L(3, 1, 1)];
const fill5 = (ls: Layer[]) => [...ls, ...SPARE].slice(0, 5);

/** t = strings from src/i18n/viz/convolution.yaml under "rf." */
export default function ReceptiveFieldExplorer({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [all, setAll] = useState<Layer[]>(fill5(PRESETS.vgg));
  const [count, setCount] = useState(3);
  const [preset, setPreset] = useState<PresetName | null>("vgg");
  const [sel, setSel] = useState<{ level: number; pos: number } | null>(null);

  const layers = all.slice(0, count);
  const len = useMemo(() => lengths(N0, layers), [JSON.stringify(layers)]);
  const tab = useMemo(() => rfTable(layers), [JSON.stringify(layers)]);
  // Default selection: the top-layer cell whose field is centred closest to the middle of the input.
  let top = count;
  while (top > 0 && len[top] === 0) top--;
  const mid = Math.min(len[top] - 1, Math.max(0, Math.round((N0 - 1) / 2 / tab[top].j)));
  const cur = sel && sel.level <= top && sel.pos < len[sel.level] ? sel : { level: top, pos: mid };
  const sets = useMemo(() => trace(N0, layers, cur.level, cur.pos), [JSON.stringify(layers), cur.level, cur.pos]);

  const r = tab[cur.level].r;
  const a = rfStart(layers, cur.level, cur.pos), b = a + r - 1;
  const used = [...sets[0]];
  const lo = Math.min(...used), hi = Math.max(...used);
  const clipped = a < 0 || b > N0 - 1;
  const holes = hi - lo + 1 - used.length;

  const yOf = (l: number) => TOP + (count - l) * ROW;
  const cx = (l: number, o: number) => (o * tab[l].j + 0.5) * CW; // cell o of level l sits over the centre of its field
  const H = yOf(0) + SQ + 40;

  const applyPreset = (name: PresetName) => { setAll(fill5(PRESETS[name])); setCount(PRESETS[name].length); setPreset(name); setSel(null); };
  const setLayer = (i: number, patch: Partial<Layer>) => {
    setAll(all.map((l, j) => (j === i ? { ...l, ...patch } : l))); setPreset(null); setSel(null);
  };

  // Lines from each highlighted cell to the inputs it reads one level below.
  const lines: { x1: number; y1: number; x2: number; y2: number; k: string }[] = [];
  for (let l = cur.level; l >= 1; l--) {
    const ly = layers[l - 1], p = samePad(ly);
    for (const o of sets[l])
      for (let q = 0; q < ly.k; q++) {
        const i = o * ly.s - p + q * ly.d;
        if (i >= 0 && i < len[l - 1]) lines.push({ x1: cx(l, o), y1: yOf(l) + SQ, x2: cx(l - 1, i), y2: yOf(l - 1), k: `${l}-${o}-${i}` });
      }
  }

  const levelLabel = (l: number) =>
    l === 0 ? fmt(t["lbl.input"], { n: N0 })
      : fmt(t["lbl.layer"], { i: l, k: layers[l - 1].k, s: layers[l - 1].s, d: layers[l - 1].d, n: len[l], r: tab[l].r, j: tab[l].j });

  const seg = (label: string, vals: number[], v: number, on: (x: number) => void) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {vals.map((x) => <button key={x} aria-pressed={v === x} onClick={() => on(x)}>{x}</button>)}
      </span>
    </span>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {(Object.keys(PRESETS) as PresetName[]).map((k) => (
            <button key={k} aria-pressed={preset === k} onClick={() => applyPreset(k)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
      </div>
      <div className="controls">
        {seg(t["layers"], [1, 2, 3, 4, 5], count, (x) => { setCount(x); setPreset(null); setSel(null); })}
      </div>
      <div style={{ display: "grid", gap: 6, margin: "4px 0 12px", fontSize: 13.5 }}>
        {layers.map((l, i) => (
          <div key={i} style={{ display: "flex", flexWrap: "wrap", gap: "6px 12px", alignItems: "center" }}>
            <strong style={{ minWidth: 64 }}>{fmt(t["layer_n"], { i: i + 1 })}</strong>
            {seg("k", KS, l.k, (k) => setLayer(i, { k }))}
            {seg("s", SS, l.s, (s) => setLayer(i, { s }))}
            {seg("d", DS, l.d, (d) => setLayer(i, { d }))}
          </div>
        ))}
      </div>

      <svg viewBox={`-6 0 ${W + 12} ${H}`} width="100%" style={{ display: "block", maxWidth: 600, margin: "0 auto", background: "var(--surface-2)", borderRadius: 8 }}
        role="img" aria-label={fmt(t["aria"], { r, u: used.length })}>
        {lines.map((ln) => (
          <line key={ln.k} x1={ln.x1} y1={ln.y1} x2={ln.x2} y2={ln.y2} style={{ stroke: "var(--accent)", strokeWidth: 0.8, opacity: 0.55 }} />
        ))}
        {len.map((n, l) => (
          <g key={l}>
            <text x={0} y={yOf(l) - 5} fontSize={11} style={{ fill: l === cur.level ? "var(--accent)" : "var(--muted)", fontWeight: l === cur.level ? 650 : 400, paintOrder: "stroke", stroke: "var(--surface-2)", strokeWidth: 3, strokeLinejoin: "round" }}>{levelLabel(l)}</text>
            {Array.from({ length: n }, (_, o) => {
              const on = sets[l]?.has(o);
              const me = l === cur.level && o === cur.pos;
              const x = cx(l, o) - SQ / 2;
              if (x < -6 || x > W + 6) return null;
              return (
                <rect key={o} x={x} y={yOf(l)} width={SQ} height={SQ} rx={2}
                  role={l > 0 ? "button" : undefined} tabIndex={l > 0 ? 0 : undefined}
                  aria-label={l > 0 ? fmt(t["cell_aria"], { l, o }) : undefined}
                  onClick={l > 0 ? () => setSel({ level: l, pos: o }) : undefined}
                  onKeyDown={l > 0 ? (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setSel({ level: l, pos: o }); } } : undefined}
                  style={{
                    cursor: l > 0 ? "pointer" : "default",
                    fill: me ? "var(--accent)" : on ? "color-mix(in oklab, var(--accent) 45%, var(--surface))" : "var(--surface)",
                    stroke: on ? "var(--accent)" : "var(--border)", strokeWidth: 1,
                    transition: reduce ? undefined : "fill .25s, stroke .25s",
                  }} />
              );
            })}
          </g>
        ))}
        {/* bracket under the input: the theoretical field from the formula */}
        {(() => {
          const y0 = yOf(0) + SQ + 8;
          const xa = (Math.max(a, 0)) * CW + 1, xb = (Math.min(b, N0 - 1) + 1) * CW - 1;
          return (
            <g>
              <path d={`M${xa} ${y0 - 4} V${y0} H${xb} V${y0 - 4}`} fill="none" style={{ stroke: clipped ? "var(--warn)" : "var(--ok)", strokeWidth: 1.6 }} />
              <text x={(xa + xb) / 2} y={y0 + 13} textAnchor="middle" fontSize={10} style={{ fill: clipped ? "var(--warn)" : "var(--ok)", fontWeight: 600 }}>
                {clipped ? fmt(t["bracket_clip"], { r, a, b }) : fmt(t["bracket"], { r })}
              </text>
            </g>
          );
        })()}
      </svg>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.r"]}</div><div className="v">{r}</div></div>
        <div className="stat"><div className="k">{t["stat.span"]}</div><div className="v" style={{ color: clipped ? "var(--warn)" : undefined }}>{hi - lo + 1}</div></div>
        <div className="stat"><div className="k">{t["stat.used"]}</div><div className="v" style={{ color: holes > 0 ? "var(--warn)" : undefined }}>{used.length}</div></div>
      </div>

      <div className="table-wrap" style={{ marginTop: 12 }}>
        <table style={{ fontSize: 13, fontVariantNumeric: "tabular-nums", width: "auto", whiteSpace: "nowrap" }}>
          <thead><tr style={{ whiteSpace: "nowrap" }}><th>{t["col.layer"]}</th><th>k · s · d</th><th>{t["col.r"]}</th><th>{t["col.j"]}</th></tr></thead>
          <tbody>
            {layers.slice(0, cur.level).map((l, i) => (
              <tr key={i}>
                <td style={{ padding: "3px 8px" }}>{i + 1}</td>
                <td style={{ padding: "3px 8px", whiteSpace: "nowrap" }}>{l.k} · {l.s} · {l.d}</td>
                <td style={{ padding: "3px 8px", fontFamily: "var(--mono)", whiteSpace: "nowrap" }}>{tab[i].r} + ({l.k} − 1)·{l.d}·{tab[i].j} = <strong>{tab[i + 1].r}</strong></td>
                <td style={{ padding: "3px 8px", fontFamily: "var(--mono)", whiteSpace: "nowrap" }}>{tab[i].j}·{l.s} = {tab[i + 1].j}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="viz-sub" style={{ marginTop: 10 }} aria-live="polite">
        {[
          clipped ? fmt(t["note_clip"], { a, b }) : "",
          holes > 0 ? fmt(t["note_holes"], { r: hi - lo + 1, u: used.length }) : "",
          !clipped && holes === 0 ? t["note"] : "",
        ].filter(Boolean).join(" ")}
      </p>
    </div>
  );
}
