import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { codeRange, demoRow, effectiveBits, gridLevels, quantizeRow, ROW_LEN, type Scheme } from "./logic";

const BITS = [8, 4, 3, 2] as const;
const GROUPS = [ROW_LEN, 32, 16, 8] as const; // ROW_LEN = one scale for the whole row (per-tensor)
const SCALE_BITS = 16; // FP16 scale per group; a zero point is stored with the same bits as the weights

// plot geometry
const W = 640, H = 270, ml = 34, mr = 8, mt = 14, mb = 22;
const YMAX = 1.5;
const xOf = (i: number) => ml + ((i + 0.5) / ROW_LEN) * (W - ml - mr);
const yOf = (v: number) => mt + ((YMAX - Math.max(-YMAX, Math.min(YMAX, v))) / (2 * YMAX)) * (H - mt - mb);

/** t = strings from src/i18n/viz/quantization.yaml under "row." */
export default function QuantizeRow({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [bits, setBits] = useState<number>(4);
  const [scheme, setScheme] = useState<Scheme>("sym");
  const [group, setGroup] = useState<number>(ROW_LEN);
  const [outliers, setOutliers] = useState(true);

  const x = useMemo(() => demoRow(outliers), [outliers]);
  const r = useMemo(() => quantizeRow(x, bits, scheme, group), [x, bits, scheme, group]);
  const [qmin, qmax] = codeRange(bits, scheme);
  const nCodes = qmax - qmin + 1;
  const used = new Set(r.q.map((c, i) => `${Math.floor(i / group)}:${c}`)).size;
  const nGroups = ROW_LEN / group;
  const perTensor = group === ROW_LEN;
  const zeroBits = scheme === "asym" ? bits : 0;
  const eff = effectiveBits(bits, group, SCALE_BITS, zeroBits);
  const tr = reduce ? "none" : "cy .3s, y1 .3s, y2 .3s";

  const seg = <T extends string | number>(label: string, opts: [string, T][], value: T, set: (v: T) => void) => (
    <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map(([name, v]) => <button key={String(v)} aria-pressed={value === v} onClick={() => set(v)}>{name}</button>)}
      </span>
    </label>
  );

  const note = outliers && perTensor && bits <= 4 ? "note.outlier_tensor"
    : outliers && !perTensor ? "note.outlier_group"
    : bits === 8 ? "note.eight"
    : bits === 2 ? "note.two"
    : "note.default";

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        {seg(t["bits"], BITS.map((b) => [String(b), b] as [string, number]), bits, setBits)}
        {seg(t["scheme"], [[t["scheme.sym"], "sym"], [t["scheme.asym"], "asym"]] as [string, Scheme][], scheme, setScheme)}
      </div>
      <div className="controls">
        {seg(t["gran"], GROUPS.map((g) => [g === ROW_LEN ? t["gran.tensor"] : fmt(t["gran.group"], { g }), g] as [string, number]), group, setGroup)}
        {seg(t["outliers"], [[t["on"], 1], [t["off"], 0]] as [string, number][], outliers ? 1 : 0, (v) => setOutliers(v === 1))}
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", fontSize: 12 }} role="img" aria-label={fmt(t["plot_aria"], { mse: r.mse.toExponential(1) })}>
        {/* groups: alternate shading, grid levels inside each group */}
        {Array.from({ length: nGroups }, (_, gi) => {
          const x0 = xOf(gi * group) - (W - ml - mr) / ROW_LEN / 2;
          const x1 = xOf((gi + 1) * group - 1) + (W - ml - mr) / ROW_LEN / 2;
          const levels = nCodes <= 16 ? gridLevels(r.scales[gi], r.zeros[gi], bits, scheme).filter((v) => Math.abs(v) <= YMAX) : [];
          return (
            <g key={gi}>
              {gi % 2 === 1 && <rect x={x0} y={mt} width={x1 - x0} height={H - mt - mb} style={{ fill: "var(--surface-2)" }} />}
              {levels.map((v, k) => <line key={k} x1={x0} x2={x1} y1={yOf(v)} y2={yOf(v)} style={{ stroke: "var(--accent)", opacity: 0.35 }} strokeWidth={1} strokeDasharray="3 3" />)}
            </g>
          );
        })}
        {/* axes */}
        {[-1.5, -1, -0.5, 0, 0.5, 1, 1.5].map((v) => (
          <g key={v}>
            <text x={ml - 5} y={yOf(v) + 4} textAnchor="end" style={{ fill: "var(--muted)" }}>{v}</text>
            {v === 0 && <line x1={ml} x2={W - mr} y1={yOf(0)} y2={yOf(0)} style={{ stroke: "var(--border)" }} />}
          </g>
        ))}
        <text x={(ml + W - mr) / 2} y={H - 5} textAnchor="middle" style={{ fill: "var(--muted)" }}>{t["x"]}</text>
        {/* error bars, originals, dequantized */}
        {x.map((v, i) => {
          const d = r.deq[i];
          const clipped = Math.abs(v) > YMAX;
          return (
            <g key={i}>
              <line x1={xOf(i)} x2={xOf(i)} y1={yOf(v)} y2={yOf(d)} style={{ stroke: "var(--bad)", transition: tr }} strokeWidth={2} opacity={0.75} />
              {clipped ? (
                <g>
                  <path d={v > 0 ? `M${xOf(i) - 5},${yOf(v) + 6} L${xOf(i) + 5},${yOf(v) + 6} L${xOf(i)},${yOf(v) - 2} Z` : `M${xOf(i) - 5},${yOf(v) - 6} L${xOf(i) + 5},${yOf(v) - 6} L${xOf(i)},${yOf(v) + 2} Z`}
                    style={{ fill: "var(--warn)" }} />
                  <text x={xOf(i) + 8} y={yOf(v) + (v > 0 ? 9 : -2)} style={{ fill: "var(--warn)", fontWeight: 600 }}>{v}</text>
                </g>
              ) : <circle cx={xOf(i)} cy={yOf(v)} r={3.2} style={{ fill: "var(--surface)", stroke: "var(--text)" }} strokeWidth={1.2} />}
              {Math.abs(d) <= YMAX && <rect x={xOf(i) - 2.6} y={yOf(d) - 2.6} width={5.2} height={5.2} style={{ fill: "var(--accent)", transition: reduce ? "none" : "y .3s" }} />}
            </g>
          );
        })}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><svg width="10" height="10" style={{ verticalAlign: -1 }}><circle cx="5" cy="5" r="3.5" style={{ fill: "var(--surface)", stroke: "var(--text)" }} /></svg> {t["legend.orig"]}</span>
        <span><span style={{ display: "inline-block", width: 9, height: 9, background: "var(--accent)", verticalAlign: -1 }} /> {t["legend.deq"]}</span>
        <span><span style={{ display: "inline-block", width: 3, height: 11, background: "var(--bad)", verticalAlign: -1 }} /> {t["legend.err"]}</span>
        {nCodes <= 16 ? <span><span style={{ display: "inline-block", width: 16, borderTop: "1px dashed var(--accent)", verticalAlign: 3 }} /> {t["legend.grid"]}</span>
          : <span>{fmt(t["legend.dense"], { n: nCodes })}</span>}
        {outliers && <span><span style={{ color: "var(--warn)" }}>▲</span> {t["legend.clip"]}</span>}
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.mse"]}</div><div className="v" style={{ color: "var(--accent)" }}>{r.mse.toExponential(1)}</div></div>
        <div className="stat"><div className="k">{t["stat.zeroed"]}</div><div className="v">{r.zeroed} / {ROW_LEN}</div></div>
        <div className="stat"><div className="k">{t[perTensor ? "stat.codes" : "stat.codes_g"]}</div><div className="v">{fmt(t["stat.codes_v"], { u: Number((used / nGroups).toFixed(1)), n: nCodes })}</div></div>
        <div className="stat"><div className="k">{t["stat.eff"]}</div>
          <div className="v">{perTensor ? `≈ ${bits}` : Number(eff.toFixed(3))}</div>
          <div className="k" style={{ marginTop: 2 }}>{perTensor ? t["eff.tensor"] : `${bits} + (${SCALE_BITS}${zeroBits ? ` + ${zeroBits}` : ""}) / ${group}`}</div>
        </div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }} aria-live="polite">{t[note]}</p>
    </div>
  );
}
