import { useMemo, useState, type ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import {
  ELEM_FORMATS, N_VALUES, ROW, SCALE_MODES, TENSORS, demoTensor, fmtMax, quantize, window,
  type ElemFmt, type ScaleMode, type TensorKind,
} from "./logic";

const OUTLIERS = [0, 10, 100, 1000];
const RATIOS = [0.25, 1, 10]; // delayed scaling: amax from history / amax now
const W = 360, ml = 10, mr = 10, mt = 8, RH = 17;
const ROWS = N_VALUES / ROW;
const PW = W - ml - mr;
const H = mt + ROWS * RH + 30;
const AXIS: Record<TensorKind, [number, number]> = { act: [-5, 3], grad: [-10, -1] }; // log10 |x|
const BITS: Record<ElemFmt, number> = { e4m3: 8, e5m2: 8, e2m1: 4 };

const pct = (v: number) => (v < 0.001 ? "<0.1%" : v < 0.1 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`);

/** t = strings from src/i18n/viz/new-optimizers-fp8.yaml under "fp8." */
export default function Fp8ScalingLab({ t }: { t: Record<string, string> }) {
  const [kind, setKind] = useState<TensorKind>("act");
  const [out, setOut] = useState(100);
  const [f, setF] = useState<ElemFmt>("e4m3");
  const [mode, setMode] = useState<ScaleMode>("tensor");
  const [ratio, setRatio] = useState(1);

  const x = useMemo(() => demoTensor(kind, out), [kind, out]);
  const q = useMemo(() => quantize(x, f, mode, ratio), [x, f, mode, ratio]);

  const pickFormat = (g: ElemFmt) => { setF(g); if (g !== "e2m1" && mode === "nv16") setMode("mx32"); };
  const [lo, hi] = AXIS[kind];
  const sx = (v: number) => {
    const l = v === 0 ? lo : Math.log10(Math.abs(v));
    return ml + ((Math.max(lo, Math.min(hi, l)) - lo) / (hi - lo)) * PW;
  };
  // the representable |x| window of one scaling block, drawn inside its row
  const band = (s: number, y: number, h: number, key: string) => {
    if (!Number.isFinite(s)) return null;
    const [a, b] = window(f, s);
    const x0 = sx(a), x1 = sx(b);
    return x1 > x0 ? <rect key={key} x={x0} y={y} width={x1 - x0} height={h} fill="var(--accent-soft)" /> : null;
  };
  const bands: ReactNode[] = [];
  for (let r = 0; r < ROWS; r++) {
    const y = mt + r * RH + 1;
    if (q.blockSize >= ROW) bands.push(band(q.scale[r * ROW], y, RH - 2, `b${r}`));
    else for (let h = 0; h < ROW / q.blockSize; h++) bands.push(band(q.scale[r * ROW + h * q.blockSize], y + h * ((RH - 2) / 2), (RH - 2) / 2 - 0.5, `b${r}-${h}`));
  }
  const dotY = (i: number) => {
    const r = Math.floor(i / ROW), j = i % ROW;
    if (q.blockSize < ROW) return mt + r * RH + 1 + (Math.floor(j / q.blockSize) + 0.5) * ((RH - 2) / 2);
    return mt + r * RH + RH / 2 + ((j % 4) - 1.5) * 2.2;
  };
  const color = (i: number) => (q.saturated[i] ? "var(--bad)" : q.zeroed[i] ? "var(--warn)" : "var(--accent)");
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((v) => (hi - lo > 8 ? v % 2 === 0 : true));

  const bits = mode === "mx32" ? BITS[f] + 8 / 32 : mode === "nv16" ? BITS[f] + 8 / 16 : BITS[f];
  const modeNote = mode === "delayed" ? t[`note.delayed.${ratio < 1 ? "low" : ratio > 1 ? "high" : "same"}`] : t[`note.${mode}`];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <div className="seg" role="group" aria-label={t["tensor_aria"]}>
          {TENSORS.map((k) => <button key={k} aria-pressed={k === kind} onClick={() => setKind(k)}>{t[`tensor.${k}`]}</button>)}
        </div>
        {kind === "act" && (
          <div className="seg" role="group" aria-label={t["outlier_aria"]}>
            {OUTLIERS.map((o) => <button key={o} aria-pressed={o === out} onClick={() => setOut(o)}>{o === 0 ? t["outlier.none"] : fmt(t["outlier.x"], { n: o })}</button>)}
          </div>
        )}
      </div>
      <div className="controls">
        <div className="seg" role="group" aria-label={t["format_aria"]}>
          {ELEM_FORMATS.map((g) => <button key={g} aria-pressed={g === f} onClick={() => pickFormat(g)}>{t[`format.${g}`]}</button>)}
        </div>
      </div>
      <div className="controls">
        <div className="seg" role="group" aria-label={t["mode_aria"]}>
          {SCALE_MODES.map((m) => (
            <button key={m} aria-pressed={m === mode} disabled={m === "nv16" && f !== "e2m1"} title={m === "nv16" && f !== "e2m1" ? t["mode.nv16_only"] : undefined}
              style={m === "nv16" && f !== "e2m1" ? { opacity: 0.45, cursor: "default" } : undefined} onClick={() => setMode(m)}>{t[`mode.${m}`]}</button>
          ))}
        </div>
        {mode === "delayed" && (
          <div className="seg" role="group" aria-label={t["ratio_aria"]}>
            {RATIOS.map((r) => <button key={r} aria-pressed={r === ratio} onClick={() => setRatio(r)}>{fmt(t["ratio"], { r })}</button>)}
          </div>
        )}
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 620, fontSize: 11 }} role="img"
        aria-label={fmt(t["chart_aria"], { sat: q.nSat, zero: q.nZero, n: N_VALUES })}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={sx(10 ** v)} x2={sx(10 ** v)} y1={mt} y2={mt + ROWS * RH} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={sx(10 ** v)} y={mt + ROWS * RH + 13} textAnchor="middle" fill="var(--muted)">{v === 0 ? "1" : `1e${v}`.replace("e-", "e−")}</text>
          </g>
        ))}
        {bands}
        {Array.from({ length: ROWS - 1 }, (_, r) => (
          <line key={r} x1={ml} x2={W - mr} y1={mt + (r + 1) * RH} y2={mt + (r + 1) * RH} stroke="var(--border)" strokeWidth={0.6} />
        ))}
        {x.map((v, i) => <circle key={i} cx={sx(v)} cy={dotY(i)} r={q.saturated[i] || q.zeroed[i] ? 2.6 : 2} fill={color(i)} opacity={0.9} />)}
        <text x={W - mr} y={H - 3} textAnchor="end" fill="var(--muted)">{t["x"]}</text>
      </svg>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: "var(--accent)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.ok"]}</span>
        <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: "var(--bad)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.sat"]}</span>
        <span><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: "var(--warn)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.zero"]}</span>
        <span><span style={{ display: "inline-block", width: 12, height: 10, background: "var(--accent-soft)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.window"]}</span>
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.sat"]}</div><div className="v" style={{ color: q.nSat ? "var(--bad)" : undefined }}>{q.nSat} / {N_VALUES}</div></div>
        <div className="stat"><div className="k">{t["stat.zero"]}</div><div className="v" style={{ color: q.nZero ? "var(--warn)" : undefined }}>{q.nZero} / {N_VALUES}</div></div>
        <div className="stat"><div className="k">{t["stat.rel"]}</div><div className="v">{pct(q.relErr)}</div></div>
        <div className="stat"><div className="k">{t["stat.med"]}</div><div className="v">{pct(q.medRelErr)}</div></div>
        <div className="stat"><div className="k">{t["stat.bits"]}</div><div className="v">{Number.isInteger(bits) ? bits : bits.toFixed(2)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>
        {fmt(t[`fmt.${f}`], { max: fmtMax(f) })} {modeNote}
      </p>
    </div>
  );
}
