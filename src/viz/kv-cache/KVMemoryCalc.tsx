import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { fmtBytes, fmtTokens, memoryPlan, type ModelShape } from "./logic";

// Keys are i18n ids (kv-cache.yaml calc.preset.<key>). Shapes follow Llama-3-8B / Llama-3-70B; "8b-mha" is the same
// 8B model with one KV head per query head (32), for comparison.
const PRESETS: Record<string, ModelShape> = {
  "8b": { layers: 32, kvHeads: 8, headDim: 128, params: 8e9 },
  "8b-mha": { layers: 32, kvHeads: 32, headDim: 128, params: 8e9 },
  "70b": { layers: 80, kvHeads: 8, headDim: 128, params: 70e9 },
};
type Preset = keyof typeof PRESETS;
const DTYPES = [["bf16", 2], ["fp8", 1], ["int4", 0.5]] as const;
const GPUS = [24, 80] as const;
const LOG_N = { min: 9, max: 17 }; // 512 … 128k tokens
const LOG_B = { min: 0, max: 8 }; // 1 … 256 sequences

/** t = strings from src/i18n/viz/kv-cache.yaml under "calc." */
export default function KVMemoryCalc({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [preset, setPreset] = useState<Preset>("8b");
  const [wBytes, setWBytes] = useState<number>(2);
  const [kvBytes, setKvBytes] = useState<number>(2);
  const [gpu, setGpu] = useState<number>(80);
  const [logN, setLogN] = useState(13);
  const [logB, setLogB] = useState(4);
  const n = 2 ** logN;
  const batch = 2 ** logB;
  const m = PRESETS[preset];
  const p = useMemo(() => memoryPlan({ model: m, kvBytes, wBytes, context: n, batch, gpuGiB: gpu }), [m, kvBytes, wBytes, n, batch, gpu]);
  const dtypeName = (b: number) => DTYPES.find((d) => d[1] === b)?.[0] ?? "";

  // Stacked bar. The scale is the larger of the GPU and the total, so an overflow sticks out past the GPU line.
  const scale = Math.max(p.gpu, p.total);
  const segs = [
    { key: "weights", v: p.weights, bg: "var(--neg)" },
    { key: "kv", v: p.kv, bg: "var(--pos)" },
    { key: "overhead", v: p.overhead, bg: "repeating-linear-gradient(45deg, var(--surface-2) 0 4px, var(--border) 4px 7px)" },
  ];
  const free = Math.max(0, p.gpu - p.total);
  const gpuX = (p.gpu / scale) * 100;

  const seg = (label: string, opts: [string, number][], value: number, set: (v: number) => void, aria: string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span className="seg" role="group" aria-label={aria}>
        {opts.map(([name, v]) => <button key={name} aria-pressed={value === v} onClick={() => set(v)}>{name}</button>)}
      </span>
    </label>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["model_aria"]}>
          {(Object.keys(PRESETS) as Preset[]).map((k) => (
            <button key={k} aria-pressed={k === preset} onClick={() => setPreset(k)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
        {seg(t["gpu"], GPUS.map((g) => [`${g} GB`, g]), gpu, setGpu, t["gpu"])}
      </div>
      <div className="controls">
        {seg(t["weights_dtype"], DTYPES.map(([a, b]) => [a, b]), wBytes, setWBytes, t["weights_dtype"])}
        {seg(t["kv_dtype"], DTYPES.map(([a, b]) => [a, b]), kvBytes, setKvBytes, t["kv_dtype"])}
      </div>
      <div className="controls">
        <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 240px", minWidth: 0 }}>
          <span>{t["context"]}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{fmtTokens(n)}</strong></span>
          <input style={{ width: "100%" }} type="range" min={LOG_N.min} max={LOG_N.max} step={1} value={logN} onChange={(e) => setLogN(+e.target.value)} aria-label={t["context"]} />
        </label>
        <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 240px", minWidth: 0 }}>
          <span>{t["batch"]}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{batch}</strong></span>
          <input style={{ width: "100%" }} type="range" min={LOG_B.min} max={LOG_B.max} step={1} value={logB} onChange={(e) => setLogB(+e.target.value)} aria-label={t["batch"]} />
        </label>
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "4px 0 10px", overflowWrap: "anywhere" }}>
        {fmt(t["formula"], { L: m.layers, h: m.kvHeads, d: m.headDim, b: kvBytes, x: fmtBytes(p.perToken) })}
      </p>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.token"]}</div><div className="v">{fmtBytes(p.perToken)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.seq"], { n: fmtTokens(n) })}</div><div className="v">{fmtBytes(p.perSeq)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.kv"], { b: batch })}</div><div className="v">{fmtBytes(p.kv)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.max"], { n: fmtTokens(n) })}</div>
          <div className="v" style={{ color: p.maxSeqs === 0 ? "var(--bad)" : undefined }}>{p.weightsFit ? p.maxSeqs : t["no_fit_weights"]}</div></div>
      </div>

      {/* memory bar */}
      <div style={{ marginTop: 16 }}>
        <div style={{ position: "relative", height: 30, display: "flex", gap: 2, background: "var(--surface-2)", borderRadius: 6, overflow: "visible" }}
          role="img" aria-label={fmt(t["bar_aria"], { total: fmtBytes(p.total), gpu: `${gpu} GB` })}>
          {segs.map((s, i) => s.v > 0 && (
            <div key={s.key} title={`${t[`legend.${s.key}`]}: ${fmtBytes(s.v)}`}
              style={{ width: `calc(${(s.v / scale) * 100}% - 2px)`, minWidth: 2, background: s.bg, transition: reduce ? "none" : "width .3s",
                borderRadius: i === 0 ? "6px 0 0 6px" : i === segs.length - 1 && free === 0 ? "0 6px 6px 0" : 0 }} />
          ))}
          <div title={t["gpu_line"]} style={{ position: "absolute", left: `calc(${gpuX}% - 1px)`, top: -6, bottom: -6, width: 2, background: "var(--text)" }} />
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", marginTop: 8 }}>
          <span><Swatch bg="var(--neg)" /> {t["legend.weights"]} ({dtypeName(wBytes)}): <strong style={{ color: "var(--text)" }}>{fmtBytes(p.weights)}</strong></span>
          <span><Swatch bg="var(--pos)" /> {t["legend.kv"]} ({dtypeName(kvBytes)}): <strong style={{ color: "var(--text)" }}>{fmtBytes(p.kv)}</strong></span>
          <span><Swatch bg="repeating-linear-gradient(45deg, var(--surface-2) 0 3px, var(--border) 3px 5px)" /> {t["legend.overhead"]}: <strong style={{ color: "var(--text)" }}>{fmtBytes(p.overhead)}</strong></span>
          <span><span style={{ display: "inline-block", width: 2, height: 12, background: "var(--text)", verticalAlign: -1, marginRight: 4 }} />{fmt(t["legend.gpu"], { gpu })}</span>
        </div>
        <p style={{ margin: "10px 0 0", fontSize: 14, fontWeight: 600, color: p.fits ? "var(--ok)" : "var(--bad)" }} aria-live="polite">
          {p.fits ? `✓ ${fmt(t["fits"], { free: fmtBytes(free) })}` : `✗ ${fmt(t["no_fit"], { over: fmtBytes(p.total - p.gpu) })}`}
        </p>
      </div>

      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Swatch({ bg }: { bg: string }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, background: bg, verticalAlign: -1, marginRight: 2, border: "1px solid var(--border)" }} />;
}
