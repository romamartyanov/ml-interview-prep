import { useMemo, useState } from "react";
import { fmt as tf } from "../../i18n/locales";
import { attentionCost, fmt, fmtBytes } from "./logic";

// Keys are i18n ids (viz.yaml cost.preset.<key>).
const PRESETS = {
  gpt2: { d: 768, layers: 12, heads: 12 },
  "8b": { d: 4096, layers: 32, heads: 32 },
  "70b": { d: 8192, layers: 80, heads: 64 },
} as const;
type Preset = keyof typeof PRESETS;
const LOG_N = { min: 9, max: 20 }; // 512 … 1M tokens

/** t = strings from src/i18n/viz.yaml under "cost." */
export default function AttentionCostCalc({ t }: { t: Record<string, string> }) {
  const [preset, setPreset] = useState<Preset>("8b");
  const [logN, setLogN] = useState(13);
  const [bytes, setBytes] = useState(2);
  const { d, layers, heads } = PRESETS[preset];
  const n = 2 ** logN;
  const c = useMemo(() => attentionCost({ d, layers, n, heads, bytes, batch: 1 }), [d, layers, n, heads, bytes]);

  // share-of-FLOPs curve over n (log axis)
  const W = 420, H = 110;
  const pts = Array.from({ length: 45 }, (_, k) => {
    const ln = LOG_N.min + ((LOG_N.max - LOG_N.min) * k) / 44;
    const s = attentionCost({ d, layers, n: 2 ** ln, heads, bytes, batch: 1 }).attnShareCausal;
    return [((ln - LOG_N.min) / (LOG_N.max - LOG_N.min)) * W, H - s * H] as const;
  });
  const cx = ((logN - LOG_N.min) / (LOG_N.max - LOG_N.min)) * W;
  const crossX = ((Math.log2(c.crossoverCausal) - LOG_N.min) / (LOG_N.max - LOG_N.min)) * W;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["size_aria"]}>
          {(Object.keys(PRESETS) as Preset[]).map((p) => (
            <button key={p} aria-pressed={p === preset} onClick={() => setPreset(p)}>{t[`preset.${p}`]}</button>
          ))}
        </span>
        <span className="seg" role="group" aria-label={t["dtype_aria"]}>
          <button aria-pressed={bytes === 2} onClick={() => setBytes(2)}>bf16</button>
          <button aria-pressed={bytes === 4} onClick={() => setBytes(4)}>fp32</button>
        </span>
      </div>
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: 1, minWidth: 240 }}>
          {t["context"]} <strong style={{ minWidth: 52, fontVariantNumeric: "tabular-nums" }}>{fmt(n, n >= 1e6 ? 1 : 0)}</strong>
          <input style={{ flex: 1 }} type="range" min={LOG_N.min} max={LOG_N.max} step={0.25} value={logN} onChange={(e) => setLogN(+e.target.value)} aria-label={t["context_aria"]} />
        </label>
      </div>
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "4px 0" }}>{tf(t["shape"], { d, L: layers, h: heads, p: fmt(c.params, 1) })}</p>
      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.matmul"]}</div><div className="v">{fmt(c.matmulFlopsPerToken, 1)}</div></div>
        <div className="stat"><div className="k">{t["stat.attn"]}</div><div className="v">{fmt(c.attnFlopsPerTokenCausal, 1)}</div></div>
        <div className="stat"><div className="k">{t["stat.share"]}</div><div className="v">{Math.round(c.attnShareCausal * 100)}%</div></div>
        <div className="stat"><div className="k">{t["stat.mem"]}</div><div className="v">{fmtBytes(c.scoreMatBytesPerLayer)}</div></div>
      </div>
      <svg viewBox={`-30 -10 ${W + 40} ${H + 34}`} width="100%" style={{ maxWidth: W + 40, marginTop: 12 }} role="img" aria-label={t["chart_aria"]}>
        <line x1={0} x2={W} y1={H} y2={H} stroke="var(--border)" />
        <line x1={0} x2={0} y1={0} y2={H} stroke="var(--border)" />
        {[0, 0.5, 1].map((v) => <text key={v} x={-6} y={H - v * H + 4} fontSize={10} textAnchor="end" fill="var(--muted)">{v * 100}%</text>)}
        <line x1={0} x2={W} y1={H / 2} y2={H / 2} stroke="var(--border)" strokeDasharray="3 4" />
        {crossX >= 0 && crossX <= W && (
          <g>
            <line x1={crossX} x2={crossX} y1={0} y2={H} stroke="var(--muted)" strokeDasharray="2 3" />
            <text x={crossX + 4} y={10} fontSize={10} fill="var(--muted)">{tf(t["crossover"], { n: fmt(c.crossoverCausal, 0) })}</text>
          </g>
        )}
        <polyline points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <circle cx={cx} cy={H - c.attnShareCausal * H} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        {[9, 12, 15, 18, 20].map((ln) => (
          <text key={ln} x={((ln - LOG_N.min) / (LOG_N.max - LOG_N.min)) * W} y={H + 16} fontSize={10} textAnchor="middle" fill="var(--muted)">{fmt(2 ** ln, 0)}</text>
        ))}
        <text x={W / 2} y={H + 30} fontSize={10.5} textAnchor="middle" fill="var(--muted)">{t["axis"]}</text>
      </svg>
      <p className="viz-sub" style={{ marginTop: 8 }}>{t["note"]}</p>
    </div>
  );
}
