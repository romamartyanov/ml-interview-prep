import { useMemo, useState, type ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import { divisors, flopsPerToken, fmtNum, fmtTokens, headOptions, paramCount, PRESET_CTX, PRESETS, rule12, type ArchConfig, type PresetKey } from "./logic";

const VOCABS = [32000, 50257, 128256, 256000];
const LOG_N = { min: 7, max: 20 }; // 128 … 1M tokens
const nearest = (xs: number[], v: number) => xs.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a), xs[0]);

/** t = strings from src/i18n/viz/transformer.yaml under "cost." */
export default function CostCalc({ t }: { t: Record<string, string> }) {
  const [preset, setPreset] = useState<PresetKey | null>("llama2");
  const [c, setC] = useState<ArchConfig>({ ...PRESETS.llama2 });
  const [logN, setLogN] = useState(Math.log2(PRESET_CTX.llama2));
  const n = Math.round(2 ** logN);

  const pickPreset = (p: PresetKey) => { setPreset(p); setC({ ...PRESETS[p] }); setLogN(Math.log2(PRESET_CTX[p])); };
  const edit = (patch: Partial<ArchConfig>) => {
    setPreset(null);
    setC((old) => {
      const next = { ...old, ...patch };
      if (patch.d !== undefined) {
        // keep the FFN ratio and a valid head count when d changes
        next.dFF = Math.round((old.dFF / old.d) * next.d);
        next.heads = nearest(headOptions(next.d), old.heads);
      }
      if (patch.d !== undefined || patch.heads !== undefined) next.kvHeads = nearest(divisors(next.heads), Math.min(old.kvHeads, next.heads));
      return next;
    });
  };

  const p = useMemo(() => paramCount(c), [c]);
  const f = useMemo(() => flopsPerToken(c, n), [c, n]);
  const heads = headOptions(c.d);
  const kvs = divisors(c.heads);
  const ratio = c.dFF / c.d;

  const parts = [
    { key: "embed", v: p.embed, bg: "var(--neg)" },
    { key: "attn", v: p.attn, bg: "var(--accent)" },
    { key: "ffn", v: p.ffn, bg: "var(--pos)" },
    { key: "head", v: p.head, bg: "var(--lead)" },
    { key: "norms", v: p.norms, bg: "var(--muted)" },
  ];

  // attention share of forward FLOPs vs context (log x axis)
  const CW = 420, CH = 110;
  const xOf = (ln: number) => ((ln - LOG_N.min) / (LOG_N.max - LOG_N.min)) * CW;
  const pts = Array.from({ length: 53 }, (_, k) => {
    const ln = LOG_N.min + ((LOG_N.max - LOG_N.min) * k) / 52;
    return [xOf(ln), CH - flopsPerToken(c, 2 ** ln).attnShare * CH] as const;
  });
  const crossLn = Math.log2(f.crossoverN);

  const slider = (label: string, value: string, input: ReactNode) => (
    <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 200px", minWidth: 0 }}>
      <span>{label}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{value}</strong></span>
      {input}
    </label>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {(Object.keys(PRESETS) as PresetKey[]).map((k) => (
            <button key={k} aria-pressed={k === preset} onClick={() => pickPreset(k)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
        {preset === null && <span style={{ fontSize: 13, color: "var(--muted)" }}>{t["custom"]}</span>}
      </div>
      <div className="controls">
        {slider(t["d"], String(c.d), <input type="range" min={256} max={16384} step={128} value={c.d} onChange={(e) => edit({ d: +e.target.value })} aria-label={t["d"]} />)}
        {slider(t["layers"], String(c.layers), <input type="range" min={1} max={128} step={1} value={c.layers} onChange={(e) => edit({ layers: +e.target.value })} aria-label={t["layers"]} />)}
      </div>
      <div className="controls">
        {slider(t["heads"], fmt(t["heads_v"], { h: c.heads, dh: c.d / c.heads }),
          <input type="range" min={0} max={heads.length - 1} step={1} value={Math.max(0, heads.indexOf(c.heads))} onChange={(e) => edit({ heads: heads[+e.target.value] })} aria-label={t["heads"]} />)}
        {slider(t["kv"], c.kvHeads === c.heads ? fmt(t["kv_mha"], { k: c.kvHeads }) : c.kvHeads === 1 ? t["kv_mqa"] : fmt(t["kv_gqa"], { k: c.kvHeads }),
          <input type="range" min={0} max={kvs.length - 1} step={1} value={Math.max(0, kvs.indexOf(c.kvHeads))} onChange={(e) => edit({ kvHeads: kvs[+e.target.value] })} aria-label={t["kv"]} />)}
      </div>
      <div className="controls">
        {slider(t["ffn_ratio"], fmt(t["ffn_ratio_v"], { r: +ratio.toFixed(3), dff: c.dFF }),
          <input type="range" min={1} max={8} step={1 / 64} value={ratio} onChange={(e) => edit({ dFF: Math.round(+e.target.value * c.d) })} aria-label={t["ffn_ratio"]} />)}
        {slider(t["ctx"], fmtTokens(n),
          <input type="range" min={LOG_N.min} max={LOG_N.max} step={0.25} value={logN} onChange={(e) => setLogN(+e.target.value)} aria-label={t["ctx"]} />)}
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["ffn_aria"]}>
          <button aria-pressed={c.ffn === "gelu"} onClick={() => edit({ ffn: "gelu" })}>{t["ffn.gelu"]}</button>
          <button aria-pressed={c.ffn === "swiglu"} onClick={() => edit({ ffn: "swiglu" })}>{t["ffn.swiglu"]}</button>
        </span>
        <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span style={{ color: "var(--muted)" }}>{t["vocab"]}</span>
          <span className="seg" role="group" aria-label={t["vocab"]}>
            {VOCABS.map((v) => <button key={v} aria-pressed={c.vocab === v} onClick={() => edit({ vocab: v })}>{fmtNum(v, 0)}</button>)}
          </span>
        </label>
        <span className="seg" role="group" aria-label={t["tied_aria"]}>
          <button aria-pressed={c.tied} onClick={() => edit({ tied: true })}>{t["tied"]}</button>
          <button aria-pressed={!c.tied} onClick={() => edit({ tied: false })}>{t["untied"]}</button>
        </span>
      </div>

      {/* parameters */}
      <p style={{ margin: "14px 0 6px", fontWeight: 600 }}>{fmt(t["params_total"], { p: fmtNum(p.total, 2) })}</p>
      <div style={{ display: "flex", height: 18, borderRadius: 5, overflow: "hidden", background: "var(--surface-2)" }} role="img" aria-label={fmt(t["params_total"], { p: fmtNum(p.total, 2) })}>
        {parts.map((x) => <span key={x.key} style={{ width: `${(x.v / p.total) * 100}%`, background: x.bg, transition: "width 0.3s" }} />)}
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 6 }}>
        {parts.filter((x) => x.v > 0).map((x) => (
          <span key={x.key}><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 2, background: x.bg, marginRight: 4, verticalAlign: -1 }} />
            {t[`part.${x.key}`]} {fmtNum(x.v)} ({x.v / p.total < 0.001 ? "<0.1" : ((x.v / p.total) * 100).toFixed(x.v / p.total < 0.01 ? 1 : 0)}%)</span>
        ))}
      </div>
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "6px 0 0" }}>
        {fmt(t["rule12"], { L: c.layers, d: c.d, r: fmtNum(rule12(c.d, c.layers)), x: fmtNum(p.attn + p.ffn), per: fmtNum(p.perLayer, 2), k: +(p.perLayer / (c.d * c.d)).toFixed(2) })}
      </p>

      {/* FLOPs */}
      <div className="stat-row" style={{ marginTop: 14 }}>
        <div className="stat"><div className="k">{t["stat.matmul"]}</div><div className="v">{fmtNum(f.matmul)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.attn"], { n: fmtTokens(n) })}</div><div className="v">{fmtNum(f.attn)}</div></div>
        <div className="stat"><div className="k">{t["stat.share"]}</div><div className="v">{Math.round(f.attnShare * 100)}%</div></div>
        <div className="stat"><div className="k">{t["stat.train"]}</div><div className="v">{fmtNum(f.train)}</div></div>
      </div>
      <svg viewBox={`-34 -10 ${CW + 46} ${CH + 46}`} width="100%" style={{ maxWidth: CW + 46, marginTop: 12 }} role="img" aria-label={t["chart_aria"]}>
        <line x1={0} x2={CW} y1={CH} y2={CH} stroke="var(--border)" />
        <line x1={0} x2={0} y1={0} y2={CH} stroke="var(--border)" />
        {[0, 0.5, 1].map((v) => <text key={v} x={-6} y={CH - v * CH + 4} fontSize={10} textAnchor="end" fill="var(--muted)">{v * 100}%</text>)}
        <line x1={0} x2={CW} y1={CH / 2} y2={CH / 2} stroke="var(--border)" strokeDasharray="3 4" />
        {crossLn >= LOG_N.min && crossLn <= LOG_N.max && (
          <g>
            <line x1={xOf(crossLn)} x2={xOf(crossLn)} y1={0} y2={CH} stroke="var(--muted)" strokeDasharray="2 3" />
            {/* left of the crossover the curve is below 50%, so the top-left corner is free; near the left edge use bottom-right */}
            <text x={xOf(crossLn) + (crossLn > 11 ? -4 : 4)} y={crossLn > 11 ? 10 : CH - 8} fontSize={10} fill="var(--muted)" textAnchor={crossLn > 11 ? "end" : "start"}>{fmt(t["crossover"], { n: fmtTokens(Math.round(f.crossoverN)) })}</text>
          </g>
        )}
        <polyline points={pts.map((q) => q.join(",")).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <circle cx={xOf(logN)} cy={CH - f.attnShare * CH} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        {[7, 10, 13, 16, 20].map((ln) => <text key={ln} x={xOf(ln)} y={CH + 16} fontSize={10} textAnchor="middle" fill="var(--muted)">{fmtTokens(2 ** ln)}</text>)}
        <text x={CW / 2} y={CH + 31} fontSize={10.5} textAnchor="middle" fill="var(--muted)">{t["axis"]}</text>
      </svg>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
