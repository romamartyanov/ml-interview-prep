import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  PRESETS, attnParams, countParams, decodeRead, distinctExperts, flopsPerToken, gpusToHold, type MoeShape,
} from "./logic";
import { useWidth } from "./useWidth";

const BYTES = [
  { key: "bf16", b: 2 },
  { key: "fp8", b: 1 },
  { key: "int4", b: 0.5 },
] as const;
const GPU_BYTES = 80e9; // one 80 GB GPU (H100 / A100 80 GB), weights only
const BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

const CUSTOM0: MoeShape = PRESETS[0].shape; // custom mode starts from Mixtral 8x7B

/** "46.70B", "12.9B", "1.03T", "176M" */
function pn(x: number): string {
  if (x >= 1e12) return `${(x / 1e12).toFixed(2)}T`;
  if (x >= 1e11) return `${Math.round(x / 1e9)}B`;
  if (x >= 1e9) return `${(x / 1e9).toFixed(x >= 1e10 ? 1 : 2)}B`;
  if (x >= 1e6) return `${Math.round(x / 1e6)}M`;
  return `${Math.round(x / 1e3)}K`;
}
/** bytes → "93.4 GB", "2.05 TB" */
function pb(x: number): string {
  if (x >= 1e12) return `${(x / 1e12).toFixed(2)} TB`;
  if (x >= 1e9) return `${(x / 1e9).toFixed(x >= 1e11 ? 0 : 1)} GB`;
  return `${(x / 1e6).toFixed(0)} MB`;
}
const pctS = (x: number) => (x < 0.0995 ? (x * 100).toFixed(1) : String(Math.round(x * 100)));

type Field = "d" | "layers" | "denseLayers" | "denseFf" | "experts" | "topk" | "shared" | "expertFf" | "heads" | "kvHeads" | "vocab";
const FIELDS: { f: Field; min: number; max: number }[] = [
  { f: "d", min: 256, max: 16384 }, { f: "layers", min: 1, max: 200 }, { f: "denseLayers", min: 0, max: 200 },
  { f: "denseFf", min: 0, max: 65536 }, { f: "experts", min: 1, max: 1024 }, { f: "topk", min: 1, max: 64 },
  { f: "shared", min: 0, max: 8 }, { f: "expertFf", min: 64, max: 65536 }, { f: "heads", min: 1, max: 256 },
  { f: "kvHeads", min: 1, max: 256 }, { f: "vocab", min: 1000, max: 400000 },
];

/** t = strings from src/i18n/viz/moe.yaml under "calc." */
export default function MoeCalculator({ t }: { t: Record<string, string> }) {
  const [sel, setSel] = useState<string>("mixtral");
  const [custom, setCustom] = useState<MoeShape>(CUSTOM0);
  const [bytesKey, setBytesKey] = useState<(typeof BYTES)[number]["key"]>("bf16");
  const [bi, setBi] = useState(0);
  const [chartRef, cw] = useWidth<HTMLDivElement>(640);

  const preset = PRESETS.find((p) => p.id === sel);
  const m: MoeShape = preset ? preset.shape : custom;
  const valid = m.topk <= m.experts && m.denseLayers <= m.layers && (m.attn.kind !== "gqa" || m.attn.heads % m.attn.kvHeads === 0);
  const c = useMemo(() => countParams(m), [m]);
  const flops = flopsPerToken(m);
  const B = BATCHES[bi];
  const bpp = BYTES.find((x) => x.key === bytesKey)!.b;
  const rd = decodeRead(m, B, bpp);

  const setField = (f: Field, v: number) => {
    if (!Number.isFinite(v)) return;
    setCustom((o) => {
      const a = o.attn.kind === "gqa" ? o.attn : { kind: "gqa" as const, heads: 32, kvHeads: 8, headDim: 128 };
      if (f === "heads" || f === "kvHeads") {
        const heads = f === "heads" ? v : a.heads, kvHeads = f === "kvHeads" ? v : a.kvHeads;
        return { ...o, attn: { kind: "gqa", heads, kvHeads, headDim: Math.max(1, Math.round(o.d / heads)) } };
      }
      if (f === "d") return { ...o, d: v, attn: { ...a, headDim: Math.max(1, Math.round(v / a.heads)) } };
      return { ...o, [f]: v };
    });
  };
  const fieldVal = (f: Field) => (f === "heads" || f === "kvHeads" ? (m.attn.kind === "gqa" ? m.attn[f] : m.attn.heads) : m[f]);

  // ---------- stacked bars: where the parameters are, total vs active ----------
  const parts = [
    { key: "attn", v: c.attn, act: c.attn, fill: "var(--neg)" },
    { key: "embed", v: c.embed + c.head, act: c.embed + c.head, fill: "var(--muted)" },
    { key: "dense", v: c.dense + c.shared + c.router + c.norms, act: c.dense + c.shared + c.router + c.norms, fill: "var(--lead)" },
    { key: "routed", v: c.routed, act: c.routedActive, fill: "var(--pos)" },
  ];
  const BW = Math.max(260, cw), bl = 70, br = 8, bh = 22;
  const sx = (v: number) => (v / c.total) * (BW - bl - br);
  const bars = (key: "total" | "active", y: number) => {
    let x = bl;
    return (
      <g key={key}>
        <text x={bl - 6} y={y + bh / 2 + 4} textAnchor="end" fill="var(--muted)" fontSize={11.5}>{t[`bar.${key}`]}</text>
        {parts.map((p) => {
          const w = sx(key === "total" ? p.v : p.act), x0 = x;
          x += w;
          return w > 0.3 ? (
            <rect key={p.key} x={x0} y={y} width={Math.max(0.5, w - 1.5)} height={bh} rx={2} fill={p.fill}>
              <title>{`${t[`part.${p.key}`]}: ${pn(key === "total" ? p.v : p.act)}`}</title>
            </rect>
          ) : null;
        })}
        <text x={Math.min(x + 4, BW - br)} y={y + bh / 2 + 4} textAnchor={x + 60 > BW ? "end" : "start"} fill="var(--text)" fontSize={11.5}
          fontWeight={650} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{pn(key === "total" ? c.total : c.active)}</text>
      </g>
    );
  };

  // ---------- distinct experts vs batch (log x) ----------
  const LH = 120, ll = 36, lr = 12, lt = 10, lb = 22;
  const lx = (i: number) => ll + (i / (BATCHES.length - 1)) * (BW - ll - lr);
  const ly = (v: number) => lt + (1 - v / m.experts) * (LH - lt - lb);
  const curve = BATCHES.map((b, i) => `${i ? "L" : "M"}${lx(i).toFixed(1)},${ly(distinctExperts(m.experts, m.topk, b)).toFixed(1)}`).join("");

  const pub = preset?.published;
  const memRows = BYTES.map((x) => ({
    key: x.key, moe: c.total * x.b, dense: c.active * x.b, gpus: gpusToHold(c.total * x.b, GPU_BYTES), gpusDense: gpusToHold(c.active * x.b, GPU_BYTES),
  }));

  const vars = {
    total: pn(c.total), active: pn(c.active), share: pctS(c.active / c.total), flops: `${(flops / 1e9).toFixed(1)}`,
    experts: m.experts, k: m.topk, B, distinct: rd.distinct.toFixed(1), frac: pctS(rd.distinct / m.experts),
    read: pb(rd.total), all: pb(c.total * bpp), act: pb(c.active * bpp), perTok: pb(rd.perToken), moeLayers: c.moeLayers,
    expert: pn(c.expert), dtype: t[`dtype.${bytesKey}`],
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset"]}>
          {PRESETS.map((p) => <button key={p.id} aria-pressed={sel === p.id} onClick={() => setSel(p.id)}>{t[`preset.${p.id}`]}</button>)}
          <button aria-pressed={sel === "custom"} onClick={() => setSel("custom")}>{t["preset.custom"]}</button>
        </span>
      </div>

      {preset && <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 8px" }}>{t[`src.${preset.id}`]}</p>}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: "6px 12px", fontSize: 13, margin: "6px 0 10px" }}>
        {FIELDS.map(({ f, min, max }) => (
          <label key={f} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
            <span style={{ color: "var(--muted)" }}>{t[`f.${f}`]}</span>
            {preset ? (
              <strong style={{ fontVariantNumeric: "tabular-nums" }}>
                {(f === "heads" || f === "kvHeads") && m.attn.kind === "mla" ? (f === "heads" ? m.attn.heads : t["mla"]) : fieldVal(f)}
              </strong>
            ) : (
              <input type="number" min={min} max={max} value={fieldVal(f)} onChange={(e) => setField(f, Math.max(min, Math.min(max, Math.round(+e.target.value))))}
                style={{ width: "100%", minWidth: 0, font: "inherit", padding: "2px 6px", border: "1px solid var(--border)", borderRadius: 6, background: "var(--surface)", color: "var(--text)" }} />
            )}
          </label>
        ))}
        <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          <span style={{ color: "var(--muted)" }}>{t["f.tied"]}</span>
          {preset ? <strong>{m.tied ? t["yes"] : t["no"]}</strong> : (
            <input type="checkbox" checked={custom.tied} onChange={(e) => setCustom((o) => ({ ...o, tied: e.target.checked }))} style={{ alignSelf: "flex-start" }} />
          )}
        </label>
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "0 0 10px" }}>
        {fmt(m.attn.kind === "mla" ? t["attn.mla"] : t["attn.gqa"], { per: pn(attnParams(m.d, m.attn)), hd: m.attn.kind === "gqa" ? m.attn.headDim : 0 })}
      </p>

      {!valid ? <p style={{ color: "var(--bad)", fontSize: 14 }}>{t["invalid"]}</p> : (
        <>
          <div className="stat-row">
            <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.total"]}</div><div className="v">{pn(c.total)}</div>
              {pub && <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.pub"], { v: pn(pub.total), d: ((c.total / pub.total - 1) * 100).toFixed(1) })}</div>}</div>
            <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.active"]}</div><div className="v">{pn(c.active)}</div>
              {pub && <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.pub"], { v: pn(pub.active), d: ((c.active / pub.active - 1) * 100).toFixed(1) })}</div>}</div>
            <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.flops"]}</div><div className="v">{vars.flops} G</div>
              <div style={{ fontSize: 12, color: "var(--muted)" }}>{t["stat.flops_sub"]}</div></div>
            <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.ratio"]}</div><div className="v">{(c.total / c.active).toFixed(1)}×</div>
              <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.ratio_sub"], { share: vars.share })}</div></div>
          </div>
          {preset && <p style={{ fontSize: 13, margin: "8px 0 0" }}>{t[`gap.${preset.id}`]}</p>}

          <div ref={chartRef} style={{ width: "100%", minWidth: 0, marginTop: 12 }}>
            <svg viewBox={`0 0 ${BW} ${2 * bh + 14}`} width="100%" style={{ display: "block" }} role="img"
              aria-label={fmt(t["bar.aria"], vars)}>
              {bars("total", 0)}
              {bars("active", bh + 12)}
            </svg>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 6 }}>
            {parts.map((p) => (
              <span key={p.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <svg width={12} height={12} aria-hidden="true"><rect width={12} height={12} rx={2} fill={p.fill} /></svg>
                {t[`part.${p.key}`]} {pn(p.v)}
              </span>
            ))}
          </div>

          <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{t["mem.title"]}</p>
          <div className="table-wrap">
            <table style={{ fontSize: 13.5, borderCollapse: "collapse", width: "100%" }}>
              <thead><tr>
                <th style={{ textAlign: "left" }}>{t["mem.dtype"]}</th><th style={{ textAlign: "right" }}>{t["mem.moe"]}</th>
                <th style={{ textAlign: "right" }}>{t["mem.gpus"]}</th><th style={{ textAlign: "right" }}>{t["mem.dense"]}</th>
                <th style={{ textAlign: "right" }}>{t["mem.gpus"]}</th>
              </tr></thead>
              <tbody>
                {memRows.map((r) => (
                  <tr key={r.key}>
                    <td>{t[`dtype.${r.key}`]}</td><td style={{ textAlign: "right" }}>{pb(r.moe)}</td><td style={{ textAlign: "right" }}>{r.gpus}</td>
                    <td style={{ textAlign: "right" }}>{pb(r.dense)}</td><td style={{ textAlign: "right" }}>{r.gpusDense}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 0" }}>{t["mem.note"]}</p>

          {/* ---------- inference panel ---------- */}
          <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", marginTop: 14, background: "var(--surface-2)" }}>
            <p style={{ margin: "0 0 4px", fontWeight: 650, fontSize: 14 }}>{t["inf.title"]}</p>
            <div className="controls" style={{ margin: "4px 0" }}>
              <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
                <span style={{ flex: "none" }}>{t["inf.batch"]}</span>
                <strong style={{ minWidth: 38, flex: "none", fontVariantNumeric: "tabular-nums" }}>{B}</strong>
                <input type="range" min={0} max={BATCHES.length - 1} step={1} value={bi} onChange={(e) => setBi(+e.target.value)}
                  aria-label={t["inf.batch_aria"]} style={{ flex: 1, minWidth: 0, maxWidth: 320 }} />
              </label>
              <span className="seg" role="group" aria-label={t["mem.dtype"]}>
                {BYTES.map((x) => <button key={x.key} aria-pressed={bytesKey === x.key} onClick={() => setBytesKey(x.key)}>{t[`dtype.${x.key}`]}</button>)}
              </span>
            </div>
            <p style={{ margin: "4px 0 8px", fontSize: 14, lineHeight: 1.55 }} aria-live="polite">{fmt(t["inf.cap"], vars)}</p>
            <svg viewBox={`0 0 ${BW} ${LH}`} width="100%" style={{ display: "block", fontSize: 10.5 }} role="img" aria-label={fmt(t["inf.aria"], vars)}>
              <line x1={ll} x2={BW - lr} y1={ly(0)} y2={ly(0)} stroke="var(--border)" />
              <line x1={ll} x2={BW - lr} y1={ly(m.experts)} y2={ly(m.experts)} stroke="var(--border)" strokeDasharray="3 3" />
              <text x={ll - 4} y={ly(m.experts) + 4} textAnchor="end" fill="var(--muted)">{m.experts}</text>
              <text x={ll - 4} y={ly(0) + 4} textAnchor="end" fill="var(--muted)">0</text>
              {BATCHES.map((b, i) => (i % 2 === 0 || BW > 480) && (
                <text key={b} x={lx(i)} y={LH - 6} textAnchor="middle" fill="var(--muted)">{b}</text>
              ))}
              <path d={curve} fill="none" stroke="var(--accent)" strokeWidth={2} />
              <circle cx={lx(bi)} cy={ly(rd.distinct)} r={4.5} fill="var(--accent)" stroke="var(--surface-2)" strokeWidth={2} />
              <text x={Math.min(lx(bi) + 7, BW - lr)} y={ly(rd.distinct) + (rd.distinct / m.experts > 0.8 ? 16 : -6)} textAnchor={lx(bi) > BW * 0.75 ? "end" : "start"}
                fill="var(--text)" fontWeight={650} stroke="var(--surface-2)" strokeWidth={3} paintOrder="stroke">{rd.distinct.toFixed(1)}</text>
            </svg>
            <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "2px 0 0" }}>{t["inf.axis"]}</p>
            <div className="stat-row" style={{ marginTop: 8 }}>
              <div className="stat" style={{ flex: "1 1 120px", minWidth: 0, background: "var(--surface)" }}><div className="k">{t["inf.distinct"]}</div><div className="v">{rd.distinct.toFixed(1)} / {m.experts}</div></div>
              <div className="stat" style={{ flex: "1 1 120px", minWidth: 0, background: "var(--surface)" }}><div className="k">{t["inf.read"]}</div><div className="v">{pb(rd.total)}</div>
                <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["inf.read_sub"], vars)}</div></div>
              <div className="stat" style={{ flex: "1 1 120px", minWidth: 0, background: "var(--surface)" }}><div className="k">{t["inf.per_token"]}</div><div className="v">{pb(rd.perToken)}</div></div>
            </div>
            <p style={{ fontSize: 12.5, color: "var(--warn)", margin: "8px 0 0" }}>{t["inf.assume"]}</p>
          </div>
        </>
      )}
      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
