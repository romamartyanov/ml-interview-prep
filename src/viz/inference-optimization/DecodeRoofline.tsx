import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { crossoverBatch, decodeStep, GiB, GPUS, MODELS } from "./logic";

// Keys are i18n ids (viz/inference-optimization.yaml roof.gpu.<key>, roof.model.<key>).
const GPU_KEYS = ["a100", "h100", "l4", "rtx4090"] as const;
const MODEL_KEYS = ["3b", "8b", "70b"] as const;
const W_DTYPES = [["bf16", 2], ["fp8", 1], ["int4", 0.5]] as const;
const KV_DTYPES = [["bf16", 2], ["fp8", 1]] as const;
const LOG_B = { min: 0, max: 10 }; // 1 … 1024 sequences
const LOG_N = { min: 8, max: 15 }; // 256 … 32k tokens

const ST = { flex: "1 1 110px", minWidth: 0 };
const W = 640, H = 250, PADL = 54, PADR = 14, PADT = 14, PADB = 34;

const fmtTok = (n: number) => (n >= 1e4 ? `${Math.round(n / 1e3)}k` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : n >= 10 ? `${Math.round(n)}` : n.toFixed(1));
const fmtGiB = (b: number) => `${(b / GiB).toFixed(b / GiB >= 100 ? 0 : 1)} GiB`;
const fmtCtx = (n: number) => (n >= 1024 ? `${n / 1024}k` : `${n}`);

/** t = strings from src/i18n/viz/inference-optimization.yaml under "roof." */
export default function DecodeRoofline({ t }: { t: Record<string, string> }) {
  const [gk, setGk] = useState<(typeof GPU_KEYS)[number]>("h100");
  const [mk, setMk] = useState<(typeof MODEL_KEYS)[number]>("8b");
  const [wBytes, setWBytes] = useState<number>(2);
  const [kvBytes, setKvBytes] = useState<number>(2);
  const [logB, setLogB] = useState(0);
  const [logN, setLogN] = useState(11);
  const batch = 2 ** logB, ctx = 2 ** logN;
  const gpu = GPUS[gk], model = MODELS[mk];
  const base = { gpu, model, wBytes, kvBytes, ctx };
  const d = useMemo(() => decodeStep({ ...base, batch }), [gk, mk, wBytes, kvBytes, batch, ctx]);
  const cross = useMemo(() => crossoverBatch(base), [gk, mk, wBytes, kvBytes, ctx]);

  // Chart: total tokens/s against batch (both log scales).
  const curve = useMemo(() => {
    const pts: { b: number; mem: number; comp: number; act: number }[] = [];
    for (let lb = LOG_B.min; lb <= LOG_B.max + 1e-9; lb += 0.125) {
      const b = 2 ** lb;
      const s = decodeStep({ ...base, batch: b });
      pts.push({ b, mem: b / s.tMem, comp: b / s.tComp, act: s.total });
    }
    return pts;
  }, [gk, mk, wBytes, kvBytes, ctx]);
  const compRoof = curve[0].comp;
  const yMinLog = Math.floor(Math.log10(curve[0].act * 0.7));
  const yMaxLog = Math.ceil(Math.log10(Math.max(compRoof * 1.6, ...curve.map((p) => p.act * 1.2))));
  const x = (b: number) => PADL + ((Math.log2(b) - LOG_B.min) / (LOG_B.max - LOG_B.min)) * (W - PADL - PADR);
  const y = (v: number) => PADT + (1 - (Math.log10(Math.max(v, 10 ** yMinLog)) - yMinLog) / (yMaxLog - yMinLog)) * (H - PADT - PADB);
  const path = (k: "mem" | "comp" | "act") => curve.map((p, i) => `${i ? "L" : "M"}${x(p.b).toFixed(1)},${y(p[k]).toFixed(1)}`).join(" ");
  const fitX = d.maxBatch >= 2 ** LOG_B.max ? null : x(Math.max(2 ** LOG_B.min, d.maxBatch + 1));
  const crossIn = Number.isFinite(cross) && cross >= 1 && cross <= 2 ** LOG_B.max;

  const seg = (label: string, opts: readonly (readonly [string, number])[], value: number, set: (v: number) => void) => (
    <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map(([name, v]) => <button key={name} aria-pressed={value === v} onClick={() => set(v)}>{name}</button>)}
      </span>
    </label>
  );
  const slider = (label: string, shown: string, v: number, r: { min: number; max: number }, set: (v: number) => void) => (
    <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 220px", minWidth: 0 }}>
      <span>{label}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{shown}</strong></span>
      <input style={{ width: "100%" }} type="range" min={r.min} max={r.max} step={1} value={v} onChange={(e) => set(+e.target.value)} aria-label={label} />
    </label>
  );

  const used = d.weights + d.kv;
  const boundColor = d.bound === "memory" ? "var(--neg)" : "var(--pos)";

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["gpu_aria"]}>
          {GPU_KEYS.map((k) => <button key={k} aria-pressed={k === gk} onClick={() => setGk(k)}>{t[`gpu.${k}`]}</button>)}
        </span>
        <span className="seg" role="group" aria-label={t["model_aria"]}>
          {MODEL_KEYS.map((k) => <button key={k} aria-pressed={k === mk} onClick={() => setMk(k)}>{t[`model.${k}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        {seg(t["weights"], W_DTYPES, wBytes, setWBytes)}
        {seg(t["kv"], KV_DTYPES, kvBytes, setKvBytes)}
      </div>
      <div className="controls">
        {slider(t["batch"], String(batch), logB, LOG_B, setLogB)}
        {slider(t["ctx"], fmtCtx(ctx), logN, LOG_N, setLogN)}
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "4px 0 10px", overflowWrap: "anywhere" }}>
        {fmt(t["gpu_line"], { bw: (gpu.bw / 1e12).toFixed(gpu.bw < 1e12 ? 2 : 2), tf: Math.round(gpu.flops / 1e12), mem: gpu.memGiB, ridge: Math.round(d.ridge) })}
      </p>

      <div className="stat-row">
        <div className="stat" style={ST}><div className="k">{fmt(t["stat.mem"], { b: fmtGiB(d.budget) })}</div>
          <div className="v" style={{ color: d.fits ? undefined : "var(--bad)" }}>{fmtGiB(used)}</div></div>
        <div className="stat" style={ST}><div className="k">{fmt(t["stat.max"], { n: fmtCtx(ctx) })}</div>
          <div className="v" style={{ color: d.maxBatch === 0 ? "var(--bad)" : undefined }}>{d.maxBatch === 0 && d.weights > d.budget ? t["no_weights"] : d.maxBatch}</div></div>
        <div className="stat" style={ST}><div className="k">{t["stat.step"]}</div>
          <div className="v">{(d.t * 1e3).toFixed(d.t < 0.01 ? 2 : 1)} ms</div>
          <div style={{ fontSize: 12.5, color: boundColor, fontWeight: 600 }}>{t[`bound.${d.bound}`]}</div></div>
        <div className="stat" style={ST}><div className="k">{t["stat.per_seq"]}</div><div className="v">{fmtTok(d.perSeq)}</div></div>
        <div className="stat" style={ST}><div className="k">{t["stat.total"]}</div><div className="v">{fmtTok(d.total)}</div></div>
      </div>

      <p style={{ fontSize: 13.5, margin: "10px 0 4px", overflowWrap: "anywhere" }}>
        {fmt(t["breakdown"], {
          w: (d.weights / 1e9).toFixed(1), kv: (d.kv / 1e9).toFixed(1), bw: (gpu.bw / 1e12).toFixed(2), tm: (d.tMem * 1e3).toFixed(2),
          f: (d.flops / 1e12).toFixed(2), tf: Math.round(gpu.flops / 1e12), tc: (d.tComp * 1e3).toFixed(2), ai: d.intensity.toFixed(0),
        })}
      </p>

      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block", marginTop: 6 }} role="img"
        aria-label={fmt(t["chart_aria"], { b: batch, v: fmtTok(d.total) })}>
        <defs>
          <clipPath id="roof-clip"><rect x={PADL} y={PADT} width={W - PADL - PADR} height={H - PADT - PADB} /></clipPath>
          <pattern id="roof-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="7" style={{ stroke: "var(--border)", strokeWidth: 3 }} />
          </pattern>
        </defs>
        {/* grid */}
        {Array.from({ length: yMaxLog - yMinLog + 1 }, (_, i) => yMinLog + i).map((e) => (
          <g key={e}>
            <line x1={PADL} x2={W - PADR} y1={y(10 ** e)} y2={y(10 ** e)} style={{ stroke: "var(--border)" }} strokeWidth={1} />
            <text x={PADL - 6} y={y(10 ** e) + 4} textAnchor="end" style={{ fill: "var(--muted)", fontSize: 11 }}>{fmtTok(10 ** e)}</text>
          </g>
        ))}
        {[1, 4, 16, 64, 256, 1024].map((b) => (
          <text key={b} x={x(b)} y={H - PADB + 16} textAnchor="middle" style={{ fill: "var(--muted)", fontSize: 11 }}>{b}</text>
        ))}
        <text x={(PADL + W - PADR) / 2} y={H - 4} textAnchor="middle" style={{ fill: "var(--muted)", fontSize: 11.5 }}>{t["x_axis"]}</text>
        <text x={12} y={(PADT + H - PADB) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(PADT + H - PADB) / 2})`} style={{ fill: "var(--muted)", fontSize: 11.5 }}>{t["y_axis"]}</text>
        {/* does not fit */}
        {fitX !== null && (
          <g>
            <rect x={fitX} y={PADT} width={W - PADR - fitX} height={H - PADT - PADB} fill="url(#roof-hatch)" opacity={0.8} />
            <text x={Math.min(fitX + 6, W - PADR - 4)} y={H - PADB - 8} textAnchor={fitX > W - 140 ? "end" : "start"} style={{ fill: "var(--bad)", fontSize: 11.5, fontWeight: 600 }}>{t["no_fit_zone"]}</text>
          </g>
        )}
        <g clipPath="url(#roof-clip)">
          <path d={path("act")} fill="none" style={{ stroke: "var(--text)" }} strokeWidth={3} />
          <path d={path("mem")} fill="none" style={{ stroke: "var(--neg)" }} strokeWidth={1.6} strokeDasharray="5 4" />
          <path d={path("comp")} fill="none" style={{ stroke: "var(--pos)" }} strokeWidth={1.6} strokeDasharray="5 4" />
        </g>
        {crossIn && (
          <g>
            <line x1={x(cross)} x2={x(cross)} y1={PADT} y2={H - PADB} style={{ stroke: "var(--pos)" }} strokeDasharray="2 3" />
            <text x={x(cross) - 4} y={PADT + 30} textAnchor="end" style={{ fill: "var(--pos)", fontSize: 11 }}>{fmt(t["cross"], { b: Math.round(cross) })}</text>
          </g>
        )}
        <circle cx={x(batch)} cy={y(d.total)} r={5.5} style={{ fill: boundColor, stroke: "var(--surface)" }} strokeWidth={2} />
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
        <span><Line c="var(--text)" /> {t["legend.actual"]}</span>
        <span><Line c="var(--neg)" dashed /> {t["legend.mem"]}</span>
        <span><Line c="var(--pos)" dashed /> {t["legend.comp"]}</span>
      </div>
      <p style={{ margin: "10px 0 0", fontSize: 14 }} aria-live="polite">
        {Number.isFinite(cross) ? fmt(t["verdict.cross"], { b: Math.round(cross) }) : t["verdict.never"]}
      </p>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Line({ c, dashed }: { c: string; dashed?: boolean }) {
  return <span style={{ display: "inline-block", width: 18, height: 0, borderTop: `2.5px ${dashed ? "dashed" : "solid"} ${c}`, verticalAlign: 3, marginRight: 2 }} />;
}
