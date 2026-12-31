import { useState } from "react";
import { fmt } from "../../i18n/locales";
import { memory, type IndexKind, type MemCfg, type Store } from "./logic";
import { numFmt } from "./numfmt";

const NS = [1e6, 1e7, 1e8, 1e9, 1e10];
const DS = [128, 384, 768, 1024, 1536, 3072];
const KINDS: IndexKind[] = ["flat", "hnsw", "ivfpq"];
const STORES: Store[] = ["fp32", "fp16", "int8", "binary"];
const MS = [16, 32, 64, 96, 128];
const BIGM = [8, 16, 32, 64];
const RAMS = [64, 256, 1024];

/** t = strings from src/i18n/viz/vector-search.yaml under "mem." */
export default function VectorMemoryCalc({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const [c, setC] = useState<MemCfg>({ n: 1e8, d: 768, kind: "hnsw", store: "fp32", m: 96, M: 32 });
  const [ram, setRam] = useState(256);
  const set = (p: Partial<MemCfg>) => setC((o) => {
    const nx = { ...o, ...p };
    if (nx.d % nx.m !== 0) nx.m = [...MS].reverse().find((m) => nx.d % m === 0) ?? 16;
    return nx;
  });
  const out = memory(c);

  const size = (bytes: number) => {
    if (bytes >= 1e12) return `${nf.fixed(bytes / 1e12, bytes >= 1e14 ? 0 : 2)} TB`;
    if (bytes >= 1e9) return `${nf.fixed(bytes / 1e9, bytes >= 1e11 ? 0 : 1)} GB`;
    return `${nf.fixed(bytes / 1e6, 1)} MB`;
  };
  const nName = (n: number) => t[`n.${n}`];
  const machines = Math.ceil(out.total / (ram * 1e9));
  const share = out.total / (ram * 1e9);

  const seg = <T extends string | number>(label: string, vals: T[], cur: T, on: (v: T) => void, name: (v: T) => string, disabled?: (v: T) => boolean) => (
    <div className="controls" style={{ margin: "6px 0" }}>
      <span style={{ minWidth: 92 }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {vals.map((v) => (
          <button key={String(v)} aria-pressed={cur === v} disabled={disabled?.(v)} onClick={() => on(v)}>{name(v)}</button>
        ))}
      </span>
    </div>
  );

  // the stacked bar: parts of the total
  const parts = [
    { key: "vec", bytes: out.vecBytes * c.n, color: "var(--accent)" },
    { key: "links", bytes: out.linkBytes * c.n, color: "var(--warn)" },
    { key: "ids", bytes: out.idBytes * c.n, color: "var(--muted)" },
  ].filter((p) => p.bytes > 0);
  const scale = Math.max(out.total, ram * 1e9);

  const options: { key: string; cfg: MemCfg }[] = [
    { key: "flat-fp32", cfg: { ...c, kind: "flat", store: "fp32" } },
    { key: "flat-fp16", cfg: { ...c, kind: "flat", store: "fp16" } },
    { key: "flat-int8", cfg: { ...c, kind: "flat", store: "int8" } },
    { key: "flat-binary", cfg: { ...c, kind: "flat", store: "binary" } },
    { key: "hnsw-fp32", cfg: { ...c, kind: "hnsw", store: "fp32" } },
    { key: "hnsw-int8", cfg: { ...c, kind: "hnsw", store: "int8" } },
    { key: "ivfpq", cfg: { ...c, kind: "ivfpq" } },
  ];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      {seg(t["n"], NS, c.n, (n) => set({ n }), nName)}
      {seg(t["d"], DS, c.d, (d) => set({ d }), String)}
      {seg(t["kind"], KINDS, c.kind, (kind) => set({ kind }), (k) => t[`kind.${k}`])}
      {c.kind !== "ivfpq" && seg(t["store"], STORES, c.store, (store) => set({ store }), (s) => t[`store.${s}`])}
      {c.kind === "ivfpq" && seg(t["m"], MS, c.m, (m) => set({ m }), String, (m) => c.d % m !== 0)}
      {c.kind === "hnsw" && seg("M", BIGM, c.M, (M) => set({ M }), String)}
      {seg(t["ram"], RAMS, ram, setRam, (r) => `${r} GB`)}

      <div className="stat-row" style={{ marginTop: 10 }}>
        <div className="stat" style={{ flex: "1 1 150px", minWidth: 0 }}>
          <div className="k">{t["stat.per"]}</div>
          <div className="v">{fmt(t["bytes"], { b: nf.int(out.perVector) })}</div>
          <div style={{ fontSize: 12.5, color: "var(--muted)" }}>
            {[
              fmt(t["part.vec"], { b: nf.int(out.vecBytes) }),
              out.linkBytes ? fmt(t["part.links"], { b: nf.int(out.linkBytes), M2: 2 * c.M }) : "",
              out.idBytes ? fmt(t["part.ids"], { b: out.idBytes }) : "",
            ].filter(Boolean).join(" + ")}
          </div>
        </div>
        <div className="stat" style={{ flex: "1 1 150px", minWidth: 0 }}>
          <div className="k">{fmt(t["stat.total"], { n: nName(c.n) })}</div>
          <div className="v">{size(out.total)}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 150px", minWidth: 0 }}>
          <div className="k">{fmt(t["stat.fit"], { ram })}</div>
          <div className="v" style={{ color: machines <= 1 ? "var(--ok)" : "var(--bad)" }}>
            {machines <= 1 ? fmt(t["fit.yes"], { pct: Math.max(1, Math.round(share * 100)) }) : fmt(t["fit.no"], { m: nf.int(machines) })}
          </div>
        </div>
      </div>

      <div style={{ marginTop: 10 }} role="img" aria-label={fmt(t["bar.aria"], { total: size(out.total), ram })}>
        <div style={{ position: "relative", height: 22, background: "var(--surface-2)", borderRadius: 6, overflow: "hidden", display: "flex", gap: 2 }}>
          {parts.map((p) => (
            <div key={p.key} title={`${t[`legend.${p.key}`]}: ${size(p.bytes)}`}
              style={{ width: `${(100 * p.bytes) / scale}%`, minWidth: 2, background: p.color, borderRadius: 4 }} />
          ))}
          <div style={{ position: "absolute", left: `${(100 * ram * 1e9) / scale}%`, top: 0, bottom: 0, width: 2, marginLeft: -2, background: "var(--text)" }} />
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          {parts.map((p) => (
            <span key={p.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: 2, background: p.color, display: "inline-block" }} />{t[`legend.${p.key}`]}
            </span>
          ))}
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 2, height: 12, background: "var(--text)", display: "inline-block" }} />{fmt(t["legend.ram"], { ram })}
          </span>
        </div>
      </div>

      {(c.kind === "ivfpq" || c.store === "binary") && (
        <p style={{ fontSize: 13.5, margin: "8px 0 0" }}>{fmt(t["rescore"], { full: size(4 * c.d * c.n) })}</p>
      )}

      <div className="table-wrap" style={{ overflowX: "auto", marginTop: 10 }}>
        <table style={{ fontSize: 13, fontVariantNumeric: "tabular-nums" }}>
          <caption style={{ textAlign: "left", color: "var(--muted)", fontSize: 12.5, paddingBottom: 4 }}>{fmt(t["table"], { n: nName(c.n), d: c.d, M: c.M, m: c.m })}</caption>
          <thead><tr><th>{t["th.option"]}</th><th>{t["th.per"]}</th><th>{t["th.total"]}</th></tr></thead>
          <tbody>
            {options.map((o) => {
              const r = memory(o.cfg);
              return (
                <tr key={o.key}>
                  <td>{fmt(t[`opt.${o.key}`], { M: c.M, m: c.m })}</td>
                  <td>{fmt(t["bytes"], { b: nf.int(r.perVector) })}</td>
                  <td>{size(r.total)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
