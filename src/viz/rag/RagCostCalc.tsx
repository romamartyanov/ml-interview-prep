import { useState } from "react";
import { fmt } from "../../i18n/locales";
import { numFmt } from "../vector-search/numfmt";
import { COST_DEFAULT, ragCost, type CostInputs } from "./logic";

const KS = [1, 3, 5, 8, 10, 20];
const CHUNKS = [200, 300, 500, 800, 1000];
const SYSTEMS = [250, 1000, 3000];
const HISTORIES = [0, 2000, 8000];
const ANSWERS = [150, 300, 800];
const WINDOWS = [8_000, 32_000, 128_000, 200_000, 1_000_000];
// Example price pairs ($ per 1M input / output tokens). Illustrations of price tiers, not any vendor's price list.
const PRICES: [number, number][] = [[0.25, 1.25], [1, 5], [3, 15], [15, 75]];
const PER_DAY = [1_000, 50_000, 1_000_000];
const HITS = [0.5, 0.9, 0.99];
const LOST_URL = "https://arxiv.org/abs/2307.03172";

/** t = strings from src/i18n/viz/rag.yaml under "cost." */
export default function RagCostCalc({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const [c, setC] = useState<CostInputs>(COST_DEFAULT);
  const set = (p: Partial<CostInputs>) => setC((o) => ({ ...o, ...p }));
  const out = ragCost(c);

  const tok = (n: number) => (n >= 1e6 ? fmt(t["tok.m"], { v: nf.fixed(n / 1e6, n % 1e6 ? 1 : 0) }) : n >= 1e3 && n % 1e3 === 0 ? fmt(t["tok.k"], { v: nf.int(n / 1e3) }) : nf.int(n));
  const money = (v: number) => {
    const digits = v >= 100 ? 0 : v >= 1 ? 2 : v >= 0.001 ? 4 : 5;
    return fmt(t["money"], { v: digits === 0 ? nf.int(v) : nf.fixed(v, digits) });
  };
  const perDayName = (n: number) => t[`perday.${n}`];

  const seg = <T extends string | number>(label: string, vals: T[], cur: T, on: (v: T) => void, name: (v: T) => string) => (
    <div className="controls" style={{ margin: "6px 0" }}>
      <span style={{ minWidth: 118 }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {vals.map((v) => <button key={String(v)} aria-pressed={cur === v} onClick={() => on(v)}>{name(v)}</button>)}
      </span>
    </div>
  );

  const parts = [
    { key: "system", n: c.system, color: "var(--muted)" },
    { key: "history", n: c.history, color: "var(--warn)" },
    { key: "chunks", n: c.k * c.chunk, color: "var(--accent)" },
    { key: "question", n: c.question, color: "var(--text)" },
    { key: "answer", n: c.answer, color: "var(--ok)" },
  ].filter((p) => p.n > 0);
  const winShare = out.total / c.window;
  const inShare = out.inCost / out.perQuery;

  const rows = [...new Set([3, c.k, 10])].sort((a, b) => a - b).map((k) => ({ k, r: ragCost({ ...c, k }) }));
  const cacheOther = ragCost({ ...c, caching: !c.caching });
  const off = c.caching ? cacheOther : out, on = c.caching ? out : cacheOther;
  const saving = off.perMonth - on.perMonth;
  const priceIdx = PRICES.findIndex(([a, b]) => a === c.priceIn && b === c.priceOut);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      {seg(t["k"], KS, c.k, (k) => set({ k }), String)}
      {seg(t["chunk"], CHUNKS, c.chunk, (chunk) => set({ chunk }), String)}
      {seg(t["system"], SYSTEMS, c.system, (system) => set({ system }), (v) => nf.int(v))}
      {seg(t["history"], HISTORIES, c.history, (history) => set({ history }), (v) => nf.int(v))}
      {seg(t["answer"], ANSWERS, c.answer, (answer) => set({ answer }), String)}
      {seg(t["window"], WINDOWS, c.window, (window) => set({ window }), tok)}
      {seg(t["price"], PRICES.map((_, i) => i), priceIdx, (i) => set({ priceIn: PRICES[i][0], priceOut: PRICES[i][1] }),
        (i) => { const [a, b] = PRICES[i]; return fmt(t["price.v"], { a: nf.fixed(a, a < 1 ? 2 : 0), b: nf.fixed(b, b % 1 ? 2 : 0) }); })}
      {seg(t["perday"], PER_DAY, c.perDay, (perDay) => set({ perDay }), perDayName)}
      {seg(t["caching"], [false, true].map(String), String(c.caching), (v) => set({ caching: v === "true" }), (v) => t[`caching.${v}`])}
      {c.caching && seg(t["hit"], HITS, c.hitRate, (hitRate) => set({ hitRate }), (h) => `${Math.round(h * 100)}%`)}

      <div style={{ marginTop: 10 }} role="img" aria-label={fmt(t["bar.aria"], { input: nf.int(out.input), total: nf.int(out.total), window: nf.int(c.window) })}>
        <p style={{ margin: "0 0 4px", fontSize: 13 }}>{fmt(t["bar"], { input: nf.int(out.input), answer: nf.int(c.answer), total: nf.int(out.total) })}</p>
        <div style={{ height: 22, background: "var(--surface-2)", borderRadius: 6, overflow: "hidden", display: "flex", gap: 2 }}>
          {parts.map((p) => (
            <div key={p.key} title={`${t[`legend.${p.key}`]}: ${nf.int(p.n)}`}
              style={{ width: `${(100 * p.n) / out.total}%`, minWidth: 2, background: p.color, borderRadius: 4 }} />
          ))}
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          {parts.map((p) => (
            <span key={p.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: 2, background: p.color, display: "inline-block" }} />
              {`${t[`legend.${p.key}`]} ${nf.int(p.n)}`}
            </span>
          ))}
        </div>
        <p style={{ margin: "8px 0 4px", fontSize: 13 }}>
          {out.fits
            ? fmt(t["win.ok"], { window: tok(c.window), pct: winShare < 0.01 ? nf.fixed(winShare * 100, 1) : nf.int(winShare * 100) })
            : <strong style={{ color: "var(--bad)" }}>{fmt(t["win.over"], { window: tok(c.window), total: nf.int(out.total) })}</strong>}
        </p>
        <div style={{ height: 8, background: "var(--surface-2)", borderRadius: 4, overflow: "hidden" }}>
          <div style={{ width: `${Math.min(100, 100 * winShare)}%`, minWidth: 2, height: "100%", background: out.fits ? "var(--accent)" : "var(--bad)" }} />
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat" style={{ flex: "1 1 140px", minWidth: 0 }}>
          <div className="k">{t["stat.query"]}</div><div className="v">{money(out.perQuery)}</div>
          <div style={{ fontSize: 12.5, color: "var(--muted)" }}>{fmt(t["stat.split"], { a: money(out.inCost), b: money(out.outCost) })}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 140px", minWidth: 0 }}>
          <div className="k">{fmt(t["stat.month"], { n: perDayName(c.perDay) })}</div><div className="v">{money(out.perMonth)}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 140px", minWidth: 0 }}>
          <div className="k">{t["stat.inshare"]}</div><div className="v">{`${nf.int(inShare * 100)}%`}</div>
        </div>
      </div>

      <div className="table-wrap" style={{ overflowX: "auto", marginTop: 10 }}>
        <table style={{ fontSize: 13, fontVariantNumeric: "tabular-nums" }}>
          <caption style={{ textAlign: "left", color: "var(--muted)", fontSize: 12.5, paddingBottom: 4 }}>{fmt(t["table"], { chunk: c.chunk })}</caption>
          <thead><tr><th>k</th><th>{t["th.input"]}</th><th>{t["th.query"]}</th><th>{t["th.month"]}</th></tr></thead>
          <tbody>
            {rows.map(({ k, r }) => (
              <tr key={k} style={k === c.k ? { fontWeight: 650 } : undefined}>
                <td>{k === c.k ? fmt(t["th.yours"], { k }) : k}</td>
                <td>{nf.int(r.input)}</td>
                <td>{money(r.perQuery)}</td>
                <td>{money(r.perMonth)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p style={{ fontSize: 13.5, margin: "8px 0 0" }}>
        {fmt(t[out.prefix < c.minCache ? "cache.short" : c.caching ? "cache.on" : "cache.off"], {
          prefix: nf.int(out.prefix), min: nf.int(c.minCache), hit: Math.round(c.hitRate * 100), save: money(saving), pct: nf.int((100 * saving) / off.perMonth),
        })}
      </p>
      {c.k >= 10 && (
        <p style={{ fontSize: 13.5, margin: "6px 0 0" }}>
          {t["lost"]} <a href={LOST_URL} target="_blank" rel="noopener">{t["lost.link"]}</a>
        </p>
      )}
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
