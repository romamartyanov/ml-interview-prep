import { useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  DEMO_RELS, averagePrecision, dcgAtK, discount, gain, idealOrder, ndcgAtK, precisionAtK, recallAtK, reciprocalRank,
} from "./logic";

const KS = [1, 3, 5, 10];
const START = DEMO_RELS.map((_, i) => i);

/** t = strings from src/i18n/viz/metrics.yaml under "rank." */
export default function RankingMetrics({ t }: { t: Record<string, string> }) {
  const [order, setOrder] = useState<number[]>(START);
  const [grade, setGrade] = useState<number[]>(DEMO_RELS);
  const [k, setK] = useState(5);

  const rels = order.map((id) => grade[id]);
  const move = (pos: number, dir: -1 | 1) => {
    const j = pos + dir;
    if (j < 0 || j >= order.length) return;
    const next = [...order];
    [next[pos], next[j]] = [next[j], next[pos]];
    setOrder(next);
  };
  const cycle = (id: number) => setGrade(grade.map((g, i) => (i === id ? (g + 1) % 4 : g)));
  const sortBy = (dir: 1 | -1) => setOrder([...order].sort((a, b) => dir * (grade[b] - grade[a]) || a - b));
  const reset = () => { setOrder(START); setGrade(DEMO_RELS); };

  const head = { fontSize: 11.5, color: "var(--muted)", fontWeight: 400 } as const;
  const num = { textAlign: "right", fontVariantNumeric: "tabular-nums" } as const;
  const arrow = { border: "1px solid var(--border)", background: "var(--surface)", borderRadius: 6, padding: "0 6px", cursor: "pointer", fontSize: 12, lineHeight: "20px" } as const;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span>k</span>
        <span className="seg" role="group" aria-label={t["k_aria"]}>
          {KS.map((v) => <button key={v} aria-pressed={v === k} onClick={() => setK(v)}>{v}</button>)}
        </span>
        <button className="btn" onClick={() => sortBy(1)}>{t["ideal"]}</button>
        <button className="btn" onClick={() => sortBy(-1)}>{t["worst"]}</button>
        <button className="btn" onClick={reset}>{t["reset"]}</button>
      </div>

      <div role="group" aria-label={t["table_aria"]}
        style={{ display: "grid", gridTemplateColumns: "22px minmax(30px, auto) 52px repeat(3, minmax(34px, 1fr)) 54px", columnGap: 6, rowGap: 3, alignItems: "center", fontSize: 13, maxWidth: 560 }}>
        <span style={head}>#</span>
        <span style={head}>{t["col.doc"]}</span>
        <span style={head}>{t["col.grade"]}</span>
        <span style={{ ...head, ...num }}>{t["col.gain"]}</span>
        <span style={{ ...head, ...num }}>{t["col.disc"]}</span>
        <span style={{ ...head, ...num }}>{t["col.contrib"]}</span>
        <span />
        {order.map((id, pos) => {
          const g = grade[id], inK = pos < k;
          return (
            <div key={id} style={{ display: "contents" }}>
              <span style={{ ...num, color: "var(--muted)", opacity: inK ? 1 : 0.45 }}>{pos + 1}</span>
              <span style={{ fontFamily: "var(--mono)", opacity: inK ? 1 : 0.45 }}>{`d${id + 1}`}</span>
              <button onClick={() => cycle(id)} aria-label={fmt(t["grade_aria"], { doc: `d${id + 1}`, g })} title={t["grade_hint"]}
                style={{ border: "1px solid var(--border)", borderRadius: 6, cursor: "pointer", padding: "1px 0", fontWeight: 600, fontSize: 13,
                  background: g ? "var(--accent-soft)" : "var(--surface-2)", color: g ? "var(--accent)" : "var(--muted)", opacity: inK ? 1 : 0.6 }}>
                {g}{" "}{"●".repeat(g)}
              </button>
              <span style={{ ...num, opacity: inK ? 1 : 0.45 }}>{gain(g)}</span>
              <span style={{ ...num, opacity: inK ? 1 : 0.45 }}>{discount(pos).toFixed(2)}</span>
              <span style={{ ...num, fontWeight: inK && g ? 650 : 400, opacity: inK ? 1 : 0.35 }}>{inK ? (gain(g) * discount(pos)).toFixed(2) : "—"}</span>
              <span style={{ display: "flex", gap: 3, justifyContent: "flex-end" }}>
                <button style={arrow} onClick={() => move(pos, -1)} disabled={pos === 0} aria-label={fmt(t["up_aria"], { doc: `d${id + 1}` })}>▲</button>
                <button style={arrow} onClick={() => move(pos, 1)} disabled={pos === order.length - 1} aria-label={fmt(t["down_aria"], { doc: `d${id + 1}` })}>▼</button>
              </span>
              {pos === k - 1 && k < order.length && (
                <div style={{ gridColumn: "1 / -1", borderTop: "1.5px dashed var(--accent)", fontSize: 11.5, color: "var(--accent)", paddingTop: 1 }}>{fmt(t["cut"], { k })}</div>
              )}
            </div>
          );
        })}
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "10px 0" }}>
        {t["ideal_label"]}{" "}
        <span style={{ fontFamily: "var(--mono)", color: "var(--text)" }}>{idealOrder(rels).join(" ")}</span>
      </p>

      <div className="stat-row">
        <div className="stat"><div className="k">{fmt(t["stat.p"], { k })}</div><div className="v">{precisionAtK(rels, k).toFixed(2)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.r"], { k })}</div><div className="v">{recallAtK(rels, k).toFixed(2)}</div></div>
        <div className="stat"><div className="k">{t["stat.rr"]}</div><div className="v">{reciprocalRank(rels).toFixed(2)}</div></div>
        <div className="stat"><div className="k">{t["stat.ap"]}</div><div className="v">{averagePrecision(rels).toFixed(2)}</div></div>
      </div>
      <div className="stat-row" style={{ marginTop: 10 }}>
        <div className="stat"><div className="k">{fmt(t["stat.dcg"], { k })}</div><div className="v">{dcgAtK(rels, k).toFixed(2)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.idcg"], { k })}</div><div className="v">{dcgAtK(idealOrder(rels), k).toFixed(2)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.ndcg"], { k })}</div><div className="v">{ndcgAtK(rels, k).toFixed(3)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
