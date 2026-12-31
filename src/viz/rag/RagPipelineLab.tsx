import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { numFmt } from "../vector-search/numfmt";
import {
  LAB_DEFAULT, PAGES, QUESTIONS, STEPS, TOY_BUDGET, TOY_SYSTEM_TOKENS, answerShare, avgPrompt, goldOverlap, holdsAnswer,
  ranksFor, recallFor, runPipeline, toyPromptTokens, words, type LabConfig, type LabResult, type Retriever,
} from "./logic";

const KS = [1, 3, 5, 8];
const RETRIEVERS: Retriever[] = ["bm25", "dense", "hybrid"];
const PAGE_WORDS = new Map(PAGES.map((p) => [p.id, words(p.paras.join(" "))]));

// Results are pure functions of the configuration: cache them so the tour and the sliders stay instant.
const cache = new Map<string, LabResult>();
function run(cfg: LabConfig) {
  const key = `${cfg.size}/${cfg.overlap}/${cfg.retriever}/${cfg.k}`;
  let r = cache.get(key);
  if (!r) { r = runPipeline(cfg); cache.set(key, r); }
  return r;
}

const badge = (label: string, color: string) => (
  <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, color, border: `1px solid ${color}`, borderRadius: 4, padding: "0 6px", whiteSpace: "nowrap" }}>
    {label}
  </span>
);

/** t = strings from src/i18n/viz/rag.yaml under "lab." */
export default function RagPipelineLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const nf = numFmt(t);
  const r2 = (x: number) => nf.fixed(x, 2);
  const [cfg, setCfg] = useState<LabConfig>(LAB_DEFAULT);
  const [qid, setQid] = useState(STEPS[0].q);
  const [tour, setTour] = useState<number | null>(0);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setQid(STEPS[n - 1].q); setTour(n - 1); }
  }, []);

  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); setQid(STEPS[i].q); };
  const set = (c: Partial<LabConfig>) => {
    setCfg((o) => { const nx = { ...o, ...c }; nx.overlap = Math.min(nx.overlap, nx.size - 1); return nx; });
    setTour(null);
  };

  const res = useMemo(() => run(cfg), [cfg]);
  const base = run(LAB_DEFAULT);
  const qi = res.perQ.findIndex((r) => r.q.id === qid);
  const cur = res.perQ[qi];
  const rk = ranksFor(res, qid);
  const fits = res.perQ.filter((r) => r.fits).length;
  const prompt = avgPrompt(res);
  const pct = (x: number) => String(Math.round(100 * x));
  const rankText = (r: number | null) => (r === null ? t["rank.none"] : String(r));

  // ---------- caption (computed live, so it always matches the numbers shown) ----------
  const caption = (() => {
    const v: Record<string, string | number> = {
      size: cfg.size, overlap: cfg.overlap, chunks: res.chunks.length, fits, k: cfg.k, recall: r2(res.recall), mrr: r2(res.mrr),
      prompt: Math.round(prompt), budget: TOY_BUDGET, share: pct(answerShare(res)), share0: pct(answerShare(base)),
      prompt0: Math.round(avgPrompt(base)), q: cur.q.text, glen: cur.goldLen, rank: rankText(cur.rankOfAnswer),
      rb: rankText(rk.bm25), rd: rankText(rk.dense), rh: rankText(rk.hybrid),
    };
    if (tour === null) return fmt(t["cap.free"], v);
    const key = STEPS[tour].key;
    if (key === "hybrid") {
      const r2q = ranksFor(res, "q2");
      return fmt(t["cap.hybrid"], {
        ...v, rh2: rankText(r2q.hybrid), Rb: r2(recallFor(res, "bm25", cfg.k)), Rd: r2(recallFor(res, "dense", cfg.k)), Rh: r2(recallFor(res, "hybrid", cfg.k)),
      });
    }
    return fmt(t[`cap.${key}`], v);
  })();

  // ---------- one retrieved chunk ----------
  const scoreText = (s: number) => (cfg.retriever === "hybrid" ? nf.fixed(s, 4) : r2(s));
  const chunkView = (ci: number, rank: number) => {
    const c = res.chunks[ci];
    const pw = PAGE_WORDS.get(c.page)!;
    const whole = holdsAnswer(c, cur.q.page, cur.gold);
    const part = goldOverlap(c, cur.q.page, cur.gold);
    const [gs, ge] = cur.gold;
    const a = Math.max(c.start, Math.min(gs, c.end)), b = Math.max(a, Math.min(ge, c.end));
    const hasMark = c.page === cur.q.page && part > 0;
    return (
      <li key={ci} style={{ border: `1px solid ${whole ? "var(--ok)" : "var(--border)"}`, borderRadius: 8, padding: "6px 10px", background: "var(--surface)", minWidth: 0 }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "2px 10px", fontSize: 13 }}>
          <strong style={{ fontVariantNumeric: "tabular-nums" }}>#{rank}</strong>
          <span style={{ color: "var(--muted)" }}>{fmt(t["chunk.where"], { page: c.title, a: c.start + 1, b: c.end })}</span>
          <span style={{ fontVariantNumeric: "tabular-nums", color: "var(--muted)" }}>{fmt(t["chunk.score"], { s: scoreText(cur.scores.get(ci) ?? 0) })}</span>
          <span style={{ marginLeft: "auto" }}>
            {whole ? badge(`✓ ${t["chunk.whole"]}`, "var(--ok)")
              : part > 0 ? badge(fmt(t["chunk.part"], { a: part, b: cur.goldLen }), "var(--warn)")
              : badge(t["chunk.none"], "var(--muted)")}
          </span>
        </div>
        <p lang="en" style={{ margin: "4px 0 0", fontSize: 13, lineHeight: 1.5, maxHeight: "7.6em", overflowY: "auto", overflowWrap: "anywhere" }}>
          {hasMark ? (
            <>
              {pw.slice(c.start, a).join(" ")}{a > c.start ? " " : ""}
              <mark style={{ background: "var(--accent-soft)", color: "inherit", borderRadius: 3, padding: "0 2px" }}>{pw.slice(a, b).join(" ")}</mark>
              {b < c.end ? " " : ""}{pw.slice(b, c.end).join(" ")}
            </>
          ) : c.text}
        </p>
      </li>
    );
  };

  // ---------- the toy prompt bar ----------
  const qWords = words(cur.q.text).length;
  const total = toyPromptTokens(cur);
  const parts = [
    { key: "system", n: TOY_SYSTEM_TOKENS, color: "var(--muted)" },
    { key: "question", n: qWords, color: "var(--warn)" },
    { key: "chunks", n: cur.contextTokens, color: "var(--accent)" },
  ];
  const scale = Math.max(total, TOY_BUDGET) * 1.05;
  const tr = reduce ? undefined : "width .25s ease";

  const range = (label: string, v: number, min: number, max: number, step: number, on: (v: number) => void) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 28, flex: "none", fontVariantNumeric: "tabular-nums" }}>{v}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 260 }} type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => on(+e.target.value)} aria-label={label} />
    </label>
  );
  const stepName = (i: number) => t[`step.${STEPS[i].key}`];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {t["sub"]}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {STEPS.map((s, i) => (
                <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={stepName(i)}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: stepName(i) })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEPS.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(STEPS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${stepName(tour)}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 12 }}>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 100%", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["question"]}</span>
          <select value={qid} onChange={(e) => { setQid(e.target.value); setTour(null); }} lang="en"
            style={{ flex: 1, minWidth: 0, maxWidth: "100%", font: "inherit", fontSize: 14, padding: "3px 6px", borderRadius: 6, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)" }}>
            {QUESTIONS.map((q, i) => <option key={q.id} value={q.id}>{`${i + 1}. ${q.text}`}</option>)}
          </select>
        </label>
      </div>
      <div className="controls">
        {range(t["size"], cfg.size, 10, 200, 2, (v) => set({ size: v }))}
        {range(t["overlap"], cfg.overlap, 0, Math.min(80, cfg.size - 1), 1, (v) => set({ overlap: v }))}
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["retriever"]}>
          {RETRIEVERS.map((m) => (
            <button key={m} aria-pressed={cfg.retriever === m} onClick={() => set({ retriever: m })}>{t[`ret.${m}`]}</button>
          ))}
        </span>
        <span>k</span>
        <span className="seg" role="group" aria-label="k">
          {KS.map((v) => <button key={v} aria-pressed={cfg.k === v} onClick={() => set({ k: v })}>{v}</button>)}
        </span>
      </div>

      <div className="stat-row" style={{ marginTop: 10 }}>
        <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
          <div className="k">{fmt(t["stat.recall"], { k: cfg.k })}</div><div className="v">{r2(res.recall)}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
          <div className="k">{t["stat.mrr"]}</div><div className="v">{r2(res.mrr)}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
          <div className="k">{t["stat.fits"]}</div><div className="v">{`${fits} / ${res.perQ.length}`}</div>
        </div>
        <div className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
          <div className="k">{t["stat.prompt"]}</div>
          <div className="v" style={{ color: prompt > TOY_BUDGET ? "var(--bad)" : undefined }}>{nf.int(prompt)}</div>
        </div>
      </div>

      {/* hit grid over the 10 questions */}
      <div style={{ marginTop: 10 }}>
        <p style={{ margin: "0 0 4px", fontSize: 13 }}>{fmt(t["grid"], { k: cfg.k })}</p>
        <div role="group" aria-label={fmt(t["grid"], { k: cfg.k })} style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {res.perQ.map((r, i) => {
            const st = r.hit ? "hit" : r.fits ? "miss" : "nofit";
            const color = st === "hit" ? "var(--ok)" : st === "miss" ? "var(--bad)" : "var(--warn)";
            const mark = st === "hit" ? "✓" : st === "miss" ? "✗" : "÷";
            return (
              <button key={r.q.id} className="btn" onClick={() => { setQid(r.q.id); setTour(null); }} aria-pressed={r.q.id === qid}
                title={r.q.text} aria-label={fmt(t[`grid.${st}`], { i: i + 1, q: r.q.text, rank: rankText(r.rankOfAnswer) })}
                style={{ padding: "2px 8px", minWidth: 46, borderColor: color, color, fontVariantNumeric: "tabular-nums",
                  outline: r.q.id === qid ? "2px solid var(--text)" : undefined, outlineOffset: 1 }}>
                {i + 1} {mark}
              </button>
            );
          })}
        </div>
        <p style={{ margin: "4px 0 0", fontSize: 12.5, color: "var(--muted)" }}>{t["grid.legend"]}</p>
      </div>

      {/* the selected question */}
      <div style={{ marginTop: 12, borderTop: "1px solid var(--border)", paddingTop: 10 }}>
        <p style={{ margin: 0, fontSize: 14 }}><strong>{t["q"]}</strong> <span lang="en">{cur.q.text}</span></p>
        <p style={{ margin: "4px 0 0", fontSize: 13.5 }}>
          <strong>{t["gold"]}</strong> <span lang="en">{cur.q.answer}</span>{" "}
          <span style={{ color: "var(--muted)" }}>{fmt(t["gold.len"], { n: cur.goldLen })}</span>
        </p>
        <p style={{ margin: "4px 0 0", fontSize: 13.5 }}>
          {cur.fits ? t["fits.yes"] : <span style={{ color: "var(--warn)" }}>{fmt(t["fits.no"], { n: cur.goldLen, size: cfg.size })}</span>}{" "}
          {fmt(t["ranks"], { rb: rankText(rk.bm25), rd: rankText(rk.dense), rh: rankText(rk.hybrid) })}
        </p>
        <p style={{ margin: "8px 0 4px", fontSize: 13 }}>{fmt(t["topk"], { k: cfg.k, ret: t[`ret.${cfg.retriever}`], score: t[`score.${cfg.retriever}`] })}</p>
        <ol style={{ listStyle: "none", padding: 0, margin: 0, display: "grid", gap: 6 }}>
          {cur.top.map((ci, i) => chunkView(ci, i + 1))}
        </ol>
      </div>

      {/* the toy prompt */}
      <div style={{ marginTop: 12 }} role="img"
        aria-label={fmt(t["bar.aria"], { total, budget: TOY_BUDGET, chunks: cur.contextTokens })}>
        <p style={{ margin: "0 0 4px", fontSize: 13 }}>
          {fmt(t["bar"], { total, budget: TOY_BUDGET })}{" "}
          {total > TOY_BUDGET && <strong style={{ color: "var(--bad)" }}>{t["bar.over"]}</strong>}
        </p>
        <div style={{ position: "relative", height: 20, background: "var(--surface-2)", borderRadius: 6, overflow: "hidden", display: "flex", gap: 2 }}>
          {parts.map((p) => (
            <div key={p.key} title={`${t[`part.${p.key}`]}: ${p.n}`}
              style={{ width: `${(100 * p.n) / scale}%`, minWidth: p.n ? 2 : 0, background: p.color, borderRadius: 4, transition: tr }} />
          ))}
          <div style={{ position: "absolute", left: `${(100 * TOY_BUDGET) / scale}%`, top: 0, bottom: 0, width: 2, marginLeft: -1, background: "var(--text)" }} />
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          {parts.map((p) => (
            <span key={p.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: 2, background: p.color, display: "inline-block" }} />{fmt(t[`legend.${p.key}`], { n: p.n })}
            </span>
          ))}
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 2, height: 12, background: "var(--text)", display: "inline-block" }} />{fmt(t["legend.budget"], { n: TOY_BUDGET })}
          </span>
        </div>
      </div>

      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
