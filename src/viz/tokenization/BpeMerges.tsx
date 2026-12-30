import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { bpeSteps, DEFAULT_CORPUS, encode, EOW, type Pair } from "./logic";

const N_MERGES = 10;
const TOP_PAIRS = 6;
// Chip colours cycle through theme variables; each token keeps its colour (index in the vocab).
const HUES = ["var(--accent)", "var(--pos)", "var(--mid)", "var(--lead)", "var(--neg)", "var(--warn)"];

const show = (s: string) => s.replace(EOW, "_");
const pairText = (p: Pair) => `${show(p[0])} + ${show(p[1])}`;

/** t = strings from src/i18n/viz/tokenization.yaml under "bpe." */
export default function BpeMerges({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const steps = useMemo(() => bpeSteps(DEFAULT_CORPUS, N_MERGES), []);
  const last = steps.length - 1;
  const [step, setStep] = useState(0);
  const [word, setWord] = useState("lowest");

  // ?step=N (1-based) deep-links a step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1 && n <= steps.length) setStep(n - 1);
  }, [steps.length]);

  const s = steps[step];
  const base = steps[0].vocab.length;
  const hue = (tok: string) => HUES[Math.max(0, s.vocab.indexOf(tok)) % HUES.length];
  const mergedTok = s.merged ? s.merged[0] + s.merged[1] : null;
  const encoded = encode(word.toLowerCase().replace(/\s+/g, ""), s.merges);
  const tokens = s.words.reduce((a, w) => a + w.freq * w.symbols.length, 0);

  const caption = step === 0
    ? fmt(t["step.start"], { n: base })
    : fmt(t["step.merge"], { pair: pairText(s.merged!), tok: show(mergedTok!), c: steps[step - 1].next!.count });
  const nextText = s.next ? fmt(t["next"], { pair: pairText(s.next.pair), c: s.next.count }) : t["no_pairs"];

  const chip = (tok: string, k: string | number, fresh: boolean) => {
    const c = hue(tok);
    return (
      <motion.span key={`${step}-${k}`} initial={reduce || !fresh ? false : { opacity: 0, scale: 0.6 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.3 }}
        style={{ display: "inline-block", padding: "2px 7px", borderRadius: 6, fontFamily: "var(--mono)", fontSize: 13, lineHeight: 1.5,
          background: `color-mix(in oklab, ${c} ${fresh ? 38 : 16}%, var(--surface))`,
          border: `1.5px solid ${fresh ? c : `color-mix(in oklab, ${c} 45%, var(--surface))`}`, color: "var(--text)", fontWeight: fresh ? 700 : 400 }}>
        {show(tok)}
      </motion.span>
    );
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <button className="btn" onClick={() => setStep(Math.max(0, step - 1))} disabled={step === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => setStep(Math.min(last, step + 1))} disabled={step === last}>{t["next_btn"]}</button>
        <button className="btn" onClick={() => setStep(0)} disabled={step === 0}>{t["reset"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)" }}>{fmt(t["step_of"], { i: step, n: last })}</span>
      </div>

      <motion.p key={step} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
        style={{ margin: "6px 0 12px", minHeight: "3.2em" }} aria-live="polite">
        {caption} {nextText}
      </motion.p>

      <div style={{ display: "grid", gap: 8 }}>
        <div style={{ fontSize: 12.5, color: "var(--muted)" }}>{t["corpus"]}</div>
        {s.words.map((w) => (
          <div key={w.word} style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 4 }}>
            <span style={{ minWidth: "4.2em", fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["freq"], { f: w.freq })}</span>
            {w.symbols.map((sym, i) => chip(sym, `${w.word}-${i}`, sym === mergedTok))}
          </div>
        ))}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, marginTop: 14 }}>
        <div style={{ flex: "1 1 220px", minWidth: 0 }}>
          <div style={{ fontSize: 12.5, color: "var(--muted)", marginBottom: 4 }}>{t["pairs"]}</div>
          <table style={{ borderCollapse: "collapse", fontSize: 13.5, width: "100%" }}>
            <thead>
              <tr style={{ color: "var(--muted)", textAlign: "left" }}>
                <th style={{ fontWeight: 500, padding: "2px 6px" }}>{t["col.pair"]}</th>
                <th style={{ fontWeight: 500, padding: "2px 6px", textAlign: "right" }}>{t["col.count"]}</th>
              </tr>
            </thead>
            <tbody>
              {s.pairs.slice(0, TOP_PAIRS).map((p, i) => {
                const chosen = i === 0 && s.next !== null;
                return (
                  <tr key={p.pair.join(" ")} style={{ background: chosen ? "var(--accent-soft)" : "transparent", fontWeight: chosen ? 700 : 400 }}>
                    <td style={{ padding: "2px 6px", fontFamily: "var(--mono)", borderTop: "1px solid var(--border)" }}>{pairText(p.pair)}{chosen ? ` ${t["chosen"]}` : ""}</td>
                    <td style={{ padding: "2px 6px", textAlign: "right", fontVariantNumeric: "tabular-nums", borderTop: "1px solid var(--border)" }}>{p.count}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {s.pairs.length === 0 && <p className="viz-sub">{t["no_pairs"]}</p>}
        </div>
        <div style={{ flex: "1 1 200px", minWidth: 0 }}>
          <div style={{ fontSize: 12.5, color: "var(--muted)", marginBottom: 4 }}>{t["merges"]}</div>
          {s.merges.length === 0 ? <p className="viz-sub" style={{ margin: 0 }}>{t["no_merges"]}</p> : (
            <ol style={{ margin: 0, paddingLeft: "1.6em", fontFamily: "var(--mono)", fontSize: 13 }}>
              {s.merges.map((m, i) => (
                <li key={i} style={{ fontWeight: i === s.merges.length - 1 ? 700 : 400 }}>{pairText(m)} → {show(m[0] + m[1])}</li>
              ))}
            </ol>
          )}
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 14 }}>
        <div className="stat"><div className="k">{t["stat.vocab"]}</div><div className="v">{s.vocab.length}</div></div>
        <div className="stat"><div className="k">{t["stat.merges"]}</div><div className="v">{s.merges.length}</div></div>
        <div className="stat"><div className="k">{t["stat.tokens"]}</div><div className="v">{tokens}</div></div>
      </div>

      <div style={{ marginTop: 14 }}>
        <label style={{ fontSize: 13.5, display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          {t["try"]}
          <input value={word} onChange={(e) => setWord(e.target.value.slice(0, 24))} maxLength={24}
            style={{ font: "inherit", fontFamily: "var(--mono)", padding: "3px 8px", borderRadius: 6, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)", width: "10em", maxWidth: "100%" }} />
        </label>
        {word.trim() !== "" && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 8, alignItems: "center" }} aria-label={t["encoded_aria"]}>
            {encoded.map((tok, i) => chip(tok, `enc-${i}`, false))}
            <span style={{ fontSize: 13, color: "var(--muted)", marginLeft: 4 }}>{fmt(t["n_tokens"], { n: encoded.length })}</span>
          </div>
        )}
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
