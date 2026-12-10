import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { Heatmap } from "../shared/Heatmap";
import { attentionTrace, toyModel } from "./logic";

// Tokens are data for the toy model (English words), not UI text.
const TOKENS = ["the", "cat", "sat", "on", "the", "mat"];
const D_MODEL = 8;
const STEPS = ["x", "qkv", "s", "scale", "mask", "a", "o"] as const;

/** t = strings from src/i18n/viz.yaml under "stepper." */
export default function AttentionStepper({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [step, setStep] = useState(0);
  const [sel, setSel] = useState(2);
  const [causal, setCausal] = useState(true);
  const [scaled, setScaled] = useState(true);
  const [heads, setHeads] = useState<1 | 2>(1);
  const [head, setHead] = useState(0);
  const [cell, setCell] = useState<[number, number]>([2, 1]);
  const [playing, setPlaying] = useState(false);

  // ?step=N (1-based) deep-links a step, e.g. from an interview note or for screenshots.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1 && n <= STEPS.length) setStep(n - 1);
  }, []);

  const { X, w } = useMemo(() => toyModel(TOKENS, D_MODEL), []);
  const tr = useMemo(() => attentionTrace(X, w, { causal, scaled, head: Math.min(head, heads - 1), heads }), [X, w, causal, scaled, head, heads]);

  useEffect(() => {
    if (!playing) return;
    if (step >= STEPS.length - 1) { setPlaying(false); return; }
    const id = setTimeout(() => setStep((s) => s + 1), 2200);
    return () => clearTimeout(id);
  }, [playing, step]);

  const s = STEPS[step];
  const labels = TOKENS.map((x, i) => `${x}${TOKENS.indexOf(x) !== i ? "₂" : ""}`);
  const key = `${step}-${causal}-${scaled}-${heads}-${head}`;
  const [ci, cj] = cell;
  const dotTerms = tr.Q[ci].map((q, k) => `${q.toFixed(2)}×${tr.K[cj][k].toFixed(2)}`);
  const masked = t["masked"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls" role="group" aria-label={t["query_aria"]}>
        <span style={{ color: "var(--muted)" }}>{t["query"]}</span>
        {labels.map((l, i) => (
          <button key={i} className="btn" aria-pressed={sel === i} onClick={() => { setSel(i); setCell([i, cell[1]]); }}
            style={sel === i ? { background: "var(--accent)", color: "white", borderColor: "var(--accent)" } : undefined}>{l}</button>
        ))}
      </div>

      <div className="controls">
        <button className="btn" onClick={() => { setPlaying(false); setStep(Math.max(0, step - 1)); }} disabled={step === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (step === STEPS.length - 1) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : step === STEPS.length - 1 ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => { setPlaying(false); setStep(Math.min(STEPS.length - 1, step + 1)); }} disabled={step === STEPS.length - 1}>{t["next"]}</button>
        <span style={{ display: "flex", gap: 4 }} aria-label={fmt(t["step_of"], { i: step + 1, n: STEPS.length })}>
          {STEPS.map((x, i) => (
            <button key={x} onClick={() => { setPlaying(false); setStep(i); }} title={t[`step.${x}.title`]} aria-label={t[`step.${x}.title`]}
              style={{ width: 22, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= step ? "var(--accent)" : "var(--border)" }} />
          ))}
        </span>
      </div>

      <div className="controls" style={{ color: "var(--muted)" }}>
        <label><input type="checkbox" checked={causal} onChange={(e) => setCausal(e.target.checked)} /> {t["causal"]}</label>
        <label><input type="checkbox" checked={scaled} onChange={(e) => setScaled(e.target.checked)} /> {t["scale"]}</label>
        <span className="seg" role="group" aria-label={t["heads_aria"]}>
          <button aria-pressed={heads === 1} onClick={() => { setHeads(1); setHead(0); }}>{t["heads1"]}</button>
          <button aria-pressed={heads === 2} onClick={() => setHeads(2)}>{t["heads2"]}</button>
        </span>
        {heads === 2 && (
          <span className="seg" role="group" aria-label={t["which_aria"]}>
            <button aria-pressed={head === 0} onClick={() => setHead(0)}>{t["head_a"]}</button>
            <button aria-pressed={head === 1} onClick={() => setHead(1)}>{t["head_b"]}</button>
          </span>
        )}
      </div>

      <motion.p key={step} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} style={{ margin: "6px 0 12px", minHeight: "3.2em" }} aria-live="polite">
        <strong>{step + 1}. {t[`step.${s}.title`]}.</strong> {t[`step.${s}.text`]}
      </motion.p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 18, alignItems: "flex-start", overflowX: "auto", paddingBottom: 4 }}>
        {s === "x" && <Heatmap m={tr.X} rowLabels={labels} title={t["m.x"]} highlightRow={sel} animKey={key} cell={32} maskedTitle={masked} />}
        {s === "qkv" && (
          <>
            <Heatmap m={tr.Q} rowLabels={labels} title={fmt(t["m.q"], { dk: tr.dk })} highlightRow={sel} animKey={key} cell={tr.dk > 4 ? 26 : 30} maskedTitle={masked} />
            <Heatmap m={tr.K} rowLabels={labels} title={t["m.k"]} animKey={key} cell={tr.dk > 4 ? 26 : 30} maskedTitle={masked} />
            <Heatmap m={tr.V} rowLabels={labels} title={t["m.v"]} animKey={key} cell={tr.dk > 4 ? 26 : 30} maskedTitle={masked} />
          </>
        )}
        {(s === "s" || s === "scale" || s === "mask") && (
          <div>
            <Heatmap
              m={s === "s" ? tr.S : s === "scale" ? tr.Ss : tr.Sm}
              rowLabels={labels} colLabels={labels} highlightRow={sel} animKey={key} cell={40} maskedTitle={masked}
              title={s === "s" ? t["m.s"] : s === "scale" ? (scaled ? fmt(t["m.ss"], { dk: tr.dk }) : t["m.ss_off"]) : causal ? t["m.sm"] : t["m.sm_off"]}
              onCell={(i, j) => { setCell([i, j]); setSel(i); }}
            />
            {s === "s" && (
              <p style={{ fontFamily: "var(--mono)", fontSize: 12.5, color: "var(--muted)", marginTop: 8, maxWidth: 520, overflowWrap: "anywhere" }}>
                q<sub>{labels[ci]}</sub>·k<sub>{labels[cj]}</sub> = {dotTerms.slice(0, 3).join(" + ")} + … = <strong style={{ color: "var(--text)" }}>{tr.S[ci][cj].toFixed(3)}</strong>
              </p>
            )}
          </div>
        )}
        {s === "a" && (
          <>
            <div>
              <Heatmap m={tr.A} rowLabels={labels} colLabels={labels} scheme="weights" digits={2} highlightRow={sel} animKey={key} cell={40} title={t["m.a"]} onCell={(i) => setSel(i)} maskedTitle={masked} />
            </div>
            <Arcs labels={labels} weights={tr.A[sel]} sel={sel} animKey={key} t={t} />
          </>
        )}
        {s === "o" && <WeightedSum labels={labels} a={tr.A[sel]} V={tr.V} o={tr.O[sel]} sel={sel} animKey={key} masked={masked} />}
      </div>
      {heads === 2 && step >= 5 && <p className="viz-sub" style={{ marginTop: 10 }}>{t["heads_note"]}</p>}
    </div>
  );
}

function Arcs({ labels, weights, sel, animKey, t }: { labels: string[]; weights: number[]; sel: number; animKey: string; t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const W = 380, gap = W / labels.length, H = 170;
  const x = (i: number) => gap * i + gap / 2;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} style={{ maxWidth: "100%", fontSize: 12 }} role="img" aria-label={fmt(t["arcs.aria"], { token: labels[sel] })}>
      <text x={4} y={14} fill="var(--muted)" fontSize={11}>{t["arcs.query"]}</text>
      <text x={4} y={H - 4} fill="var(--muted)" fontSize={11}>{t["arcs.keys"]}</text>
      {labels.map((_, j) => (
        <motion.line key={`${animKey}-${j}`} x1={x(sel)} y1={36} x2={x(j)} y2={H - 46}
          stroke="var(--accent)" strokeLinecap="round"
          initial={reduce ? false : { pathLength: 0, opacity: 0 }}
          animate={{ pathLength: 1, opacity: weights[j] === 0 ? 0.08 : 0.15 + 0.85 * weights[j] }}
          transition={{ duration: 0.5, delay: reduce ? 0 : j * 0.05 }}
          strokeWidth={1 + 12 * weights[j]} strokeDasharray={weights[j] === 0 ? "3 4" : undefined} />
      ))}
      <rect x={x(sel) - 26} y={14} width={52} height={22} rx={6} fill="var(--accent)" />
      <text x={x(sel)} y={29} textAnchor="middle" fill="white" fontWeight={600}>{labels[sel]}</text>
      {labels.map((l, j) => (
        <g key={j}>
          <text x={x(j)} y={H - 30} textAnchor="middle" fill="var(--text)">{l}</text>
          <text x={x(j)} y={H - 16} textAnchor="middle" fill="var(--muted)" fontSize={11} style={{ fontVariantNumeric: "tabular-nums" }}>{weights[j].toFixed(2)}</text>
        </g>
      ))}
    </svg>
  );
}

function WeightedSum({ labels, a, V, o, sel, animKey, masked }: { labels: string[]; a: number[]; V: number[][]; o: number[]; sel: number; animKey: string; masked: string }) {
  const reduce = useReducedMotion();
  return (
    <div style={{ display: "grid", gridTemplateColumns: "auto auto", gap: "4px 10px", alignItems: "center", fontFamily: "var(--mono)", fontSize: 12.5 }}>
      {labels.map((l, j) => (
        <motion.div key={`${animKey}-${j}`} style={{ display: "contents" }}>
          <span style={{ textAlign: "right", color: a[j] === 0 ? "var(--muted)" : "var(--text)" }}>{a[j].toFixed(2)} × v<sub>{l}</sub></span>
          <motion.div initial={reduce ? false : { opacity: 0, x: -8 }} animate={{ opacity: a[j] === 0 ? 0.3 : 0.45 + 0.55 * a[j], x: 0 }} transition={{ delay: reduce ? 0 : j * 0.08 }}>
            <Heatmap m={[V[j]]} cell={38} digits={1} animKey={`${animKey}-v${j}`} maskedTitle={masked} />
          </motion.div>
        </motion.div>
      ))}
      <span style={{ textAlign: "right", fontWeight: 700, borderTop: "1px solid var(--border)", paddingTop: 6 }}>= o<sub>{labels[sel]}</sub></span>
      <motion.div style={{ borderTop: "1px solid var(--border)", paddingTop: 6 }} initial={reduce ? false : { opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: reduce ? 0 : 0.6 }}>
        <Heatmap m={[o]} cell={38} digits={2} animKey={`${animKey}-o`} maskedTitle={masked} />
      </motion.div>
    </div>
  );
}
