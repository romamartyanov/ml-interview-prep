import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { fmt } from "../../i18n/locales";
import { kvWork, kvWorkUpTo } from "./logic";

// Tokens are data for the toy example (English words), not UI text.
const PROMPT = ["The", "cat", "sat", "on", "the"];
const OUT = ["mat", "and", "fell", "asleep", "."];
const ALL = [...PROMPT, ...OUT];
const SLOTS = PROMPT.length + OUT.length - 1; // the last output token is never fed back in
// UI step 0 = prompt only; UI step k ≥ 1 = generation step k − 1 (0 = prefill, then decode steps).
const N_STEPS = 1 + OUT.length;
const CELL = 46;
const LABEL_W = 30;

type Mode = "cache" | "nocache";

/** t = strings from src/i18n/viz/kv-cache.yaml under "stepper." */
export default function KVCacheStepper({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [step, setStep] = useState(0);
  const [mode, setMode] = useState<Mode>("cache");
  const [playing, setPlaying] = useState(false);

  // ?step=N (1-based) deep-links a step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1 && n <= N_STEPS) setStep(n - 1);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (step >= N_STEPS - 1) { setPlaying(false); return; }
    const id = setTimeout(() => setStep((s) => s + 1), 2000);
    return () => clearTimeout(id);
  }, [playing, step]);

  const g = step - 1; // generation step index, −1 before prefill
  const cacheLen = g < 0 ? 0 : PROMPT.length + g; // positions with K/V after this step
  const work = g < 0 ? { withCache: 0, withoutCache: 0 } : kvWorkUpTo(PROMPT.length, g);
  const total = kvWork(PROMPT.length, OUT.length);
  const visible = g < 0 ? PROMPT.length : PROMPT.length + g; // tokens in the input so far
  const isNew = (j: number) => g === 0 ? j < PROMPT.length : j === cacheLen - 1;
  const computedNow = g < 0 ? 0 : mode === "cache" ? (g === 0 ? PROMPT.length : 1) : cacheLen;
  const reused = g <= 0 || mode === "nocache" ? 0 : cacheLen - 1;

  const kind = g < 0 ? "start" : g === 0 ? "prefill" : "decode";
  const text = fmt(t[`step.${kind}.text`] ?? "", { token: ALL[cacheLen - 1] ?? "", next: OUT[g] ?? "", n: cacheLen, old: cacheLen - 1, p: PROMPT.length });
  const title = kind === "decode" ? fmt(t["step.decode.title"], { i: g }) : t[`step.${kind}.title`];

  const cellBg = (j: number) => {
    if (j >= cacheLen) return { background: "transparent", border: "1.5px dashed var(--border)", color: "var(--muted)" };
    if (mode === "nocache") return { background: "color-mix(in oklab, var(--warn) 55%, var(--surface))", border: "1.5px solid var(--warn)", color: "var(--text)" };
    if (isNew(j)) return { background: "var(--accent)", border: "1.5px solid var(--accent)", color: "white" };
    return { background: "var(--accent-soft)", border: "1.5px solid color-mix(in oklab, var(--accent) 35%, var(--surface))", color: "var(--accent)" };
  };
  const animKey = `${step}-${mode}`;
  const animates = (j: number) => j < cacheLen && (mode === "nocache" || isNew(j));

  const row = (label: "K" | "V") => (
    <>
      <span style={{ fontFamily: "var(--mono)", fontWeight: 700, color: "var(--muted)", alignSelf: "center", textAlign: "right", paddingRight: 6 }}>{label}</span>
      {Array.from({ length: SLOTS }, (_, j) => (
        <motion.div key={`${animKey}-${label}-${j}`}
          initial={reduce || !animates(j) ? false : { opacity: 0, scale: 0.5 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.3, delay: reduce ? 0 : (mode === "nocache" || g === 0 ? j * 0.05 : 0) }}
          title={j < cacheLen ? fmt(t["cell_title"], { kv: label, token: ALL[j], pos: j + 1 }) : t["empty_slot"]}
          style={{ ...cellBg(j), height: 30, borderRadius: 6, display: "grid", placeItems: "center", fontFamily: "var(--mono)", fontSize: 12 }}>
          {j < cacheLen ? `${label.toLowerCase()}${j + 1}` : ""}
        </motion.div>
      ))}
    </>
  );

  const bar = (label: string, v: number, color: string) => (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 150px) minmax(0, 1fr) 3.2em", gap: 8, alignItems: "center", fontSize: 13.5 }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span style={{ background: "var(--surface-2)", borderRadius: 4, height: 14, overflow: "hidden" }}>
        <span style={{ display: "block", height: "100%", background: color, borderRadius: 4, width: `${(v / total.withoutCache) * 100}%` }} />
      </span>
      <strong style={{ fontVariantNumeric: "tabular-nums", textAlign: "right" }}>{v}</strong>
    </div>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <button className="btn" onClick={() => { setPlaying(false); setStep(Math.max(0, step - 1)); }} disabled={step === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (step === N_STEPS - 1) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : step === N_STEPS - 1 ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => { setPlaying(false); setStep(Math.min(N_STEPS - 1, step + 1)); }} disabled={step === N_STEPS - 1}>{t["next"]}</button>
        <span style={{ display: "flex", gap: 4 }} aria-label={fmt(t["step_of"], { i: step + 1, n: N_STEPS })}>
          {Array.from({ length: N_STEPS }, (_, i) => (
            <button key={i} onClick={() => { setPlaying(false); setStep(i); }} aria-label={fmt(t["step_of"], { i: i + 1, n: N_STEPS })}
              style={{ width: 22, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= step ? "var(--accent)" : "var(--border)" }} />
          ))}
        </span>
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          <button aria-pressed={mode === "cache"} onClick={() => setMode("cache")}>{t["mode.cache"]}</button>
          <button aria-pressed={mode === "nocache"} onClick={() => setMode("nocache")}>{t["mode.nocache"]}</button>
        </span>
      </div>

      <motion.p key={animKey} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} style={{ margin: "6px 0 12px", minHeight: "3.2em" }} aria-live="polite">
        <strong>{step + 1}. {title}.</strong> {text}
        {mode === "nocache" && g > 0 && <> {fmt(t["nocache_note"], { n: cacheLen })}</>}
      </motion.p>

      <div style={{ overflowX: "auto", paddingBottom: 6 }}>
        <div style={{ display: "grid", gridTemplateColumns: `${LABEL_W}px repeat(${SLOTS}, ${CELL}px)`, gap: 4, minWidth: LABEL_W + SLOTS * (CELL + 4) }}>
          {/* query row: only the token(s) being processed this step have a query */}
          <span style={{ fontFamily: "var(--mono)", fontWeight: 700, color: "var(--muted)", alignSelf: "center", textAlign: "right", paddingRight: 6 }}>Q</span>
          {Array.from({ length: SLOTS }, (_, j) => {
            const active = g >= 0 && (g === 0 ? j < PROMPT.length : j === cacheLen - 1);
            return (
              <div key={`q-${j}`} title={active ? fmt(t["q_title"], { token: ALL[j] }) : undefined}
                style={{ height: 24, borderRadius: 6, display: "grid", placeItems: "center", fontFamily: "var(--mono)", fontSize: 12,
                  background: active ? "color-mix(in oklab, var(--pos) 25%, var(--surface))" : "transparent",
                  border: active ? "1.5px solid var(--pos)" : "1.5px solid transparent", color: "var(--text)" }}>
                {active ? `q${j + 1}` : ""}
              </div>
            );
          })}
          {row("K")}
          {row("V")}
          {/* token row */}
          <span />
          {Array.from({ length: SLOTS }, (_, j) => (
            <span key={`tok-${j}`} style={{ textAlign: "center", fontSize: 13, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis",
              color: j < visible ? "var(--text)" : "var(--border)", fontWeight: j >= PROMPT.length && j < visible ? 650 : 400,
              borderTop: j >= PROMPT.length && j < visible ? "2px solid var(--accent)" : "2px solid var(--border)", paddingTop: 2 }}>
              {j < visible ? ALL[j] : "·"}
            </span>
          ))}
        </div>
        <div style={{ display: "flex", gap: 16, fontSize: 12.5, color: "var(--muted)", marginTop: 8, marginLeft: LABEL_W, flexWrap: "wrap" }}>
          <span><Swatch bg="var(--accent)" /> {t["legend.new"]}</span>
          <span><Swatch bg="var(--accent-soft)" border="color-mix(in oklab, var(--accent) 35%, var(--surface))" /> {t["legend.cached"]}</span>
          <span><Swatch bg="color-mix(in oklab, var(--warn) 55%, var(--surface))" border="var(--warn)" /> {t["legend.recomputed"]}</span>
          <span><Swatch bg="color-mix(in oklab, var(--pos) 25%, var(--surface))" border="var(--pos)" /> {t["legend.query"]}</span>
        </div>
      </div>

      {g >= 0 && (
        <p style={{ margin: "12px 0 6px", fontSize: 14 }}>
          <strong>{t["out_label"]}</strong> <span style={{ fontFamily: "var(--mono)", background: "var(--surface-2)", padding: "1px 8px", borderRadius: 4 }}>{OUT[g]}</span>
          <span style={{ color: "var(--muted)" }}> · {fmt(t["this_step"], { c: computedNow, r: reused })}</span>
        </p>
      )}

      <div style={{ display: "grid", gap: 6, marginTop: 10 }}>
        <div style={{ fontSize: 12.5, color: "var(--muted)" }}>{t["counter"]}</div>
        {bar(t["with"], work.withCache, "var(--accent)")}
        {bar(t["without"], work.withoutCache, "var(--warn)")}
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{fmt(t["note"], { a: total.withCache, b: total.withoutCache })}</p>
    </div>
  );
}

function Swatch({ bg, border }: { bg: string; border?: string }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, background: bg, border: `1.5px solid ${border ?? bg}`, verticalAlign: -1, marginRight: 2 }} />;
}
