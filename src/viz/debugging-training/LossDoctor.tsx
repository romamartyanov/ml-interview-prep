import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  BATCH, DOUBLE_SOFTMAX_FLOOR, FAULTS, HIDDEN, HIDDEN_BIG, LN_C, LR, LR_HIGH, LR_LOW, LR_OVERFIT, NAN_STEP, NOISE_SMALL,
  N_TRAIN, N_TRAIN_SMALL, N_VAL, PRIOR, PRIOR_H, STEPS, quizRound, runSummary, simulate, smooth, type Fault,
} from "./logic";

const W = 620, H = 298, ml = 40, mr = 14, mt = 22, mb = 34;
const PW = W - ml - mr, PH = H - mt - mb;
const Y_MAX = 2.5;
const sx = (step: number) => ml + (step / STEPS) * PW;
const sy = (v: number) => mt + (1 - Math.min(Y_MAX, Math.max(0, v)) / Y_MAX) * PH;
const num = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "NaN");
const big = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString("en-US").replace(/,/g, " ") : v.toFixed(v >= 10 ? 0 : 1));

/** Path through finite points; a non-finite value ends the line. */
function path(xs: number[], ys: number[]): string {
  let d = "", open = false;
  ys.forEach((y, i) => {
    if (!Number.isFinite(y)) { open = false; return; }
    d += `${open ? "L" : "M"}${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`;
    open = true;
  });
  return d;
}

function Chart({ fault, seed, t, reveal }: { fault: Fault; seed: number; t: Record<string, string>; reveal: boolean }) {
  const run = simulate(fault, seed);
  const steps = run.train.map((_, i) => i + 1);
  const sm = smooth(run.train);
  const showFloor = reveal && fault === "double_softmax";
  const ticksY = [0, 0.5, 1, 1.5, 2, 2.5];
  const ticksX = [0, 50, 100, 150, 200, 250, 300];
  const aria = fmt(t["chart_aria"], {
    init: num(run.initLoss), end: num(runSummary(run).valEnd), nan: run.nanAt > 0 ? fmt(t["aria_nan"], { step: run.nanAt }) : "",
  });
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={aria} style={{ display: "block", maxWidth: 760, fontSize: 11 }}>
      <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
      {ticksY.map((v) => (
        <g key={`y${v}`}>
          <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
          <text x={ml - 5} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{v.toFixed(1)}</text>
        </g>
      ))}
      {ticksX.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={mt + PH + 13} textAnchor={v === STEPS ? "end" : "middle"} fill="var(--muted)">{v}</text>
      ))}
      <text x={ml + PW} y={H - 3} textAnchor="end" fill="var(--muted)">{t["x"]}</text>
      <text x={ml} y={mt - 9} fill="var(--muted)">{t["y"]}</text>

      {/* reference lines */}
      <line x1={ml} x2={ml + PW} y1={sy(LN_C)} y2={sy(LN_C)} stroke="var(--text)" strokeOpacity={0.55} strokeDasharray="6 4" strokeWidth={1.2} />
      <text x={ml + PW - 4} y={sy(LN_C) - 4} textAnchor="end" fill="var(--text)" fillOpacity={0.75} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
        {fmt(t["ref.lnc"], { v: num(LN_C) })}
      </text>
      <line x1={ml} x2={ml + PW} y1={sy(PRIOR_H)} y2={sy(PRIOR_H)} stroke="var(--warn)" strokeDasharray="2 3" strokeWidth={1.4} />
      <text x={ml + PW - 4} y={sy(PRIOR_H) + 12} textAnchor="end" fill="var(--warn)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
        {fmt(t["ref.prior"], { v: num(PRIOR_H) })}
      </text>
      {showFloor && (
        <>
          <line x1={ml} x2={ml + PW} y1={sy(DOUBLE_SOFTMAX_FLOOR)} y2={sy(DOUBLE_SOFTMAX_FLOOR)} stroke="var(--bad)" strokeDasharray="2 3" strokeWidth={1.4} />
          <text x={ml + PW - 4} y={sy(DOUBLE_SOFTMAX_FLOOR) + 12} textAnchor="end" fill="var(--bad)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
            {fmt(t["ref.floor"], { v: num(DOUBLE_SOFTMAX_FLOOR) })}
          </text>
        </>
      )}

      {/* curves */}
      <path d={path(steps, run.train)} fill="none" stroke="var(--neg)" strokeOpacity={0.28} strokeWidth={1} />
      <path d={path(steps, sm)} fill="none" stroke="var(--neg)" strokeWidth={1.8} strokeDasharray="5 3" />
      <path d={path(run.valSteps, run.val)} fill="none" stroke="var(--pos)" strokeWidth={2.4} strokeLinejoin="round" />
      <circle cx={sx(0)} cy={sy(run.initLoss)} r={3.5} fill="var(--surface)" stroke="var(--pos)" strokeWidth={2} />

      {run.nanAt > 0 && (
        <g>
          <line x1={sx(run.nanAt)} x2={sx(run.nanAt)} y1={mt} y2={mt + PH} stroke="var(--bad)" strokeWidth={2} />
          <text x={sx(run.nanAt) + 5} y={mt + 14} fill="var(--bad)" fontWeight={650} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
            {fmt(t["nan_mark"], { step: run.nanAt })}
          </text>
        </g>
      )}
    </svg>
  );
}

function Legend({ t, floor }: { t: Record<string, string>; floor: boolean }) {
  const item = (stroke: string, label: string, dash?: string, w = 2, op = 1) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <svg width={22} height={8} aria-hidden="true"><line x1={0} x2={22} y1={4} y2={4} stroke={stroke} strokeWidth={w} strokeDasharray={dash} strokeOpacity={op} /></svg>
      {label}
    </span>
  );
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", margin: "6px 0 0" }}>
      {item("var(--neg)", t["leg.train_raw"], undefined, 1.2, 0.35)}
      {item("var(--neg)", t["leg.train"], "5 3", 1.8)}
      {item("var(--pos)", t["leg.val"], undefined, 2.4)}
      {item("var(--text)", t["leg.lnc"], "6 4", 1.2, 0.6)}
      {item("var(--warn)", t["leg.prior"], "2 3", 1.4)}
      {floor && item("var(--bad)", t["leg.floor"], "2 3", 1.4)}
    </div>
  );
}

function captionVars(fault: Fault, seed: number) {
  const run = simulate(fault, seed), s = runSummary(run), ok = runSummary(simulate("healthy", seed));
  return {
    init: num(s.init), lnc: num(LN_C), prior: num(PRIOR_H), floor: num(DOUBLE_SOFTMAX_FLOOR),
    val_min: num(s.valMin), val_min_step: s.valMinStep, val_end: num(s.valEnd), train_end: num(s.trainEnd),
    healthy_end: num(ok.valEnd), max: big(s.trainMax), growth: big(s.stepGrowth), nan_step: NAN_STEP,
    lr: LR, lr_high: LR_HIGH, lr_low: LR_LOW, ratio_high: Math.round(LR_HIGH / LR), ratio_low: Math.round(LR / LR_LOW), steps: STEPS, lr_over: LR_OVERFIT, n_small: N_TRAIN_SMALL, noise: Math.round(NOISE_SMALL * 100),
    n_train: N_TRAIN.toLocaleString("en-US").replace(/,/g, " "), hidden_big: HIDDEN_BIG,
  };
}

/** t = strings from src/i18n/viz/debugging-training.yaml under "doc." */
export default function LossDoctor({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [mode, setMode] = useState<"explore" | "quiz">("explore");
  const [fault, setFault] = useState<Fault>("healthy");
  const [seed, setSeed] = useState(1);
  const [round, setRound] = useState(0);
  const [picked, setPicked] = useState<Fault | null>(null);
  const [score, setScore] = useState({ right: 0, total: 0 });

  // ?fault=nan or ?quiz=1 deep-links a state, e.g. for screenshots.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const f = q.get("fault") as Fault | null;
    if (f && (FAULTS as readonly string[]).includes(f)) setFault(f);
    if (q.get("quiz") === "1") setMode("quiz");
  }, []);

  const quiz = useMemo(() => quizRound(round), [round]);
  const shown: Fault = mode === "quiz" ? quiz.fault : fault;
  const qSeed = mode === "quiz" ? 1 + (round % 5) : seed;
  const s = runSummary(simulate(shown, qSeed));
  const revealed = mode === "explore" || picked !== null;
  const caption = fmt(t[`cap.${shown}`], captionVars(shown, qSeed));

  const pick = (f: Fault) => {
    if (picked) return;
    setPicked(f);
    setScore((v) => ({ right: v.right + (f === quiz.fault ? 1 : 0), total: v.total + 1 }));
  };
  const next = () => { setPicked(null); setRound((r) => r + 1); };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], {
        hidden: HIDDEN, n_train: N_TRAIN.toLocaleString("en-US").replace(/,/g, " "), n_val: N_VAL, batch: BATCH, lr: LR, steps: STEPS,
        prior: PRIOR.map((p) => `${Math.round(p * 100)}%`).join(" / "),
      })}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          {(["explore", "quiz"] as const).map((m) => (
            <button key={m} aria-pressed={mode === m} onClick={() => { setMode(m); setPicked(null); }}>{t[`mode.${m}`]}</button>
          ))}
        </span>
        {mode === "explore" && <button className="btn" onClick={() => setSeed((v) => v + 1)}>{t["new_data"]}</button>}
        {mode === "quiz" && <span style={{ color: "var(--muted)" }}>{fmt(t["score"], { right: score.right, total: score.total })}</span>}
      </div>
      {mode === "explore" && (
        <div className="controls">
          <span style={{ color: "var(--muted)" }}>{t["fault"]}</span>
          <span className="seg" role="group" aria-label={t["fault_aria"]}>
            {FAULTS.map((f) => <button key={f} aria-pressed={f === fault} onClick={() => setFault(f)}>{t[`f.${f}`]}</button>)}
          </span>
        </div>
      )}

      <div style={{ transition: reduce ? undefined : "opacity .2s ease" }}>
        <Chart fault={shown} seed={qSeed} t={t} reveal={revealed} />
      </div>
      <Legend t={t} floor={revealed && shown === "double_softmax"} />
      {s.trainMax > Y_MAX && (
        <p className="viz-sub" style={{ margin: "4px 0 0", color: "var(--bad)", fontWeight: 600 }}>
          {fmt(t["off_chart"], { max: big(s.trainMax), cap: Y_MAX.toFixed(1) })}
        </p>
      )}

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.init"]}</div><div className="v">{num(s.init)}</div></div>
        <div className="stat"><div className="k">{t["stat.best"]}</div><div className="v">{num(s.valMin)} <span style={{ fontSize: 13, color: "var(--muted)", fontWeight: 500 }}>{fmt(t["at_step"], { step: s.valMinStep })}</span></div></div>
        <div className="stat"><div className="k">{t["stat.val_end"]}</div><div className="v">{s.nanAt > 0 ? "NaN" : s.valEnd > 100 ? big(s.valEnd) : num(s.valEnd)}</div></div>
        <div className="stat"><div className="k">{t["stat.train_end"]}</div><div className="v">{s.nanAt > 0 ? "NaN" : s.trainEnd > 100 ? big(s.trainEnd) : num(s.trainEnd)}</div></div>
      </div>

      {mode === "quiz" && (
        <div style={{ marginTop: 12 }}>
          <p style={{ margin: "0 0 6px", fontWeight: 600 }}>{t["quiz.q"]}</p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {quiz.options.map((f) => {
              const isRight = f === quiz.fault, chosen = f === picked;
              const border = picked ? (isRight ? "var(--ok)" : chosen ? "var(--bad)" : "var(--border)") : "var(--border)";
              return (
                <button key={f} className="btn" onClick={() => pick(f)} disabled={picked !== null && !chosen && !isRight}
                  style={{ borderColor: border, borderWidth: picked && (isRight || chosen) ? 2 : 1, textAlign: "left" }}>
                  {t[`q.${f}`]}
                </button>
              );
            })}
          </div>
          {picked && (
            <p className="viz-sub" style={{ marginTop: 10, color: "var(--text)" }} aria-live="polite">
              <strong style={{ color: picked === quiz.fault ? "var(--ok)" : "var(--bad)" }}>
                {picked === quiz.fault ? t["quiz.right"] : fmt(t["quiz.wrong"], { answer: t[`q.${quiz.fault}`] })}
              </strong>{" "}
              {caption}
            </p>
          )}
          {picked && <button className="btn primary" onClick={next}>{t["quiz.next"]}</button>}
        </div>
      )}
      {mode === "explore" && (
        <p className="viz-sub" style={{ marginTop: 12, color: "var(--text)" }} aria-live="polite">
          <strong>{t[`f.${fault}`]}.</strong> {caption}
        </p>
      )}
      <p className="viz-sub" style={{ marginTop: 6 }}>{t["note"]}</p>
    </div>
  );
}
