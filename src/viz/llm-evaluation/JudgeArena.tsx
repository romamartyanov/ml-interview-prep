import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { Heatmap } from "../shared/Heatmap";
import { bootstrapRatings, btRatings, eloWinProb, rankOrder, simulateArena, winRates, type JudgeMode } from "./logic";

/** True quality of the four toy models on the Elo-like scale (mean 1000, 60 points apart). */
const TRUE = [1090, 1030, 970, 910];
const NAMES = ["A", "B", "C", "D"];
const FAVORED = 3; // "unbalanced order": model D is shown first in 90% of its battles
const SHARE = 0.9;
const PRIOR = 0.5; // half a virtual tie per pair keeps every rating finite at small battle counts
const BOOT = 200;
const PER_PAIR = [20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000];
const TRUE_WR = TRUE.map((ri, i) => TRUE.map((rj, j) => (i === j ? 0.5 : eloWinProb(ri - rj))));

const W = 340, ml = 70, mr = 38, mt = 6, ROW = 34, PW = W - ml - mr;
const H = mt + ROW * TRUE.length + 26;
const X_LO = 780, X_HI = 1220;
const sx = (r: number) => ml + ((Math.min(X_HI, Math.max(X_LO, r)) - X_LO) / (X_HI - X_LO)) * PW;

const n0 = (v: number) => v.toLocaleString("en-US").replace(/,/g, " ");
const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v))}`;

/** t = strings from src/i18n/viz/llm-evaluation.yaml under "arena." */
export default function JudgeArena({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [beta, setBeta] = useState(0.15);
  const [mode, setMode] = useState<JudgeMode>("single");
  const [unbal, setUnbal] = useState(true);
  const [ppIdx, setPpIdx] = useState(PER_PAIR.indexOf(100));
  const [seed, setSeed] = useState(1);
  const [view, setView] = useState<"judge" | "true">("judge");
  const perPair = PER_PAIR[ppIdx];

  const sim = useMemo(
    () => simulateArena({ trueRatings: TRUE, beta, perPair, mode, favored: unbal ? FAVORED : null, favoredShare: SHARE, seed }),
    [beta, perPair, mode, unbal, seed],
  );
  const fit = useMemo(() => btRatings(sim.W, PRIOR), [sim]);
  const ci = useMemo(() => bootstrapRatings(sim.battles, TRUE.length, BOOT, seed + 1000, PRIOR), [sim, seed]);
  const wr = useMemo(() => winRates(sim.W).map((row) => row.map((v) => (Number.isNaN(v) ? 0.5 : v))), [sim]);

  const name = (i: number) => fmt(t["model"], { m: NAMES[i] });
  const order = rankOrder(fit);
  const rankOk = order.every((m, k) => m === k);
  const orderStr = order.map((i) => NAMES[i]).join(" > ");
  const err = fit.map((v, i) => v - TRUE[i]);
  const worst = err.reduce((b, v, i) => (Math.abs(v) > Math.abs(err[b]) ? i : b), 0);
  const maxErr = Math.round(Math.abs(err[worst]));
  const pctFlips = sim.battles.length ? Math.round((100 * sim.flips) / sim.battles.length) : 0;
  const tr = reduce ? undefined : "transform .3s ease";
  const b100 = Math.round(beta * 100);

  // Caption: which effect is on screen, with the numbers from this run.
  const d = FAVORED;
  const dIn = ci[d].lo <= TRUE[d] && TRUE[d] <= ci[d].hi;
  let caption: string;
  if (beta === 0) caption = fmt(t["caption.nobias"], { err: maxErr, n: perPair });
  else if (mode === "both") {
    caption = fmt(t["caption.both"], { flips: pctFlips, two: 2 * b100, err: maxErr, calls: n0(sim.calls), half: n0(sim.calls / 2) });
    if (unbal) caption += " " + t["caption.both_unbal"];
  } else if (!unbal) caption = fmt(t["caption.single_bal"], { beta: beta.toFixed(2), err: maxErr });
  else {
    caption = fmt(t["caption.single_unbal"], {
      share: SHARE * 100, a: SHARE.toFixed(1), b: (1 - SHARE).toFixed(1), beta: beta.toFixed(2), shift: Math.round((2 * SHARE - 1) * beta * 100), fit: Math.round(fit[d]), true: TRUE[d], delta: signed(err[d]),
    });
    if (!rankOk) caption += " " + fmt(t["caption.rank_bad"], { order: orderStr });
    if (!dIn) caption += " " + fmt(t["caption.ci_miss"], { lo: Math.round(ci[d].lo), hi: Math.round(ci[d].hi), true: TRUE[d] });
  }

  const label = { display: "flex", alignItems: "center", gap: 8, flex: "1 1 260px", minWidth: 0 } as const;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <label style={label}>
          <span style={{ flex: "none" }}>{t["beta"]}</span>
          <strong style={{ width: 36, flex: "none", fontVariantNumeric: "tabular-nums" }}>{beta.toFixed(2)}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={0.3} step={0.01} value={beta}
            onChange={(e) => setBeta(+e.target.value)} aria-label={t["beta_aria"]} />
        </label>
        <label style={label}>
          <span style={{ flex: "none" }}>{t["per_pair"]}</span>
          <strong style={{ width: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{perPair}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={PER_PAIR.length - 1} step={1} value={ppIdx}
            onChange={(e) => setPpIdx(+e.target.value)} aria-label={t["per_pair_aria"]} aria-valuetext={String(perPair)} />
        </label>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          <button aria-pressed={mode === "single"} onClick={() => setMode("single")}>{t["mode.single"]}</button>
          <button aria-pressed={mode === "both"} onClick={() => setMode("both")}>{t["mode.both"]}</button>
        </span>
        <span className="seg" role="group" aria-label={t["order_aria"]}>
          <button aria-pressed={!unbal} onClick={() => setUnbal(false)}>{t["order.bal"]}</button>
          <button aria-pressed={unbal} onClick={() => setUnbal(true)}>{fmt(t["order.unbal"], { share: SHARE * 100 })}</button>
        </span>
        <button className="btn" onClick={() => setSeed((s) => s + 1)}>{t["rerun"]}</button>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "16px 28px", alignItems: "flex-start", margin: "6px 0 4px" }}>
        <div>
          <span className="seg" role="group" aria-label={t["view_aria"]} style={{ marginBottom: 8 }}>
            <button aria-pressed={view === "judge"} onClick={() => setView("judge")}>{t["view.judge"]}</button>
            <button aria-pressed={view === "true"} onClick={() => setView("true")}>{t["view.true"]}</button>
          </span>
          <Heatmap m={view === "judge" ? wr : TRUE_WR} rowLabels={NAMES} colLabels={NAMES} scheme="weights" cell={44} digits={2}
            animKey={view} title={t[`heat.${view}`]} />
          <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "6px 0 0", maxWidth: 230 }}>{t["heat.note"]}</p>
        </div>

        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 460 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4, fontFamily: "var(--mono)" }}>{t["chart.title"]}</figcaption>
          <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", fontSize: 11 }} role="img"
            aria-label={fmt(t["chart.aria"], { list: fit.map((v, i) => `${name(i)} ${Math.round(v)} (${TRUE[i]})`).join(", ") })}>
            {[800, 900, 1000, 1100, 1200].map((v) => (
              <g key={v}>
                <line x1={sx(v)} x2={sx(v)} y1={mt} y2={mt + ROW * TRUE.length} stroke="var(--border)" strokeDasharray={v === 1000 ? undefined : "2 4"} />
                <text x={sx(v)} y={mt + ROW * TRUE.length + 13} textAnchor="middle" fill="var(--muted)" fontSize={10}>{v}</text>
              </g>
            ))}
            <text x={ml + PW} y={H - 1} textAnchor="end" fill="var(--muted)" fontSize={10}>{t["chart.x"]}</text>
            {TRUE.map((tr0, i) => {
              const cy = mt + ROW * i + ROW / 2;
              const off = Math.abs(err[i]) >= 25;
              return (
                <g key={i}>
                  <text x={ml - 8} y={cy + 4} textAnchor="end" fill="var(--text)">{name(i)}</text>
                  <g style={{ transform: `translateX(${sx(ci[i].lo)}px)`, transition: tr }}>
                    <line x1={0} x2={0} y1={cy - 5} y2={cy + 5} stroke="var(--accent)" strokeWidth={1.5} />
                  </g>
                  <g style={{ transform: `translateX(${sx(ci[i].hi)}px)`, transition: tr }}>
                    <line x1={0} x2={0} y1={cy - 5} y2={cy + 5} stroke="var(--accent)" strokeWidth={1.5} />
                  </g>
                  <rect x={sx(ci[i].lo)} y={cy - 1.25} width={Math.max(0, sx(ci[i].hi) - sx(ci[i].lo))} height={2.5} fill="var(--accent)" opacity={0.55}
                    style={{ transition: reduce ? undefined : "x .3s ease, width .3s ease" }} />
                  <path d={`M${sx(tr0)},${cy - 7} l6,7 l-6,7 l-6,-7 z`} fill="var(--surface)" stroke="var(--text)" strokeWidth={1.4} />
                  <g style={{ transform: `translateX(${sx(fit[i])}px)`, transition: tr }}>
                    <circle cx={0} cy={cy} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1} />
                  </g>
                  <text x={W - 2} y={cy + 4} textAnchor="end" fill={off ? "var(--bad)" : "var(--muted)"} fontWeight={off ? 650 : 400}
                    style={{ fontVariantNumeric: "tabular-nums" }}>{Math.round(fit[i])}</text>
                </g>
              );
            })}
          </svg>
          <div style={{ display: "flex", gap: "4px 14px", flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
            <span><svg width="14" height="12" style={{ verticalAlign: "middle", marginRight: 5 }} aria-hidden="true"><circle cx="7" cy="6" r="4.5" fill="var(--accent)" /></svg>{t["legend.fit"]}</span>
            <span><svg width="14" height="12" style={{ verticalAlign: "middle", marginRight: 5 }} aria-hidden="true"><line x1="1" x2="13" y1="6" y2="6" stroke="var(--accent)" strokeWidth="2" /></svg>{t["legend.ci"]}</span>
            <span><svg width="14" height="14" style={{ verticalAlign: "middle", marginRight: 5 }} aria-hidden="true"><path d="M7,1 l6,6 l-6,6 l-6,-6 z" fill="var(--surface)" stroke="var(--text)" strokeWidth="1.3" /></svg>{t["legend.true"]}</span>
          </div>
        </figure>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.calls"]}</div><div className="v">{n0(sim.calls)}</div></div>
        <div className="stat"><div className="k">{t["stat.rank"]}</div>
          <div className="v" style={{ color: rankOk ? "var(--ok)" : "var(--bad)" }}>{orderStr}</div></div>
        <div className="stat"><div className="k">{t["stat.err"]}</div><div className="v">{signed(err[worst])} <span style={{ fontSize: 13, fontWeight: 500, color: "var(--muted)" }}>({NAMES[worst]})</span></div></div>
        <div className="stat"><div className="k">{t["stat.flips"]}</div>
          <div className="v">{mode === "both" ? `${pctFlips}%` : <span style={{ display: "block", fontSize: 13, fontWeight: 500, lineHeight: 1.35, marginTop: 3, color: "var(--muted)" }}>{t["stat.flips_na"]}</span>}</div></div>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, color: "var(--text)" }} aria-live="polite">{caption}</p>
      <p className="viz-sub" style={{ marginTop: 6 }}>{t["note"]}</p>
    </div>
  );
}
