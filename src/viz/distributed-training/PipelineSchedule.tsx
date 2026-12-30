import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { pipelineSchedule, type Schedule } from "./logic";
import { useWidth } from "./useWidth";

const SCHEDS: Schedule[] = ["gpipe", "1f1b", "interleaved"];
const V = 2; // chunks per GPU in the interleaved schedule
const TF = 1, TB = 2; // forward and backward time of one micro-batch on one stage (backward ≈ 2× forward, an assumption)

interface Cfg { sched: Schedule; p: number; m: number }
// Guided tour. Captions are computed from the generated timelines.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "gpipe", cfg: { sched: "gpipe", p: 4, m: 4 } },
  { key: "more", cfg: { sched: "gpipe", p: 4, m: 16 } },
  { key: "1f1b", cfg: { sched: "1f1b", p: 4, m: 16 } },
  { key: "inter", cfg: { sched: "interleaved", p: 4, m: 16 } },
];

/** 8.57% → "8.6", 15.8% → "16". */
const pct = (x: number) => (x * 100 < 9.95 ? (x * 100).toFixed(1) : String(Math.round(x * 100)));
const n1 = (x: number) => String(Math.round(x * 10) / 10);

/** t = strings from src/i18n/viz/distributed-training.yaml under "pipe." */
export default function PipelineSchedule({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(STEPS[0].cfg);
  const [tour, setTour] = useState<number | null>(0);
  // The SVG is drawn at its real pixel width, so text stays readable and the timeline shrinks to fit (no sideways scroll).
  const [wrap, w] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step (larger N belong to the planner on the same page and are ignored).
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);

  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const { sched, p, m: mChosen } = cfg;
  const r = useMemo(() => pipelineSchedule(p, mChosen, sched, V, TF, TB), [p, mChosen, sched]);
  const m = r.m;
  // the other schedules at the same p, m, for the captions
  const ref1 = useMemo(() => pipelineSchedule(p, m, "1f1b", V, TF, TB), [p, m]);
  const refG = useMemo(() => pipelineSchedule(p, m, "gpipe", V, TF, TB), [p, m]);

  const vv = r.v;
  const cfText = sched === "interleaved"
    ? `(p−1)/(v·m+p−1) = ${p - 1}/${vv * m + p - 1}`
    : `(p−1)/(m+p−1) = ${p - 1}/${m + p - 1}`;
  const firstStartLast = Math.min(...r.ops.filter((o) => o.stage === p - 1).map((o) => o.start));
  // smallest m with bubble ≤ 10%: (p−1)/(v·m+p−1) ≤ 0.1 ⇔ m ≥ 9(p−1)/v; interleaved also needs m to be a multiple of p
  const m10raw = Math.ceil((9 * (p - 1)) / vv);
  const m10 = sched === "interleaved" ? Math.ceil(m10raw / p) * p : m10raw;

  const vars = {
    p, m, v: vv, pm1: p - 1, mp: vv * m + p - 1, bubble: pct(r.bubble), cf: pct(r.closedForm), cfText, makespan: n1(r.makespan),
    ideal: n1(r.ideal), peak: n1(r.peak[0]), gpeak: n1(refG.peak[0]), p1: n1(ref1.peak[0]), b1: pct(ref1.bubble), mk1: n1(ref1.makespan),
    wait: n1(firstStartLast), sched: t[`sched.${sched}`], m10, vs: p * vv, next: p + 1,
  };
  const caption = tour !== null ? fmt(t[`cap.${STEPS[tour].key}`], vars)
    : fmt(t["cap.free"], vars) + " " + (r.bubble <= 0.1 ? t["cap.free_ok"] : fmt(t["cap.free_hint"], vars));

  // ---------- geometry (1 SVG unit = 1 CSS pixel) ----------
  const ml = 46, mr = 10, rowH = 22, rowGap = 5, top = 4;
  const PW = w - ml - mr;
  const xMax = 3 * (m + p - 1); // GPipe / 1F1B makespan: a shared scale, so a shorter schedule looks shorter
  const sx = (x: number) => ml + (x / xMax) * PW;
  const tlH = top + p * (rowH + rowGap);
  const axisY = tlH + 12;
  const memTitle = axisY + 34, memTop = memTitle + 16, memH = 48;
  const H = memTop + memH + 18;
  const yMax = Math.max(m, ...r.peak); // memory strip scale: GPipe's peak (m), so the 1F1B drop is visible
  const sy = (n: number) => memTop + memH - (n / yMax) * memH;
  const tickStep = [1, 2, 5, 10, 20].find((s) => xMax / s <= Math.max(4, PW / 55)) ?? 20;
  const ticks = Array.from({ length: Math.floor(xMax / tickStep) + 1 }, (_, i) => i * tickStep);
  const tr = reduce ? undefined : "transform .45s ease";

  const fillOf = (kind: "F" | "B", chunk: number) => {
    const base = kind === "F" ? "var(--neg)" : "var(--pos)";
    return chunk === 0 ? base : `color-mix(in oklab, ${base} 50%, var(--surface))`;
  };
  const series = r.series[0];
  const memPath = series.map((s, i) => `${i ? "H" : "M"}${sx(s.t).toFixed(1)}${i ? "" : `,${sy(0)}`}V${sy(s.n).toFixed(1)}`).join("");
  const peakAt = series.find((s) => s.n === r.peak[0])!;

  const range = (label: string, value: number, min: number, max: number, on: (v: number) => void, aria: string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px", minWidth: 0 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 22, flex: "none", fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 320 }} type="range" min={min} max={max} step={1} value={value}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["simplified"]}
        </span>
        {t["sub"]}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
            onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
          <span className="seg" role="group" aria-label={t["tour"]}>
            {STEPS.map((s, i) => (
              <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${s.key}`]}
                aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: t[`step.${s.key}`] })}>{i + 1}</button>
            ))}
          </span>
          <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEPS.length - 1}
            onClick={() => go(tour === null ? 0 : Math.min(STEPS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 12 }}>
        <span className="seg" role="group" aria-label={t["sched_aria"]}>
          {SCHEDS.map((s) => <button key={s} aria-pressed={s === sched} onClick={() => set({ sched: s })}>{t[`sched.${s}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        {range(t["p"], p, 2, 8, (v) => set({ p: v }), t["p_aria"])}
        {range(t["m"], mChosen, 1, 16, (v) => set({ m: v }), t["m_aria"])}
      </div>
      {m !== mChosen && <p style={{ fontSize: 13, color: "var(--warn)", margin: "0 0 8px" }}>{fmt(t["m_rounded"], { m, chosen: mChosen, p })}</p>}

      <div ref={wrap} style={{ width: "100%", minWidth: 0 }}>
        <svg viewBox={`0 0 ${w} ${H}`} width="100%" style={{ display: "block", fontSize: 11 }} role="img"
          aria-label={fmt(t["chart_aria"], vars)}>
          <defs>
            <pattern id="dt-pipe-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="6" height="6" fill="var(--surface-2)" />
              <line x1="0" y1="0" x2="0" y2="6" stroke="var(--muted)" strokeWidth="1.5" opacity="0.45" />
            </pattern>
          </defs>
          {/* rows: idle background (bubble) up to the end of the schedule */}
          {Array.from({ length: p }, (_, i) => {
            const y = top + i * (rowH + rowGap);
            return (
              <g key={i}>
                <text x={ml - 6} y={y + rowH / 2 + 4} textAnchor="end" fill="var(--muted)">{fmt(t["gpu"], { i: i + 1 })}</text>
                <rect x={ml} y={y} width={sx(r.makespan) - ml} height={rowH} fill="url(#dt-pipe-hatch)" />
              </g>
            );
          })}
          {r.ops.map((o) => {
            const x = sx(o.start), bw = sx(o.end) - sx(o.start), y = top + o.stage * (rowH + rowGap);
            const label = String(o.mb + 1);
            const showLabel = bw >= 6 + 6.5 * label.length;
            return (
              <g key={`${o.kind}-${o.stage}-${o.chunk}-${o.mb}`} style={{ transform: `translate(${x}px, ${y}px)`, transition: tr }}>
                <rect x={0.4} y={0} width={Math.max(0.6, bw - 0.8)} height={rowH} rx={Math.min(3, bw / 4)} fill={fillOf(o.kind, o.chunk)} />
                {showLabel && (
                  <text x={bw / 2} y={rowH / 2 + 4} textAnchor="middle" fontSize={10.5} fontWeight={600}
                    fill={o.chunk === 0 ? "var(--surface)" : "var(--text)"}>{label}</text>
                )}
              </g>
            );
          })}
          {/* end of the step */}
          <line x1={sx(r.makespan)} x2={sx(r.makespan)} y1={top - 2} y2={tlH} stroke="var(--text)" strokeWidth={1.5} />
          {/* time axis */}
          <line x1={ml} x2={ml + PW} y1={tlH + 1} y2={tlH + 1} stroke="var(--border)" />
          {ticks.map((v) => (
            <text key={v} x={sx(v)} y={axisY} textAnchor={v === 0 ? "start" : "middle"} fill="var(--muted)" fontSize={10}>{v}</text>
          ))}
          <text x={ml + PW} y={axisY + 12} textAnchor="end" fill="var(--muted)" fontSize={10}>{t["axis"]}</text>

          {/* activations held on GPU 1 */}
          <text x={ml} y={memTitle} fill="var(--muted)" fontSize={10.5}>{t["mem.title"]}</text>
          <line x1={ml} x2={ml + PW} y1={sy(0)} y2={sy(0)} stroke="var(--border)" />
          <line x1={ml} x2={ml + PW} y1={sy(yMax)} y2={sy(yMax)} stroke="var(--border)" strokeDasharray="2 4" />
          <text x={ml - 6} y={sy(yMax) + 4} textAnchor="end" fill="var(--muted)" fontSize={10}>{n1(yMax)}</text>
          <text x={ml - 6} y={sy(0) + 4} textAnchor="end" fill="var(--muted)" fontSize={10}>0</text>
          <path d={`${memPath}V${sy(0)}Z`} fill="var(--accent)" opacity={0.16} />
          <path d={memPath} fill="none" stroke="var(--accent)" strokeWidth={1.8} strokeLinejoin="round" />
          {(() => {
            const px = sx(peakAt.t), right = px > ml + PW * 0.6;
            return (
              <text x={px + (right ? -4 : 4)} y={sy(r.peak[0]) - 4} textAnchor={right ? "end" : "start"}
                fill="var(--accent)" fontWeight={650} fontSize={10.5} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">
                {fmt(t["mem.peak"], { n: n1(r.peak[0]) })}
              </text>
            );
          })()}
        </svg>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 6 }}>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}><Box fill="var(--neg)" />{t["legend.f"]}</span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}><Box fill="var(--pos)" />{t["legend.b"]}</span>
        {sched === "interleaved" && (
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <Box fill="color-mix(in oklab, var(--neg) 50%, var(--surface))" /><Box fill="color-mix(in oklab, var(--pos) 50%, var(--surface))" />{t["legend.chunk2"]}
          </span>
        )}
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={14} height={12} aria-hidden="true"><rect width={14} height={12} rx={2} fill="url(#dt-pipe-hatch)" stroke="var(--border)" /></svg>{t["legend.bubble"]}
        </span>
        <span>{t["legend.num"]}</span>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.makespan"]}</div><div className="v">{n1(r.makespan)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.ideal"], { ideal: n1(r.ideal) })}</div></div>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.bubble"]}</div><div className="v">{pct(r.bubble)}%</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{t["stat.measured"]}</div></div>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.closed"]}</div><div className="v">{pct(r.closedForm)}%</div>
          <div style={{ fontSize: 12, color: "var(--muted)", fontFamily: "var(--mono)" }}>{cfText}</div></div>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.peak"]}</div><div className="v">{n1(r.peak[0])}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{t["stat.peak_sub"]}</div></div>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Box({ fill }: { fill: string }) {
  return <svg width={12} height={12} aria-hidden="true"><rect width={12} height={12} rx={2} fill={fill} /></svg>;
}
