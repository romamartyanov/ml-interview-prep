import { scaleLinear, scaleLog } from "d3-scale";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import {
  CANARY_PRESETS, POWER, ROLL, STRATEGIES, requiredNewN, rollout, rolloutLane, stagePower, stageStarts,
  type Lane, type RolloutCfg, type Strategy,
} from "./logic";
import { Badge, Panel, Range, Seg, Swatch, Tour, n0, nearest, stepFrom } from "./ui";

type Preset = keyof typeof CANARY_PRESETS;
interface Cfg { p0: number; p1: number; latReg: number; clickDrop: number; perMin: number; preset: Preset; alpha: number; focus: Strategy }
const BASE: Cfg = { p0: 0.01, p1: 0.02, latReg: 0, clickDrop: 0, perMin: 1000, preset: "standard", alpha: 0.05, focus: "canary" };
// Guided tour: each step is a full setting of the controls. Captions are computed from logic for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "exposure", cfg: BASE },
  { key: "small", cfg: { ...BASE, p1: 0.012 } },
  { key: "shadow", cfg: { ...BASE, p1: 0.01, clickDrop: 0.1, focus: "shadow" } },
  { key: "bluegreen", cfg: { ...BASE, p1: 0.05, focus: "bluegreen" } },
];
const P0S = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05];
const P1S = [0.001, 0.002, 0.005, 0.01, 0.011, 0.012, 0.015, 0.02, 0.03, 0.05, 0.1, 0.3];
const LATS = [0, 10, 20, 50, 100, 200];
const DROPS = [0, 0.01, 0.02, 0.05, 0.1, 0.2];
const TRAFFIC = [100, 300, 1000, 3000, 10000, 30000];
const ALPHAS = [0.1, 0.05, 0.01] as const;
const PRESETS = Object.keys(CANARY_PRESETS) as Preset[];
const COLOR: Record<Strategy, string> = { bigbang: "var(--pos)", canary: "var(--accent)", bluegreen: "var(--lead)", shadow: "var(--muted)" };
const BAD = "var(--bad)";

/** 0.012 → "1.2", 0.01 → "1", 0.001 → "0.1". */
const pp = (x: number) => String(Number((x * 100).toFixed(2)));
const toCfg = (c: Cfg): RolloutCfg => ({ p0: c.p0, p1: c.p1, latReg: c.latReg, clickDrop: c.clickDrop, perMin: c.perMin, stages: CANARY_PRESETS[c.preset], alpha: c.alpha });

/** t = strings from src/i18n/viz/model-serving.yaml under "ro." */
export default function RolloutSim({ t }: { t: Record<string, string> }) {
  const [cfg, setCfg] = useState<Cfg>(STEPS[0].cfg);
  const [tour, setTour] = useState<number | null>(0);
  // ?rstep=N opens only this chart's tour step; ?step=N (shared with the lab above) works too when rstep is absent.
  useEffect(() => {
    const i = stepFrom(["rstep", "step"], STEPS.length);
    if (i !== null) { setCfg(STEPS[i].cfg); setTour(i); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };
  const focus = (s: Strategy) => setCfg((o) => ({ ...o, focus: s })); // highlighting does not leave the tour

  const rc = toCfg(cfg);
  const res = useMemo(() => rollout(rc), [cfg.p0, cfg.p1, cfg.latReg, cfg.clickDrop, cfg.perMin, cfg.preset, cfg.alpha]);
  const { H, lanes } = res;
  const stages = rc.stages;
  const name = (s: Strategy) => t[`s.${s}`];
  const when = (l: Lane) => (l.detect === null ? t["never"] : fmt(t["at_min"], { m: l.detect }));
  const key = tour === null ? null : STEPS[tour].key;
  const minutesText = (m: number) => (!Number.isFinite(m) ? t["forever"] : m >= 120 ? fmt(t["hours"], { h: (m / 60).toFixed(m >= 1200 ? 0 : 1) }) : fmt(t["minutes"], { m }));
  const stageOf = (l: Lane) => {
    if (l.detect === null) return "";
    const starts = stageStarts(stages);
    let i = 0;
    starts.forEach((s, k) => { if (l.detect! - 1 >= s) i = k; });
    return pp(stages[i].share);
  };

  // ---------- caption ----------
  const caption = (() => {
    const { bigbang: bb, canary: ca, bluegreen: bg, shadow: sh } = lanes;
    if (key === "exposure") {
      return fmt(t["cap.exposure"], {
        p0: pp(cfg.p0), p1: pp(cfg.p1), N: n0(cfg.perMin), tb: bb.detect ?? "—", rd: ROLL.redeployMin, eb: n0(bb.exposed), xb: n0(bb.extraErrors),
        tc: ca.detect ?? "—", sc: stageOf(ca), ec: n0(ca.exposed), xc: n0(ca.extraErrors), ratio: (bb.exposed / Math.max(1, ca.exposed)).toFixed(0),
        sh: ROLL.shiftMin,
      });
    }
    if (key === "small") {
      const st = stagePower(rc, 0);
      const s0 = stages[0];
      const tail = ca.detect === null
        ? fmt(t["cap.small_never"], { H, ec: n0(ca.exposed), xc: n0(ca.extraErrors) })
        : fmt(t["cap.small_late"], { tc: ca.detect, sc: stageOf(ca), ec: n0(ca.exposed), xc: n0(ca.extraErrors) });
      return fmt(t["cap.small"], {
        p0: pp(cfg.p0), p1: pp(cfg.p1), s: pp(s0.share), N: n0(cfg.perMin), m: s0.minutes, n: n0(st.nNew),
        e1: (st.nNew * cfg.p1).toFixed(1), e0: (st.nNew * cfg.p0).toFixed(1), a: cfg.alpha, pw: Math.round(POWER * 100),
        perArm: n0(st.perArm), need: minutesText(st.minutes), needN: Number.isFinite(st.needN) ? n0(st.needN) : "∞", rest: pp(1 - s0.share),
      }) + " " + tail;
    }
    if (key === "shadow") {
      const errCfg = { ...rc, p1: STEPS[0].cfg.p1, clickDrop: 0 };
      const shErr = rolloutLane(errCfg, "shadow");
      const shLat = rolloutLane({ ...rc, latReg: 100, clickDrop: 0 }, "shadow");
      return fmt(t["cap.shadow"], {
        mirror: Math.round(ROLL.mirror * 100), p1e: pp(errCfg.p1), p0: pp(cfg.p0), ts: shErr.detect ?? "—", tl: shLat.detect ?? "—", lat: 100,
        latN: n0(ROLL.latMinN), c0: pp(ROLL.click0), c1: pp(ROLL.click0 * (1 - cfg.clickDrop)),
        shOk: sh.detect === null ? t["cap.shadow_pass"] : fmt(t["cap.shadow_caught"], { m: sh.detect }),
        tc: ca.detect ?? "—", ec: n0(ca.exposed), tb: bb.detect ?? "—", eb: n0(bb.exposed), H,
      });
    }
    if (key === "bluegreen") {
      const smokeNeed = requiredNewN(cfg.p0, cfg.p1, cfg.perMin * ROLL.smokeMin, cfg.alpha);
      const crash = rolloutLane({ ...rc, p1: 0.3 }, "bluegreen");
      return fmt(t["cap.bluegreen"], {
        sn: ROLL.smokeN, sm: ROLL.smokeMin, p0: pp(cfg.p0), p1: pp(cfg.p1), need: Number.isFinite(smokeNeed) ? n0(smokeNeed) : "∞",
        smoke: bg.reason === "smoke" ? t["cap.bg_smoke_caught"] : t["cap.bg_smoke_pass"],
        sw: ROLL.smokeMin, tg: bg.detect ?? "—", sh: ROLL.shiftMin, eg: n0(bg.exposed), eb: n0(bb.exposed), rd: ROLL.redeployMin,
        ec: n0(ca.exposed), tc: ca.detect ?? "—", crash: crash.reason === "smoke" ? t["cap.bg_crash"] : "",
      });
    }
    const l = lanes[cfg.focus];
    if (l.detect === null) return fmt(t["cap.free_never"], { s: name(cfg.focus), H, e: n0(l.exposed), x: n0(l.extraErrors) });
    return fmt(t["cap.free"], { s: name(cfg.focus), m: l.detect, why: t[`why.${l.reason}`], e: n0(l.exposed), x: n0(l.extraErrors) });
  })();

  const hasErr = cfg.p1 > cfg.p0;
  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub"><Badge>{t["badge"]}</Badge>{t["sub"]}</p>

      <Tour t={t} keys={STEPS.map((s) => s.key)} tour={tour} go={go} caption={caption} />

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 250px), 1fr))", gap: "2px 18px", marginTop: 12 }}>
        <Seg label={t["focus"]} value={cfg.focus} options={STRATEGIES} name={name} on={focus} />
        <Seg label={t["preset"]} value={cfg.preset} options={PRESETS} name={(p) => t[`preset.${p}`]} on={(preset) => set({ preset })} />
        <Range label={t["p0"]} value={`${pp(cfg.p0)}%`} aria={t["p0_aria"]} min={0} max={P0S.length - 1} step={1}
          pos={nearest(P0S, cfg.p0)} on={(v) => set({ p0: P0S[v] })} />
        <Range label={t["p1"]} value={`${pp(cfg.p1)}%`} aria={t["p1_aria"]} min={0} max={P1S.length - 1} step={1}
          pos={nearest(P1S, cfg.p1)} on={(v) => set({ p1: P1S[v] })} />
        <Range label={t["lat"]} value={`+${cfg.latReg} ${t["ms"]}`} aria={t["lat_aria"]} min={0} max={LATS.length - 1} step={1}
          pos={nearest(LATS, cfg.latReg)} on={(v) => set({ latReg: LATS[v] })} />
        <Range label={t["drop"]} value={cfg.clickDrop > 0 ? `−${pp(cfg.clickDrop)}%` : "0%"} aria={t["drop_aria"]} min={0} max={DROPS.length - 1} step={1}
          pos={nearest(DROPS, cfg.clickDrop)} on={(v) => set({ clickDrop: DROPS[v] })} />
        <Range label={t["traffic"]} value={fmt(t["per_min"], { v: n0(cfg.perMin) })} aria={t["traffic_aria"]} min={0} max={TRAFFIC.length - 1} step={1}
          pos={nearest(TRAFFIC, cfg.perMin)} on={(v) => set({ perMin: TRAFFIC[v] })} />
        <Seg label={t["alpha"]} value={cfg.alpha} options={ALPHAS} name={(a) => String(a)} on={(alpha) => set({ alpha })} />
      </div>
      <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "var(--muted)" }}>
        {fmt(t["schedule"], { s: stages.map((s) => `${pp(s.share)}%`).join(" → "), m: stages.map((s) => s.minutes).join("/") })}{" "}
        {fmt(t["guard_hint"], { a: cfg.alpha, pw: Math.round(POWER * 100), tol: ROLL.latTol, n: n0(ROLL.latMinN), c0: pp(ROLL.click0) })}
      </p>

      {/* can each stage catch the error change on its own? */}
      <div style={{ marginTop: 10, fontSize: 13 }}>
        <div style={{ color: "var(--muted)", marginBottom: 4 }}>
          {hasErr ? fmt(t["stages"], { p0: pp(cfg.p0), p1: pp(cfg.p1) }) : t["stages_none"]}
        </div>
        {hasErr && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {stages.filter((s) => s.share < 1).map((s, i) => {
              const st = stagePower(rc, i);
              return (
                <span key={i} style={{
                  border: `1px solid ${st.enough ? "var(--ok)" : "var(--border)"}`, borderRadius: 6, padding: "2px 8px", background: "var(--surface-2)",
                  fontVariantNumeric: "tabular-nums",
                }}>
                  {fmt(t["chip"], { s: pp(s.share), m: s.minutes, n: n0(st.nNew) })}{" "}
                  <strong style={{ color: st.enough ? "var(--ok)" : BAD }}>
                    {st.enough ? t["chip_ok"] : fmt(t["chip_no"], { need: minutesText(st.minutes) })}
                  </strong>
                </span>
              );
            })}
          </div>
        )}
      </div>

      <Panel title={t["lanes"]} sub={fmt(t["lanes_sub"], { H })}>
        <Lanes t={t} lanes={lanes} H={H} cfg={rc} focus={cfg.focus} onFocus={focus} name={name} when={when} />
      </Panel>

      <Panel title={t["cum"]} sub={t["cum_sub"]}>
        <Cumulative t={t} lanes={lanes} H={H} focus={cfg.focus} name={name} />
      </Panel>

      <Panel title={t["table"]}>
        <Table t={t} lanes={lanes} focus={cfg.focus} name={name} when={when} clicks={cfg.clickDrop > 0} />
      </Panel>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>
        {fmt(t["note"], { rd: ROLL.redeployMin, sh: ROLL.shiftMin, sn: ROLL.smokeN, sm: ROLL.smokeMin, tol: ROLL.latTol, n: n0(ROLL.latMinN), c0: pp(ROLL.click0) })}
      </p>
    </div>
  );
}

// ---------- timeline: user share on the new version, per strategy ----------
function Lanes({ t, lanes, H, cfg, focus, onFocus, name, when }: {
  t: Record<string, string>; lanes: Record<Strategy, Lane>; H: number; cfg: RolloutCfg; focus: Strategy; onFocus: (s: Strategy) => void;
  name: (s: Strategy) => string; when: (l: Lane) => string;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(640, 260);
  const narrow = w < 540;
  const ml = 8, mr = 8, head = narrow ? 30 : 17, band = 30, gap = 14, laneH = head + band + gap, mt = 2, mb = 26;
  const Ht = mt + STRATEGIES.length * laneH + mb;
  const sx = scaleLinear().domain([0, H]).range([ml, w - mr]);
  const xTicks = sx.ticks(Math.max(3, Math.floor((w - ml - mr) / 60)));
  const starts = stageStarts(cfg.stages);
  return (
    <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
      <svg viewBox={`0 0 ${w} ${Ht}`} width="100%" role="img" style={{ display: "block", fontSize: 10.5 }}
        aria-label={fmt(t["lanes_aria"], {
          list: STRATEGIES.map((s) => `${name(s)}: ${when(lanes[s])}, ${n0(lanes[s].exposed)}`).join("; "),
        })}>
        {STRATEGIES.map((s, k) => {
          const l = lanes[s];
          const y0 = mt + k * laneH;
          const yb = y0 + head, yB = yb + band;
          // height ∝ √share, so the 1% and 5% canary stages stay visible next to 100%
          const h = (v: number) => yB - Math.sqrt(v) * band;
          // step area of the user share, split into normal minutes and rollback minutes (still exposed, after detection)
          const area = (pick: (t: number) => boolean) => {
            let d = "";
            l.share.forEach((v, m) => { if (v > 0 && pick(m)) d += `M${sx(m)},${yB}V${h(v)}H${sx(m + 1)}V${yB}Z`; });
            return d;
          };
          const inRollback = (m: number) => l.detect !== null && m >= l.detect && (l.back === null || m < l.back);
          const sideLevel = l.side.map((v, m) => ({ v, m })).filter((x) => x.v > 0);
          const result = l.detect === null
            ? fmt(t[s === "shadow" ? "lane_shadow_pass" : "lane_never"], { H, e: n0(l.exposed) })
            : fmt(t["lane_caught"], { m: l.detect, why: t[`why.${l.reason}`], e: n0(l.exposed) });
          const on = focus === s;
          return (
            <g key={s} onClick={() => onFocus(s)} style={{ cursor: "pointer" }}>
              {on && <rect x={2} y={y0 - 1} width={w - 4} height={laneH - gap + 4} rx={6} fill="var(--accent-soft)" opacity={0.7} />}
              <text x={ml} y={y0 + 11} fill="var(--text)" fontWeight={on ? 700 : 600} fontSize={11.5}>
                <tspan fill={COLOR[s]}>■ </tspan>{name(s)}
                {!narrow && <tspan fill={l.detect === null && s !== "shadow" ? BAD : "var(--muted)"} fontWeight={400} fontSize={10.5}>{"  ·  " + result}</tspan>}
              </text>
              {narrow && <text x={ml} y={y0 + 24} fill={l.detect === null && s !== "shadow" ? BAD : "var(--muted)"}>{result}</text>}
              <rect x={sx(0)} y={yb} width={sx(H) - sx(0)} height={band} fill="var(--surface-2)" />
              <line x1={sx(0)} x2={sx(H)} y1={yb} y2={yb} stroke="var(--border)" strokeDasharray="2 3" />
              <path d={area((m) => !inRollback(m))} fill={COLOR[s]} opacity={0.68} />
              <path d={area(inRollback)} fill={BAD} opacity={0.7} />
              {sideLevel.length > 0 && (
                <g>
                  <path d={sideLevel.map(({ v, m }) => `M${sx(m)},${yB}V${h(v) + 1}H${sx(m + 1)}V${yB}Z`).join("")} fill={COLOR.shadow} opacity={0.16} />
                  <path d={sideLevel.map(({ v, m }) => `M${sx(m)},${h(v) + 1}H${sx(m + 1)}`).join("")} stroke={COLOR.shadow} strokeWidth={1.6} strokeDasharray="4 3" />
                  {(() => {
                    const label = t[s === "shadow" ? "mirror" : "smoke"];
                    const x0 = sx(sideLevel[0].m), x1 = sx(sideLevel[sideLevel.length - 1].m + 1);
                    const fits = x1 - x0 >= label.length * 4.8 + 5;
                    const after = Math.max(x1, l.detect !== null ? sx(l.detect) : 0) + 5; // outside the area, past the red line
                    return (
                      <text x={fits ? x0 + 3 : after} y={yB - 9} fill="var(--muted)" fontSize={9.5} stroke="var(--surface-2)" strokeWidth={2.5} paintOrder="stroke">
                        {label}
                      </text>
                    );
                  })()}
                </g>
              )}
              {s === "canary" && starts.map((st, i) => {
                const x = sx(st);
                const room = (i + 1 < starts.length ? sx(starts[i + 1]) : sx(H)) - x;
                return (
                  <g key={i}>
                    <line x1={x} x2={x} y1={yb} y2={yB} stroke="var(--border)" />
                    {room > 26 && (l.back === null || st < l.back) && !(l.detect !== null && sx(l.detect) >= x && sx(l.detect) - x < 30) && (
                      <text x={x + 3} y={yb + 10} fill="var(--text)" fontSize={9.5} stroke="var(--surface-2)" strokeWidth={2.5} paintOrder="stroke">
                        {`${pp(cfg.stages[i].share)}%`}
                      </text>
                    )}
                  </g>
                );
              })}
              {l.detect !== null && (
                <g>
                  <line x1={sx(l.detect)} x2={sx(l.detect)} y1={yb - 1} y2={yB + 3} stroke={BAD} strokeWidth={2.2} />
                  <path d={`M${sx(l.detect) - 4},${yB + 8}h8l-4,-5z`} fill={BAD} />
                </g>
              )}
            </g>
          );
        })}
        {xTicks.map((v) => <text key={v} x={sx(v)} y={Ht - mb + 13} textAnchor="middle" fill="var(--muted)">{v}</text>)}
        <text x={w - mr} y={Ht - 3} textAnchor="end" fill="var(--muted)">{t["minutes_x"]}</text>
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, marginTop: 4, color: "var(--muted)" }}>
        <span><span style={{ display: "inline-block", width: 12, height: 10, background: "var(--accent)", opacity: 0.68, verticalAlign: "middle" }} /> {t["leg.share"]}</span>
        <span><span style={{ display: "inline-block", width: 12, height: 10, background: BAD, opacity: 0.7, verticalAlign: "middle" }} /> {t["leg.rollback"]}</span>
        <span><Swatch color={COLOR.shadow} dash="4 3" width={2} /> {t["leg.side"]}</span>
        <span><span style={{ color: BAD }}>▲</span> {t["leg.caught"]}</span>
      </div>
    </div>
  );
}

// ---------- cumulative user requests on the new version (log scale) ----------
function Cumulative({ t, lanes, H, focus, name }: {
  t: Record<string, string>; lanes: Record<Strategy, Lane>; H: number; focus: Strategy; name: (s: Strategy) => string;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(640, 260);
  const ml = 44, mr = 12, mt = 10, mb = 28, Hc = 200;
  const max = Math.max(10, ...STRATEGIES.map((s) => lanes[s].exposed));
  const top = Math.pow(10, Math.ceil(Math.log10(max)));
  const sx = scaleLinear().domain([0, H]).range([ml, w - mr]);
  const sy = scaleLog().domain([1, top]).range([Hc - mb, mt]).clamp(true);
  const yTicks = Array.from({ length: Math.round(Math.log10(top)) + 1 }, (_, i) => Math.pow(10, i));
  const xTicks = sx.ticks(Math.max(3, Math.floor((w - ml - mr) / 60)));
  const kfmt = (v: number) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1e3 ? `${v / 1e3}k` : String(v));
  const shown = STRATEGIES.filter((s) => s !== "shadow");
  return (
    <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
      <svg viewBox={`0 0 ${w} ${Hc}`} width="100%" role="img" style={{ display: "block", fontSize: 10.5 }}
        aria-label={fmt(t["cum_aria"], { list: STRATEGIES.map((s) => `${name(s)} ${n0(lanes[s].exposed)}`).join(", ") })}>
        <rect x={ml} y={mt} width={w - ml - mr} height={Hc - mb - mt} fill="none" stroke="var(--border)" />
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={ml} x2={w - mr} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3.5} textAnchor="end" fill="var(--muted)">{kfmt(v)}</text>
          </g>
        ))}
        {xTicks.map((v) => <text key={v} x={sx(v)} y={Hc - mb + 13} textAnchor="middle" fill="var(--muted)">{v}</text>)}
        <text x={w - mr} y={Hc - 3} textAnchor="end" fill="var(--muted)">{t["minutes_x"]}</text>
        {shown.map((s) => {
          const l = lanes[s];
          let d = "";
          let started = false;
          l.cum.forEach((v, m) => {
            if (v < 1) return;
            d += `${started ? "L" : "M"}${sx(m + 1).toFixed(1)},${sy(v).toFixed(1)}`;
            started = true;
          });
          const on = focus === s;
          return <path key={s} d={d} fill="none" stroke={COLOR[s]} strokeWidth={on ? 3 : 1.8} opacity={on ? 1 : 0.6} strokeLinejoin="round" />;
        })}
        {shown.map((s) => {
          const l = lanes[s];
          if (l.detect === null || l.cum[l.detect - 1] < 1) return null;
          return <circle key={s} cx={sx(l.detect)} cy={sy(l.cum[l.detect - 1])} r={4} fill="var(--surface)" stroke={BAD} strokeWidth={2} />;
        })}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, marginTop: 4 }}>
        {shown.map((s) => <span key={s}><Swatch color={COLOR[s]} width={focus === s ? 3 : 2} /> {name(s)}</span>)}
        <span style={{ color: "var(--muted)" }}>{t["cum_shadow"]}</span>
        <span style={{ color: "var(--muted)" }}><span style={{ color: BAD }}>○</span> {t["leg.caught"]}</span>
      </div>
    </div>
  );
}

// ---------- comparison table ----------
function Table({ t, lanes, focus, name, when, clicks }: {
  t: Record<string, string>; lanes: Record<Strategy, Lane>; focus: Strategy; name: (s: Strategy) => string; when: (l: Lane) => string; clicks: boolean;
}) {
  const [ref, w] = useWidth<HTMLDivElement>(640, 200);
  const narrow = w < 520;
  const cols = narrow ? "repeat(5, minmax(0, 1fr))" : "minmax(0, 1.3fr) repeat(5, minmax(0, 1fr))";
  const row = (head: boolean) => ({
    display: "grid", gridTemplateColumns: cols, gap: narrow ? "2px 6px" : 8, alignItems: "baseline", padding: "5px 2px",
    borderTop: head ? "none" : "1px solid var(--border)",
    // long headers (e.g. Russian) must wrap inside their narrow column at 375px
    ...(head ? ({ fontSize: 11.5, color: "var(--muted)", hyphens: "auto", overflowWrap: "anywhere" } as const) : {}),
  }) as const;
  const num = { textAlign: "right", fontVariantNumeric: "tabular-nums" } as const;
  return (
    <div ref={ref} role="table" aria-label={t["table"]} style={{ fontSize: 13 }}>
      <div role="row" style={row(true)}>
        {!narrow && <span role="columnheader">{t["col.strategy"]}</span>}
        <span role="columnheader" style={num}>{t["col.exposed"]}</span>
        <span role="columnheader" style={num}>{clicks ? t["col.bad_clicks"] : t["col.bad"]}</span>
        <span role="columnheader" style={num}>{t["col.when"]}</span>
        <span role="columnheader" style={num}>{t["col.double"]}</span>
        <span role="columnheader" style={num}>{t["col.users"]}</span>
      </div>
      {STRATEGIES.map((s) => {
        const l = lanes[s];
        return (
          <div role="row" key={s} style={{ ...row(false), background: focus === s ? "var(--accent-soft)" : undefined, borderRadius: 4 }}>
            <span role="cell" style={{ fontWeight: focus === s ? 700 : 500, gridColumn: narrow ? "1 / -1" : undefined, minWidth: 0 }}>
              <span style={{ color: COLOR[s] }}>■</span> {name(s)}
            </span>
            <strong role="cell" style={num}>{n0(l.exposed)}</strong>
            <span role="cell" style={num}>{n0(l.extraErrors)}{clicks && <><br /><span style={{ color: "var(--muted)", fontSize: 12 }}>{l.lostClicks >= 0.5 ? `−${n0(l.lostClicks)}` : "0"}</span></>}</span>
            <span role="cell" style={{ ...num, color: l.detect === null && s !== "shadow" ? BAD : undefined }}>{when(l)}</span>
            <span role="cell" style={num}>{l.doubleCapacity ? t["yes"] : t["no"]}</span>
            <span role="cell" style={{ ...num, color: l.userImpact ? undefined : BAD }}>{l.userImpact ? t["yes"] : t["no"]}</span>
          </div>
        );
      })}
      <p style={{ margin: "6px 0 0", fontSize: 12, color: "var(--muted)" }}>{t["table_hint"]}</p>
    </div>
  );
}

