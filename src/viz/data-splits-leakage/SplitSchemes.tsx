import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import {
  CV_K, NEST_INNER, SCHEMES, TOY_GROUP_SIZES, TOY_N, TOY_POS, TS_SPLITS, asymptoticMax, binomCdf, expectedBestInflation,
  expectedMaxNormal, groupKFold, kFold, nestedCV, schemeView, simulateWinner, toyTable, type Role, type Scheme,
} from "./logic";

interface Cfg { scheme: Scheme; gap: number; outer: number; M: number; n: number; p: number }
const BASE: Cfg = { scheme: "kfold", gap: 1, outer: 0, M: 20, n: 1000, p: 0.8 };
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "kfold", cfg: { ...BASE } },
  { key: "group", cfg: { ...BASE, scheme: "group" } },
  { key: "time", cfg: { ...BASE, scheme: "time", gap: 1 } },
  { key: "nested", cfg: { ...BASE, scheme: "nested", outer: 0, M: 100 } },
];
const SEED = 1;
const N_OPTIONS = [200, 1000, 5000];
const P_OPTIONS = [0.6, 0.8, 0.9];
const TRIALS = 2000;
const GROUP_NAMES = "ABCDEF";
const GROUP_FILL = ["var(--accent)", "var(--mid)", "var(--warn)", "var(--lead)", "var(--pos)", "var(--neg)"];
const ROLE_FILL: Record<Role, string> = {
  train: "color-mix(in oklab, var(--neg) 70%, var(--surface))",
  val: "var(--pos)",
  test: "var(--lead)",
  gap: "url(#ss-hatch)",
  none: "var(--surface-2)",
};
const M_TICKS = [1, 2, 5, 10, 20, 50, 100, 200];
const M_TICKS_NARROW = [1, 5, 20, 50, 200];
/** Reference values of E[max of M standard normals] for the note, computed (not typed in). */
const NOTE_VARS = {
  e2: expectedMaxNormal(2).toFixed(2), e10: expectedMaxNormal(10).toFixed(2), e100: expectedMaxNormal(100).toFixed(2),
  e20: expectedMaxNormal(20).toFixed(2), a20: asymptoticMax(20).toFixed(2),
};
const pp = (x: number, d = 2) => (x * 100).toFixed(d);
/** +0.03 / −0.03; a value that rounds to zero shows as 0.00 (no "−0.00"). */
const signed = (x: number) => (Math.abs(x * 100) < 0.005 ? "0.00" : `${x > 0 ? "+" : "−"}${pp(Math.abs(x))}`);
const rowList = (rows: number[]) => rows.map((i) => i + 1).join(", ");

/** t = strings from src/i18n/viz/data-splits-leakage.yaml under "cv." */
export default function SplitSchemes({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(STEPS[0].cfg);
  const [tour, setTour] = useState<number | null>(0);
  const [wrapG, wg] = useWidth<HTMLDivElement>(640);
  const [wrapW, ww] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step; ?cvstep=N opens only this one (the lab above also reads ?step).
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    const n = Number(q.get("cvstep") ?? q.get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const toy = useMemo(() => toyTable(), []);
  const all = useMemo(() => Array.from({ length: TOY_N }, (_, i) => i), []);
  const view = useMemo(() => schemeView(cfg.scheme, toy, { gap: cfg.gap, outer: cfg.outer, seed: SEED }), [cfg.scheme, cfg.gap, cfg.outer, toy]);
  const outerFold = useMemo(() => nestedCV(TOY_N, CV_K, NEST_INNER, SEED).outer, []);

  // ---------- scheme caption numbers ----------
  const cvVars = useMemo(() => {
    const posK = schemeView("kfold", toy, { gap: 0, outer: 0, seed: SEED }).heldPos;
    const posS = schemeView("stratified", toy, { gap: 0, outer: 0, seed: SEED }).heldPos;
    const gf = groupKFold(toy.group, CV_K);
    const sizes = Array.from({ length: CV_K }, (_, f) => gf.filter((v) => v === f).length);
    const posG = schemeView("group", toy, { gap: 0, outer: 0, seed: SEED }).heldPos;
    // a group that kFold splits over several folds (to contrast with group k-fold)
    const kf = kFold(all, CV_K, SEED);
    const spread = TOY_GROUP_SIZES.map((_, g) => new Set(all.filter((i) => toy.group[i] === g).map((i) => kf[i])).size);
    const worst = spread.indexOf(Math.max(...spread));
    const gA = 0;
    const ts = cfg.scheme === "time" ? view.roles : schemeView("time", toy, { gap: cfg.gap, outer: 0, seed: SEED }).roles;
    const first = ts[0], last = ts[ts.length - 1];
    const range = (roles: Role[], role: Role) => { const r = all.filter((i) => roles[i] === role); return r.length ? `${r[0] + 1}–${r[r.length - 1] + 1}` : "—"; };
    const outerTest = all.filter((i) => outerFold[i] === cfg.outer);
    return {
      k: CV_K, n: TOY_N, pos: TOY_POS, ideal: (TOY_POS / CV_K).toString(), posK: posK.join(" / "), posS: posS.join(" / "),
      sizes: sizes.join(" / "), posG: posG.join(" / "), gA: GROUP_NAMES[gA], gAsize: TOY_GROUP_SIZES[gA], gAfold: gf[toy.group.indexOf(gA)] + 1,
      worst: GROUP_NAMES[worst], worstSize: TOY_GROUP_SIZES[worst], worstFolds: spread[worst], groups: TOY_GROUP_SIZES.length,
      splits: TS_SPLITS, size: Math.floor(TOY_N / (TS_SPLITS + 1)), gap: cfg.gap,
      t1: range(first, "train"), v1: range(first, "val"), tL: range(last, "train"), vL: range(last, "val"),
      outer: cfg.outer + 1, inner: NEST_INNER, outerRows: rowList(outerTest), rest: TOY_N - outerTest.length,
    };
  }, [toy, all, cfg.scheme, cfg.gap, cfg.outer, view, outerFold]);

  // ---------- winner's curse ----------
  const w = useMemo(() => {
    const { M, n, p } = cfg;
    const cdf = binomCdf(n, p);
    const sigma = Math.sqrt((p * (1 - p)) / n);
    const exact = expectedBestInflation(M, n, p, cdf);
    const sim = simulateWinner(M, n, p, TRIALS, SEED, cdf);
    const curveM = Array.from({ length: 41 }, (_, i) => Math.round(Math.exp((i / 40) * Math.log(200))));
    const uniq = [...new Set(curveM)];
    const curve = uniq.map((m) => ({ m, exact: expectedBestInflation(m, n, p, cdf), asy: sigma * asymptoticMax(m) }));
    return { sigma, exact, sim, curve, eMax: expectedMaxNormal(M), asy: asymptoticMax(M) };
  }, [cfg.M, cfg.n, cfg.p]);
  const wVars = {
    M: cfg.M, n: cfg.n.toLocaleString("en-US").replace(/,/g, " "), p: pp(cfg.p, 0), sigma: pp(w.sigma), best: pp(cfg.p + w.sim.best, 1),
    sim: pp(w.sim.best), exact: pp(w.exact), mult: (w.exact / w.sigma).toFixed(2), eMax: w.eMax.toFixed(2), normal: pp(w.sigma * w.eMax),
    asy: pp(w.sigma * w.asy), asyMult: w.asy.toFixed(2), fresh: signed(w.sim.fresh), freshAcc: pp(cfg.p + w.sim.fresh, 1), trials: TRIALS.toLocaleString("en-US").replace(/,/g, " "),
  };

  const stepKey = tour === null ? null : STEPS[tour].key;
  const caption = stepKey !== null
    ? fmt(t[`cap.${stepKey}`], { ...cvVars, ...wVars })
    : fmt(t[`scheme_cap.${cfg.scheme}`], { ...cvVars, ...wVars });

  // ---------- grid geometry ----------
  const nested = cfg.scheme === "nested";
  const rowsOfGrid: { label: string; roles: Role[] }[] = [
    ...(nested ? [{ label: t["grid.outer"], roles: all.map((i): Role => (outerFold[i] === cfg.outer ? "test" : "train")) }] : []),
    ...view.roles.map((roles, i) => ({ label: fmt(t[nested ? "grid.inner" : cfg.scheme === "time" ? "grid.split" : "grid.fold"], { i: i + 1 }), roles })),
  ];
  const gl = 58, gr = 4, cellH = 18, rowGap = 4, top = 4;
  const cw = (wg - gl - gr) / TOY_N;
  const bandY = top + rowsOfGrid.length * (cellH + rowGap) + 8;
  const gridH = bandY + 2 * (cellH + rowGap) + 30;
  const tr = reduce ? undefined : "fill .25s ease";
  const usedRoles = new Set(rowsOfGrid.flatMap((r) => r.roles));

  // ---------- winner chart geometry ----------
  const wl = 40, wr = 12, wt = 14, wb = 34, wH = 230;
  const PW = ww - wl - wr, PH = wH - wt - wb;
  const yMax = Math.max(...w.curve.map((c) => c.asy)) * 1.08;
  const lx = (m: number) => wl + (Math.log(m) / Math.log(200)) * PW;
  const ly = (v: number) => wt + (1 - (v + yMax * 0.06) / (yMax * 1.06)) * PH;
  const path = (key: "exact" | "asy") => w.curve.map((c, i) => `${i ? "L" : "M"}${lx(c.m).toFixed(1)},${ly(c[key]).toFixed(1)}`).join("");
  const yStep = [0.25, 0.5, 1, 2, 5].find((s) => (yMax * 100) / s <= 5) ?? 5;
  const yTicks = Array.from({ length: Math.floor((yMax * 100) / yStep) + 1 }, (_, i) => i * yStep);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], cvVars)}</p>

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
        <span className="seg" role="group" aria-label={t["scheme_aria"]}>
          {SCHEMES.map((s) => <button key={s} aria-pressed={cfg.scheme === s} onClick={() => set({ scheme: s })}>{t[`scheme.${s}`]}</button>)}
        </span>
        {cfg.scheme === "time" && (
          <>
            <span style={{ color: "var(--muted)" }}>{t["gap"]}</span>
            <span className="seg" role="group" aria-label={t["gap_aria"]}>
              {[0, 1, 2].map((g) => <button key={g} aria-pressed={cfg.gap === g} onClick={() => set({ gap: g })}>{g}</button>)}
            </span>
          </>
        )}
        {nested && (
          <>
            <span style={{ color: "var(--muted)" }}>{t["outer"]}</span>
            <span className="seg" role="group" aria-label={t["outer_aria"]}>
              {Array.from({ length: CV_K }, (_, o) => <button key={o} aria-pressed={cfg.outer === o} onClick={() => set({ outer: o })}>{o + 1}</button>)}
            </span>
          </>
        )}
      </div>

      <div ref={wrapG} style={{ width: "100%", minWidth: 0 }}>
        <svg viewBox={`0 0 ${wg} ${gridH}`} width="100%" style={{ display: "block", fontSize: 11 }} role="img"
          aria-label={fmt(t["grid.aria"], { scheme: t[`scheme.${cfg.scheme}`], n: TOY_N, splits: rowsOfGrid.length })}>
          <defs>
            <pattern id="ss-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="5" height="5" fill="var(--surface-2)" />
              <line x1="0" y1="0" x2="0" y2="5" stroke="var(--warn)" strokeWidth="2" />
            </pattern>
          </defs>
          {rowsOfGrid.map((row, ri) => {
            const y = top + ri * (cellH + rowGap);
            return (
              <g key={ri}>
                <text x={gl - 6} y={y + cellH / 2 + 4} textAnchor="end" fill={nested && ri === 0 ? "var(--lead)" : "var(--muted)"} fontWeight={nested && ri === 0 ? 650 : 400}>{row.label}</text>
                {row.roles.map((role, i) => (
                  <rect key={i} x={gl + i * cw + 0.75} y={y} width={Math.max(1, cw - 1.5)} height={cellH} rx={2}
                    stroke={role === "none" ? "var(--border)" : undefined} strokeWidth={0.6}
                    style={{ fill: ROLE_FILL[role], transition: tr }} />
                ))}
              </g>
            );
          })}
          {nested && <line x1={gl} x2={wg - gr} y1={top + cellH + rowGap / 2} y2={top + cellH + rowGap / 2} stroke="var(--border)" />}
          {/* class and group bands */}
          <text x={gl - 6} y={bandY + cellH / 2 + 4} textAnchor="end" fill="var(--muted)">{t["grid.class"]}</text>
          <text x={gl - 6} y={bandY + cellH + rowGap + cellH / 2 + 4} textAnchor="end" fill="var(--muted)">{t["grid.group"]}</text>
          {all.map((i) => {
            const cx = gl + i * cw + cw / 2;
            return (
              <g key={i}>
                <circle cx={cx} cy={bandY + cellH / 2} r={Math.min(4.5, cw / 2 - 1)} fill={toy.y[i] ? "var(--text)" : "none"} stroke="var(--text)" strokeWidth={1.2} />
                <rect x={gl + i * cw + 0.75} y={bandY + cellH + rowGap} width={Math.max(1, cw - 1.5)} height={cellH} rx={2}
                  fill={`color-mix(in oklab, ${GROUP_FILL[toy.group[i]]} 40%, var(--surface))`} />
                {cw >= 9 && (
                  <text x={cx} y={bandY + cellH + rowGap + cellH / 2 + 4} textAnchor="middle" fill="var(--text)" fontSize={10.5} fontWeight={600}>{GROUP_NAMES[toy.group[i]]}</text>
                )}
              </g>
            );
          })}
          {/* time axis */}
          {[1, 6, 12, 18, 24].map((v) => (
            <text key={v} x={gl + (v - 0.5) * cw} y={gridH - 16} textAnchor="middle" fill="var(--muted)" fontSize={10}>{v}</text>
          ))}
          <text x={wg - gr} y={gridH - 3} textAnchor="end" fill="var(--muted)" fontSize={10.5}>{t["grid.time"]}</text>
        </svg>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
        {(["train", "val", "test", "gap", "none"] as Role[]).filter((r) => usedRoles.has(r)).map((r) => (
          <span key={r} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={12} height={12} aria-hidden="true"><rect width={12} height={12} rx={2} fill={ROLE_FILL[r]} stroke={r === "none" || r === "gap" ? "var(--border)" : undefined} /></svg>
            {t[`role.${r}`]}
          </span>
        ))}
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <svg width={12} height={12} aria-hidden="true"><circle cx={6} cy={6} r={4.5} fill="var(--text)" /></svg>{t["key.pos"]}
        </span>
      </div>

      {/* ---------- winner's curse ---------- */}
      <div style={{ borderTop: "1px solid var(--border)", marginTop: 16, paddingTop: 12 }}>
        <p style={{ margin: "0 0 2px", fontWeight: 650 }}>{t["w.title"]}</p>
        <p className="viz-sub" style={{ marginBottom: 6 }}>{fmt(t["w.sub"], wVars)}</p>
        <div className="controls">
          <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
            <span style={{ flex: "none" }}>{t["w.M"]}</span>
            <strong style={{ minWidth: 28, flex: "none", fontVariantNumeric: "tabular-nums" }}>{cfg.M}</strong>
            <input style={{ flex: 1, minWidth: 0, maxWidth: 320 }} type="range" min={1} max={200} step={1} value={cfg.M}
              onChange={(e) => set({ M: +e.target.value })} aria-label={t["w.M_aria"]} />
          </label>
        </div>
        <div className="controls">
          <span style={{ color: "var(--muted)" }}>{t["w.n"]}</span>
          <span className="seg" role="group" aria-label={t["w.n_aria"]}>
            {N_OPTIONS.map((n) => <button key={n} aria-pressed={cfg.n === n} onClick={() => set({ n })}>{n.toLocaleString("en-US").replace(/,/g, " ")}</button>)}
          </span>
          <span style={{ color: "var(--muted)" }}>{t["w.p"]}</span>
          <span className="seg" role="group" aria-label={t["w.p_aria"]}>
            {P_OPTIONS.map((p) => <button key={p} aria-pressed={cfg.p === p} onClick={() => set({ p })}>{Math.round(p * 100)}%</button>)}
          </span>
        </div>
        <div ref={wrapW} style={{ width: "100%", minWidth: 0 }}>
          <svg viewBox={`0 0 ${ww} ${wH}`} width="100%" style={{ display: "block", fontSize: 11 }} role="img" aria-label={fmt(t["w.aria"], wVars)}>
            {yTicks.map((v) => (
              <g key={v}>
                <line x1={wl} x2={wl + PW} y1={ly(v / 100)} y2={ly(v / 100)} stroke="var(--border)" strokeDasharray={v === 0 ? undefined : "2 4"} />
                <text x={wl - 5} y={ly(v / 100) + 3.5} textAnchor="end" fill="var(--muted)">{v === 0 ? "0" : `+${v}`}</text>
              </g>
            ))}
            {(PW < 420 ? M_TICKS_NARROW : M_TICKS).map((m) => (
              <text key={m} x={lx(m)} y={wt + PH + 14} textAnchor={m === 1 ? "start" : m === 200 ? "end" : "middle"} fill="var(--muted)">{m}</text>
            ))}
            <text x={wl + PW} y={wH - 3} textAnchor="end" fill="var(--muted)">{t["w.x"]}</text>
            <text x={wl} y={wt - 3} fill="var(--muted)">{t["w.y"]}</text>
            <path d={path("asy")} fill="none" stroke="var(--muted)" strokeWidth={1.6} strokeDasharray="5 4" />
            <path d={path("exact")} fill="none" stroke="var(--bad)" strokeWidth={2.4} strokeLinejoin="round" />
            <line x1={wl} x2={wl + PW} y1={ly(0)} y2={ly(0)} stroke="var(--ok)" strokeWidth={2.4} />
            {/* current M */}
            <line x1={lx(cfg.M)} x2={lx(cfg.M)} y1={wt} y2={wt + PH} stroke="var(--text)" strokeOpacity={0.35} />
            <circle cx={lx(cfg.M)} cy={ly(w.exact)} r={4.5} fill="var(--bad)" />
            <circle cx={lx(cfg.M)} cy={ly(w.sim.best)} r={6.5} fill="none" stroke="var(--text)" strokeWidth={1.4} />
            <circle cx={lx(cfg.M)} cy={ly(w.sim.fresh)} r={4.5} fill="var(--ok)" stroke="var(--surface)" strokeWidth={1.2} />
            {(() => {
              const right = lx(cfg.M) > wl + PW * 0.62;
              return (
                <text x={lx(cfg.M) + (right ? -8 : 8)} y={ly(w.exact) - 8} textAnchor={right ? "end" : "start"} fill="var(--bad)" fontWeight={700}
                  stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">+{pp(w.exact)}</text>
              );
            })()}
          </svg>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          <Line stroke="var(--bad)" w={2.4} label={t["w.leg.exact"]} />
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={14} height={14} aria-hidden="true"><circle cx={7} cy={7} r={5.5} fill="none" stroke="var(--text)" strokeWidth={1.4} /></svg>{fmt(t["w.leg.sim"], wVars)}
          </span>
          <Line stroke="var(--muted)" w={1.6} dash="5 4" label={t["w.leg.asy"]} />
          <Line stroke="var(--ok)" w={2.4} label={t["w.leg.fresh"]} />
        </div>
        <div className="stat-row" style={{ marginTop: 10 }}>
          <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["w.stat.sigma"]}</div><div className="v">{pp(w.sigma)}</div>
            <div style={{ fontSize: 12, color: "var(--muted)", fontFamily: "var(--mono)" }}>√(p(1−p)/n)</div></div>
          <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["w.stat.exact"]}</div><div className="v" style={{ color: "var(--bad)" }}>+{pp(w.exact)}</div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["w.stat.exact_sub"], wVars)}</div></div>
          <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["w.stat.asy"]}</div><div className="v">+{pp(w.sigma * w.asy)}</div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["w.stat.asy_sub"], wVars)}</div></div>
          <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["w.stat.fresh"]}</div><div className="v" style={{ color: "var(--ok)" }}>{signed(w.sim.fresh)}</div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["w.stat.fresh_sub"], wVars)}</div></div>
        </div>
        <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{fmt(t["w.note"], NOTE_VARS)}</p>
      </div>
    </div>
  );
}

function Line({ stroke, w, dash, label }: { stroke: string; w: number; dash?: string; label: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <svg width={22} height={8} aria-hidden="true"><line x1={0} x2={22} y1={4} y2={4} stroke={stroke} strokeWidth={w} strokeDasharray={dash} /></svg>
      {label}
    </span>
  );
}
