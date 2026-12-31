import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import {
  ACT_GAMMA, CLEAN, DEFAULT_SEED, DUP_FRAC, FUT_MONTHS, FUT_USERS, GT_USER_FRAC, KNN_K, K_SELECT, LAB_TOUR, MODELS, MONTHS,
  NOISE_OPTIONS, N_DEV, N_FUT, POST_NOISE, SPLITS, TEST_MONTHS, USERS, WINDOW, runLab, type LabCfg, type LabResult,
} from "./logic";

type Cfg = Omit<LabCfg, "seed">;
const Z95 = 1.96;

const pct = (x: number) => (x * 100).toFixed(1);
const pts = (x: number) => (Math.abs(x * 100) < 0.05 ? "0.0" : `${x > 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)}`);
const num = (v: number) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");
/** 95% noise band of the gap: both scores are noisy (clustered test rows, so the effective n is used). */
const bandOf = (r: LabResult) => Z95 * Math.sqrt(r.seEff ** 2 + r.seFut ** 2);

const BAR_TRAIN = "color-mix(in oklab, var(--neg) 72%, var(--surface))";
const BAR_TEST = "var(--pos)";
const FUT = "var(--lead)";
const UNUSED = "color-mix(in oklab, var(--muted) 22%, var(--surface))";

/** t = strings from src/i18n/viz/data-splits-leakage.yaml under "lab." */
export default function LeakageLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(LAB_TOUR[0].cfg);
  const [seed, setSeed] = useState(DEFAULT_SEED);
  const [tour, setTour] = useState<number | null>(0);
  const [wrapC, wc] = useWidth<HTMLDivElement>(640);
  const [wrapG, wg] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= LAB_TOUR.length) { setCfg(LAB_TOUR[n - 1].cfg); setTour(n - 1); }
  }, []);

  // Warm the one-time cache of the feature-selection step (≈0.1 s) while the browser is idle, so step 4 opens at once.
  useEffect(() => {
    const warm = () => { const c = LAB_TOUR.find((s) => s.key === "prep")!.cfg; runLab({ ...c, seed: DEFAULT_SEED }); runLab({ ...c, seed: DEFAULT_SEED, prepAll: false }); };
    type IdleWin = { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number; cancelIdleCallback?: (n: number) => void };
    const win = window as unknown as IdleWin;
    if (win.requestIdleCallback && win.cancelIdleCallback) {
      const id = win.requestIdleCallback(warm, { timeout: 4000 });
      return () => win.cancelIdleCallback?.(id);
    }
    const id = window.setTimeout(warm, 1500);
    return () => window.clearTimeout(id);
  }, []);

  const go = (i: number) => { setTour(i); setCfg(LAB_TOUR[i].cfg); setSeed(DEFAULT_SEED); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const r = useMemo(() => runLab({ ...cfg, seed }), [cfg, seed]);
  const key = tour === null ? null : LAB_TOUR[tour].key;
  const band = bandOf(r);
  const tooHigh = r.gap > band;

  // ---------- caption numbers, all from logic ----------
  const vars = useMemo(() => {
    const clean = runLab({ ...CLEAN, seed });
    const v: Record<string, string | number> = {
      off: pct(r.offline), fut: pct(r.future), gap: pts(r.gap), band: (band * 100).toFixed(1),
      users: USERS, months: MONTHS, testUsers: r.testUsers, trainUsers: r.trainUsers, shared: r.sharedUsers,
      nTest: num(r.nTest), nTrain: num(r.nTrain), unused: num(r.nUnused), unusedPct: Math.round((100 * r.nUnused) / (r.nTrain + r.nTest + r.nUnused)),
      dupRows: num(r.dupRows), dupPct: Math.round(DUP_FRAC * 100), dupCross: num(r.dupCross),
      cleanOff: pct(clean.offline), cleanFut: pct(clean.future), dOff: pts(r.offline - clean.offline),
      k: KNN_K, kSel: K_SELECT, noise: num(cfg.nNoise), nDev: num(N_DEV), nFut: num(N_FUT), futUsers: FUT_USERS, futMonths: FUT_MONTHS,
      testMonths: TEST_MONTHS, trainMonths: MONTHS - TEST_MONTHS, win: WINDOW, postNoise: POST_NOISE, gamma: ACT_GAMMA,
      gtPct: Math.round(GT_USER_FRAC * 100), base: pct(r.baseline), icc: r.icc.toFixed(2), de: r.designEffect.toFixed(1),
      nEff: num(r.nEff), seEff: (r.seEff * 100).toFixed(1), se: (r.se * 100).toFixed(1), rowsPerUser: r.rowsPerUser.toFixed(0),
    };
    v.verdict = fmt(t[r.gap > band ? "verdict.high" : r.gap < -band ? "verdict.low" : "verdict.ok"], { band: v.band });
    if (key === "prep") {
      const inside = runLab({ ...cfg, seed, prepAll: false }), scale = runLab({ ...cfg, seed, prepAll: false, scaleOnlyAll: true });
      Object.assign(v, { offIn: pct(inside.offline), futIn: pct(inside.future), dScale: pts(scale.offline - inside.offline), dPrep: pts(r.offline - inside.offline) });
    }
    if (key === "centred" || key === "honest") {
      const other = runLab({ ...cfg, seed, centred: !cfg.centred });
      Object.assign(v, { offOther: pct(other.offline), futOther: pct(other.future), gapOther: pts(other.gap) });
    }
    if (key === "honest") {
      const knn = runLab({ ...cfg, seed, model: "knn" });
      Object.assign(v, { offKnn: pct(knn.offline), futKnn: pct(knn.future) });
    }
    return v;
  }, [r, cfg, seed, key, band, t]);

  const leaks: string[] = [];
  if (cfg.split === "random" || cfg.split === "time") leaks.push(fmt(t["leak.users"], { n: r.sharedUsers }));
  if (cfg.dups && r.dupCross > 0) leaks.push(fmt(t["leak.dups"], { n: num(r.dupCross) }));
  if (cfg.prepAll && cfg.nNoise > 0) leaks.push(t["leak.prep"]);
  if (cfg.postLabel) leaks.push(t["leak.post"]);
  if (cfg.centred) leaks.push(t["leak.centred"]);
  const caption = key !== null ? fmt(t[`cap.${key}`], vars)
    : fmt(t["cap.free"], vars) + " " + (tooHigh ? t["cap.free_high"] : t["cap.free_ok"])
      + (leaks.length ? " " + fmt(t["cap.free_leaks"], { list: leaks.join("; ") }) : "");

  // ---------- chart: offline vs future ----------
  const ml = 12, mr = 14, X0 = 0.4, X1 = 1;
  const PW = wc - ml - mr;
  const sx = (v: number) => ml + ((Math.min(X1, Math.max(X0, v)) - X0) / (X1 - X0)) * PW;
  const rowsY = [30, 84], barH = 22;
  const chartH = rowsY[1] + barH + 54;
  const bars = [
    { label: fmt(t["chart.offline"], { split: t[`split.${cfg.split}`] }), v: r.offline, se: r.seEff, color: BAR_TEST },
    { label: fmt(t["chart.future"], { users: FUT_USERS, months: FUT_MONTHS }), v: r.future, se: r.seFut, color: FUT },
  ];
  const gapColor = tooHigh ? "var(--bad)" : "var(--ok)";
  const xLo = sx(Math.min(r.offline, r.future)), xHi = sx(Math.max(r.offline, r.future));
  const tr = reduce ? undefined : "width .35s ease, x .35s ease";
  const ticks = PW < 420 ? [0.4, 0.6, 0.8, 1] : [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];

  // ---------- grid: users × months ----------
  const gl = 40, gr = 6, gap = 12, rowH = 2, gt = 18;
  const cw = (wg - gl - gr - gap) / (MONTHS + FUT_MONTHS);
  const gridH = USERS * rowH;
  const fx = gl + MONTHS * cw + gap;
  const cells = useMemo(() => {
    const out: { x: number; y: number; w: number; fill: string; dup: boolean }[] = [];
    for (let u = 0; u < USERS; u++) {
      // merge equal neighbours in a row into one rect (fewer DOM nodes)
      let m0 = 0;
      for (let m = 1; m <= MONTHS; m++) {
        const s0 = r.side[u * MONTHS + m0];
        if (m < MONTHS && r.side[u * MONTHS + m] === s0) continue;
        const fill = s0 === 0 ? BAR_TRAIN : s0 === 1 ? BAR_TEST : UNUSED;
        out.push({ x: m0, y: u, w: m - m0, fill, dup: false });
        m0 = m;
      }
      for (let m = 0; m < MONTHS; m++) if (r.dupMark[u * MONTHS + m]) out.push({ x: m, y: u, w: 1, fill: "", dup: true });
    }
    return out;
  }, [r]);

  const toggle = (k: "prepAll" | "dups" | "postLabel" | "centred") => (
    <button key={k} className="btn" aria-pressed={cfg[k]} onClick={() => set({ [k]: !cfg[k] } as Partial<Cfg>)}
      style={{ padding: "3px 10px", fontSize: 13.5, borderColor: cfg[k] ? "var(--bad)" : undefined, color: cfg[k] ? "var(--bad)" : undefined, fontWeight: cfg[k] ? 600 : undefined }}>
      {cfg[k] ? "☑" : "☐"} {t[`toggle.${k}`]}
    </button>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["synthetic"]}
        </span>
        {fmt(t["sub"], vars)}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {LAB_TOUR.map((s, i) => (
                <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${s.key}`]}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: LAB_TOUR.length, name: t[`step.${s.key}`] })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === LAB_TOUR.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(LAB_TOUR.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "6.2em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${LAB_TOUR[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 12 }}>
        <span style={{ color: "var(--muted)" }}>{t["split"]}</span>
        <span className="seg" role="group" aria-label={t["split_aria"]}>
          {SPLITS.map((s) => <button key={s} aria-pressed={cfg.split === s} onClick={() => set({ split: s })}>{t[`split.${s}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        <span style={{ color: "var(--muted)" }}>{t["model"]}</span>
        <span className="seg" role="group" aria-label={t["model_aria"]}>
          {MODELS.map((m) => <button key={m} aria-pressed={cfg.model === m} onClick={() => set({ model: m })}>{fmt(t[`model.${m}`], { k: KNN_K })}</button>)}
        </span>
      </div>
      <div className="controls">
        <span style={{ color: "var(--muted)" }}>{t["leaks"]}</span>
        {toggle("prepAll")}{toggle("dups")}{toggle("postLabel")}{toggle("centred")}
      </div>
      <div className="controls">
        <span style={{ color: "var(--muted)" }}>{fmt(t["noise"], { k: K_SELECT })}</span>
        <span className="seg" role="group" aria-label={t["noise_aria"]}>
          {NOISE_OPTIONS.map((n) => <button key={n} aria-pressed={cfg.nNoise === n} onClick={() => set({ nNoise: n })}>{num(n)}</button>)}
        </span>
        <button className="btn" onClick={() => { setSeed((s) => s + 1); setTour(null); }}>{t["new_data"]}</button>
      </div>

      {/* ---------- offline vs future ---------- */}
      <div ref={wrapC} style={{ width: "100%", minWidth: 0, marginTop: 4 }}>
        <svg viewBox={`0 0 ${wc} ${chartH}`} width="100%" style={{ display: "block", fontSize: 12 }} role="img"
          aria-label={fmt(t["chart.aria"], vars)}>
          {ticks.map((v) => (
            <g key={v}>
              <line x1={sx(v)} x2={sx(v)} y1={rowsY[0] - 4} y2={rowsY[1] + barH + 4} stroke="var(--border)" strokeDasharray="2 4" />
              <text x={sx(v)} y={rowsY[1] + barH + 18} textAnchor={v === X1 ? "end" : v === X0 ? "start" : "middle"} fill="var(--muted)" fontSize={11}>{Math.round(v * 100)}%</text>
            </g>
          ))}
          <text x={ml + PW} y={chartH - 4} textAnchor="end" fill="var(--muted)" fontSize={11}>{t["chart.x"]}</text>
          {/* gap band */}
          <rect x={xLo} y={rowsY[0] - 4} height={rowsY[1] + barH + 8 - rowsY[0]} fill={gapColor} opacity={0.13}
            style={{ width: Math.max(1, xHi - xLo), transition: tr }} />
          {bars.map((b, i) => {
            const y = rowsY[i], x = sx(b.v);
            const lo = sx(b.v - Z95 * b.se), hi = sx(b.v + Z95 * b.se);
            const inside = x - ml > 120;
            return (
              <g key={i}>
                <text x={ml} y={y - 7} fill="var(--text)" fontSize={12.5} fontWeight={600}>{b.label}</text>
                <rect x={ml} y={y} height={barH} rx={3} fill={b.color} opacity={0.85} style={{ width: Math.max(1, x - ml), transition: tr }} />
                <line x1={lo} x2={hi} y1={y + barH / 2} y2={y + barH / 2} stroke="var(--text)" strokeWidth={1.4} />
                <line x1={lo} x2={lo} y1={y + 6} y2={y + barH - 6} stroke="var(--text)" strokeWidth={1.4} />
                <line x1={hi} x2={hi} y1={y + 6} y2={y + barH - 6} stroke="var(--text)" strokeWidth={1.4} />
                <text x={inside ? Math.min(lo, x) - 6 : hi + 6} y={y + barH / 2 + 4.5} textAnchor={inside ? "end" : "start"} fontWeight={700} fontSize={13}
                  fill={inside ? "var(--surface)" : "var(--text)"}>{pct(b.v)}%</text>
              </g>
            );
          })}
          {/* baseline: always predict the majority class */}
          <line x1={sx(r.baseline)} x2={sx(r.baseline)} y1={rowsY[0] - 2} y2={rowsY[1] + barH + 2} stroke="var(--muted)" strokeWidth={1.4} strokeDasharray="4 3" />
          <text x={sx(r.baseline) + 4} y={rowsY[1] + barH + 32} fill="var(--muted)" fontSize={11}>{fmt(t["chart.base"], { v: pct(r.baseline) })}</text>
          {/* gap label: right of both whiskers, between the two bars */}
          {(() => {
            const label = fmt(t["chart.gap"], { gap: pts(r.gap) });
            const xr = Math.max(...bars.map((b) => sx(b.v + Z95 * b.se))) + 10;
            const room = ml + PW - xr > 7.2 * label.length;
            const y = (rowsY[0] + barH + rowsY[1]) / 2 + 4;
            return (
              <text x={room ? xr : ml + PW} y={room ? y : rowsY[1] + barH + 32} textAnchor={room ? "start" : "end"} fill={gapColor} fontWeight={700} fontSize={12.5}
                stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{label}</text>
            );
          })()}
        </svg>
      </div>

      {/* ---------- who went where ---------- */}
      <p style={{ margin: "10px 0 4px", fontSize: 13, fontWeight: 600 }}>{t["grid.title"]}</p>
      <div ref={wrapG} style={{ width: "100%", minWidth: 0 }}>
        <svg viewBox={`0 0 ${wg} ${gt + gridH + 30}`} width="100%" style={{ display: "block", fontSize: 11 }} role="img"
          aria-label={fmt(t["grid.aria"], vars)}>
          <text x={gl} y={12} fill="var(--muted)">{fmt(t["grid.dev"], { users: USERS, months: MONTHS })}</text>
          {wg >= 520 && <text x={fx} y={12} fill={FUT}>{t["grid.fut"]}</text>}
          <g transform={`translate(0, ${gt})`} shapeRendering="crispEdges">
            {cells.map((c, i) => c.dup
              ? <rect key={i} x={gl + c.x * cw + cw * 0.35} y={c.y * rowH - 0.4} width={Math.max(2, cw * 0.3)} height={rowH + 0.8} fill="var(--text)" />
              : <rect key={i} x={gl + c.x * cw} y={c.y * rowH} width={c.w * cw + 0.2} height={rowH + 0.05} fill={c.fill} />)}
            <rect x={gl} y={0} width={MONTHS * cw} height={gridH} fill="none" stroke="var(--border)" />
            <rect x={fx} y={0} width={FUT_MONTHS * cw} height={gridH} fill={FUT} opacity={0.75} />
            <text x={fx + (FUT_MONTHS * cw) / 2} y={gridH / 2} textAnchor="middle" fill="var(--surface)" fontWeight={650} fontSize={11}
              transform={cw * FUT_MONTHS < 70 ? `rotate(-90 ${fx + (FUT_MONTHS * cw) / 2} ${gridH / 2})` : undefined}>
              {fmt(t["grid.fut_users"], { n: FUT_USERS })}
            </text>
            <text x={gl - 5} y={6} textAnchor="end" fill="var(--muted)">1</text>
            <text x={gl - 5} y={gridH} textAnchor="end" fill="var(--muted)">{USERS}</text>
            <text x={gl - 10} y={gridH / 2} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 ${gl - 10} ${gridH / 2})`}>{t["grid.users"]}</text>
            {[1, 4, 8, 12, 16].map((m) => (
              <text key={m} x={gl + (m - 0.5) * cw} y={gridH + 13} textAnchor="middle" fill="var(--muted)">{m}</text>
            ))}
            {[17, 22].map((m) => (
              <text key={m} x={fx + (m - MONTHS - 0.5) * cw} y={gridH + 13} textAnchor="middle" fill="var(--muted)">{m}</text>
            ))}
            <text x={wg - gr} y={gridH + 26} textAnchor="end" fill="var(--muted)">{t["grid.month"]}</text>
          </g>
        </svg>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
        <Key fill={BAR_TRAIN} label={t["key.train"]} />
        <Key fill={BAR_TEST} label={t["key.test"]} />
        {r.nUnused > 0 && <Key fill={UNUSED} label={t["key.unused"]} />}
        <Key fill={FUT} label={t["key.future"]} />
        {cfg.dups && <Key fill="var(--text)" thin label={t["key.dup"]} />}
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.rows"]}</div>
          <div className="v">{num(r.nTrain)} / {num(r.nTest)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{r.nUnused > 0 ? fmt(t["stat.unused"], { n: num(r.nUnused) }) : t["stat.rows_sub"]}</div></div>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.shared"]}</div>
          <div className="v" style={{ color: r.sharedUsers > 0 ? "var(--bad)" : undefined }}>{r.sharedUsers} / {r.testUsers}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{t["stat.shared_sub"]}</div></div>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.dups"]}</div>
          <div className="v" style={{ color: r.dupCross > 0 ? "var(--bad)" : undefined }}>{num(r.dupCross)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{cfg.dups ? fmt(t["stat.dups_sub"], { n: num(r.dupRows) }) : t["stat.dups_off"]}</div></div>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.se"]}</div>
          <div className="v">±{(r.seEff * 100).toFixed(1)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.se_sub"], vars)}</div></div>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{fmt(t["note"], vars)}</p>
    </div>
  );
}

function Key({ fill, label, stroke, thin }: { fill: string; label: string; stroke?: boolean; thin?: boolean }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <svg width={12} height={12} aria-hidden="true">
        <rect x={thin ? 4 : 0} width={thin ? 4 : 12} height={12} rx={2} fill={fill} stroke={stroke ? "var(--border)" : undefined} />
      </svg>
      {label}
    </span>
  );
}
