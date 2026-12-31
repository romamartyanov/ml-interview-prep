import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState, type ReactElement } from "react";
import { fmt } from "../../i18n/locales";
import { numFmt } from "../vector-search/numfmt";
import { LAB, SIGMA_MAX, labMetrics, xtSlice, type Mode } from "./logic";

const MODES: Mode[] = ["true", "independent", "coupled", "frozen"];
type Col = "frame" | "flicker" | "warp" | "motion";
const COLS: Col[] = ["frame", "flicker", "warp", "motion"];
interface Cfg { sigma: number; seed: number }
const BASE: Cfg = { sigma: 1.5, seed: 1 };
// Guided tour. Each step highlights rows and a metric column; all numbers in captions are computed live.
const STEPS: { key: string; rows: Mode[]; col: Col | null }[] = [
  { key: "indep", rows: ["true", "independent"], col: null },
  { key: "coupled", rows: ["independent", "coupled"], col: null },
  { key: "blind", rows: ["independent", "coupled"], col: "frame" },
  { key: "temporal", rows: ["independent", "coupled"], col: "warp" },
  { key: "frozen", rows: ["true", "frozen"], col: "motion" },
];
const SCALE = 4; // CSS px per toy pixel at full size

/** One toy frame or x–t slice as SVG: only lit pixels are drawn, opacity = intensity. */
function Pixels({ rows, label, marker }: { rows: number[][]; label: string; marker?: number }) {
  const H = rows.length, W = rows[0]?.length ?? 0;
  const cells: ReactElement[] = [];
  rows.forEach((r, i) => r.forEach((v, j) => {
    if (v > 0.02) cells.push(<rect key={`${i}-${j}`} x={j} y={i} width={1.02} height={1.02} fill="var(--accent)" opacity={Math.min(1, v)} />);
  }));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width={W * SCALE} height={H * SCALE} preserveAspectRatio="none"
      style={{ display: "block", width: "100%", maxWidth: W * SCALE, height: "auto", aspectRatio: `${W} / ${H}`, background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 4 }}
      role="img" aria-label={label}>
      {cells}
      {marker !== undefined && <rect x={0} y={marker} width={W} height={1} fill="none" stroke="var(--warn)" strokeWidth={0.25} />}
    </svg>
  );
}

/** t = strings from src/i18n/viz/video-generation.yaml under "lab." */
export default function TemporalLab({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) setTour(n - 1);
  }, []);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setFrame((f) => (f + 1) % LAB.T), 1000 / 8);
    return () => clearInterval(id);
  }, [playing]);
  useEffect(() => { if (reduce) setPlaying(false); }, [reduce]);

  const go = (i: number) => { setTour(i); setCfg(BASE); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const res = useMemo(() => Object.fromEntries(MODES.map((m) => [m, labMetrics(m, cfg.sigma, cfg.seed)])) as Record<Mode, ReturnType<typeof labMetrics>>,
    [cfg.sigma, cfg.seed]);
  const slices = useMemo(() => Object.fromEntries(MODES.map((m) => [m, xtSlice(res[m].frames)])) as Record<Mode, number[][]>, [res]);
  const frameRows = (m: Mode) => {
    const f = res[m].frames[frame];
    return Array.from({ length: LAB.H }, (_, i) => Array.from(f.subarray(i * LAB.W, (i + 1) * LAB.W)));
  };

  const f1 = (v: number) => nf.fixed(v, 1);
  const val = (m: Mode, c: Col) => (c === "frame" ? f1(res[m].frame) : c === "motion" ? nf.fixed(res[m].motion, 2) : f1(res[m][c]));
  const vars: Record<string, string | number> = {
    sigma: nf.fixed(cfg.sigma, 2), T: LAB.T,
    fT: val("true", "frame"), fI: val("independent", "frame"), fC: val("coupled", "frame"), fF: val("frozen", "frame"),
    kT: val("true", "flicker"), kI: val("independent", "flicker"), kC: val("coupled", "flicker"), kF: val("frozen", "flicker"),
    wT: val("true", "warp"), wI: val("independent", "warp"), wC: val("coupled", "warp"), wF: val("frozen", "warp"),
    mT: val("true", "motion"), mI: val("independent", "motion"), mC: val("coupled", "motion"), mF: val("frozen", "motion"),
    ratio: nf.fixed(res.independent.warp / Math.max(1e-9, res.coupled.warp), 1),
  };
  const step = tour === null ? null : STEPS[tour];
  const caption = step ? fmt(t[`cap.${step.key}`], vars) : fmt(t["cap.free"], vars);
  const hiRow = (m: Mode) => !step || step.rows.includes(m);
  const hiCol = (c: Col) => step?.col === c;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 240px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["sigma"]}</span>
          <strong style={{ minWidth: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{nf.fixed(cfg.sigma, 2)}</strong>
          <input style={{ flex: 1, minWidth: 0, maxWidth: 220 }} type="range" min={0} max={SIGMA_MAX} step={0.25} value={cfg.sigma}
            onChange={(e) => set({ sigma: +e.target.value })} aria-label={t["sigma_aria"]} />
        </label>
        <button className="btn" onClick={() => set({ seed: cfg.seed + 1 })}>{t["redraw"]}</button>
      </div>
      <div className="controls">
        <button className="btn" onClick={() => setPlaying((p) => !p)} disabled={!!reduce} aria-pressed={playing}>{playing ? t["pause"] : t["play"]}</button>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["frame"]}</span>
          <strong style={{ minWidth: 46, flex: "none", fontVariantNumeric: "tabular-nums" }}>{frame + 1} / {LAB.T}</strong>
          <input style={{ flex: 1, minWidth: 0, maxWidth: 220 }} type="range" min={0} max={LAB.T - 1} step={1} value={frame}
            onChange={(e) => { setPlaying(false); setFrame(+e.target.value); }} aria-label={t["frame_aria"]} />
        </label>
      </div>

      {/* guided tour */}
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
          <strong>{step ? `${(tour ?? 0) + 1}. ${t[`step.${step.key}`]}.` : t["yours"]}</strong> {caption}
        </p>
      </div>

      {/* the four videos */}
      <div style={{ display: "grid", gap: 10, marginTop: 12 }}>
        {MODES.map((m) => (
          <div key={m} style={{
            display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "4px 12px", padding: 8, borderRadius: 8,
            border: `1px solid ${step && step.rows.includes(m) ? "var(--accent)" : "var(--border)"}`, opacity: hiRow(m) ? 1 : 0.45,
            transition: reduce ? undefined : "opacity .25s, border-color .25s",
          }}>
            <div style={{ gridColumn: "1 / -1", fontSize: 13.5 }}><strong>{t[`row.${m}`]}</strong> <span style={{ color: "var(--muted)" }}>{t[`row.${m}.note`]}</span></div>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 2 }}>{fmt(t["col.frame_img"], { i: frame + 1 })}</div>
              <Pixels rows={frameRows(m)} label={fmt(t["frame_img_aria"], { name: t[`row.${m}`], i: frame + 1 })} />
            </div>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 2 }}>{t["col.slice"]}</div>
              <Pixels rows={slices[m]} marker={frame} label={fmt(t["slice_aria"], { name: t[`row.${m}`] })} />
            </div>
          </div>
        ))}
      </div>

      {/* metrics table */}
      <div className="table-wrap" style={{ marginTop: 12 }}>
        <table style={{ width: "100%", fontSize: 13.5, borderCollapse: "collapse", fontVariantNumeric: "tabular-nums" }}>
          <thead>
            <tr>
              <th style={{ textAlign: "left", padding: "4px 6px" }}>{t["col.video"]}</th>
              {COLS.map((c) => (
                <th key={c} style={{ textAlign: "right", padding: "4px 6px", background: hiCol(c) ? "var(--accent-soft)" : undefined }}>{t[`col.${c}`]}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {MODES.map((m) => (
              <tr key={m} style={{ borderTop: "1px solid var(--border)", opacity: hiRow(m) ? 1 : 0.5 }}>
                <td style={{ padding: "4px 6px" }}>{t[`row.${m}`]}</td>
                {COLS.map((c) => (
                  <td key={c} style={{ textAlign: "right", padding: "4px 6px", background: hiCol(c) ? "var(--accent-soft)" : undefined, fontWeight: hiCol(c) && hiRow(m) ? 650 : undefined }}>{val(m, c)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "8px 0 0" }}>{t["foot"]}</p>
    </div>
  );
}
