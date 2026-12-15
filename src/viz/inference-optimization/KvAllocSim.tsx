import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { avgEfficiency, simulate, TRACE, type AllocMode, type SimEvent, type SlotKind } from "./logic";

const SLOTS = 384, COLS = 32, ROWS = SLOTS / COLS, GROWTH = 8;
const CELL = 19, GAP = 1, VW = COLS * (CELL + GAP), VH = ROWS * (CELL + GAP);
const BLOCKS = [4, 8, 16, 32] as const;
// One colour per request, from theme variables only.
const COLORS = ["var(--accent)", "var(--pos)", "var(--mid)", "var(--lead)", "var(--warn)", "var(--bad)", "var(--neg)",
  "color-mix(in oklab, var(--mid) 50%, var(--neg))"];

/** t = strings from src/i18n/viz/inference-optimization.yaml under "alloc." */
export default function KvAllocSim({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [mode, setMode] = useState<AllocMode>("contig");
  const [bs, setBs] = useState<number>(16);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const moved = useRef(false);
  useEffect(() => { moved.current = true; });

  const frames = useMemo(() => simulate(TRACE, { mode, slots: SLOTS, blockSize: bs, growth: GROWTH }), [mode, bs]);
  const other = useMemo(() => ({
    contig: simulate(TRACE, { mode: "contig", slots: SLOTS, blockSize: bs, growth: GROWTH }),
    paged: simulate(TRACE, { mode: "paged", slots: SLOTS, blockSize: bs, growth: GROWTH }),
  }), [bs]);
  const last = frames.length - 1;
  const si = Math.min(step, last);
  const f = frames[si];

  // ?step=N (1-based) deep-links a tick of the default (contiguous) run.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1) setStep(n - 1);
  }, []);
  useEffect(() => {
    if (!playing) return;
    if (si >= last) { setPlaying(false); return; }
    const id = setTimeout(() => setStep(si + 1), 1600);
    return () => clearTimeout(id);
  }, [playing, si, last]);
  const go = (n: number) => { setPlaying(false); setStep(Math.max(0, Math.min(last, n))); };

  const cellFill = (owner: number, kind: SlotKind) => {
    if (kind === "free") return "var(--surface-2)";
    const c = COLORS[owner % COLORS.length];
    if (kind === "used") return c;
    if (kind === "reserved") return `color-mix(in oklab, ${c} 28%, var(--surface))`;
    return "url(#alloc-hatch)";
  };
  // first slot of each owner's run gets the request number
  const labelAt = new Set<number>();
  f.map.forEach((s, i) => { if (s.owner >= 0 && (i === 0 || f.map[i - 1].owner !== s.owner)) labelAt.add(i); });

  const evText = (e: SimEvent) => {
    const r = e.r + 1;
    if (e.kind === "admit") return fmt(t["ev.admit"], { r, len: e.len });
    if (e.kind === "finish") return fmt(t["ev.finish"], { r });
    if (e.kind === "preempt") return fmt(t["ev.preempt"], { r });
    if (mode === "paged") return fmt(t["ev.wait_paged"], { r, need: e.need, free: e.free });
    return e.free >= e.need ? fmt(t["ev.wait_ext"], { r, need: e.need, free: e.free, gap: e.gap }) : fmt(t["ev.wait_full"], { r, need: e.need, free: e.free });
  };
  const allocated = f.used + f.reserved + f.internal;
  const eff = allocated ? Math.round((f.used / allocated) * 100) : 100;
  const pct = (v: number) => `${Math.round((v / SLOTS) * 100)}%`;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { slots: SLOTS, g: GROWTH })}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          {(["contig", "paged"] as const).map((m) => <button key={m} aria-pressed={mode === m} onClick={() => setMode(m)}>{t[`mode.${m}`]}</button>)}
        </span>
        <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", opacity: mode === "paged" ? 1 : 0.45 }}>
          <span style={{ color: "var(--muted)" }}>{t["block"]}</span>
          <span className="seg" role="group" aria-label={t["block"]}>
            {BLOCKS.map((b) => <button key={b} aria-pressed={bs === b} disabled={mode !== "paged"} onClick={() => setBs(b)}>{b}</button>)}
          </span>
        </label>
      </div>
      <div className="controls">
        <button className="btn" onClick={() => go(si - 1)} disabled={si === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (si === last) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : si === last ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => go(si + 1)} disabled={si === last}>{t["next"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["tick_of"], { i: si + 1, n: frames.length })}</span>
      </div>

      <motion.div key={`${mode}-${bs}-${si}`} initial={reduce || !moved.current ? false : { opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2 }}
        style={{ margin: "4px 0 10px", minHeight: "3.4em", fontSize: 14.5 }} aria-live="polite">
        <strong>{fmt(t["tick"], { t: si + 1 })}</strong>{" "}
        {si > 0 && fmt(t["grow"], { g: GROWTH })}{" "}
        {f.events.map((e, i) => <span key={i}>{evText(e)} </span>)}
        {f.events.length === 0 && si > 0 && <span style={{ color: "var(--muted)" }}>{t["ev.none"]}</span>}
      </motion.div>

      <svg viewBox={`0 0 ${VW} ${VH}`} style={{ width: "100%", height: "auto", display: "block" }} role="img"
        aria-label={fmt(t["grid_aria"], { used: f.used, wasted: f.reserved + f.internal, free: f.free })}>
        <defs>
          <pattern id="alloc-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="5" height="5" style={{ fill: "var(--surface)" }} />
            <line x1="0" y1="0" x2="0" y2="5" style={{ stroke: "var(--bad)", strokeWidth: 1.6 }} />
          </pattern>
        </defs>
        {f.map.map((s, i) => {
          const cx = (i % COLS) * (CELL + GAP), cy = Math.floor(i / COLS) * (CELL + GAP);
          return (
            <g key={i}>
              <rect x={cx} y={cy} width={CELL} height={CELL} rx={2}
                style={{ fill: cellFill(s.owner, s.kind), stroke: s.kind === "internal" || s.kind === "reserved" ? COLORS[s.owner % COLORS.length] : "none", strokeWidth: 1 }} />
              {labelAt.has(i) && <text x={cx + CELL / 2} y={cy + CELL / 2 + 4} textAnchor="middle" style={{ fill: s.kind === "used" ? "var(--surface)" : "var(--text)", fontSize: 11, fontWeight: 700 }}>{s.owner + 1}</text>}
            </g>
          );
        })}
        {mode === "paged" && Array.from({ length: SLOTS / bs }, (_, b) => b).filter((b) => (b * bs) % COLS !== 0).map((b) => {
          const i = b * bs, cx = (i % COLS) * (CELL + GAP) - GAP / 2, cy = Math.floor(i / COLS) * (CELL + GAP);
          return <line key={b} x1={cx} x2={cx} y1={cy - 1} y2={cy + CELL + 1} style={{ stroke: "var(--text)" }} strokeWidth={1.4} />;
        })}
      </svg>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", marginTop: 8 }}>
        <span><Swatch bg="var(--accent)" /> {t["legend.used"]}</span>
        <span><Swatch bg="color-mix(in oklab, var(--accent) 28%, var(--surface))" border="var(--accent)" /> {t["legend.reserved"]}</span>
        <span><Swatch bg="repeating-linear-gradient(45deg, var(--surface) 0 2px, var(--bad) 2px 3.5px)" border="var(--bad)" /> {t["legend.internal"]}</span>
        <span><Swatch bg="var(--surface-2)" /> {t["legend.free"]}</span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, margin: "10px 0" }}>
        {TRACE.map((q, r) => {
          const st = f.status[r];
          return (
            <span key={r} title={fmt(t["req_title"], { r: r + 1, p: q.prompt, f: q.final, m: q.max })}
              style={{ fontSize: 12, fontFamily: "var(--mono)", padding: "2px 7px", borderRadius: 6, border: `1.5px solid ${COLORS[r]}`,
                opacity: st === "future" ? 0.4 : 1, background: st === "running" ? `color-mix(in oklab, ${COLORS[r]} 18%, var(--surface))` : "var(--surface)",
                textDecoration: st === "done" ? "line-through" : undefined }}>
              {r + 1}: {st === "running" ? `${f.lens[r]}/${q.final}` : t[`st.${st}`]}
            </span>
          );
        })}
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.running"]}</div><div className="v">{f.running}<span style={{ fontSize: 13, color: "var(--muted)", fontWeight: 400 }}> · {fmt(t["stat.waiting"], { n: f.waiting })}</span></div></div>
        <div className="stat"><div className="k">{t["stat.used"]}</div><div className="v">{f.used} <span style={{ fontSize: 13, color: "var(--muted)", fontWeight: 400 }}>({pct(f.used)})</span></div></div>
        <div className="stat"><div className="k">{t["stat.wasted"]}</div><div className="v" style={{ color: f.reserved + f.internal > f.used ? "var(--bad)" : undefined }}>{f.reserved + f.internal} <span style={{ fontSize: 13, color: "var(--muted)", fontWeight: 400 }}>({pct(f.reserved + f.internal)})</span></div></div>
        <div className="stat"><div className="k">{t["stat.eff"]}</div><div className="v">{eff}%</div></div>
      </div>

      <p style={{ margin: "10px 0 0", fontSize: 14 }}>
        {fmt(t["summary"], {
          c: other.contig.length, ce: Math.round(avgEfficiency(other.contig) * 100),
          p: other.paged.length, pe: Math.round(avgEfficiency(other.paged) * 100), bs,
          pr: other.paged.at(-1)!.preemptions,
        })}
      </p>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Swatch({ bg, border }: { bg: string; border?: string }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, background: bg, border: `1px solid ${border ?? "var(--border)"}`, verticalAlign: -1, marginRight: 2 }} />;
}
