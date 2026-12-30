import { scaleLinear } from "d3-scale";
import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "./useWidth";
import {
  GB, GPU_MEM, GPUS_PER_NODE, MFU, MICRO_BATCHES, MODELS, NET_BW, NVLINK_BW, RESERVE, activationBytes, computeSeconds, fmtBytes,
  minGpusToFit, modelStateBytes, num, plan, commPerStep, type Link, type PlanInput, type Warning, type ZeroStage,
} from "./logic";

const GPU_OPTS = [8, 16, 32, 64, 128, 256] as const;
const TP_OPTS = [1, 2, 4, 8, 16] as const;
const PP_OPTS = [1, 2, 4, 8] as const;
const SEQ_OPTS = [1024, 2048, 4096, 8192, 16384, 32768] as const;
const MB_OPTS = [1, 2, 4, 8] as const;
const MODEL_KEYS = ["1.3b", "7b", "13b", "70b"] as const;
type ModelKey = (typeof MODEL_KEYS)[number];

interface Cfg {
  model: ModelKey; gpus: number; zero: ZeroStage; tp: number; pp: number; seq: number; micro: number;
  checkpointing: boolean; sp: boolean; flash: boolean;
}
const BASE: Cfg = { model: "7b", gpus: 8, zero: 0, tp: 1, pp: 1, seq: 2048, micro: 1, checkpointing: false, sp: false, flash: true };
// Guided tour: each step is a full setting of the controls. Captions are computed from logic for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "ddp", cfg: BASE },
  { key: "zero", cfg: { ...BASE, zero: 3 } },
  { key: "long", cfg: { ...BASE, zero: 3, seq: 16384 } },
  { key: "ckpt", cfg: { ...BASE, zero: 3, seq: 16384, checkpointing: true } },
  { key: "big", cfg: { ...BASE, model: "70b", zero: 3, seq: 4096, checkpointing: true } },
  { key: "3d", cfg: { ...BASE, model: "70b", gpus: 64, zero: 1, tp: 8, pp: 4, seq: 4096, sp: true } },
  { key: "cross", cfg: { ...BASE, model: "70b", gpus: 64, zero: 1, tp: 16, pp: 4, seq: 4096, sp: true } },
];

const input = (c: Cfg): PlanInput => ({ ...c, model: MODELS[c.model] });
const shortTok = (s: number) => `${s / 1024}k`;
/** Parameter counts: "7B", "2.19B" would not multiply back exactly, so non-round values are shown in millions ("2188M"). */
const bn = (x: number) => (Math.abs(x / 1e7 - Math.round(x / 1e7)) < 1e-6 ? `${num(x / 1e9)}B` : `${Math.round(x / 1e6)}M`);
const pctOf = (x: number) => Math.round(x * 100);

// Colours: the three model states (what ZeRO shards), activations orange, the reserve hatched. Distinct hues read in both themes.
const SEG = [
  { key: "params", fill: "var(--neg)" },
  { key: "grads", fill: "var(--lead)" },
  { key: "optimizer", fill: "var(--mid)" },
  { key: "act", fill: "var(--pos)" },
  { key: "reserve", fill: "url(#dt-plan-hatch)" },
] as const;

/** t = strings from src/i18n/viz/distributed-training.yaml under "plan." */
export default function ParallelismPlanner({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [boxRef, boxW] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);

  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = <K extends keyof Cfg>(k: K, v: Cfg[K]) => { setCfg((c) => ({ ...c, [k]: v })); setTour(null); };

  const pin = input(cfg);
  const r = useMemo(() => plan(pin), [cfg]); // eslint-disable-line react-hooks/exhaustive-deps
  const model = MODELS[cfg.model];

  const time = (s: number) => (s >= 1 ? `${s.toFixed(1)} ${t["unit.s"]}` : s >= 0.001 ? `${Math.round(s * 1000)} ${t["unit.ms"]}` : `<1 ${t["unit.ms"]}`);
  const linkName = (l: Link) => t[`link.${l}`];

  // ---------- caption (all numbers from logic) ----------
  const caption = useMemo(() => {
    if (!r.valid) return fmt(t["cap.invalid"], { tp: cfg.tp, pp: cfg.pp, gpus: cfg.gpus });
    const verdict = r.fits ? fmt(t["verdict.fits"], { free: fmtBytes(GPU_MEM - r.total) }) : fmt(t["verdict.nofit"], { over: fmtBytes(r.total - GPU_MEM) });
    const common = {
      states: fmtBytes(r.states.total), act: fmtBytes(r.act.total), res: fmtBytes(RESERVE), total: fmtBytes(r.total), verdict,
      N: r.dp, gpus: cfg.gpus, model: t[`model.${cfg.model}`], s: shortTok(cfg.seq), comp: time(r.compute),
    };
    const key = tour === null ? null : STEPS[tour].key;
    if (key === "ddp") {
      return fmt(t["cap.ddp"], { ...common, w: fmtBytes(r.states.params), g: fmtBytes(r.states.grads), o: fmtBytes(r.states.optimizer), psi: bn(model.params) });
    }
    if (key === "zero") {
      const st = ([0, 1, 2, 3] as const).map((z) => modelStateBytes(model.params, z, r.dp).total);
      const c0 = commPerStep({ ...pin, zero: 0, dp: r.dp }).dp;
      const c2 = commPerStep({ ...pin, zero: 2, dp: r.dp }).dp;
      return fmt(t["cap.zero"], {
        ...common, z0: fmtBytes(st[0]), z1: fmtBytes(st[1]), z2: fmtBytes(st[2]), z3: fmtBytes(st[3]), c0: fmtBytes(c0), c2: fmtBytes(c2),
        c3pass: fmtBytes(r.comm.dpPerPass), c3: fmtBytes(r.comm.dp), ratio: num(r.comm.dpPerPass / c0), m: MICRO_BATCHES,
      });
    }
    if (key === "long") {
      const noFlash = activationBytes({ ...pin, flash: false }).total;
      return fmt(t["cap.long"], { ...common, x: num(r.act.total / r.states.total), noflash: fmtBytes(noFlash) });
    }
    if (key === "ckpt") {
      const before = plan({ ...pin, checkpointing: false });
      const cBefore = computeSeconds(model, cfg.tp, cfg.pp, cfg.seq, cfg.micro, false);
      return fmt(t["cap.ckpt"], {
        ...common, input: fmtBytes(r.act.perLayerInput), L: model.layers, layer: fmtBytes(r.act.perLayer),
        before: before.valid ? fmtBytes(before.act.total) : "—", cb: time(cBefore), extra: pctOf(r.compute / cBefore - 1),
      });
    }
    if (key === "big") {
      const minG = minGpusToFit(pin, GPU_OPTS);
      return fmt(t["cap.big"], { ...common, psi: bn(model.params), min: minG ?? "—" });
    }
    if (key === "3d") {
      return fmt(t["cap.3d"], {
        ...common, tp: cfg.tp, pp: cfg.pp, inflight: r.act.inFlight, tpc: fmtBytes(r.comm.tp), tpt: time(r.comm.time.tp),
        dpc: fmtBytes(r.comm.dp), dpt: time(r.comm.time.dp), m: MICRO_BATCHES, bub: pctOf(r.bubble),
      });
    }
    if (key === "cross") {
      return fmt(t["cap.cross"], {
        ...common, tpc: fmtBytes(r.comm.tp), tpt: time(r.comm.time.tp), x: num(r.comm.time.tp / r.compute),
        nvt: time(r.comm.tp / NVLINK_BW), net: num(NET_BW / GB), nvl: num(NVLINK_BW / GB),
      });
    }
    // free exploration
    const parts = [
      { k: "params", v: r.states.params }, { k: "grads", v: r.states.grads }, { k: "optimizer", v: r.states.optimizer }, { k: "act", v: r.act.total },
    ].sort((a, b) => b.v - a.v);
    const kinds = (["dp", "tp", "pp"] as const).filter((k) => r.comm[k] > 0).sort((a, b) => r.comm.time[b] - r.comm.time[a]);
    let s = fmt(t["cap.free"], { ...common, zero: t[`zero.${cfg.zero}`], biggest: t[`legend.${parts[0].k}`], bv: fmtBytes(parts[0].v) });
    if (kinds.length) {
      const k = kinds[0];
      s += " " + fmt(t["cap.free_comm"], { kind: t[`kind.${k}`], bytes: fmtBytes(r.comm[k]), link: linkName(r.comm.link[k]), time: time(r.comm.time[k]), comp: time(r.compute) });
    }
    return s;
  }, [r, tour, cfg, t]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- memory bar ----------
  const W = boxW, H = 66, x0 = 8, x1 = W - 12, barY = 22, barH = 24; // 1 SVG unit = 1 CSS pixel
  const CAP = 4 * GPU_MEM; // longer bars are cut with a break mark
  const total = r.valid ? r.total : 0;
  const domMax = Math.min(CAP, Math.max(total, GPU_MEM) * 1.06);
  const sx = scaleLinear().domain([0, domMax]).range([x0, x1]);
  const segVals = r.valid
    ? { params: r.states.params, grads: r.states.grads, optimizer: r.states.optimizer, act: r.act.total, reserve: RESERVE }
    : { params: 0, grads: 0, optimizer: 0, act: 0, reserve: 0 };
  let acc = 0;
  const segs = SEG.map((s) => {
    const v = segVals[s.key];
    const a = Math.min(acc, domMax), b = Math.min(acc + v, domMax);
    acc += v;
    return { ...s, v, x: sx(a), w: Math.max(0, sx(b) - sx(a)) };
  });
  const cut = total > domMax;
  const lineX = sx(GPU_MEM);
  const tr = reduce ? undefined : "x .3s ease, width .3s ease";

  // ---------- GPU map ----------
  const nodes = cfg.gpus / GPUS_PER_NODE;
  // As many nodes per row as fit (a divisor of the node count, so rows are full); small cells when there are many nodes.
  const gap = nodes > 8 ? 6 : 8, pad = 3;
  const minCell = nodes > 8 ? 8 : 16;
  const fitN = Math.max(1, Math.floor((boxW + gap) / (GPUS_PER_NODE * minCell + 2 * pad + gap)));
  let perRow = 1;
  for (let k = 1; k <= Math.min(nodes, fitN); k++) if (nodes % k === 0) perRow = k;
  const cell = Math.min(34, (((boxW - gap * (perRow - 1)) / perRow) - 2 * pad) / GPUS_PER_NODE);
  const nodeW = cell * GPUS_PER_NODE + 2 * pad;
  const MW = perRow * nodeW + gap * (perRow - 1);
  const cellH = Math.min(26, Math.max(10, cell));
  const nodeH = cellH + 2 * pad;
  const rows = Math.ceil(nodes / perRow);
  const MH = rows * (nodeH + gap) - gap + 2;
  const dpDeg = r.valid ? r.dp : 1;
  const stageOf = (rank: number) => Math.floor(rank / (cfg.tp * dpDeg));
  const shade = (st: number) => (cfg.pp <= 1 ? 45 : Math.round(22 + (68 * st) / (cfg.pp - 1)));
  const tpCross = cfg.tp > GPUS_PER_NODE;

  const warnings = (r.warnings as Warning[]).filter((w) => w !== "noFit" && w !== "invalid");
  const stat = (k: string, v: string, sub?: string, color?: string) => (
    <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}>
      <div className="k">{k}</div>
      <div className="v" style={{ color }}>{v}</div>
      {sub && <div style={{ fontSize: 12, color: "var(--muted)", lineHeight: 1.35 }}>{sub}</div>}
    </div>
  );
  const commStat = (k: "dp" | "tp" | "pp", extra?: string) => {
    if (!r.valid) return stat(t[`stat.${k}`], "—");
    const bytes = r.comm[k];
    if (bytes === 0) return stat(t[`stat.${k}`], "—", t[`stat.none.${k}`]);
    const sub = `${linkName(r.comm.link[k])} · ≈ ${time(r.comm.time[k])}${extra ? ` · ${extra}` : ""}`;
    return stat(t[`stat.${k}`], fmtBytes(bytes), sub, r.comm.link[k] === "net" && k === "tp" ? "var(--bad)" : undefined);
  };

  const seg = <V extends string | number>(label: string, opts: readonly V[], value: V, on: (v: V) => void, show: (v: V) => string = String) => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap", minWidth: 0 }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map((o) => <button key={String(o)} aria-pressed={o === value} onClick={() => on(o)}>{show(o)}</button>)}
      </span>
    </span>
  );
  const toggle = (k: "checkpointing" | "sp" | "flash") => (
    <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
      <input type="checkbox" checked={cfg[k]} onChange={(e) => set(k, e.target.checked)} style={{ accentColor: "var(--accent)", margin: 0 }} />
      <span>{t[`toggle.${k}`]}</span>
    </label>
  );

  // formula lines
  const pl = r.valid ? r.states.local : 0;
  const stateFormula = [
    `16 × ${bn(pl)}`, `4 × ${bn(pl)} + 12 × ${bn(pl)} / ${dpDeg}`, `2 × ${bn(pl)} + 14 × ${bn(pl)} / ${dpDeg}`, `16 × ${bn(pl)} / ${dpDeg}`,
  ][cfg.zero];
  const tpOn = cfg.tp > 1, spOn = tpOn && cfg.sp;
  const attnTerm = cfg.flash ? "" : tpOn && !spOn ? " + 5·a·s/(h·t)" : " + 5·a·s/h";
  const layerFormula = !tpOn ? `s·b·h·(34${attnTerm})` : spOn ? `s·b·h·(34${attnTerm}) / t` : `s·b·h·(10 + 24/t${attnTerm})`;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["simplified"]}
        </span>
        {t["sub"]}
      </p>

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
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      {/* controls */}
      <div className="controls" style={{ marginTop: 12 }}>
        {seg(t["model"], MODEL_KEYS, cfg.model, (v) => set("model", v), (v) => t[`model.${v}`])}
        {seg(t["gpus"], GPU_OPTS, cfg.gpus, (v) => set("gpus", v))}
      </div>
      <div className="controls">
        {seg(t["zero"], [0, 1, 2, 3] as const, cfg.zero, (v) => set("zero", v), (v) => t[`zero.${v}`])}
        {seg(t["tp"], TP_OPTS, cfg.tp, (v) => set("tp", v))}
        {seg(t["pp"], PP_OPTS, cfg.pp, (v) => set("pp", v))}
      </div>
      <div className="controls">
        {seg(t["seq"], SEQ_OPTS, cfg.seq, (v) => set("seq", v), shortTok)}
        {seg(t["micro"], MB_OPTS, cfg.micro, (v) => set("micro", v))}
      </div>
      <div className="controls" style={{ gap: "6px 18px" }}>
        {toggle("checkpointing")}
        {toggle("sp")}
        {toggle("flash")}
      </div>

      {/* memory bar */}
      <div ref={boxRef} style={{ marginTop: 14, minWidth: 0 }}>
        <div style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["bar.title"]}</div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", fontSize: 11 }} role="img"
          aria-label={r.valid ? fmt(t["bar.aria"], { total: fmtBytes(r.total), states: fmtBytes(r.states.total), act: fmtBytes(r.act.total) }) : t["bar.invalid"]}>
          <defs>
            <pattern id="dt-plan-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="5" height="5" fill="var(--surface-2)" />
              <line x1="0" y1="0" x2="0" y2="5" stroke="var(--muted)" strokeWidth="1.6" opacity="0.55" />
            </pattern>
          </defs>
          <rect x={x0} y={barY} width={x1 - x0} height={barH} rx={4} fill="var(--surface-2)" />
          {segs.map((s) => s.w > 0 && (
            <rect key={s.key} x={s.x} y={barY} width={s.w} height={barH} fill={s.fill} stroke="var(--surface)" strokeWidth={1}
              style={{ transition: tr }}><title>{`${t[`legend.${s.key}`]}: ${fmtBytes(s.v)}`}</title></rect>
          ))}
          {cut && (
            <g>
              <path d={`M${x1 - 14},${barY - 3} l6,${barH + 6} M${x1 - 9},${barY - 3} l6,${barH + 6}`} stroke="var(--surface)" strokeWidth={3} />
              <text x={x1} y={barY - 8} textAnchor="end" fill="var(--bad)" fontWeight={650}>{fmt(t["bar.cut"], { total: fmtBytes(total) })}</text>
            </g>
          )}
          {sx.ticks(5).map((v) => (
            <text key={v} x={sx(v)} y={H - 6} textAnchor="middle" fill="var(--muted)">{num(v / GB)}</text>
          ))}
          <line x1={lineX} x2={lineX} y1={barY - 8} y2={barY + barH + 6} stroke="var(--text)" strokeWidth={2} />
          <text x={lineX} y={barY - 11} textAnchor={lineX > x1 - 30 ? "end" : "middle"} fill="var(--text)" fontWeight={650}>{t["bar.line"]}</text>
        </svg>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          {SEG.map((s) => (
            <span key={s.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <svg width={12} height={12} aria-hidden="true"><rect width={12} height={12} rx={2} fill={s.fill} stroke="var(--border)" /></svg>
              {t[`legend.${s.key}`]}{s.key === "reserve" ? "*" : ""}: <strong style={{ color: "var(--text)" }}>{r.valid ? fmtBytes(segVals[s.key]) : "—"}</strong>
            </span>
          ))}
        </div>
        <p style={{ margin: "8px 0 0", fontSize: 14, fontWeight: 600, color: !r.valid ? "var(--bad)" : r.fits ? "var(--ok)" : "var(--bad)" }}>
          {!r.valid ? `✗ ${fmt(t["invalid"], { tp: cfg.tp, pp: cfg.pp, gpus: cfg.gpus })}`
            : r.fits ? `✓ ${fmt(t["fits"], { total: fmtBytes(r.total), free: fmtBytes(GPU_MEM - r.total) })}`
              : `✗ ${fmt(t["nofit"], { total: fmtBytes(r.total), over: fmtBytes(r.total - GPU_MEM) })}`}
        </p>
        {r.valid && (
          <div style={{ fontSize: 12.5, color: "var(--muted)", marginTop: 4, fontFamily: "var(--mono)", overflowWrap: "anywhere", lineHeight: 1.5 }}>
            <div>{fmt(t["formula.states"], { z: t[`zero.${cfg.zero}`], f: stateFormula, v: fmtBytes(r.states.total) })}</div>
            <div>{cfg.checkpointing
              ? fmt(t["formula.act_ckpt"], { n: r.act.inFlight, L: r.act.layersPerStage, i: fmtBytes(r.act.perLayerInput), one: fmtBytes(r.act.perLayer), v: fmtBytes(r.act.total) })
              : fmt(t["formula.act"], { n: r.act.inFlight, L: r.act.layersPerStage, one: fmtBytes(r.act.perLayer), v: fmtBytes(r.act.total) })}</div>
            <div>{fmt(t["formula.layer"], { f: layerFormula })}</div>
          </div>
        )}
      </div>

      {/* stats */}
      <div className="stat-row" style={{ marginTop: 14, display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(max(130px, 30%), 1fr))" }}>
        {stat(t["stat.dp_deg"], r.valid ? String(r.dp) : "—", fmt(t["stat.dp_deg_sub"], { gpus: cfg.gpus, tp: cfg.tp, pp: cfg.pp }))}
        {stat(t["stat.mem"], r.valid ? fmtBytes(r.total) : "—", t["stat.mem_sub"], r.valid ? (r.fits ? "var(--ok)" : "var(--bad)") : undefined)}
        {commStat("dp")}
        {commStat("tp")}
        {commStat("pp", r.valid && r.bubble > 0 ? fmt(t["stat.bubble"], { b: pctOf(r.bubble) }) : undefined)}
        {stat(t["stat.compute"], r.valid ? time(r.compute) : "—", fmt(t["stat.compute_sub"], { mfu: Math.round(MFU * 100) }))}
      </div>

      {warnings.length > 0 && (
        <ul style={{ listStyle: "none", padding: 0, margin: "12px 0 0", display: "grid", gap: 6 }} aria-live="polite">
          {warnings.map((w) => (
            <li key={w} style={{ fontSize: 13.5, color: "var(--text)", borderLeft: "3px solid var(--warn)", background: "color-mix(in oklab, var(--warn) 10%, var(--surface))", padding: "5px 10px", borderRadius: "0 6px 6px 0" }}>
              <strong style={{ color: "var(--warn)" }}>⚠</strong> {fmt(t[`warn.${w}`], { tp: cfg.tp, pp: cfg.pp, L: model.layers, a: model.heads, node: GPUS_PER_NODE })}
            </li>
          ))}
        </ul>
      )}

      {/* GPU map */}
      {r.valid && (
        <figure style={{ margin: "14px 0 0" }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4 }}>
            {fmt(t["map.title"], { nodes, gpus: cfg.gpus, tp: cfg.tp, pp: cfg.pp, dp: r.dp })}
          </figcaption>
          <svg viewBox={`0 0 ${MW} ${MH}`} width={MW} height={MH} style={{ display: "block", maxWidth: "100%", fontSize: 11 }} role="img"
            aria-label={fmt(t["map.aria"], { nodes, tp: cfg.tp, pp: cfg.pp, dp: r.dp })}>
            {Array.from({ length: nodes }, (_, n) => {
              const nx = (n % perRow) * (nodeW + gap), ny = Math.floor(n / perRow) * (nodeH + gap) + 1;
              const ranks = Array.from({ length: GPUS_PER_NODE }, (_, k) => n * GPUS_PER_NODE + k);
              // TP groups (runs of tp consecutive ranks) that touch this node, as cell ranges inside the node
              const groups: { from: number; to: number }[] = [];
              if (cfg.tp > 1) {
                const lo = n * GPUS_PER_NODE, hi = lo + GPUS_PER_NODE - 1;
                for (let g = Math.floor(lo / cfg.tp); g * cfg.tp <= hi; g++)
                  groups.push({ from: Math.max(g * cfg.tp, lo) - lo, to: Math.min((g + 1) * cfg.tp - 1, hi) - lo });
              }
              return (
                <g key={n}>
                  <rect x={nx + 0.5} y={ny} width={nodeW - 1} height={nodeH} rx={4} fill="none" stroke="var(--border)" />
                  {ranks.map((rk, k) => {
                    const st = stageOf(rk), sh = shade(st);
                    return (
                      <g key={rk}>
                        <rect x={nx + pad + k * cell + 0.75} y={ny + pad} width={cell - 1.5} height={cellH} rx={2}
                          fill={`color-mix(in oklab, var(--accent) ${sh}%, var(--surface))`} />
                        {cell >= 14 && (
                          <text x={nx + pad + k * cell + cell / 2} y={ny + pad + cellH / 2 + 3.5} textAnchor="middle"
                            fill={sh > 55 ? "var(--surface)" : "var(--text)"}>{st + 1}</text>
                        )}
                      </g>
                    );
                  })}
                  {/* a TP group that continues in the next node of the same row: link the two halves */}
                  {tpCross && groups.some((g) => g.to === GPUS_PER_NODE - 1 && ((n + 1) * GPUS_PER_NODE) % cfg.tp !== 0) && (n + 1) % perRow !== 0 && (
                    <line x1={nx + nodeW - pad} x2={nx + nodeW + gap + pad} y1={ny + pad + cellH / 2} y2={ny + pad + cellH / 2}
                      stroke="var(--bad)" strokeWidth={2} strokeDasharray="4 2" />
                  )}
                  {groups.map((g) => (
                    <rect key={g.from} x={nx + pad + g.from * cell} y={ny + pad - 1.5} width={(g.to - g.from + 1) * cell} height={cellH + 3} rx={3}
                      fill="none" stroke={tpCross ? "var(--bad)" : "var(--text)"} strokeWidth={tpCross ? 2 : 1.4} strokeDasharray={tpCross ? "4 2" : undefined} />
                  ))}
                </g>
              );
            })}
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 6 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <svg width={34} height={12} aria-hidden="true">
                {[0, 1, 2].map((i) => <rect key={i} x={i * 11.5} width={10} height={12} rx={2} fill={`color-mix(in oklab, var(--accent) ${[22, 56, 90][i]}%, var(--surface))`} />)}
              </svg>
              {t["map.stage"]}
            </span>
            {cfg.tp > 1 && (
              <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <svg width={22} height={12} aria-hidden="true"><rect x={1} y={1} width={20} height={10} rx={2} fill="none" stroke={tpCross ? "var(--bad)" : "var(--text)"} strokeWidth={1.4} strokeDasharray={tpCross ? "4 2" : undefined} /></svg>
                {t[tpCross ? "map.tp_cross" : "map.tp"]}
              </span>
            )}
            <span>{t["map.node"]}</span>
          </div>
        </figure>
      )}

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>
        {fmt(t["note"], {
          m: MICRO_BATCHES, res: num(RESERVE / GB), nvl: num(NVLINK_BW / GB), net: num(NET_BW / GB), mfu: Math.round(MFU * 100),
          seqs: r.valid ? r.globalSeqs : "—", tokens: r.valid ? (r.globalTokens >= 1e6 ? `${num(r.globalTokens / 1e6)}M` : `${Math.round(r.globalTokens / 1e3)}k`) : "—",
        })}
      </p>
    </div>
  );
}
