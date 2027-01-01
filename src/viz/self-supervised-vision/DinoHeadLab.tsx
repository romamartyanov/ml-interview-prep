import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { DH, DH_M, DH_SEEDS, DH_TAU_S, DH_TAU_T, DINO_DEFAULT, dinoVerdict, runDino, type DinoCfg } from "./logic";
import { TOY_BADGE, numFmt } from "./format";
import { useWidth } from "./useWidth";

const PRESETS: { key: string; cfg: Partial<DinoCfg> }[] = [
  { key: "defaults", cfg: {} },
  { key: "nocenter", cfg: { center: false } },
  { key: "nosharp", cfg: { sharpen: false } },
  { key: "hot", cfg: { tauT: 0.08 } },
  { key: "slow", cfg: { m: 0.999 } },
];
const LAST = DH.steps / DH.every;
const same = (a: DinoCfg, b: DinoCfg) => a.center === b.center && a.sharpen === b.sharpen && a.tauT === b.tauT && a.tauS === b.tauS && a.m === b.m;

/** t = strings from src/i18n/viz/self-supervised-vision.yaml under "dino." */
export default function DinoHeadLab({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const f2 = (v: number) => nf.fixed(v, 2);
  const [cfg, setCfg] = useState<DinoCfg>(DINO_DEFAULT);
  const [frame, setFrame] = useState(LAST);
  const [ref, w] = useWidth<HTMLDivElement>(680);
  const set = (c: Partial<DinoCfg>) => { setCfg((o) => ({ ...o, ...c })); setFrame(LAST); };

  // ?preset=nocenter etc. opens a preset (handy for screenshots and links from the page)
  useEffect(() => {
    const p = new URLSearchParams(location.search).get("preset");
    const hit = PRESETS.find((x) => x.key === p);
    if (hit) setCfg({ ...DINO_DEFAULT, ...hit.cfg });
  }, []);

  const run = useMemo(() => runDino(cfg), [cfg]);
  const fr = run.frames[Math.min(frame, LAST)];
  const now = run.trace[fr.step], end = run.trace[run.trace.length - 1];
  const verdict = dinoVerdict(now);
  const lnK = Math.log(DH.K);
  const vars = {
    step: fr.step, perH: f2(now.perH), batchH: f2(now.batchH), max: nf.pct(now.maxMean), lnK: f2(lnK), K: DH.K,
    tauT: nf.fixed(run.tauT, 2), tauS: nf.fixed(cfg.tauS, 2), m: String(cfg.m).replace(".", t["dec"] ?? "."), ratio: nf.fixed(cfg.tauS / run.tauT, 2),
    thr: nf.fixed(DH.rho * cfg.tauS, 3), rho: nf.fixed(DH.rho, 1),
    tauS0: nf.fixed(DH.tauS, 1), thr0: nf.fixed(DH.rho * DH.tauS, 2),
  };

  // ---------- geometry ----------
  const W = Math.max(280, w);
  const padL = 34, padR = 8;
  const bw = (W - padL - padR) / DH.K;
  const bH = 120, bTop = 10, bBot = 22;
  const maxP = [0.25, 0.5, 1].find((v) => v >= Math.max(...fr.mean) * 1.02) ?? 1;
  const by = (v: number) => bTop + bH * (1 - v / maxP);
  const hmW = Math.min(W, 520), cell = (hmW - padL) / DH.K, rowH = Math.max(4, Math.min(7, cell * 0.5));
  const hmH = DH.B * rowH;
  const lH = 110, lTop = 8, lBot = 20;
  const lx = (s: number) => padL + (s / DH.steps) * (W - padL - padR);
  const ly = (v: number) => lTop + (lH - lTop - lBot) * (1 - v / (lnK * 1.04));
  const line = (k: "perH" | "batchH") => run.trace.map((s, i) => `${i ? "L" : "M"}${lx(s.step).toFixed(1)},${ly(s[k]).toFixed(1)}`).join("");

  const seg = <T extends string | number | boolean>(label: string, opts: readonly T[], cur: T, on: (v: T) => void, show: (v: T) => string, disabled = false) => (
    <div className="controls" style={{ margin: "4px 0" }}>
      <span style={{ minWidth: 0 }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map((o) => <button key={String(o)} aria-pressed={cur === o} disabled={disabled} onClick={() => on(o)}>{show(o)}</button>)}
      </span>
    </div>
  );
  const num = (v: number) => String(v).replace(".", t["dec"] ?? ".");

  return (
    <div className="viz card" ref={ref}>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub"><span style={TOY_BADGE}>{t["toy"]}</span>{fmt(t["sub"], { K: DH.K, B: DH.B, steps: DH.steps })}</p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)", fontSize: 13.5, lineHeight: 1.6 }}>
        <div><strong>{t["formula.center"]}</strong></div>
        <div><strong>{t["formula.teacher"]}</strong></div>
        <div style={{ color: "var(--muted)" }}>{t["formula.defaults"]}</div>
      </div>

      <div className="controls" style={{ marginTop: 10 }}>
        <span>{t["preset"]}</span>
        <span className="seg" role="group" aria-label={t["preset"]}>
          {PRESETS.map((p) => (
            <button key={p.key} aria-pressed={same(cfg, { ...DINO_DEFAULT, ...p.cfg })} onClick={() => set({ ...DINO_DEFAULT, ...p.cfg, seed: cfg.seed })}>{t[`preset.${p.key}`]}</button>
          ))}
        </span>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0 22px" }}>
        {seg(t["centering"], [true, false] as const, cfg.center, (v) => set({ center: v }), (v) => t[v ? "on" : "off"])}
        {seg(t["sharpening"], [true, false] as const, cfg.sharpen, (v) => set({ sharpen: v }), (v) => t[v ? "on" : "off"])}
        {seg(t["seed"], DH_SEEDS, cfg.seed as (typeof DH_SEEDS)[number], (v) => set({ seed: v }), (v) => String(v))}
      </div>
      {seg(t["tauT"], DH_TAU_T, cfg.tauT as (typeof DH_TAU_T)[number], (v) => set({ tauT: v }), num, !cfg.sharpen)}
      {seg(t["tauS"], DH_TAU_S, cfg.tauS as (typeof DH_TAU_S)[number], (v) => set({ tauS: v }), num)}
      {seg(t["m"], DH_M, cfg.m as (typeof DH_M)[number], (v) => set({ m: v }), num, !cfg.center)}
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 260px", minWidth: 0 }}>
          <span style={{ flex: "none" }}>{t["step"]}</span>
          <strong style={{ minWidth: 30, flex: "none", fontVariantNumeric: "tabular-nums" }}>{fr.step}</strong>
          <input style={{ flex: 1, minWidth: 0, maxWidth: 360 }} type="range" min={0} max={LAST} step={1} value={frame}
            onChange={(e) => setFrame(+e.target.value)} aria-label={t["step_aria"]} />
        </label>
      </div>

      <p style={{ margin: "6px 0 8px", fontSize: 14, lineHeight: 1.55, minHeight: "3.2em" }} aria-live="polite">
        <strong>{t[`verdict.${verdict}`]}.</strong> {fmt(t[`cap.${verdict}`], vars)}
      </p>

      <div className="stat-row">
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.perH"]}</div><div className="v">{f2(now.perH)}</div></div>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.batchH"]}</div><div className="v">{f2(now.batchH)}</div></div>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.max"]}</div><div className="v">{nf.pct(now.maxMean)}%</div></div>
        <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}><div className="k">{t["stat.lnK"]}</div><div className="v">{f2(lnK)}</div></div>
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "12px 0 4px" }}>{fmt(t["bars.title"], { step: fr.step })}</p>
      <svg viewBox={`0 0 ${W} ${bTop + bH + bBot}`} width={W} height={bTop + bH + bBot} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
        role="img" aria-label={fmt(t["bars.aria"], { max: nf.pct(now.maxMean), batchH: f2(now.batchH) })}>
        {[0, maxP / 2, maxP].map((v, i) => (
          <g key={i}>
            <line x1={padL - 3} x2={W - padR} y1={by(v)} y2={by(v)} stroke="var(--border)" strokeDasharray={i ? "2 3" : undefined} />
            <text x={padL - 6} y={by(v) + 3.5} textAnchor="end" fill="var(--muted)">{nf.pct(v, Number.isInteger(Math.round(v * 1000) / 10) ? 0 : 1)}%</text>
          </g>
        ))}
        <line x1={padL} x2={W - padR} y1={by(1 / DH.K)} y2={by(1 / DH.K)} stroke="var(--warn)" strokeDasharray="4 3" />
        {fr.mean.map((p, k) => (
          <g key={k}>
            <title>{fmt(t["bars.tip"], { k: k + 1, p: nf.pct(p, 1) })}</title>
            <rect x={padL + k * bw + 1.5} y={by(p)} width={Math.max(2, bw - 3)} height={Math.max(0.8, by(0) - by(p))} fill="var(--accent)" />
            {(bw >= 22 || k % 2 === 0) && <text x={padL + k * bw + bw / 2} y={by(0) + 14} textAnchor="middle" fill="var(--muted)">{k + 1}</text>}
          </g>
        ))}
      </svg>
      <div style={{ fontSize: 12.5, color: "var(--muted)" }}>
        <svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--warn)" strokeDasharray="4 3" /></svg> {fmt(t["legend.uniform"], { K: DH.K })}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 18, alignItems: "flex-start", marginTop: 12 }}>
        <div style={{ flex: "none", maxWidth: "100%" }}>
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 4px" }}>{fmt(t["heat.title"], { B: DH.B })}</p>
          <svg viewBox={`0 0 ${hmW} ${hmH + 18}`} width={hmW} height={hmH + 18} style={{ display: "block", maxWidth: "100%", fontSize: 10 }}
            role="img" aria-label={fmt(t["heat.aria"], { B: DH.B, K: DH.K })}>
            <text x={padL - 6} y={10} textAnchor="end" fill="var(--muted)">1</text>
            <text x={padL - 6} y={hmH} textAnchor="end" fill="var(--muted)">{DH.B}</text>
            {fr.P.map((row, i) => row.map((p, k) => (
              <rect key={`${i}-${k}`} x={padL + k * cell} y={i * rowH} width={cell + 0.3} height={rowH + 0.3} shapeRendering="crispEdges"
                fill="var(--accent)" fillOpacity={Math.min(1, Math.pow(p, 0.7))} />
            )))}
            <rect x={padL} y={0} width={hmW - padL} height={hmH} fill="none" stroke="var(--border)" />
            <text x={padL + (hmW - padL) / 2} y={hmH + 14} textAnchor="middle" fill="var(--muted)">{t["heat.x"]}</text>
          </svg>
        </div>
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "12px 0 4px" }}>{t["lines.title"]}</p>
      <svg viewBox={`0 0 ${W} ${lH}`} width={W} height={lH} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
        role="img" aria-label={fmt(t["lines.aria"], { perH: f2(end.perH), batchH: f2(end.batchH), steps: DH.steps })}>
        {[0, 1, 2].map((v) => (
          <g key={v}>
            <line x1={padL - 3} x2={W - padR} y1={ly(v)} y2={ly(v)} stroke="var(--border)" strokeDasharray={v ? "2 3" : undefined} />
            <text x={padL - 6} y={ly(v) + 3.5} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        <line x1={padL} x2={W - padR} y1={ly(lnK)} y2={ly(lnK)} stroke="var(--warn)" strokeDasharray="4 3" />
        <path d={line("batchH")} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        <path d={line("perH")} fill="none" stroke="var(--pos)" strokeWidth={2} strokeDasharray="5 3" />
        <line x1={lx(fr.step)} x2={lx(fr.step)} y1={lTop} y2={lH - lBot} stroke="var(--text)" opacity={0.45} />
        <text x={W - padR} y={lH - 5} textAnchor="end" fill="var(--muted)">{fmt(t["lines.x"], { n: DH.steps })}</text>
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)" }}>
        <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--accent)" strokeWidth={2.2} /></svg> {t["legend.batchH"]}</span>
        <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--pos)" strokeWidth={2} strokeDasharray="5 3" /></svg> {t["legend.perH"]}</span>
        <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--warn)" strokeDasharray="4 3" /></svg> {fmt(t["legend.lnK"], { lnK: f2(lnK) })}</span>
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{fmt(t["note"], vars)}</p>
    </div>
  );
}
