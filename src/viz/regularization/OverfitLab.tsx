import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  AUGS, BASE, DROPS, EPOCHS, EVAL_EVERY, HIDDEN, LR, NOISES, N_SIZES, N_VAL, PATIENCES, PRESETS, Trainer, WDS, predict, summary, train, trainData, truth,
  type Cfg, type Net, type Run,
} from "./logic";

const W = 340, ml = 36, mr = 10, mt = 8;
const PH = 180, H1 = mt + PH + 24;
const PW = W - ml - mr;
const Y_LO = -1.9, Y_HI = 1.9;
const L_LO = 1e-3, L_HI = 1;
const E_LO = EVAL_EVERY, E_HI = EPOCHS;
const GRID = Array.from({ length: 121 }, (_, i) => -1 + i / 60);
const CHUNK = 150; // epochs per tick

const key = (c: Cfg) => JSON.stringify(c);
const num = (v: number) => (Math.abs(v) >= 0.1 ? v.toFixed(3) : v.toFixed(4));
const sameCfg = (a: Cfg, b: Cfg) => key(a) === key(b);

interface Live { cfg: Cfg; epochs: number[]; train: number[]; val: number[]; net: Net; done: boolean; result: Run | null }

/** t = strings from src/i18n/viz/regularization.yaml under "lab." */
export default function OverfitLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(PRESETS[0].cfg);
  const [tour, setTour] = useState<number | null>(0);
  const [live, setLive] = useState<Live | null>(null);
  const cache = useRef(new Map<string, Run>());
  const [baseRun, setBaseRun] = useState<Run | null>(null); // the "no regularisation" run, quoted in the step captions

  useEffect(() => {
    const id = setTimeout(() => {
      const k = key(PRESETS[0].cfg);
      const r = cache.current.get(k) ?? train(PRESETS[0].cfg);
      cache.current.set(k, r);
      setBaseRun(r);
    }, 30);
    return () => clearTimeout(id);
  }, []);

  // ?step=N opens preset N (1-based), e.g. for screenshots.
  useEffect(() => {
    const n = Number(new URLSearchParams(window.location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= PRESETS.length) { setCfg(PRESETS[n - 1].cfg); setTour(n - 1); }
  }, []);

  // Train in small chunks with setTimeout (requestAnimationFrame may not fire in background tabs or headless browsers).
  useEffect(() => {
    const hit = cache.current.get(key(cfg));
    if (hit) { setLive({ cfg, epochs: hit.epochs, train: hit.train, val: hit.val, net: hit.net, done: true, result: hit }); return; }
    const tr = new Trainer(cfg);
    let timer: ReturnType<typeof setTimeout> | undefined, alive = true;
    const tick = () => {
      if (!alive) return;
      tr.advance(reduce ? EPOCHS : CHUNK);
      const done = tr.done;
      const result = done ? tr.result() : null;
      if (result) cache.current.set(key(cfg), result);
      setLive({ cfg, epochs: tr.epochs.slice(), train: tr.train.slice(), val: tr.valLoss.slice(), net: result ? result.net : tr.current(), done, result });
      if (!done) timer = setTimeout(tick, 0);
    };
    timer = setTimeout(tick, 0);
    return () => { alive = false; if (timer) clearTimeout(timer); };
  }, [cfg, reduce]);

  const go = (i: number) => { setTour(i); setCfg(PRESETS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const shown = live && sameCfg(live.cfg, cfg) ? live : null;
  const res = shown?.result ?? null;
  const s = res ? summary(res, cfg.es) : null;
  const sigma2 = cfg.noise ** 2;

  // ---- chart 1: the fit
  const sx = (x: number) => ml + ((x + 1) / 2) * PW;
  const sy = (y: number) => mt + ((Y_HI - Math.max(Y_LO - 1, Math.min(Y_HI + 1, y))) / (Y_HI - Y_LO)) * PH;
  const data = useMemo(() => trainData(cfg.n, cfg.noise), [cfg.n, cfg.noise]);
  const fitPath = shown ? "M" + GRID.map((x) => `${sx(x).toFixed(1)},${sy(predict(shown.net, x)).toFixed(1)}`).join("L") : "";
  const truthPath = "M" + GRID.map((x) => `${sx(x).toFixed(1)},${sy(truth(x)).toFixed(1)}`).join("L");

  // ---- chart 2: losses, log–log
  const lx = (e: number) => ml + ((Math.log10(Math.max(E_LO, e)) - Math.log10(E_LO)) / (Math.log10(E_HI) - Math.log10(E_LO))) * PW;
  const ly = (v: number) => {
    const c = Math.min(L_HI, Math.max(L_LO, v));
    return mt + ((Math.log10(L_HI) - Math.log10(c)) / (Math.log10(L_HI) - Math.log10(L_LO))) * PH;
  };
  const lossPath = (ys: number[]) =>
    shown ? "M" + shown.epochs.map((e, i) => [e, ys[i]] as const).filter(([e]) => e >= E_LO).map(([e, v]) => `${lx(e).toFixed(1)},${ly(v).toFixed(1)}`).join("L") : "";

  const slider = (label: string, aria: string, value: string, idx: number, n: number, on: (i: number) => void) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 230px", minWidth: 0, fontSize: 14 }}>
      <span style={{ flex: "none", minWidth: 96 }}>{label}</span>
      <strong style={{ width: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 220 }} type="range" min={0} max={n - 1} step={1} value={idx}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );
  const swatch = (color: string, dash?: string, w = 2.5) => (
    <svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true">
      <line x1={0} x2={22} y1={4} y2={4} stroke={color} strokeWidth={w} strokeDasharray={dash} />
    </svg>
  );
  const idx = <T,>(arr: readonly T[], v: T) => Math.max(0, arr.indexOf(v));

  const vars = s && res ? {
    train: num(s.train), val: num(s.val), gap: num(s.gap), best: s.bestEpoch, best_val: num(s.bestVal), stop: s.stopEpoch,
    floor: sigma2.toFixed(2), w: res.wNorm.toFixed(1), n: cfg.n, wd: cfg.wd, p: cfg.drop, aug: cfg.aug, pat: cfg.patience,
    mult: (1 - LR * cfg.wd).toFixed(3), ratio: Math.round(EPOCHS / Math.max(1, s.stopEpoch)), nval_short: N_VAL,
  } : null;
  const base = baseRun;
  const caption = !vars ? fmt(t["training"], { epoch: shown?.epochs.at(-1) ?? 0, total: EPOCHS })
    : tour === null ? fmt(t["cap.yours"], vars)
    : fmt(t[`cap.${PRESETS[tour].key}`], { ...vars, base_val: base ? num(summary(base, false).val) : "…", base_w: base ? base.wNorm.toFixed(1) : "…" });

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { h: HIDDEN, nval: N_VAL, epochs: EPOCHS, lr: LR })}</p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span className="seg" role="group" aria-label={t["tour"]}>
            {PRESETS.map((p, i) => (
              <button key={p.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${p.key}`]}
                aria-label={fmt(t["step_of"], { i: i + 1, n: PRESETS.length, name: t[`step.${p.key}`] })}>{i + 1}</button>
            ))}
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${PRESETS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "0 18px", marginTop: 10 }}>
        {slider(t["n"], t["n_aria"], String(cfg.n), idx(N_SIZES, cfg.n as (typeof N_SIZES)[number]), N_SIZES.length, (i) => set({ n: N_SIZES[i] }))}
        {slider(t["noise"], t["noise_aria"], String(cfg.noise), idx(NOISES, cfg.noise as (typeof NOISES)[number]), NOISES.length, (i) => set({ noise: NOISES[i] }))}
        {slider(t["wd"], t["wd_aria"], String(cfg.wd), idx(WDS, cfg.wd as (typeof WDS)[number]), WDS.length, (i) => set({ wd: WDS[i] }))}
        {slider(t["drop"], t["drop_aria"], String(cfg.drop), idx(DROPS, cfg.drop as (typeof DROPS)[number]), DROPS.length, (i) => set({ drop: DROPS[i] }))}
        {slider(t["aug"], t["aug_aria"], String(cfg.aug), idx(AUGS, cfg.aug as (typeof AUGS)[number]), AUGS.length, (i) => set({ aug: AUGS[i] }))}
      </div>
      <div className="controls">
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <input type="checkbox" checked={cfg.es} onChange={(e) => set({ es: e.target.checked })} />
          {t["es"]}
        </label>
        <span style={{ color: cfg.es ? "var(--text)" : "var(--muted)" }}>{t["patience"]}</span>
        <span className="seg" role="group" aria-label={t["patience"]}>
          {PATIENCES.map((p) => (
            <button key={p} aria-pressed={cfg.patience === p} onClick={() => set({ patience: p })}>{p}</button>
          ))}
        </span>
        <button className="btn" onClick={() => { setCfg(BASE); setTour(null); }}>{t["reset"]}</button>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 14 }}>
        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t["fit.title"], { n: cfg.n })}</figcaption>
          <svg viewBox={`0 0 ${W} ${H1}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["fit.aria"], { n: cfg.n, val: s ? num(s.val) : "…" })}>
            <defs><clipPath id="reg-fit-clip"><rect x={ml} y={mt} width={PW} height={PH} /></clipPath></defs>
            <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
            {[-1, 0, 1].map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={sy(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            {[-1, 0, 1].map((v) => <text key={v} x={sx(v)} y={mt + PH + 12} textAnchor="middle" fill="var(--muted)">{v}</text>)}
            <text x={ml + PW / 2} y={mt + PH + 22} textAnchor="middle" fill="var(--muted)">x</text>
            <g clipPath="url(#reg-fit-clip)">
              <path d={truthPath} fill="none" stroke="var(--text)" strokeWidth={1.5} strokeDasharray="5 4" opacity={0.8} />
              {fitPath && <path d={fitPath} fill="none" stroke="var(--accent)" strokeWidth={2.4} />}
              {data.x.map((x, i) => (
                <circle key={i} cx={sx(x)} cy={sy(data.y[i])} r={2.8} fill="var(--surface)" stroke="var(--text)" strokeWidth={1.3} />
              ))}
            </g>
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span>{swatch("var(--text)", "5 4", 1.6)}{t["leg.truth"]}</span>
            <span>{swatch("var(--accent)")}{t["leg.fit"]}</span>
            <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={5} cy={5} r={3} fill="var(--surface)" stroke="var(--text)" /></svg>{t["leg.points"]}</span>
          </div>
        </figure>

        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["loss.title"]}</figcaption>
          <svg viewBox={`0 0 ${W} ${H1}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["loss.aria"], { best: s ? s.bestEpoch : "…", val: s ? num(s.bestVal) : "…" })}>
            <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
            {[0.001, 0.01, 0.1, 1].map((v) => (
              <g key={v}>
                <line x1={ml} x2={ml + PW} y1={ly(v)} y2={ly(v)} stroke="var(--border)" strokeDasharray="2 4" />
                <text x={ml - 4} y={ly(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
              </g>
            ))}
            {[10, 30, 100, 300, 1000, 3000].map((v) => (
              <text key={v} x={lx(v)} y={mt + PH + 12} textAnchor={v === 3000 ? "end" : v === 10 ? "start" : "middle"} fill="var(--muted)">{v}</text>
            ))}
            <text x={ml + PW / 2} y={mt + PH + 22} textAnchor="middle" fill="var(--muted)">{t["loss.x"]}</text>
            <line x1={ml} x2={ml + PW} y1={ly(sigma2)} y2={ly(sigma2)} stroke="var(--muted)" strokeWidth={1.2} strokeDasharray="1 3" />
            <text x={ml + 4} y={ly(sigma2) - 4} fill="var(--muted)">{fmt(t["loss.floor"], { v: sigma2.toFixed(2) })}</text>
            {shown && <path d={lossPath(shown.train)} fill="none" stroke="var(--neg)" strokeWidth={1.8} />}
            {shown && <path d={lossPath(shown.val)} fill="none" stroke="var(--pos)" strokeWidth={2.4} />}
            {s && res && (
              <g>
                <line x1={lx(s.bestEpoch)} x2={lx(s.bestEpoch)} y1={mt} y2={mt + PH} stroke="var(--pos)" strokeDasharray="3 3" />
                <circle cx={lx(s.bestEpoch)} cy={ly(s.bestVal)} r={3.8} fill="var(--surface)" stroke="var(--pos)" strokeWidth={2} />
                {res.stopped && (
                  <>
                    <line x1={lx(s.stopEpoch)} x2={lx(s.stopEpoch)} y1={mt} y2={mt + PH} stroke="var(--bad)" strokeWidth={1.6} />
                    <text x={lx(s.stopEpoch) + 4} y={mt + 12} fill="var(--bad)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">{fmt(t["loss.stop"], { e: s.stopEpoch })}</text>
                  </>
                )}
              </g>
            )}
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span>{swatch("var(--neg)", undefined, 1.8)}{t["leg.train"]}</span>
            <span>{swatch("var(--pos)")}{t["leg.val"]}</span>
            <span>{swatch("var(--pos)", "3 3", 1.2)}{t["leg.best"]}</span>
            {res?.stopped && <span>{swatch("var(--bad)", undefined, 1.6)}{t["leg.stop"]}</span>}
          </div>
        </figure>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.train"]}</div><div className="v">{s ? num(s.train) : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.val"]}</div><div className="v">{s ? num(s.val) : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.gap"]}</div><div className="v">{s ? num(s.gap) : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.best"]}</div><div className="v">{s ? s.bestEpoch : "…"}</div></div>
        <div className="stat"><div className="k">{t["stat.w"]}</div><div className="v">{res ? res.wNorm.toFixed(1) : "…"}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{fmt(t["note"], { floor: sigma2.toFixed(2) })}</p>
    </div>
  );
}
