import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import {
  G_LIST, K_MAX, MIXES, SHARPEN_DEFAULT, groupStats, problemSet, promptsForBatch, pZero, qHistogram, sharpenCurves, type Mix, type Sharpen,
} from "./logic";
import { Badge, Chart, Range, Swatch, Tour, n0, pct, stepFromUrl } from "./ui";

type Panel = "a" | "b";
interface Cfg { mix: Mix; G: number; B: number; s: Sharpen }
const BASE: Cfg = { mix: "mixed", G: 8, B: 32, s: SHARPEN_DEFAULT };
// Guided tour: each step is a full setting of the controls and the panel it is about. Captions are computed from logic.
const STEPS: { key: string; cfg: Cfg; panel: Panel }[] = [
  { key: "zero", cfg: BASE, panel: "a" },
  { key: "late", cfg: { ...BASE, mix: "easy" }, panel: "a" },
  { key: "bigG", cfg: { ...BASE, mix: "hard", G: 32 }, panel: "a" },
  { key: "sharpen", cfg: BASE, panel: "b" },
];
const G_REF = 8; // the group size the "bigG" step compares against
const Q_EX = [0.5, 0.9]; // example q values in the first caption
const Q_HARD = 0.05; // example hard-but-possible prompt in the "bigG" caption
const BINS = 20;
const K_TICKS = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const Q_GRID = Array.from({ length: 201 }, (_, i) => i / 200);
const dec = (x: number) => String(Number(x.toFixed(2)));
/** Expected prompt counts are not whole numbers: 58.43 → "58.4", 131.9 → "132". */
const n1 = (x: number) => (!Number.isFinite(x) ? "∞" : x >= 100 ? n0(x) : x.toFixed(1));

/** t = strings from src/i18n/viz/reasoning-models.yaml under "rl." */
export default function RlvrSignal({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [touched, setTouched] = useState(false);

  useEffect(() => {
    const i = stepFromUrl(STEPS.length);
    if (i !== null) { setCfg(STEPS[i].cfg); setTour(i); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); setTouched(true); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); setTouched(true); };
  const setS = (c: Partial<Sharpen>) => set({ s: { ...cfg.s, ...c } });
  const { mix, G, B, s } = cfg;
  const focus = tour === null ? null : STEPS[tour].panel;
  const tr = reduce || !touched ? undefined : "transform .3s ease";

  // ---------- numbers ----------
  const qs = problemSet(mix);
  const g = useMemo(() => groupStats(qs, G), [qs, G]);
  const hist = useMemo(() => qHistogram(qs, BINS), [qs]);
  const prompts = promptsForBatch(B, g.pZero);
  const sc = useMemo(() => sharpenCurves(mix, s), [mix, s]);
  const sampled = prompts * G, wasted = (prompts - B) * G;

  const caption = (() => {
    const key = tour === null ? null : STEPS[tour].key;
    if (key === "zero") {
      return fmt(t["cap.zero"], {
        G, qa: Q_EX[0], qb: Q_EX[1], qb1: dec(1 - Q_EX[1]), ha: pct(pZero(Q_EX[0], G)), hb: pct(pZero(Q_EX[1], G)),
        z: pct(g.pZero), w: pct(g.allWrong), r: pct(g.allRight), never: pct(g.never),
      });
    }
    if (key === "late") {
      return fmt(t["cap.late"], {
        G, r: pct(g.allRight), w: pct(g.allWrong), u: pct(g.useful), B, zf: g.pZero.toFixed(3), np: n1(prompts), samples: n0(sampled), wasted: n0(wasted),
      });
    }
    if (key === "bigG") {
      const g8 = groupStats(qs, G_REF);
      return fmt(t["cap.bigG"], {
        G, g0: G_REF, q: Q_HARD, a0: pct(pZero(Q_HARD, G_REF)), a1: pct(pZero(Q_HARD, G)), z0: pct(g8.pZero), z1: pct(g.pZero),
        w: pct(g.allWrong), never: pct(g.never), x: G / G_REF,
      });
    }
    if (key === "sharpen") return sharpCaption("cap.sharpen");
    return fmt(t["cap.free"], { G, z: pct(g.pZero), B, np: n1(prompts) }) + " " + sharpCaption("cap.free_b");
  })();

  function sharpCaption(k: string) {
    return fmt(t[sc.cross === null ? `${k}_none` : k], {
      tau: dec(s.tau), gamma: dec(s.gamma), delta: dec(s.delta), b1: pct(sc.base[0]), r1: pct(sc.rl[0]), kmax: K_MAX,
      bk: pct(sc.base[K_MAX - 1]), rk: pct(sc.rl[K_MAX - 1]), cross: sc.cross ?? "", weak: pct(sc.weakened), never: pct(sc.never),
    });
  }

  const fig = (panel: Panel, title: string, children: ReactNode) => (
    <figure style={{
      margin: 0, minWidth: 0, padding: "10px 10px 8px", borderRadius: 8, border: "1px solid var(--border)",
      outline: focus === panel ? "2px solid var(--accent)" : "none", outlineOffset: -1,
    }}>
      <figcaption style={{ fontSize: 13.5, fontWeight: 650, marginBottom: 6 }}>{title}</figcaption>
      {children}
    </figure>
  );

  // histogram bars: tallest bin = 40% of the chart height
  const maxBin = Math.max(hist.zero + hist.counts[0], ...hist.counts);
  const hScale = 0.4 / maxBin;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub"><Badge>{t["badge"]}</Badge>{fmt(t["sub"], { P: qs.length })}</p>

      <Tour t={t} keys={STEPS.map((x) => x.key)} tour={tour} go={go} caption={caption} />

      <div className="controls" style={{ margin: "12px 0 8px", gap: "4px 8px" }}>
        <span style={{ color: "var(--muted)", fontSize: 13 }}>{t["mix"]}</span>
        <span className="seg" role="group" aria-label={t["mix"]}>
          {MIXES.map((m) => <button key={m} aria-pressed={mix === m} onClick={() => set({ mix: m })}>{t[`mix.${m}`]}</button>)}
        </span>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 300px), 1fr))", gap: 12, alignItems: "start" }}>
        {/* (a) zero-signal groups */}
        {fig("a", t["a.title"], (
          <>
            <div className="controls" style={{ margin: "0 0 4px", gap: "4px 8px" }}>
              <span style={{ color: "var(--muted)", fontSize: 13 }}>{t["a.G"]}</span>
              <span className="seg" role="group" aria-label={t["a.G"]}>
                {G_LIST.map((v) => <button key={v} aria-pressed={G === v} onClick={() => set({ G: v })}>{v}</button>)}
              </span>
            </div>
            <Range label={t["a.B"]} value={String(B)} aria={t["a.B_aria"]} min={8} max={256} step={8} pos={B} on={(v) => set({ B: v })} />
            <Chart x={[0, 1]} y={[0, 1]} xTicks={[0, 0.25, 0.5, 0.75, 1]} xFmt={(v) => String(v)} yTicks={[0, 0.25, 0.5, 0.75, 1]}
              yFmt={(v) => `${Math.round(v * 100)}%`} xLabel={t["a.x"]} height={230} tr={tr}
              hline={{ y: g.pZero, label: fmt(t["a.mean"], { z: pct(g.pZero) }), color: "var(--bad)" }}
              aria={fmt(t["a.aria"], { G, z: pct(g.pZero), w: pct(g.allWrong), r: pct(g.allRight) })}
              under={(sx, sy) => (
                <g aria-hidden="true">
                  {hist.counts.map((cnt, i) => {
                    const x0 = sx(i / BINS) + 0.5, x1 = sx((i + 1) / BINS) - 0.5;
                    const z = i === 0 ? hist.zero : 0;
                    const yTop = sy((cnt + z) * hScale), yZ = sy(z * hScale);
                    return (
                      <g key={i}>
                        {cnt > 0 && <rect x={x0} width={x1 - x0} y={yTop} height={yZ - yTop} fill="var(--muted)" opacity={0.22} />}
                        {z > 0 && <rect x={x0} width={x1 - x0} y={yZ} height={sy(0) - yZ} fill="var(--bad)" opacity={0.35} />}
                      </g>
                    );
                  })}
                </g>
              )}
              series={G_LIST.map((v) => ({
                pts: Q_GRID.map((q) => [q, pZero(q, v)]), color: v === G ? "var(--accent)" : "var(--muted)",
                width: v === G ? 2.8 : 1.1, opacity: v === G ? 1 : 0.45,
              }))} />
            <div style={{ display: "flex", flexWrap: "wrap", gap: "2px 14px", fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
              <span><Swatch color="var(--accent)" /> {fmt(t["a.cur"], { G })}</span>
              <span><Swatch color="var(--muted)" width={1.2} /> {t["a.other"]}</span>
              <span><Swatch color="var(--bad)" dash="5 3" width={1.4} /> {t["a.avg"]}</span>
              <span><span style={{ display: "inline-block", width: 10, height: 10, background: "var(--muted)", opacity: 0.35, verticalAlign: "middle" }} /> {t["a.hist"]}</span>
              <span><span style={{ display: "inline-block", width: 10, height: 10, background: "var(--bad)", opacity: 0.5, verticalAlign: "middle" }} /> {t["a.never"]}</span>
            </div>
            <div className="stat-row" style={{ marginTop: 8 }}>
              <div className="stat"><div className="k">{t["a.s_zero"]}</div><div className="v">{pct(g.pZero)}%</div>
                <div className="k">{fmt(t["a.s_split"], { w: pct(g.allWrong), r: pct(g.allRight) })}</div></div>
              <div className="stat"><div className="k">{fmt(t["a.s_prompts"], { B })}</div><div className="v">{n1(prompts)}</div>
                <div className="k">{fmt(t["a.s_formula"], { B, zf: g.pZero.toFixed(3) })}</div></div>
              <div className="stat"><div className="k">{t["a.s_wasted"]}</div><div className="v">{n0(sampled)}</div>
                <div className="k">{fmt(t["a.s_wasted_n"], { wasted: n0(wasted), np: n1(prompts), G })}</div></div>
            </div>
          </>
        ))}

        {/* (b) pass@k: base vs RL toy */}
        {fig("b", t["b.title"], (
          <>
            <Range label={t["b.gamma"]} value={dec(s.gamma)} aria={t["b.gamma_aria"]} min={20} max={100} step={5}
              pos={Math.round(s.gamma * 100)} on={(v) => setS({ gamma: v / 100 })} />
            <Range label={t["b.tau"]} value={dec(s.tau)} aria={t["b.tau_aria"]} min={0} max={20} step={1}
              pos={Math.round(s.tau * 100)} on={(v) => setS({ tau: v / 100 })} />
            <Range label={t["b.delta"]} value={dec(s.delta)} aria={t["b.delta_aria"]} min={0} max={100} step={5}
              pos={Math.round(s.delta * 100)} on={(v) => setS({ delta: v / 100 })} />
            <Chart x={[1, K_MAX]} y={[0, 1]} xLog xTicks={K_TICKS} yTicks={[0, 0.25, 0.5, 0.75, 1]} yFmt={(v) => `${Math.round(v * 100)}%`}
              xLabel={t["b.x"]} height={230} tr={tr}
              vline={sc.cross === null ? undefined : { x: sc.cross, label: `k = ${sc.cross}` }}
              aria={fmt(t["b.aria"], { b1: pct(sc.base[0]), r1: pct(sc.rl[0]), kmax: K_MAX, bk: pct(sc.base[K_MAX - 1]), rk: pct(sc.rl[K_MAX - 1]) })}
              series={[
                { pts: sc.ks.map((k, i) => [k, sc.base[i]]), color: "var(--neg)", width: 2.4, dash: "6 3" },
                { pts: sc.ks.map((k, i) => [k, sc.rl[i]]), color: "var(--pos)", width: 2.6 },
              ]}
              marks={[
                { x: 1, y: sc.base[0], color: "var(--neg)" }, { x: 1, y: sc.rl[0], color: "var(--pos)" },
                { x: K_MAX, y: sc.base[K_MAX - 1], color: "var(--neg)" }, { x: K_MAX, y: sc.rl[K_MAX - 1], color: "var(--pos)" },
              ]} />
            <div style={{ display: "flex", flexWrap: "wrap", gap: "2px 14px", fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
              <span><Swatch color="var(--neg)" dash="6 3" /> {t["b.base"]}</span>
              <span><Swatch color="var(--pos)" /> {t["b.rl"]}</span>
            </div>
            <div className="stat-row" style={{ marginTop: 8 }}>
              <div className="stat"><div className="k">pass@1</div><div className="v">{pct(sc.base[0])}% → {pct(sc.rl[0])}%</div>
                <div className="k">{t["b.s_arrow"]}</div></div>
              <div className="stat"><div className="k">pass@{K_MAX}</div><div className="v">{pct(sc.base[K_MAX - 1])}% → {pct(sc.rl[K_MAX - 1])}%</div>
                <div className="k">{t["b.s_arrow"]}</div></div>
              <div className="stat"><div className="k">{t["b.s_cross"]}</div><div className="v">{sc.cross === null ? "—" : `k = ${sc.cross}`}</div>
                <div className="k">{fmt(t["b.s_weak"], { weak: pct(sc.weakened), never: pct(sc.never) })}</div></div>
            </div>
          </>
        ))}
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
