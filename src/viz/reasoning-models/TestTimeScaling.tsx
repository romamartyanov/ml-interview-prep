import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  MIXES, N_GRID, POLISH_BONUS, POLISH_SHARE, PRICE_PER_M, costPerCorrect, costPerQuestion, majoritySplit, marginalCost, peak,
  pluralityThreshold, problemSet, ttsCurves, type Mix,
} from "./logic";
import { useWidth } from "../distributed-training/useWidth";
import { Badge, Chart, Range, Swatch, Tour, kTok, n0, pct, pct1, stepFromUrl, usd } from "./ui";

type Method = "single" | "majority" | "rm" | "pass";
interface Cfg { mix: Mix; kappa: number; sigma: number; bias: boolean; tok: number; n: number }
const BASE: Cfg = { mix: "mixed", kappa: 0.3, sigma: 0.6, bias: false, tok: 2000, n: 16 };
// Guided tour: each step is a full setting of the controls plus the curve it is about. Captions are computed from logic.
const STEPS: { key: string; cfg: Cfg; focus: Method | null }[] = [
  { key: "vote", cfg: BASE, focus: "majority" },
  { key: "verifier", cfg: BASE, focus: "pass" },
  { key: "rm", cfg: { ...BASE, bias: true }, focus: "rm" },
  { key: "mistake", cfg: { ...BASE, kappa: 0.9 }, focus: "majority" },
  { key: "hard", cfg: { ...BASE, mix: "hard", n: 64 }, focus: null },
];
const N_SEL = [1, 2, 4, 8, 16, 32, 64]; // N the reader can pick: powers of 2, so "the last doubling" is always defined
const TOKS = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000];
const METHODS: { m: Method; color: string; dash?: string }[] = [
  { m: "single", color: "var(--muted)", dash: "2 4" },
  { m: "majority", color: "var(--accent)" },
  { m: "rm", color: "var(--pos)" },
  { m: "pass", color: "var(--ok)", dash: "7 4" },
];
const NMAX = N_GRID[N_GRID.length - 1];

/** t = strings from src/i18n/viz/reasoning-models.yaml under "tts." */
export default function TestTimeScaling({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  // Animate marker moves only after the reader changes something (not on load, when the width is measured and ?step= applies).
  const [touched, setTouched] = useState(false);
  // On narrow screens the table puts the method name on its own line above the three numbers.
  const [tref, tw] = useWidth<HTMLDivElement>(560, 200);
  const narrow = tw < 460;

  useEffect(() => {
    const i = stepFromUrl(STEPS.length);
    if (i !== null) { setCfg(STEPS[i].cfg); setTour(i); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); setTouched(true); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); setTouched(true); };
  const { mix, kappa, sigma, bias, tok, n } = cfg;
  const focus = tour === null ? null : STEPS[tour].focus;
  const tr = reduce || !touched ? undefined : "transform .3s ease";

  // ---------- numbers ----------
  const c = useMemo(() => ttsCurves({ mix, kappa, rm: { sigma, bias } }), [mix, kappa, sigma, bias]);
  const qs = problemSet(mix);
  const ix = (k: number) => N_GRID.indexOf(k);
  const curve = (m: Method) => (m === "single" ? N_GRID.map(() => c.single) : c[m]);
  const accAt = (m: Method, k: number) => curve(m)[ix(k)];
  const thr = pluralityThreshold(kappa);

  const caption = (() => {
    const key = tour === null ? null : STEPS[tour].key;
    if (key === "vote") {
      const pk = peak(c.majority);
      return fmt(t["cap.vote"], {
        P: qs.length, s1: pct(c.single), m4: pct(accAt("majority", 4)), m16: pct(accAt("majority", 16)), m64: pct(accAt("majority", NMAX)),
        mp: pct(pk.v), np: N_GRID[pk.i], plural: pct(c.pluralShare), k: Math.round(kappa * 100), nmax: NMAX,
      });
    }
    if (key === "verifier") {
      return fmt(t["cap.verifier"], {
        p4: pct(accAt("pass", 4)), p64: pct(accAt("pass", NMAX)), ceil: pct(1 - c.neverShare), never: pct(c.neverShare), nmax: NMAX,
        m64: pct(accAt("majority", NMAX)),
      });
    }
    if (key === "rm") {
      const pk = peak(c.rm);
      return fmt(t["cap.rm"], {
        sigma: sigma.toFixed(1), polish: Math.round(POLISH_SHARE * 100), bonus: POLISH_BONUS, pk: pct(pk.v), npk: N_GRID[pk.i],
        r64: pct(accAt("rm", NMAX)), p64: pct(accAt("pass", NMAX)), nmax: NMAX,
      });
    }
    if (key === "mistake") {
      const s = majoritySplit(mix, kappa, NMAX);
      return fmt(t["cap.mistake"], {
        k: Math.round(kappa * 100), thr: thr.toFixed(2), ms: pct(s.mistake.share), ma1: pct(s.mistake.acc1), maN: pct(s.mistake.accN),
        ps: pct(s.plural.share), pa1: pct(s.plural.acc1), paN: pct(s.plural.accN), nmax: NMAX, s1: pct(c.single), m64: pct(accAt("majority", NMAX)),
      });
    }
    if (key === "hard") {
      const pk = peak(c.majority);
      const tiny = qs.filter((q) => q > 0 && q < 0.05).length / qs.length;
      return fmt(t["cap.hard"], {
        never: pct(c.neverShare), tiny: pct(tiny), s1: pct(c.single), mp: pct(pk.v), np: N_GRID[pk.i], r64: pct(accAt("rm", NMAX)),
        p64: pct(accAt("pass", NMAX)), nmax: NMAX, tok64: n0(NMAX * tok), half: NMAX / 2,
        marg: usd(marginalCost(NMAX / 2, accAt("pass", NMAX / 2), NMAX, accAt("pass", NMAX), tok)),
        c1: usd(costPerCorrect(1, tok, c.single)), price: PRICE_PER_M,
      });
    }
    return fmt(t["cap.free"], {
      n, s1: pct(c.single), m: pct(accAt("majority", n)), r: pct(accAt("rm", n)), p: pct(accAt("pass", n)), tokq: n0(n * tok),
      cost: usd(costPerQuestion(n, tok)),
    });
  })();

  const series = METHODS.map(({ m, color, dash }) => ({
    pts: N_GRID.map((k, j) => [k, curve(m)[j]]), color, dash,
    width: focus === m ? 3.4 : m === "single" ? 1.8 : 2.4,
    opacity: focus && focus !== m && m !== "single" ? 0.3 : 1,
  }));

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub"><Badge>{t["badge"]}</Badge>{fmt(t["sub"], { P: qs.length })}</p>

      <Tour t={t} keys={STEPS.map((s) => s.key)} tour={tour} go={go} caption={caption} />

      {/* controls */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 250px), 1fr))", gap: "2px 18px", marginTop: 12 }}>
        <div className="controls" style={{ margin: "2px 0 4px", gap: "4px 8px" }}>
          <span style={{ color: "var(--muted)", fontSize: 13 }}>{t["mix"]}</span>
          <span className="seg" role="group" aria-label={t["mix"]}>
            {MIXES.map((m) => <button key={m} aria-pressed={mix === m} onClick={() => set({ mix: m })}>{t[`mix.${m}`]}</button>)}
          </span>
        </div>
        <Range label={t["kappa"]} value={`${Math.round(kappa * 100)}%`} aria={t["kappa_aria"]} min={0} max={100} step={5}
          pos={Math.round(kappa * 100)} on={(v) => set({ kappa: v / 100 })} />
        <Range label={t["sigma"]} value={sigma.toFixed(1)} aria={t["sigma_aria"]} min={1} max={20} step={1}
          pos={Math.round(sigma * 10)} on={(v) => set({ sigma: v / 10 })} />
        <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13, margin: "2px 0 4px" }}>
          <input type="checkbox" checked={bias} onChange={(e) => set({ bias: e.target.checked })} />
          <span>{fmt(t["bias"], { polish: Math.round(POLISH_SHARE * 100) })}</span>
        </label>
        <Range label={t["tok"]} value={n0(tok)} aria={t["tok_aria"]} min={0} max={TOKS.length - 1} step={1}
          pos={Math.max(0, TOKS.indexOf(tok))} on={(v) => set({ tok: TOKS[v] })} />
        <Range label={t["n"]} value={String(n)} aria={t["n_aria"]} min={0} max={N_SEL.length - 1} step={1}
          pos={Math.max(0, N_SEL.indexOf(n))} on={(v) => set({ n: N_SEL[v] })} />
      </div>
      <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "var(--muted)" }}>
        {fmt(t["kappa_hint"], { k: kappa.toFixed(2), thr: thr.toFixed(2), plural: pct(c.pluralShare) })}
      </p>

      {/* chart */}
      <figure style={{ margin: "10px 0 0", padding: "10px 10px 8px", border: "1px solid var(--border)", borderRadius: 8, minWidth: 0 }}>
        <figcaption style={{ fontSize: 13.5, fontWeight: 650, marginBottom: 6 }}>
          {t["chart"]} <span style={{ fontWeight: 400, color: "var(--muted)", fontSize: 12.5 }}>· {t[`mix.${mix}`]}</span>
        </figcaption>
        <Chart x={[1, NMAX]} y={[0, 1]} xLog xTicks={N_SEL} xSub={(v) => kTok(v * tok)} yTicks={[0, 0.25, 0.5, 0.75, 1]}
          yFmt={(v) => `${Math.round(v * 100)}%`} xLabel={t["x"]} series={series} tr={tr} height={270}
          vline={{ x: n, label: `N = ${n}` }}
          marks={METHODS.filter((o) => o.m !== "single").map((o) => ({ x: n, y: accAt(o.m, n), color: o.color }))}
          aria={fmt(t["aria"], { n, s1: pct(c.single), m: pct(accAt("majority", n)), r: pct(accAt("rm", n)), p: pct(accAt("pass", n)) })} />

        {/* legend + numbers at the chosen N */}
        <div ref={tref} role="table" aria-label={fmt(t["table_aria"], { n })} style={{ marginTop: 8, fontSize: 13 }}>
          <div role="row" style={rowStyle(true, narrow)}>
            <span role="columnheader" style={narrow ? { gridColumn: "1 / -1" } : undefined}>{fmt(t["col.method"], { n })}</span>
            <span role="columnheader" style={num}>{t["col.acc"]}</span>
            <span role="columnheader" style={num}>{t["col.per"]}</span>
            <span role="columnheader" style={num}>{fmt(t["col.last"], { a: Math.max(1, n / 2), b: n })}</span>
          </div>
          {METHODS.map(({ m, color, dash }) => {
            const a = m === "single" ? c.single : accAt(m, n);
            const nn = m === "single" ? 1 : n;
            const prev = n >= 2 && m !== "single" ? accAt(m, n / 2) : null;
            const d = prev === null ? null : a - prev;
            const marg = prev === null ? Infinity : marginalCost(n / 2, prev, n, a, tok);
            return (
              <div role="row" key={m} style={{ ...rowStyle(false, narrow), opacity: focus && focus !== m && m !== "single" ? 0.55 : 1 }}>
                <span role="cell" style={{ display: "flex", gap: 6, alignItems: "baseline", minWidth: 0, gridColumn: narrow ? "1 / -1" : undefined }}>
                  <Swatch color={color} dash={dash} />
                  <span style={{ minWidth: 0 }}>{t[`m.${m}`]}</span>
                </span>
                <strong role="cell" style={num}>{pct(a)}%</strong>
                <span role="cell" style={num}>{usd(costPerCorrect(nn, tok, a))}</span>
                <span role="cell" style={num}>
                  {d === null ? "—" : (
                    <>
                      <span style={{ color: d > 0.0005 ? "var(--text)" : "var(--bad)" }}>{d >= 0 ? "+" : "−"}{pct1(Math.abs(d))} {t["pts"]}</span>
                      <br />
                      <span style={{ color: "var(--muted)", fontSize: 12 }}>{Number.isFinite(marg) ? fmt(t["per_extra"], { c: usd(marg) }) : t["no_gain"]}</span>
                    </>
                  )}
                </span>
              </div>
            );
          })}
        </div>
        <p style={{ margin: "8px 0 0", fontSize: 13 }}>
          {fmt(t["cost_line"], { n, tok: n0(tok), total: n0(n * tok), cost: usd(costPerQuestion(n, tok)), price: PRICE_PER_M })}
        </p>
      </figure>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

const num = { textAlign: "right", fontVariantNumeric: "tabular-nums" } as const;
const rowStyle = (head: boolean, narrow: boolean) => ({
  display: "grid", gap: narrow ? "2px 8px" : 8,
  gridTemplateColumns: narrow ? "minmax(0, 0.8fr) minmax(0, 1fr) minmax(0, 1.2fr)" : "minmax(0, 1.7fr) minmax(0, 0.8fr) minmax(0, 0.9fr) minmax(0, 1.25fr)",
  alignItems: "baseline", padding: "4px 2px", borderTop: head ? "none" : "1px solid var(--border)",
  ...(head ? { fontSize: 11.5, color: "var(--muted)" } : {}),
}) as const;
