import { useReducedMotion } from "motion/react";
import { useMemo, useState, type ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import { ciHalfWidth, maxDiscordance, mde, nForPower, power, seDiffPaired, seDiffUnpaired, simulatePairedRuns, Z95 } from "./logic";

const N_MIN = 50, N_MAX = 5000;
const RUNS = 5;
const sig2 = (x: number) => Number(x.toPrecision(2));
const pp = (v: number, digits = 1) => (v * 100).toFixed(digits);
const spp = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)}`;
const int = (v: number) => v.toLocaleString("en-US").replace(/,/g, " ");

// One SVG: model scores with 95% intervals on top, five simulated runs below, sharing the accuracy axis.
const W = 340, ml = 74, mr = 50, PW = W - ml - mr, mt = 8, ROW = 26, GAP = 22;
const H1 = mt + 2 * ROW + GAP + RUNS * 20 + 26;
// Second SVG: the gap B − A with its unpaired and paired 95% intervals.
const D_LO = -0.12, D_HI = 0.24, H2 = mt + 2 * ROW + 26;
const dx = (v: number) => ml + ((Math.min(D_HI, Math.max(D_LO, v)) - D_LO) / (D_HI - D_LO)) * PW;

/** t = strings from src/i18n/viz/llm-evaluation.yaml under "noise." */
export default function EvalNoise({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [N, setN] = useState(500);
  const [pA, setPA] = useState(0.8);
  const [delta, setDelta] = useState(0.03);
  const [dRaw, setD] = useState(0.1);
  const [seed, setSeed] = useState(1);

  const pB = pA + delta;
  const dMax = maxDiscordance(pA, pB);
  const d = Math.min(Math.max(dRaw, delta, 0.01), dMax); // discordance can't be below the gap or above what the accuracies allow

  const hA = ciHalfWidth(pA, N), hB = ciHalfWidth(pB, N);
  const seU = seDiffUnpaired(pA, pB, N), seP = seDiffPaired(d, delta, N);
  const hU = Z95 * seU, hP = Z95 * seP;
  const sigU = delta > 0 && delta >= hU, sigP = delta > 0 && delta >= hP;
  const nU = delta > 0 ? nForPower(seU * seU * N, delta) : Infinity;
  const nP = delta > 0 ? nForPower(seP * seP * N, delta) : Infinity;
  const runs = useMemo(() => simulatePairedRuns(pA, delta, d, N, RUNS, seed), [pA, delta, d, N, seed]);

  // Accuracy axis: 50 points wide, following model A.
  const lo = Math.min(Math.max(pA - 0.2, 0), 0.5), hi = lo + 0.5;
  const ax = (v: number) => ml + ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * PW;
  const ticks = Array.from({ length: 11 }, (_, k) => lo + k * 0.05).filter((_, k) => k % 2 === 0);
  const tr = reduce ? undefined : "transform .3s ease";
  const trBar = reduce ? undefined : "x .3s ease, width .3s ease";

  const gaps = runs.map((r) => r.b - r.a);
  const bWins = gaps.filter((g) => g > 0).length;
  const aScores = runs.map((r) => r.a);

  const vars = {
    N: int(N), p: pp(pA, 0), delta: pp(delta), hw: pp(hA), hwU: pp(hU), hwP: pp(hP), d: pp(d, 0),
    nU: Number.isFinite(nU) ? int(nU) : "∞", nP: Number.isFinite(nP) ? int(nP) : "∞",
    zu: (delta / seU).toFixed(1), zp: (delta / seP).toFixed(1),
  };
  const key = delta === 0 ? "zero" : sigU && sigP ? "both" : sigP ? "paired" : sigU ? "unpaired" : "neither";
  const caption = fmt(t[`caption.${key}`], vars) + " " + fmt(t["caption.runs"], {
    k: bWins, runs: RUNS, amin: pp(Math.min(...aScores)), amax: pp(Math.max(...aScores)),
    gmin: spp(Math.min(...gaps)), gmax: spp(Math.max(...gaps)),
  });

  const label = { display: "flex", alignItems: "center", gap: 8, flex: "1 1 260px", minWidth: 0 } as const;
  const slider = (name: string, shown: string, input: ReactNode) => (
    <label style={label}>
      <span style={{ flex: "none" }}>{t[name]}</span>
      <strong style={{ minWidth: 52, flex: "none", whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      {input}
    </label>
  );
  const range = { flex: 1, minWidth: 0 } as const;

  const bar = (cy: number, c: number, h: number, color: string, scale: (v: number) => number) => (
    <>
      <rect x={scale(c - h)} y={cy - 4} width={Math.max(0, scale(c + h) - scale(c - h))} height={8} rx={4}
        fill={color} opacity={0.22} style={{ transition: trBar }} />
      <g style={{ transform: `translateX(${scale(c)}px)`, transition: tr }}>
        <circle cx={0} cy={cy} r={4.5} fill={color} />
      </g>
    </>
  );
  const runsTop = mt + 2 * ROW + GAP;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        {slider("n", int(N), <input style={range} type="range" min={Math.log10(N_MIN)} max={Math.log10(N_MAX)} step={0.01}
          value={Math.log10(N)} onChange={(e) => setN(Math.round(sig2(10 ** +e.target.value)))} aria-label={t["n_aria"]} aria-valuetext={String(N)} />)}
        {slider("p", `${pp(pA, 0)}%`, <input style={range} type="range" min={0.5} max={0.88} step={0.01} value={pA}
          onChange={(e) => setPA(+e.target.value)} aria-label={t["p_aria"]} />)}
      </div>
      <div className="controls">
        {slider("delta", `${pp(delta)} ${t["pp"]}`, <input style={range} type="range" min={0} max={0.1} step={0.005} value={delta}
          onChange={(e) => setDelta(+e.target.value)} aria-label={t["delta_aria"]} />)}
        {slider("d", `${pp(d, 0)}%`, <input style={range} type="range" min={0.01} max={0.4} step={0.01} value={d}
          onChange={(e) => setD(+e.target.value)} aria-label={t["d_aria"]} />)}
      </div>

      <svg viewBox={`0 0 ${W} ${H1}`} width="100%" style={{ display: "block", maxWidth: 460, fontSize: 11 }} role="img"
        aria-label={fmt(t["chart1.aria"], { a: pp(pA), b: pp(pB), hw: pp(hA) })}>
        {ticks.map((v) => (
          <g key={v.toFixed(2)}>
            <line x1={ax(v)} x2={ax(v)} y1={mt} y2={H1 - 26} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ax(v)} y={H1 - 13} textAnchor="middle" fill="var(--muted)" fontSize={10}>{`${Math.round(v * 100)}%`}</text>
          </g>
        ))}
        <text x={ml + PW} y={H1 - 1} textAnchor="end" fill="var(--muted)" fontSize={10}>{t["chart1.x"]}</text>
        {[{ p: pA, h: hA, c: "var(--neg)", n: "A" }, { p: pB, h: hB, c: "var(--pos)", n: "B" }].map((m, i) => {
          const cy = mt + ROW * i + ROW / 2;
          return (
            <g key={m.n}>
              <text x={ml - 8} y={cy + 4} textAnchor="end" fill="var(--text)">{fmt(t["model"], { m: m.n })}</text>
              {bar(cy, m.p, m.h, m.c, ax)}
              <text x={W - 2} y={cy + 4} textAnchor="end" fill="var(--muted)" style={{ fontVariantNumeric: "tabular-nums" }}>{`±${pp(m.h)}`}</text>
            </g>
          );
        })}
        <text x={4} y={runsTop - 6} fill="var(--muted)" fontSize={10}>{fmt(t["chart1.runs"], { runs: RUNS, N: int(N) })}</text>
        {runs.map((r, k) => {
          const cy = runsTop + 20 * k + 10;
          return (
            <g key={k}>
              <text x={ml - 8} y={cy + 4} textAnchor="end" fill="var(--muted)" fontSize={10.5}>{fmt(t["run"], { k: k + 1 })}</text>
              <line x1={ax(r.a)} x2={ax(r.b)} y1={cy} y2={cy} stroke="var(--muted)" strokeWidth={1.2} />
              <circle cx={ax(r.a)} cy={cy} r={3.8} fill="var(--neg)" />
              <circle cx={ax(r.b)} cy={cy} r={3.8} fill="var(--pos)" />
              <text x={W - 2} y={cy + 4} textAnchor="end" fill={delta > 0 && r.b < r.a ? "var(--bad)" : "var(--muted)"} fontSize={10.5}
                style={{ fontVariantNumeric: "tabular-nums" }}>{spp(r.b - r.a)}</text>
            </g>
          );
        })}
      </svg>

      <div className="controls" style={{ margin: "6px 0 10px" }}>
        <button className="btn" onClick={() => setSeed((s) => s + 1)}>{t["rerun"]}</button>
        <span style={{ fontSize: 12.5, color: "var(--muted)" }}>{t["legend.runs"]}</span>
      </div>

      <figure style={{ margin: 0 }}>
        <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4, fontFamily: "var(--mono)" }}>{t["chart2.title"]}</figcaption>
        <svg viewBox={`0 0 ${W} ${H2}`} width="100%" style={{ display: "block", maxWidth: 460, fontSize: 11 }} role="img"
          aria-label={fmt(t["chart2.aria"], { delta: pp(delta), hwU: pp(hU), hwP: pp(hP) })}>
          {[-0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2].map((v) => (
            <g key={v}>
              <line x1={dx(v)} x2={dx(v)} y1={mt} y2={H2 - 26} stroke={v === 0 ? "var(--text)" : "var(--border)"} strokeDasharray={v === 0 ? undefined : "2 4"} />
              <text x={dx(v)} y={H2 - 13} textAnchor="middle" fill="var(--muted)" fontSize={10}>{v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.round(Math.abs(v) * 100)}`}</text>
            </g>
          ))}
          <text x={ml + PW} y={H2 - 1} textAnchor="end" fill="var(--muted)" fontSize={10}>{t["chart2.x"]}</text>
          {[{ h: hU, sig: sigU, k: "unpaired" }, { h: hP, sig: sigP, k: "paired" }].map((r, i) => {
            const cy = mt + ROW * i + ROW / 2;
            const color = r.sig ? "var(--ok)" : "var(--muted)";
            return (
              <g key={r.k}>
                <text x={ml - 8} y={cy + 4} textAnchor="end" fill="var(--text)">{t[`chart2.${r.k}`]}</text>
                {bar(cy, delta, r.h, color, dx)}
                <text x={W - 2} y={cy + 4} textAnchor="end" fill={r.sig ? "var(--ok)" : "var(--muted)"} fontWeight={r.sig ? 650 : 400}
                  style={{ fontVariantNumeric: "tabular-nums" }}>{`±${pp(r.h)}`}</text>
              </g>
            );
          })}
        </svg>
        <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 0" }}>{t["chart2.note"]}</p>
      </figure>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.ci"]}</div><div className="v">±{pp(hA)} {t["pp"]}</div></div>
        <div className="stat"><div className="k">{t["stat.mde"]}</div><div className="v">{pp(mde(seU))} · {pp(mde(seP))} {t["pp"]}</div></div>
        <div className="stat"><div className="k">{t["stat.power"]}</div><div className="v">
          {delta > 0 ? `${Math.round(power(delta, seU) * 100)}% · ${Math.round(power(delta, seP) * 100)}%` : "—"}</div></div>
        <div className="stat"><div className="k">{t["stat.n"]}</div><div className="v">{vars.nU} · {vars.nP}</div></div>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, color: "var(--text)" }} aria-live="polite">{caption}</p>
      <p className="viz-sub" style={{ marginTop: 6 }}>{t["note"]}</p>
    </div>
  );
}
