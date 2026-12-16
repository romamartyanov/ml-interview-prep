import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { noise, qSample, quality, ringMixture, sample, sampleData, schedule, snr, type Pt, type ScheduleName } from "./logic";

const N = 300;            // points shown
const T = 1000;
const R = 2.6;            // plot half-width in data units
const S = 100;            // SVG units per data unit
const MIX = ringMixture();
const DATA = sampleData(MIX, N, 11);
const EPS = noise(N, 23);
const STEPS = [1, 4, 10, 20, 50, 1000];
const CLS_COLOR = ["var(--accent)", "var(--warn)"];

const X = (v: number) => (v + R) * S;
const Y = (v: number) => (R - v) * S;
const inside = (p: Pt) => Math.abs(p[0]) < R && Math.abs(p[1]) < R;
const pct = (v: number) => `${Math.round(v * 100)}%`;
const num = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v >= 0.001 ? v.toFixed(3) : v.toExponential(1));

type Mode = "forward" | "reverse";
type Cond = "none" | "a" | "b";

/** t = strings from src/i18n/viz/diffusion.yaml under "toy." */
export default function ToyDiffusion({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [mode, setMode] = useState<Mode>("reverse");
  const [sched, setSched] = useState<ScheduleName>("cosine");
  const [tf, setTf] = useState(300);          // forward: t in 0 … 1000 (0 = clean data)
  const [eta, setEta] = useState(0);
  const [steps, setSteps] = useState(20);
  const [cond, setCond] = useState<Cond>("none");
  const [w, setW] = useState(3);
  const [showX0, setShowX0] = useState(true);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const abs = useMemo(() => schedule(sched, T), [sched]);
  const cls = cond === "none" ? null : cond === "a" ? 0 : 1;
  const frames = useMemo(() => sample(MIX, abs, EPS, { steps, eta, cls, w }), [abs, steps, eta, cls, w]);
  const last = frames.length - 1;
  const si = Math.min(step, last);
  const fr = frames[si];

  // ?step=N opens the reverse process at step N (N sampler steps done).
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 0 && new URLSearchParams(location.search).has("step")) { setMode("reverse"); setStep(n); }
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (si >= last) { setPlaying(false); return; }
    const jump = Math.max(1, Math.round(last / 40));
    const id = setTimeout(() => setStep(Math.min(last, si + jump)), reduce ? 400 : Math.max(60, 2400 / Math.min(last, 40)));
    return () => clearTimeout(id);
  }, [playing, si, last, reduce]);

  const go = (n: number) => { setPlaying(false); setStep(Math.max(0, Math.min(last, n))); };
  const reset = <V,>(set: (v: V) => void) => (v: V) => { set(v); setStep(0); setPlaying(false); };

  // forward view
  const abF = tf === 0 ? 1 : abs[tf - 1];
  const fwd = useMemo(() => DATA.map((p, i) => [qSample(p[0], abF, EPS[i][0]), qSample(p[1], abF, EPS[i][1])] as Pt), [abF]);

  const pts = mode === "forward" ? fwd : fr.x;
  const x0s = mode === "reverse" && showX0 && si < last ? fr.x0 : [];
  const q = quality(fr.x, MIX, cls);
  const calls = si * (cls == null ? 1 : 2);
  const tShown = mode === "forward" ? tf : fr.t + 1;
  const abShown = mode === "forward" ? abF : fr.ab;

  let say = "";
  if (mode === "forward") say = tf === 0 ? t["say.f0"] : abF > 0.5 ? t["say.f1"] : abF > 0.02 ? t["say.f2"] : t["say.f3"];
  else if (si === 0) say = t["say.r0"];
  else if (si < last) say = fmt(t["say.r1"], { i: si, n: last });
  else say = steps === 1 ? t["say.one"] : q.onData < 0.5 ? t["say.few"] : cls != null && w >= 3 ? t["say.cfg"] : t["say.done"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          <button aria-pressed={mode === "forward"} onClick={() => { setMode("forward"); setPlaying(false); }}>{t["mode.forward"]}</button>
          <button aria-pressed={mode === "reverse"} onClick={() => setMode("reverse")}>{t["mode.reverse"]}</button>
        </span>
        <span className="seg" role="group" aria-label={t["sched_aria"]}>
          {(["linear", "cosine"] as const).map((s) => (
            <button key={s} aria-pressed={sched === s} onClick={() => reset(setSched)(s)}>{t[`sched.${s}`]}</button>
          ))}
        </span>
      </div>

      {mode === "forward" ? (
        <div className="controls">
          <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 260px" }}>
            t <strong style={{ minWidth: 40, fontVariantNumeric: "tabular-nums" }}>{tf}</strong>
            <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={T} step={10} value={tf} onChange={(e) => setTf(+e.target.value)} aria-label={t["t_aria"]} />
          </label>
        </div>
      ) : (
        <>
          <div className="controls">
            <span className="seg" role="group" aria-label={t["sampler_aria"]}>
              <button aria-pressed={eta === 1} onClick={() => reset(setEta)(1)}>{t["ddpm"]}</button>
              <button aria-pressed={eta === 0} onClick={() => reset(setEta)(0)}>{t["ddim"]}</button>
            </span>
            <span style={{ fontSize: 13, color: "var(--muted)" }}>{t["steps"]}</span>
            <span className="seg" role="group" aria-label={t["steps_aria"]}>
              {STEPS.map((n) => <button key={n} aria-pressed={steps === n} onClick={() => reset(setSteps)(n)}>{n}</button>)}
            </span>
          </div>
          <div className="controls">
            <span style={{ fontSize: 13, color: "var(--muted)" }}>{t["cond"]}</span>
            <span className="seg" role="group" aria-label={t["cond_aria"]}>
              {(["none", "a", "b"] as const).map((c) => <button key={c} aria-pressed={cond === c} onClick={() => reset(setCond)(c)}>{t[`cond.${c}`]}</button>)}
            </span>
            <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px", opacity: cls == null ? 0.45 : 1 }}>
              {t["w"]} <strong style={{ minWidth: 28, fontVariantNumeric: "tabular-nums" }}>{w}</strong>
              <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={8} step={0.5} value={w} disabled={cls == null}
                onChange={(e) => reset(setW)(+e.target.value)} aria-label={t["w_aria"]} />
            </label>
          </div>
          <div className="controls">
            <button className="btn" onClick={() => go(si - 1)} disabled={si === 0}>{t["back"]}</button>
            <button className="btn primary" onClick={() => { if (si === last) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : si === last ? t["replay"] : t["play"]}</button>
            <button className="btn" onClick={() => go(si + 1)} disabled={si === last}>{t["next"]}</button>
            <input style={{ flex: "1 1 120px", minWidth: 0 }} type="range" min={0} max={last} value={si} onChange={(e) => go(+e.target.value)} aria-label={t["progress_aria"]} />
            <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: si, n: last })}</span>
            <label style={{ fontSize: 13, display: "flex", alignItems: "center", gap: 5 }}>
              <input type="checkbox" checked={showX0} onChange={(e) => setShowX0(e.target.checked)} /> {t["show_x0"]}
            </label>
          </div>
        </>
      )}

      <p style={{ margin: "6px 0 10px", minHeight: "3em" }} aria-live="polite">{say}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        <svg viewBox={`0 0 ${2 * R * S} ${2 * R * S}`} width="100%" style={{ maxWidth: 420, flex: "1 1 280px", display: "block", background: "var(--surface-2)", borderRadius: 8 }}
          role="img" aria-label={fmt(t["plot_aria"], { t: tShown, on: pct(q.onData) })}>
          <line x1={X(-R)} x2={X(R)} y1={Y(0)} y2={Y(0)} stroke="var(--border)" strokeWidth={1.5} />
          <line x1={X(0)} x2={X(0)} y1={Y(-R)} y2={Y(R)} stroke="var(--border)" strokeWidth={1.5} />
          {MIX.means.map((mu, k) => (
            <circle key={k} cx={X(mu[0])} cy={Y(mu[1])} r={3 * MIX.std * S} fill="none" strokeWidth={3}
              stroke={CLS_COLOR[MIX.cls[k]]} opacity={cls == null || cls === MIX.cls[k] ? 0.75 : 0.25} />
          ))}
          {x0s.filter(inside).map((p, i) => (
            <circle key={`g${i}`} cx={X(p[0])} cy={Y(p[1])} r={5} fill="var(--accent)" opacity={0.35} />
          ))}
          {pts.filter(inside).map((p, i) => (
            <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={6} fill="var(--text)" opacity={0.7}
              style={{ transition: reduce || playing ? undefined : "cx .25s, cy .25s" }} />
          ))}
        </svg>

        <div style={{ flex: "1 1 220px", display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)" }}>
            <span><Dot c="var(--text)" /> {mode === "forward" ? t["legend.xt"] : t["legend.x"]}</span>
            {mode === "reverse" && showX0 && <span><Dot c="var(--accent)" o={0.4} /> {t["legend.x0"]}</span>}
            <span><Ring c={CLS_COLOR[0]} /> {t["legend.a"]}</span>
            <span><Ring c={CLS_COLOR[1]} /> {t["legend.b"]}</span>
          </div>
          <div className="stat-row">
            <div className="stat"><div className="k">t</div><div className="v">{tShown <= 0 ? 0 : tShown}</div></div>
            <div className="stat"><div className="k">ᾱ</div><div className="v">{num(abShown)}</div></div>
            <div className="stat"><div className="k">{t["stat.snr"]}</div><div className="v">{abShown >= 1 ? "∞" : num(snr(abShown))}</div></div>
          </div>
          {mode === "forward" ? (
            <div className="stat-row">
              <div className="stat"><div className="k">{t["stat.signal"]}</div><div className="v">{Math.sqrt(abF).toFixed(3)}</div></div>
              <div className="stat"><div className="k">{t["stat.noise"]}</div><div className="v">{Math.sqrt(1 - abF).toFixed(3)}</div></div>
            </div>
          ) : (
            <div className="stat-row">
              <div className="stat"><div className="k">{t["stat.calls"]}</div><div className="v">{calls}</div></div>
              <div className="stat"><div className="k">{cls == null ? t["stat.on"] : t["stat.on_cls"]}</div>
                <div className="v" style={{ color: si === last ? (q.onData > 0.9 ? "var(--ok)" : "var(--bad)") : undefined }}>{pct(q.onData)}</div></div>
              <div className="stat"><div className="k">{t["stat.spread"]}</div>
                <div className="v" style={{ color: si === last && q.onData > 0.9 && q.spread < 0.7 ? "var(--warn)" : undefined }}>{si === last ? q.spread.toFixed(2) : "—"}</div></div>
            </div>
          )}
          <p className="viz-sub" style={{ margin: 0 }}>{mode === "forward" ? t["note.forward"] : cls == null ? t["note.reverse"] : t["note.cfg"]}</p>
        </div>
      </div>
    </div>
  );
}

function Dot({ c, o = 0.7 }: { c: string; o?: number }) {
  return <span style={{ display: "inline-block", width: 9, height: 9, borderRadius: 5, background: c, opacity: o, verticalAlign: "middle", marginRight: 3 }} />;
}
function Ring({ c }: { c: string }) {
  return <span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 6, border: `2px solid ${c}`, verticalAlign: "middle", marginRight: 3 }} />;
}
