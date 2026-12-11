import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { SCENARIOS, acceptanceRate, expectedTokens, specRound, speedup, type SpecStep } from "./logic";

type Sc = keyof typeof SCENARIOS;
const SC: Sc[] = ["typical", "good", "bad"];
const f2 = (v: number) => v.toFixed(2);
const K = 4;

function Bar({ v, color, dashed }: { v: number; color: string; dashed?: boolean }) {
  return (
    <span style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
      <span style={{ flex: 1, minWidth: 0, height: 10, background: "var(--surface)", borderRadius: 2, position: "relative" }}>
        <span style={{ position: "absolute", inset: 0, width: `${v * 100}%`, background: dashed ? "transparent" : color, border: dashed ? `1.5px dashed ${color}` : undefined, boxSizing: "border-box", borderRadius: 2 }} />
      </span>
      <span style={{ width: 32, textAlign: "right", fontVariantNumeric: "tabular-nums", fontSize: 12.5 }}>{f2(v)}</span>
    </span>
  );
}

/** t = strings from src/i18n/viz/decoding.yaml under "spec." */
export default function SpeculativeStepper({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [sc, setSc] = useState<Sc>("typical");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [alpha, setAlpha] = useState(0.8);
  const [k, setK] = useState(4);
  const [c, setC] = useState(0.05);
  // Animate the narration only after the first user action, so it is never stuck invisible off-screen.
  const moved = useRef(false);
  useEffect(() => { moved.current = true; });

  const S = SCENARIOS[sc];
  const round = useMemo(() => specRound(S), [S]);
  const last = round.steps.length - 1;
  const si = Math.min(step, last);
  const cur: SpecStep = round.steps[si];

  // ?step=N (1-based) deep-links a step of the default scenario.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1) setStep(n - 1);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (si >= last) { setPlaying(false); return; }
    const id = setTimeout(() => setStep(si + 1), 2200);
    return () => clearTimeout(id);
  }, [playing, si, last]);

  const go = (n: number) => { setPlaying(false); setStep(Math.max(0, Math.min(last, n))); };

  // What is known after step si: which draft tokens are checked, accepted, rejected, dropped; what text was gained.
  const seen = round.steps.slice(0, si + 1);
  const verified = si >= 1;
  const status = S.draft.map((_, i) => {
    const ck = seen.find((x) => x.kind === "check" && x.pos === i) as Extract<SpecStep, { kind: "check" }> | undefined;
    if (ck) return ck.accept ? "accepted" : "rejected";
    const rej = seen.find((x) => x.kind === "check" && !x.accept) as Extract<SpecStep, { kind: "check" }> | undefined;
    if (rej && i > rej.pos) return "dropped";
    return "pending";
  });
  const gained: { tok: string; how: "accepted" | "resampled" | "bonus" }[] = [];
  for (const x of seen) {
    if (x.kind === "check" && x.accept) gained.push({ tok: S.draft[x.pos].cands[S.draft[x.pos].pick], how: "accepted" });
    if (x.kind === "resample") gained.push({ tok: S.draft[x.pos].cands[x.token], how: "resampled" });
    if (x.kind === "bonus") gained.push({ tok: S.bonus.cands[x.token], how: "bonus" });
  }

  let text = "";
  let head = t[`kind.${cur.kind}`];
  if (cur.kind === "draft") text = fmt(t["say.draft"], { tokens: S.draft.map((d) => d.cands[d.pick]).join(" ") });
  else if (cur.kind === "verify") text = t["say.verify"];
  else if (cur.kind === "check") {
    const d = S.draft[cur.pos], tok = d.cands[d.pick];
    head = fmt(t["kind.check"], { i: cur.pos + 1 });
    const v = { tok, p: f2(d.p[d.pick]), q: f2(d.q[d.pick]), r: f2(Math.min(1, cur.ratio)), u: f2(d.u) };
    text = fmt(t[cur.ratio >= 1 ? "say.accept_always" : cur.accept ? "say.accept" : "say.reject"], v);
  } else if (cur.kind === "resample") {
    const d = S.draft[cur.pos];
    const res = cur.residual.map((v, i) => (v > 0 ? `${d.cands[i]} ${f2(v)}` : "")).filter(Boolean).join(", ");
    text = fmt(t["say.resample"], { res, u: f2(d.uRes), tok: d.cands[cur.token] });
  } else if (cur.kind === "bonus") text = fmt(t["say.bonus"], { u: f2(S.bonus.u), tok: S.bonus.cands[cur.token] });
  else text = fmt(t["say.done"], { n: round.output.length, a: round.accepted });

  const focus = cur.kind === "check" || cur.kind === "resample" ? cur.pos : null;
  const chip = (bg: string, fg: string, border = "transparent") => ({
    padding: "3px 8px", borderRadius: 6, background: bg, color: fg, border: `1.5px solid ${border}`, fontFamily: "var(--mono)", fontSize: 13.5, whiteSpace: "nowrap" as const,
  });
  const stColor: Record<string, string> = { pending: "var(--muted)", accepted: "var(--ok)", rejected: "var(--bad)", dropped: "var(--muted)" };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["scenario_aria"]}>
          {SC.map((x) => <button key={x} aria-pressed={sc === x} onClick={() => { setSc(x); setPlaying(false); setStep(0); }}>{t[`sc.${x}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        <button className="btn" onClick={() => go(si - 1)} disabled={si === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (si === last) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : si === last ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => go(si + 1)} disabled={si === last}>{t["next"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: si + 1, n: last + 1 })}</span>
        <span style={{ display: "flex", flexWrap: "wrap", gap: 3 }}>
          {round.steps.map((x, i) => (
            <button key={i} onClick={() => go(i)} aria-label={fmt(t["step_of"], { i: i + 1, n: last + 1 })}
              style={{ width: 12, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= si ? (x.kind === "check" && !x.accept ? "var(--bad)" : "var(--accent)") : "var(--border)" }} />
          ))}
        </span>
      </div>

      <motion.p key={`${sc}-${si}`} initial={reduce || !moved.current ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
        style={{ margin: "6px 0 12px", minHeight: "4.6em" }} aria-live="polite">
        <strong>{si + 1}. {head}.</strong> {text}
      </motion.p>

      {/* draft row */}
      <div style={{ display: "grid", gridTemplateColumns: "auto minmax(0, 1fr)", gap: "8px 10px", alignItems: "start", fontSize: 13 }}>
        <span style={{ color: "var(--muted)", paddingTop: 4 }}>{t["row.draft"]}</span>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {S.draft.map((d, i) => {
            const st = status[i];
            const isFocus = focus === i;
            return (
              <div key={i} style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 2, minWidth: 64 }}>
                <span style={{
                  ...chip(st === "accepted" ? "color-mix(in oklab, var(--ok) 16%, var(--surface))" : st === "rejected" ? "color-mix(in oklab, var(--bad) 14%, var(--surface))" : "var(--surface-2)",
                    st === "dropped" ? "var(--muted)" : "var(--text)", isFocus ? "var(--accent)" : stColor[st] === "var(--muted)" ? "var(--border)" : stColor[st]),
                  textDecoration: st === "rejected" || st === "dropped" ? "line-through" : undefined,
                  transition: reduce ? undefined : "background .3s, border-color .3s",
                }}>{d.cands[d.pick]}</span>
                <span style={{ fontSize: 11.5, color: "var(--muted)", fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>
                  q {f2(d.q[d.pick])}{verified ? ` · p ${f2(d.p[d.pick])}` : ""}
                </span>
                <span style={{ fontSize: 11.5, color: stColor[st] }}>{t[`st.${st}`]}</span>
              </div>
            );
          })}
        </div>

        <span style={{ color: "var(--muted)", paddingTop: 4 }}>{t["row.text"]}</span>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
          {S.context.map((w, i) => <span key={i} style={chip("transparent", "var(--muted)")}>{w}</span>)}
          {gained.map((g, i) => (
            <motion.span key={`${sc}-${i}`} initial={reduce || !moved.current ? false : { opacity: 0, scale: 0.8 }} animate={{ opacity: 1, scale: 1 }}
              style={chip(g.how === "accepted" ? "color-mix(in oklab, var(--ok) 16%, var(--surface))" : "var(--accent)", g.how === "accepted" ? "var(--text)" : "white", g.how === "accepted" ? "var(--ok)" : "var(--accent)")}>
              {g.tok}
            </motion.span>
          ))}
        </div>
      </div>

      {/* focus panel: draft q vs target p at one position */}
      {(focus != null || cur.kind === "bonus") && (() => {
        const bonus = cur.kind === "bonus";
        const d = bonus ? null : S.draft[focus!];
        const cands = bonus ? S.bonus.cands : d!.cands;
        const showRes = cur.kind === "resample";
        const cols = bonus ? "minmax(52px, auto) minmax(0, 1fr)" : showRes ? "minmax(52px, auto) repeat(3, minmax(0, 1fr))" : "minmax(52px, auto) repeat(2, minmax(0, 1fr))";
        return (
          <div style={{ marginTop: 14, padding: 12, background: "var(--surface-2)", borderRadius: 8 }}>
            <p style={{ margin: "0 0 8px", fontSize: 13, fontWeight: 600 }}>{bonus ? t["panel.bonus"] : fmt(t["panel.pos"], { i: focus! + 1 })}</p>
            <div style={{ display: "grid", gridTemplateColumns: cols, gap: "4px 14px", alignItems: "center", fontSize: 13, maxWidth: bonus ? 360 : showRes ? 680 : 500 }}>
              <span style={{ color: "var(--muted)", fontSize: 12 }}>{t["col.token"]}</span>
              {!bonus && <span style={{ color: "var(--muted)", fontSize: 12 }}>{t["col.q"]}</span>}
              <span style={{ color: "var(--muted)", fontSize: 12 }}>{t["col.p"]}</span>
              {showRes && <span style={{ color: "var(--muted)", fontSize: 12 }}>{t["col.res"]}</span>}
              {cands.map((w, i) => {
                const picked = bonus ? i === (cur as Extract<SpecStep, { kind: "bonus" }>).token : i === d!.pick;
                const chosen = showRes && i === (cur as Extract<SpecStep, { kind: "resample" }>).token;
                return (
                  <div key={w} style={{ display: "contents" }}>
                    <span style={{ fontFamily: "var(--mono)", fontWeight: picked || chosen ? 700 : 400, color: chosen ? "var(--accent)" : picked ? "var(--text)" : "var(--muted)" }}>
                      {picked && !bonus ? "→ " : ""}{w}
                    </span>
                    {!bonus && <Bar v={d!.q[i]} color="var(--muted)" />}
                    <Bar v={bonus ? S.bonus.p[i] : d!.p[i]} color="var(--accent)" />
                    {showRes && <Bar v={(cur as Extract<SpecStep, { kind: "resample" }>).residual[i]} color="var(--pos)" />}
                  </div>
                );
              })}
            </div>
            {!bonus && <p style={{ margin: "8px 0 0", fontSize: 12.5, color: "var(--muted)" }}>{fmt(t["panel.beta"], { b: f2(acceptanceRate(d!.p, d!.q)) })}</p>}
          </div>
        );
      })()}

      <div className="stat-row" style={{ marginTop: 14 }}>
        <div className="stat"><div className="k">{t["stat.draft"]}</div><div className="v">{K}</div></div>
        <div className="stat"><div className="k">{t["stat.target"]}</div><div className="v">{verified ? 1 : 0}</div></div>
        <div className="stat"><div className="k">{t["stat.gained"]}</div><div className="v" style={{ color: cur.kind === "done" ? "var(--ok)" : undefined }}>{gained.length}</div></div>
      </div>

      <div style={{ marginTop: 16, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
        <p className="viz-title" style={{ fontSize: 15 }}>{t["calc.title"]}</p>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: "10px 20px", fontSize: 14, margin: "10px 0 12px" }}>
          {([["calc.alpha", alpha, setAlpha, 0.3, 0.95, 0.05, f2(alpha)], ["calc.k", k, setK, 1, 8, 1, String(k)], ["calc.c", c, setC, 0, 0.3, 0.01, f2(c)]] as const).map(([key, val, setter, min, max, stp, shown]) => (
            <label key={key} style={{ display: "flex", flexDirection: "column", gap: 4, minWidth: 0 }}>
              <span style={{ fontSize: 13, color: "var(--muted)" }}>{t[key]}</span>
              <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <strong style={{ width: 36, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
                <input style={{ flex: 1, minWidth: 0 }} type="range" min={min} max={max} step={stp} value={val}
                  onChange={(e) => (setter as (v: number) => void)(+e.target.value)} aria-label={t[key]} />
              </span>
            </label>
          ))}
        </div>
        <div className="stat-row">
          <div className="stat"><div className="k">{t["calc.tokens"]}</div><div className="v">{expectedTokens(alpha, k).toFixed(2)}</div></div>
          <div className="stat"><div className="k">{t["calc.speedup"]}</div><div className="v" style={{ color: speedup(alpha, k, c) < 1 ? "var(--bad)" : undefined }}>{speedup(alpha, k, c).toFixed(2)}×</div></div>
        </div>
        <p className="viz-sub" style={{ marginTop: 10 }}>{t["calc.note"]}</p>
      </div>
    </div>
  );
}
