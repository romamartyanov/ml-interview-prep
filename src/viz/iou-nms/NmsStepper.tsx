import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { SCENE as C, SCENE_OBJECTS, byScore, keptOrder, nmsTrace, outcome, type Box } from "./logic";

const W = 400, H = 260;
const CUTOFF = 0.35;
const f2 = (v: number) => v.toFixed(2);

/** Faint stick figures under the boxes, so the scene reads as people and a bicycle. */
function Silhouette({ cls, box }: { cls: string; box: Box }) {
  const w = box.x2 - box.x1, h = box.y2 - box.y1, cx = (box.x1 + box.x2) / 2;
  const s = { fill: "none", stroke: "var(--border)", strokeWidth: 5, strokeLinecap: "round" as const };
  if (cls === "bicycle") {
    const r = w * 0.22, wy = box.y2 - r - 4;
    return (
      <g {...s}>
        <circle cx={box.x1 + r + 4} cy={wy} r={r} />
        <circle cx={box.x2 - r - 4} cy={wy} r={r} />
        <polyline points={`${box.x1 + r + 4},${wy} ${cx - 6},${box.y1 + h * 0.35} ${box.x2 - r - 4},${wy} ${cx + 4},${wy} ${cx - 6},${box.y1 + h * 0.35}`} />
        <line x1={cx - 14} y1={box.y1 + h * 0.3} x2={cx + 2} y2={box.y1 + h * 0.3} />
      </g>
    );
  }
  const head = Math.min(16, w * 0.18);
  return (
    <g {...s}>
      <circle cx={cx} cy={box.y1 + head + 4} r={head} />
      <line x1={cx} y1={box.y1 + 2 * head + 8} x2={cx} y2={box.y1 + h * 0.62} />
      <polyline points={`${cx - w * 0.3},${box.y1 + h * 0.45} ${cx},${box.y1 + h * 0.32} ${cx + w * 0.3},${box.y1 + h * 0.45}`} />
      <polyline points={`${cx - w * 0.22},${box.y2 - 6} ${cx},${box.y1 + h * 0.62} ${cx + w * 0.22},${box.y2 - 6}`} />
    </g>
  );
}

/** t = strings from src/i18n/viz/iou-nms.yaml under "nms." */
export default function NmsStepper({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [threshold, setThreshold] = useState(0.5);
  const [perClass, setPerClass] = useState(true);
  const [soft, setSoft] = useState(false);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<number | null>(null);

  const trace = useMemo(() => nmsTrace(C, { threshold, perClass, soft, cutoff: CUTOFF }), [threshold, perClass, soft]);
  const last = trace.length - 1;
  const si = Math.min(step, last);
  const s = trace[si];
  const end = outcome(C, trace[last]);

  // ?step=N (1-based) deep-links a step of the default run, e.g. for screenshots.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1) setStep(n - 1);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (si >= last) { setPlaying(false); return; }
    const id = setTimeout(() => setStep(si + 1), 1800);
    return () => clearTimeout(id);
  }, [playing, si, last]);

  const go = (n: number) => { setPlaying(false); setStep(Math.max(0, Math.min(last, n))); };
  const cls = (i: number) => t[`cls.${C[i].cls}`];
  const cmp = new Map(s.compared.map((c) => [c.idx, c]));
  const hits = s.compared.filter((c) => c.hit);
  const cur = s.current;
  const thr = f2(threshold);

  let text = "";
  if (s.kind === "sorted") text = fmt(t["say.sorted"], { n: C.length });
  else if (s.kind === "pick") text = fmt(t["say.pick"], { id: C[cur!].id, cls: cls(cur!), score: f2(s.scores[cur!]) });
  else if (s.kind === "suppress")
    text = fmt(t[hits.length === 0 ? "say.none" : soft ? "say.soft" : "say.suppress"], {
      id: C[cur!].id, m: s.compared.length, k: hits.length, thr,
      ids: hits.map((h) => C[h.idx].id).join(", ") || "—",
      dropped: hits.filter((h) => s.status[h.idx] === "supp").map((h) => C[h.idx].id).join(", ") || "—",
      cutoff: f2(CUTOFF),
    }) + (perClass ? " " + t["say.perclass"] : "");
  else text = fmt(t["say.done"], { k: end.kept, n: C.length });

  const statusText = (i: number) => {
    const st = s.status[i];
    const c = cmp.get(i);
    if (i === cur && s.kind !== "done") return t["st.now"];
    if (c?.hit && st === "supp") return t["st.removed_now"];
    if (c?.hit) return fmt(t["st.decayed"], { a: f2(c.before), b: f2(s.scores[i]) });
    return t[`st.${st}`];
  };

  const order = byScore(s.scores);
  const keptNow = keptOrder(s);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px" }}>
          {t["threshold"]} <strong style={{ minWidth: 34, fontVariantNumeric: "tabular-nums" }}>{thr}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0.1} max={0.9} step={0.05} value={threshold}
            onChange={(e) => setThreshold(+e.target.value)} aria-label={t["threshold_aria"]} />
        </label>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode_aria"]}>
          <button aria-pressed={perClass} onClick={() => setPerClass(true)}>{t["per_class"]}</button>
          <button aria-pressed={!perClass} onClick={() => setPerClass(false)}>{t["agnostic"]}</button>
        </span>
        <span className="seg" role="group" aria-label={t["algo_aria"]}>
          <button aria-pressed={!soft} onClick={() => setSoft(false)}>{t["hard"]}</button>
          <button aria-pressed={soft} onClick={() => setSoft(true)}>{t["soft"]}</button>
        </span>
      </div>

      <div className="controls">
        <button className="btn" onClick={() => go(si - 1)} disabled={si === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (si === last) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : si === last ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => go(si + 1)} disabled={si === last}>{t["next"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: si + 1, n: trace.length })}</span>
        <span style={{ display: "flex", flexWrap: "wrap", gap: 3, maxWidth: "100%" }}>
          {trace.map((x, i) => (
            <button key={i} onClick={() => go(i)} aria-label={fmt(t["step_of"], { i: i + 1, n: trace.length })}
              style={{ width: 12, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= si ? (x.kind === "pick" ? "var(--ok)" : "var(--accent)") : "var(--border)" }} />
          ))}
        </span>
      </div>

      <motion.p key={`${si}-${threshold}-${perClass}-${soft}`} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
        style={{ margin: "6px 0 12px", minHeight: "3.2em" }} aria-live="polite">
        <strong>{si + 1}. {t[`kind.${s.kind}`]}.</strong> {text}
      </motion.p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: 440, flex: "1 1 300px", display: "block", background: "var(--surface-2)", borderRadius: 8 }}
          role="img" aria-label={fmt(t["scene_aria"], { k: keptNow.length })}>
          {SCENE_OBJECTS.map((o) => <Silhouette key={o.obj} cls={o.cls} box={o.box} />)}
          {order.slice().reverse().map((i) => {
            const st = s.status[i], c = cmp.get(i);
            const isCur = i === cur && s.kind !== "done";
            const removedNow = !!c?.hit && st === "supp";
            const stroke = isCur ? "var(--accent)" : removedNow || (c?.hit && soft) ? "var(--bad)" : st === "kept" ? "var(--ok)" : st === "supp" ? "var(--bad)" : "var(--muted)";
            const opacity = hover === i || isCur ? 1 : st === "supp" && !removedNow ? 0.12 : st === "cand" ? 0.3 + 0.7 * s.scores[i] : 0.95;
            const width = hover === i ? 4 : isCur ? 3.5 : st === "kept" ? 2.6 : 1.5;
            return (
              <rect key={C[i].id} x={C[i].x1} y={C[i].y1} width={C[i].x2 - C[i].x1} height={C[i].y2 - C[i].y1} rx={2}
                fill={isCur ? "color-mix(in oklab, var(--accent) 10%, transparent)" : "none"} stroke={stroke} strokeWidth={width} opacity={opacity}
                strokeDasharray={st === "supp" || (c?.hit && soft) ? "6 4" : undefined}
                style={{ transition: reduce ? undefined : "opacity .3s, stroke .3s, stroke-width .2s" }} />
            );
          })}
          {[...(s.kind === "done" ? keptNow : cur != null ? [cur] : []), ...(hover != null && hover !== cur ? [hover] : [])].map((i) => {
            const label = `${C[i].id} ${cls(i)} ${f2(s.scores[i])}`;
            const x = Math.min(C[i].x1, W - label.length * 6.4 - 8);
            const y = Math.max(C[i].y1 - 3, 15);
            return (
              <g key={`l${i}`} style={{ pointerEvents: "none" }}>
                <rect x={x} y={y - 13} width={label.length * 6.4 + 8} height={16} rx={3} fill={s.status[i] === "kept" && i !== cur ? "var(--ok)" : i === cur ? "var(--accent)" : "var(--text)"} />
                <text x={x + 4} y={y - 1} fontSize={11} fill="var(--bg)" fontWeight={600}>{label}</text>
              </g>
            );
          })}
        </svg>

        <table style={{ flex: "1 1 240px", fontSize: 13, width: "auto", fontVariantNumeric: "tabular-nums" }}>
          <thead>
            <tr><th>{t["col.box"]}</th><th>{t["col.score"]}</th><th>{cur != null ? fmt(t["col.iou"], { id: C[cur].id }) : "IoU"}</th><th>{t["col.status"]}</th></tr>
          </thead>
          <tbody>
            {order.map((i) => {
              const st = s.status[i], c = cmp.get(i);
              const color = i === cur && s.kind !== "done" ? "var(--accent)" : c?.hit ? "var(--bad)" : st === "kept" ? "var(--ok)" : st === "supp" ? "var(--muted)" : "var(--text)";
              return (
                <tr key={i} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)} onClick={() => setHover(hover === i ? null : i)}
                  style={{ cursor: "pointer", background: hover === i ? "var(--surface-2)" : undefined, opacity: st === "supp" && !c ? 0.5 : 1 }}>
                  <td style={{ padding: "3px 6px", whiteSpace: "nowrap" }}><strong>{C[i].id}</strong> <span style={{ color: "var(--muted)" }}>{cls(i)}</span></td>
                  <td style={{ padding: "3px 6px" }}>{f2(s.scores[i])}</td>
                  <td style={{ padding: "3px 6px", color: c?.hit ? "var(--bad)" : "var(--muted)", fontWeight: c?.hit ? 600 : 400 }}>{c ? f2(c.iou) : ""}</td>
                  <td style={{ padding: "3px 6px", color }}>{statusText(i)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.kept"]}</div><div className="v">{end.kept} / {C.length}</div></div>
        <div className="stat"><div className="k">{t["stat.found"]}</div><div className="v" style={{ color: end.found < end.objects ? "var(--bad)" : "var(--ok)" }}>{end.found} / {end.objects}</div></div>
        <div className="stat"><div className="k">{t["stat.dups"]}</div><div className="v" style={{ color: end.duplicates > 0 ? "var(--bad)" : "var(--ok)" }}>{end.duplicates}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{soft ? fmt(t["note_soft"], { cutoff: f2(CUTOFF) }) : t["note"]}</p>
    </div>
  );
}
