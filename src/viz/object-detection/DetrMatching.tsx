import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  CLASSES, DETR_GT as GT, DETR_PRED as PRED, DETR_WEIGHTS as W, NO_OBJ, ce, costMatrix, costParts, detrMatch, greedyAssign,
  oneToManyObjects, oneToManyTargets, oneToOneObjects, oneToOneTargets, positivesPerObject, totalCost, type CBox,
} from "./logic";

const SW = 320, SH = 240; // the normalised image is drawn as 320 × 240
const STEPS = ["preds", "cost", "greedy", "hungarian", "targets", "nms"] as const;
type Step = (typeof STEPS)[number];
const PCOL = ["var(--accent)", "var(--pos)", "var(--warn)", "var(--muted)", "var(--lead)", "var(--bad)"];
// Where each prediction's label goes, so labels of overlapping boxes do not collide.
type LabelPos = "mid" | "below-left" | "in-bottom-right" | "in-top-right" | "below-right" | "above-right";
const LPOS: LabelPos[] = ["mid", "below-left", "in-bottom-right", "in-top-right", "below-right", "above-right"];
function labelAt(r: { x: number; y: number; w: number; h: number }, p: LabelPos): { x: number; y: number; anchor: "start" | "middle" | "end" } {
  switch (p) {
    case "mid": return { x: r.x + r.w / 2, y: r.y + r.h / 2, anchor: "middle" };
    case "below-left": return { x: r.x, y: r.y + r.h + 10, anchor: "start" };
    case "in-bottom-right": return { x: r.x + r.w - 2, y: r.y + r.h - 4, anchor: "end" };
    case "in-top-right": return { x: r.x + r.w - 3, y: r.y + 11, anchor: "end" };
    case "below-right": return { x: r.x + r.w, y: r.y + r.h + 10, anchor: "end" };
    case "above-right": return { x: r.x + r.w, y: r.y - 3, anchor: "end" };
  }
}
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const sx = (b: CBox) => ({ x: (b.cx - b.w / 2) * SW, y: (b.cy - b.h / 2) * SH, w: b.w * SW, h: b.h * SH });

function Scene() {
  const s = { fill: "none", stroke: "var(--border)", strokeWidth: 4, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  const person = (b: CBox) => {
    const r = sx(b), cx = r.x + r.w / 2;
    return (
      <g>
        <circle cx={cx} cy={r.y + 13} r={10} />
        <line x1={cx} y1={r.y + 24} x2={cx} y2={r.y + r.h * 0.6} />
        <polyline points={`${r.x + 6},${r.y + r.h * 0.42} ${cx},${r.y + r.h * 0.28} ${r.x + r.w - 6},${r.y + r.h * 0.42}`} />
        <polyline points={`${r.x + 9},${r.y + r.h - 4} ${cx},${r.y + r.h * 0.6} ${r.x + r.w - 9},${r.y + r.h - 4}`} />
      </g>
    );
  };
  const d = sx(GT[2].box);
  return (
    <g {...s} aria-hidden="true">
      {person(GT[0].box)}
      {person(GT[1].box)}
      <ellipse cx={d.x + d.w * 0.45} cy={d.y + d.h * 0.55} rx={d.w * 0.3} ry={d.h * 0.22} />
      <circle cx={d.x + d.w * 0.82} cy={d.y + d.h * 0.32} r={d.h * 0.17} />
      <line x1={d.x + d.w * 0.25} y1={d.y + d.h * 0.7} x2={d.x + d.w * 0.22} y2={d.y + d.h - 3} />
      <line x1={d.x + d.w * 0.62} y1={d.y + d.h * 0.7} x2={d.x + d.w * 0.65} y2={d.y + d.h - 3} />
      <line x1={d.x + d.w * 0.15} y1={d.y + d.h * 0.48} x2={d.x + 4} y2={d.y + d.h * 0.25} />
    </g>
  );
}

/** t = strings from src/i18n/viz/object-detection.yaml under "detr." */
export default function DetrMatching({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [si, setSi] = useState(0);
  const [cell, setCell] = useState<[number, number]>([0, 1]); // (prediction, object): P1 → B
  const [many, setMany] = useState(false);

  // ?step=N (1-based) deep-links a step, e.g. for screenshots.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (n >= 1) setSi(Math.min(STEPS.length - 1, n - 1));
  }, []);

  const C = useMemo(() => costMatrix(PRED, GT), []);
  const hung = useMemo(() => detrMatch(PRED, GT), []);
  const greedy = useMemo(() => greedyAssign(C), [C]);
  const one = oneToOneTargets(PRED.length, GT, hung);
  const lots = oneToManyTargets(PRED, GT, 0.5);
  const step: Step = STEPS[si];
  const gtName = (g: number) => t[`gt.${g}`];
  const clsName = (c: number) => (c === NO_OBJ ? t["noobj"] : t[`cls.${CLASSES[c]}`]);
  const at = (k: Step) => STEPS.indexOf(k) <= si;

  // Which assignment is shown on the scene and in the matrix.
  const assign = step === "greedy" ? greedy : at("hungarian") ? hung : null;
  const manyMode = step === "nms" && many;
  const targets = manyMode ? lots : one;
  const showTargets = at("targets");
  const objOf = manyMode ? oneToManyObjects(PRED, GT, 0.5) : null;
  const matchedOf = (i: number) => (objOf ? objOf[i] : assign ? assign.indexOf(i) : -1);

  const [pi, gi] = cell;
  const cp = costParts(PRED[pi], GT[gi]);
  const top = (i: number) => PRED[i].p.indexOf(Math.max(...PRED[i].p));
  const maxC = Math.max(...C.flat().map(Math.abs));
  const tr = reduce ? undefined : "opacity 0.25s, stroke-width 0.25s";

  const caption = fmt(t[step === "nms" ? (many ? "say.nms.many" : "say.nms.one") : `say.${step}`], {
    g: f2(totalCost(C, greedy)), h: f2(totalCost(C, hung)),
    lossNo: f2(ce(PRED[5], NO_OBJ)), lossDog: f2(ce(PRED[5], 1)),
  });
  const perObj = positivesPerObject(manyMode ? oneToManyObjects(PRED, GT, 0.5) : oneToOneObjects(PRED.length, hung), GT.length);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <button className="btn" onClick={() => setSi(Math.max(0, si - 1))} disabled={si === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => setSi(Math.min(STEPS.length - 1, si + 1))} disabled={si === STEPS.length - 1}>{t["next"]}</button>
        <span style={{ fontSize: 13, color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: si + 1, n: STEPS.length })}</span>
        <span className="seg" role="group" aria-label={t["steps_aria"]}>
          {STEPS.map((s, k) => <button key={s} aria-pressed={k === si} onClick={() => setSi(k)}>{t[`step.${s}`]}</button>)}
        </span>
      </div>
      {step === "nms" && (
        <div className="controls">
          <span className="seg" role="group" aria-label={t["mode_aria"]}>
            <button aria-pressed={!many} onClick={() => setMany(false)}>{t["mode.one"]}</button>
            <button aria-pressed={many} onClick={() => setMany(true)}>{t["mode.many"]}</button>
          </span>
        </div>
      )}

      <div style={{ display: "flex", flexWrap: "wrap", gap: "12px 22px", alignItems: "flex-start" }}>
        <svg viewBox={`-4 -14 ${SW + 8} ${SH + 18}`} width="100%" style={{ maxWidth: 420, flex: "1 1 280px", display: "block" }} role="img" aria-label={t["scene_aria"]}>
          <rect x={0} y={0} width={SW} height={SH} fill="var(--surface-2)" stroke="var(--border)" />
          <Scene />
          {GT.map((g, k) => {
            const r = sx(g.box);
            return (
              <g key={`g${k}`}>
                <rect x={r.x} y={r.y} width={r.w} height={r.h} fill="none" stroke="var(--text)" strokeWidth={2.2} />
                <text x={r.x + 2} y={r.y - 4} fontSize={10} fontWeight={700} fill="var(--text)">{gtName(k)}</text>
              </g>
            );
          })}
          {PRED.map((p, i) => {
            const r = sx(p.box);
            const m = matchedOf(i);
            const tgt = targets[i];
            const dim = (assign && m < 0 && !showTargets) || (showTargets && tgt === NO_OBJ);
            const hl = step === "cost" && i === pi;
            return (
              <g key={`p${i}`} style={{ transition: tr }} opacity={dim ? 0.35 : 1}>
                <rect x={r.x} y={r.y} width={r.w} height={r.h} fill="none" stroke={PCOL[i]} strokeWidth={hl || m >= 0 ? 2.6 : 1.6}
                  strokeDasharray={showTargets && tgt === NO_OBJ ? "3 3" : "6 3"} style={{ transition: tr }} />
                <text x={labelAt(r, LPOS[i]).x} y={labelAt(r, LPOS[i]).y} fontSize={10} fontWeight={700} textAnchor={labelAt(r, LPOS[i]).anchor} fill={PCOL[i]}
                  stroke="var(--surface-2)" strokeWidth={3} paintOrder="stroke">
                  {`P${i + 1}`}{m >= 0 ? ` → ${gtName(m)}` : ""}
                </text>
              </g>
            );
          })}
        </svg>

        <div style={{ flex: "1 1 260px", minWidth: 0, fontSize: 13 }}>
          {!at("cost") ? (
            <table style={{ borderCollapse: "collapse", fontVariantNumeric: "tabular-nums", fontSize: 12.5 }}>
              <thead><tr><th />{[...CLASSES.map((_, c) => clsName(c)), t["noobj"]].map((h) => <th key={h} style={{ padding: "2px 6px", color: "var(--muted)", fontWeight: 500 }}>{h}</th>)}</tr></thead>
              <tbody>
                {PRED.map((p, i) => (
                  <tr key={i}>
                    <th style={{ color: PCOL[i], padding: "2px 6px", textAlign: "left" }}>P{i + 1}</th>
                    {p.p.map((v, c) => <td key={c} style={{ padding: "2px 6px", textAlign: "right", fontWeight: c === top(i) ? 700 : 400, color: c === top(i) ? "var(--text)" : "var(--muted)" }}>{f2(v)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <>
              <div role="grid" aria-label={t["matrix_aria"]} style={{ display: "grid", gridTemplateColumns: `34px repeat(${GT.length}, minmax(52px, 64px))`, gap: 3, fontVariantNumeric: "tabular-nums" }}>
                <span />
                {GT.map((_, g) => <span key={g} style={{ textAlign: "center", color: "var(--muted)", fontSize: 12 }}>{gtName(g)}</span>)}
                {PRED.map((_, i) => (
                  <div key={i} role="row" style={{ display: "contents" }}>
                    <span style={{ color: PCOL[i], fontWeight: 700, alignSelf: "center" }}>P{i + 1}</span>
                    {GT.map((_, g) => {
                      const v = C[i][g];
                      const inG = step === "greedy" && greedy[g] === i, inH = at("hungarian") && !manyMode && hung[g] === i;
                      const picked = i === pi && g === gi;
                      const share = Math.round((Math.max(0, -v) / maxC) * 55);
                      return (
                        <button key={g} role="gridcell" onClick={() => setCell([i, g])} aria-pressed={picked}
                          style={{
                            padding: "4px 2px", fontSize: 12.5, borderRadius: 6, cursor: "pointer", fontVariantNumeric: "tabular-nums",
                            background: `color-mix(in oklab, var(--ok) ${share}%, var(--surface))`, color: "var(--text)",
                            border: `2px ${inG ? "dashed" : "solid"} ${inG ? "var(--warn)" : inH ? "var(--ok)" : picked ? "var(--accent)" : "var(--border)"}`,
                            fontWeight: inG || inH ? 700 : 400,
                          }}>{f2(v)}</button>
                      );
                    })}
                  </div>
                ))}
              </div>
              <div style={{ fontFamily: "var(--mono)", fontSize: 12, marginTop: 8, lineHeight: 1.55, overflowWrap: "anywhere" }}>
                <div style={{ fontFamily: "var(--font)", color: "var(--muted)", fontSize: 12.5 }}>{fmt(t["cell"], { p: pi + 1, g: gtName(gi), cls: clsName(GT[gi].cls) })}</div>
                <div>−{W.cls}·{f2(cp.cls)} + {W.l1}·{f3(cp.l1)} − {W.giou}·{f3(cp.giou)} = <strong>{f2(cp.total)}</strong></div>
              </div>
            </>
          )}

          {showTargets && (
            <table style={{ borderCollapse: "collapse", marginTop: 10, fontSize: 12.5, fontVariantNumeric: "tabular-nums" }}>
              <thead><tr>{[t["th.pred"], t["th.target"], t["th.loss"]].map((h) => <th key={h} style={{ padding: "2px 8px 2px 0", color: "var(--muted)", fontWeight: 500, textAlign: "left" }}>{h}</th>)}</tr></thead>
              <tbody>
                {PRED.map((p, i) => (
                  <tr key={i}>
                    <td style={{ color: PCOL[i], fontWeight: 700, paddingRight: 8 }}>P{i + 1}</td>
                    <td style={{ paddingRight: 8, color: targets[i] === NO_OBJ ? "var(--muted)" : "var(--text)" }}>{clsName(targets[i])}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>−ln {f2(p.p[targets[i]])} = {f2(ce(p, targets[i]))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      <div className="stat-row" style={{ marginTop: 12 }} aria-live="polite">
        <div className="stat"><div className="k">{t["stat.greedy"]}</div><div className="v" style={{ fontSize: 15, color: at("greedy") ? "var(--warn)" : "var(--muted)" }}>{at("greedy") ? f2(totalCost(C, greedy)) : "—"}</div></div>
        <div className="stat"><div className="k">{t["stat.hung"]}</div><div className="v" style={{ fontSize: 15, color: at("hungarian") ? "var(--ok)" : "var(--muted)" }}>{at("hungarian") ? f2(totalCost(C, hung)) : "—"}</div></div>
        <div className="stat"><div className="k">{t["stat.pos"]}</div><div className="v" style={{ fontSize: 14 }}>
          {showTargets ? perObj.map((cnt, k) => (
            <span key={k} style={{ marginRight: 8, whiteSpace: "nowrap", color: cnt !== 1 ? "var(--bad)" : undefined }}>{gtName(k)} {cnt}</span>
          )) : "—"}
        </div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }} aria-live="polite">{caption}</p>
      <p className="viz-sub" style={{ marginTop: 4 }}>{t["note"]}</p>
    </div>
  );
}
