import { motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { blockSteps, diagramNodes, fmtNum, PRESET_CTX, PRESETS, withToggles, type Ffn, type NodeId, type NormPos, type PresetKey } from "./logic";

const W = 300, CX = 136, BW = 188, BH = 28, GAP = 15, R = 11, XR = 256;

/** t = strings from src/i18n/viz/transformer.yaml under "block." */
export default function BlockExplorer({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [preset, setPreset] = useState<PresetKey>("gpt2");
  const [normPos, setNormPos] = useState<NormPos>("pre");
  const [ffn, setFfn] = useState<Ffn>("gelu");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const base = PRESETS[preset];
  const c = useMemo(() => withToggles(base, ffn), [base, ffn]);
  const n = PRESET_CTX[preset];
  const steps = useMemo(() => blockSteps(c, n, normPos), [c, n, normPos]);
  const last = steps.length - 1;
  const s = steps[Math.min(step, last)];

  // ?step=N (1-based) deep-links a step.
  useEffect(() => {
    const k = Number(new URLSearchParams(location.search).get("step"));
    if (k >= 1 && k <= 13) setStep(k - 1);
  }, []);
  useEffect(() => { if (step > last) setStep(last); }, [step, last]);
  useEffect(() => {
    if (!playing) return;
    if (step >= last) { setPlaying(false); return; }
    const id = setTimeout(() => setStep((x) => x + 1), 2600);
    return () => clearTimeout(id);
  }, [playing, step, last]);

  const pickPreset = (p: PresetKey) => {
    setPreset(p);
    setFfn(PRESETS[p].ffn);
    setNormPos("pre");
  };

  // ---- diagram layout ----
  const nodes = diagramNodes(normPos);
  const pos: Record<string, { y: number; h: number }> = {};
  let y = 6;
  for (const id of nodes) {
    const h = id === "add1" || id === "add2" ? 2 * R : BH;
    if (id === (normPos === "pre" ? "norm1" : "attn")) y += 8; // room for the block frame
    pos[id] = { y, h };
    y += h + GAP;
    if (id === (normPos === "pre" ? "add2" : "norm2")) y += 20; // room for the "× N blocks" label
  }
  const H = y - GAP + 6;
  const blockIds: NodeId[] = normPos === "pre" ? ["norm1", "attn", "add1", "norm2", "ffn", "add2"] : ["attn", "add1", "norm1", "ffn", "add2", "norm2"];
  const blockTop = pos[blockIds[0]].y - 9, blockBot = pos[blockIds[5]].y + pos[blockIds[5]].h + 21;
  const normName = c.norm === "rmsnorm" ? t["node.rmsnorm"] : t["node.layernorm"];
  const label: Record<NodeId, string> = {
    tokens: t["node.tokens"],
    embed: c.pos === "learned" ? t["node.embed_pos"] : t["node.embed"],
    norm1: normName, norm2: normName, final: fmt(t["node.final"], { norm: normName }),
    attn: c.pos === "rope" ? t["node.attn_rope"] : t["node.attn"],
    ffn: ffn === "swiglu" ? t["node.ffn_swiglu"] : t["node.ffn_gelu"],
    add1: "+", add2: "+",
    head: c.tied ? t["node.head_tied"] : t["node.head"],
    out: t["node.out"],
  };
  const active = new Set(s.nodes);
  // branch point: halfway up the incoming arrow; for the first node in the block, just inside the frame
  const junction = (id: NodeId) => (id === blockIds[0] ? pos[id].y - 5 : pos[id].y - GAP / 2);
  // residual skips: from the stream just above the sub-layer to its "+"
  const skips: [NodeId, NodeId][] = normPos === "pre" ? [["norm1", "add1"], ["norm2", "add2"]] : [["attn", "add1"], ["ffn", "add2"]];

  const vars = {
    n, d: c.d, V: c.vocab, h: c.heads, hkv: c.kvHeads, dh: c.d / c.heads, dff: c.dFF, L: c.layers, norm: normName,
    nn: fmtNum(c.heads * n * n), p: fmtNum(s.params, 2),
  };
  const go = (k: number) => { setPlaying(false); setStep(Math.max(0, Math.min(last, k))); };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {(Object.keys(PRESETS) as PresetKey[]).map((p) => (
            <button key={p} aria-pressed={p === preset} onClick={() => pickPreset(p)}>{t[`preset.${p}`]}</button>
          ))}
        </span>
        <span className="seg" role="group" aria-label={t["norm_aria"]}>
          <button aria-pressed={normPos === "pre"} onClick={() => setNormPos("pre")}>{t["prenorm"]}</button>
          <button aria-pressed={normPos === "post"} onClick={() => setNormPos("post")}>{t["postnorm"]}</button>
        </span>
        <span className="seg" role="group" aria-label={t["ffn_aria"]}>
          <button aria-pressed={ffn === "gelu"} onClick={() => setFfn("gelu")}>{t["ffn.gelu"]}</button>
          <button aria-pressed={ffn === "swiglu"} onClick={() => setFfn("swiglu")}>{t["ffn.swiglu"]}</button>
        </span>
      </div>
      <div className="controls">
        <button className="btn" onClick={() => go(step - 1)} disabled={step === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (step >= last) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : step >= last ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => go(step + 1)} disabled={step >= last}>{t["next"]}</button>
        <span style={{ display: "flex", gap: 3, flexWrap: "wrap" }}>
          {steps.map((_, i) => (
            <button key={i} onClick={() => go(i)} aria-label={fmt(t["step_of"], { i: i + 1, n: steps.length })}
              style={{ width: 16, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= step ? "var(--accent)" : "var(--border)" }} />
          ))}
        </span>
      </div>
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 10px" }}>
        {fmt(t["config"], { d: c.d, L: c.layers, h: c.heads, hkv: c.kvHeads, dff: c.dFF, V: c.vocab, n })}
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))", gap: 16, alignItems: "start" }}>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: 340, justifySelf: "center" }} role="img" aria-label={t["diagram_aria"]}>
          <defs>
            <marker id="tf-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M0,0 L8,4 L0,8 z" fill="var(--muted)" />
            </marker>
          </defs>
          {/* block frame */}
          <rect x={14} y={blockTop} width={W - 20} height={blockBot - blockTop} rx={10} fill="none" stroke="var(--border)" strokeDasharray="5 4" strokeWidth={1.5} />
          <text x={22} y={blockBot - 6} fontSize={11} fill="var(--muted)" fontWeight={600}>{fmt(t["times_n"], { L: c.layers })}</text>
          {/* main arrows */}
          {nodes.slice(0, -1).map((id, i) => {
            const a = pos[id], b = pos[nodes[i + 1]];
            return <line key={`ar-${id}`} x1={CX} x2={CX} y1={a.y + a.h} y2={b.y - 1} stroke="var(--muted)" strokeWidth={1.3} markerEnd="url(#tf-arrow)" />;
          })}
          {/* residual skips */}
          {skips.map(([from, to]) => {
            const yj = junction(from);
            const ya = pos[to].y + R;
            const on = active.has(to);
            return (
              <g key={`skip-${to}`}>
                <circle cx={CX} cy={yj} r={2.5} fill={on ? "var(--accent)" : "var(--muted)"} />
                <path d={`M${CX},${yj} H${XR} V${ya} H${CX + R + 1}`} fill="none" markerEnd="url(#tf-arrow)"
                  style={{ stroke: on ? "var(--accent)" : "var(--muted)", strokeWidth: on ? 2.2 : 1.3, transition: reduce ? undefined : "stroke 0.3s" }} />
              </g>
            );
          })}
          <text x={XR + 4} y={(junction(skips[0][0]) + pos[skips[0][1]].y) / 2} fontSize={10} fill="var(--muted)" transform={`rotate(90 ${XR + 4} ${(junction(skips[0][0]) + pos[skips[0][1]].y) / 2})`} textAnchor="middle">{t["residual"]}</text>
          {/* nodes */}
          {nodes.map((id) => {
            const p = pos[id];
            const on = active.has(id);
            const fill = on ? "var(--accent-soft)" : "var(--surface-2)";
            const stroke = on ? "var(--accent)" : "var(--border)";
            const st = { fill, stroke, strokeWidth: on ? 2 : 1.2, transition: reduce ? undefined : "fill 0.3s, stroke 0.3s" };
            if (id === "add1" || id === "add2")
              return (
                <g key={id}>
                  <circle cx={CX} cy={p.y + R} r={R} style={st} />
                  <text x={CX} y={p.y + R + 4.5} fontSize={15} textAnchor="middle" fill={on ? "var(--accent)" : "var(--text)"} fontWeight={700}>+</text>
                </g>
              );
            return (
              <g key={id} onClick={() => { const k = steps.findIndex((x) => x.nodes[0] === id); if (k >= 0) go(k); }} style={{ cursor: "pointer" }}>
                <rect x={CX - BW / 2} y={p.y} width={BW} height={p.h} rx={7} style={st} />
                <text x={CX} y={p.y + p.h / 2 + 4} fontSize={11.5} textAnchor="middle" fill={on ? "var(--accent)" : "var(--text)"} fontWeight={on ? 650 : 500}>{label[id]}</text>
              </g>
            );
          })}
        </svg>

        <motion.div key={`${preset}-${normPos}-${ffn}-${step}`} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} aria-live="polite" style={{ minWidth: 0 }}>
          <p style={{ margin: "0 0 6px", fontSize: 12.5, color: "var(--muted)" }}>{fmt(t["step_of"], { i: Math.min(step, last) + 1, n: steps.length })}</p>
          <p style={{ margin: "0 0 8px" }}><strong>{fmt(t[`step.${s.key}.title`] ?? s.key, vars)}</strong></p>
          <p style={{ margin: "0 0 12px", fontSize: 14.5 }}>{fmt(t[`step.${s.key}.text`] ?? "", vars)}</p>
          <div style={{ display: "grid", gap: 6 }}>
            {s.tensors.map((x) => (
              <div key={x.name + x.sym} style={{ fontFamily: "var(--mono)", fontSize: 12.5, background: "var(--surface-2)", borderRadius: 6, padding: "5px 8px", overflowWrap: "anywhere" }}>
                <strong style={{ color: "var(--accent)" }}>{x.name}</strong> {x.sym} = ({x.dims.map((v) => v.toLocaleString("en-US")).join(", ")})
              </div>
            ))}
          </div>
          <p style={{ margin: "10px 0 0", fontSize: 13.5, color: "var(--muted)" }}>
            {s.key === "stack" ? fmt(t["params_stack"], vars) : s.params > 0 ? fmt(t["params"], vars) : t["params_none"]}
          </p>
        </motion.div>
      </div>
      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
