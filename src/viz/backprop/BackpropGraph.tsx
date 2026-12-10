import { motion, useReducedMotion } from "motion/react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { backward, buildGraph, forward, sgdStep, type Act, type GNode, type NodeId, type Values } from "./logic";

// Step keys: inputs, forward per node, backward per node (reverse order), one SGD update.
const STEPS = ["in", "f.p", "f.z", "f.h", "f.o", "f.L", "b.L", "b.o", "b.h", "b.z", "b.p", "sgd"] as const;
const FWD: NodeId[] = ["p", "z", "h", "o", "L"];
const LR = 0.1;

type Pos = Record<NodeId, [number, number]>;
const WIDE = { W: 786, H: 244, bw: 112, bh: 58, pos: { x: [66, 40], w: [66, 120], b: [66, 200], p: [200, 100], z: [330, 160], h: [460, 160], o: [590, 100], L: [724, 100] } as Pos };
const NARROW = { W: 380, H: 500, bw: 104, bh: 58, pos: { x: [76, 40], w: [190, 40], b: [304, 40], p: [133, 120], z: [247, 200], h: [247, 280], o: [133, 360], L: [133, 440] } as Pos };

/** Number with a real minus sign and no "−0.000". */
const n = (v: number, d = 3) => (Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`);
const np = (v: number, d = 3) => (v < 0 && Math.abs(v) >= 0.5 * 10 ** -d ? `(${n(v, d)})` : n(v, d)); // bracket negatives inside a product

function title(node: GNode): string {
  switch (node.id) {
    case "p": return "p = w·x";
    case "z": return "z = p + b";
    case "h": return node.op === "relu" ? "h = ReLU(z)" : "h = tanh(z)";
    case "o": return "o = h + x";
    case "L": return "L = (o − y)²";
    default: return node.id;
  }
}

function forwardLine(id: NodeId, v: Values, y: number, act: Act): string {
  switch (id) {
    case "p": return `p = w · x = ${np(v.w, 2)} × ${np(v.x, 2)} = ${n(v.p)}`;
    case "z": return `z = p + b = ${n(v.p)} + ${np(v.b, 2)} = ${n(v.z)}`;
    case "h": return act === "relu" ? `h = max(0, z) = max(0, ${n(v.z)}) = ${n(v.h)}` : `h = tanh(z) = tanh(${n(v.z)}) = ${n(v.h)}`;
    case "o": return `o = h + x = ${n(v.h)} + ${np(v.x, 2)} = ${n(v.o)}`;
    case "L": return `L = (o − y)² = (${n(v.o)} − ${np(y, 2)})² = ${n(v.L)}`;
    default: return "";
  }
}

/** t = strings from src/i18n/viz/backprop.yaml under "graph." */
export default function BackpropGraph({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const uid = useId().replace(/:/g, "");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [inp, setInp] = useState({ x: 1, w: 0.5, b: 0.2, y: 2 });
  const [act, setAct] = useState<Act>("tanh");
  const wrap = useRef<HTMLDivElement>(null);
  const [narrow, setNarrow] = useState(false);

  // ?step=N (1-based) deep-links a step, as in the attention stepper.
  useEffect(() => {
    const k = Number(new URLSearchParams(location.search).get("step"));
    if (k >= 1 && k <= STEPS.length) setStep(k - 1);
  }, []);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const check = () => setNarrow(el.clientWidth < 560);
    check();
    window.addEventListener("resize", check);
    const ro = new ResizeObserver(check);
    ro.observe(el);
    return () => { ro.disconnect(); window.removeEventListener("resize", check); };
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (step >= STEPS.length - 1) { setPlaying(false); return; }
    const id = setTimeout(() => setStep((s) => s + 1), 2400);
    return () => clearTimeout(id);
  }, [playing, step]);

  const full = { ...inp, act };
  const g = useMemo(() => buildGraph(act), [act]);
  const v = useMemo(() => forward(g, full), [g, inp.x, inp.w, inp.b, inp.y]); // eslint-disable-line react-hooks/exhaustive-deps
  const bw = useMemo(() => backward(g, v, inp.y), [g, v, inp.y]);
  const upd = useMemo(() => sgdStep(full, bw.grad, LR), [bw, inp, act]); // eslint-disable-line react-hooks/exhaustive-deps

  const s = STEPS[step];
  const phase = s === "in" || s.startsWith("f.") ? "fwd" : s === "sgd" ? "sgd" : "bwd";
  const fwdDone = s === "in" ? 0 : s.startsWith("f.") ? FWD.indexOf(s.slice(2) as NodeId) + 1 : FWD.length;
  const bIdx = s.startsWith("b.") ? step - 6 : s === "sgd" ? 5 : -1; // index into bw.steps
  const known = new Set<NodeId>(["x", "w", "b", ...FWD.slice(0, fwdDone)]);
  const cur: NodeId | null = s.startsWith("f.") || s.startsWith("b.") ? (s.slice(2) as NodeId) : null;

  // Gradients known after replaying backward steps 0..bIdx.
  const partial: Partial<Record<NodeId, number>> = {};
  if (bIdx >= 0) {
    partial.L = 1;
    bw.steps.slice(0, bIdx + 1).forEach((st) => st.edges.forEach((e) => (partial[e.to] = e.after)));
  }
  const bstep = s.startsWith("b.") ? bw.steps[bIdx] : null;
  const targets = new Set(bstep?.edges.map((e) => e.to) ?? []);

  const L = narrow ? NARROW : WIDE;
  const P = L.pos;
  const key = `${step}-${narrow}`;

  // Edge geometry: wide = left→right, narrow = top→bottom; x→o is the long skip edge.
  function ends(from: NodeId, to: NodeId): [number, number, number, number, number, number, number, number] {
    const [fx, fy] = P[from], [tx, ty] = P[to];
    if (from === "x" && to === "o") {
      return narrow
        ? [fx - L.bw / 2, fy, 4, fy, 4, ty, tx - L.bw / 2, ty]
        : [fx + L.bw / 2, fy, 330, -14, 520, 0, tx, ty - L.bh / 2];
    }
    if (narrow) {
      const sy = fy + L.bh / 2, ey = ty - L.bh / 2, m = (sy + ey) / 2;
      return [fx, sy, fx, m, tx, m, tx, ey];
    }
    const sx = fx + L.bw / 2, ex = tx - L.bw / 2, m = (sx + ex) / 2;
    return [sx, fy, m, fy, m, ty, ex, ty];
  }
  const path = (from: NodeId, to: NodeId, rev = false) => {
    const [a, b, c, d, e, f, g2, h] = ends(from, to);
    return rev ? `M${g2},${h} C${e},${f} ${c},${d} ${a},${b}` : `M${a},${b} C${c},${d} ${e},${f} ${g2},${h}`;
  };
  const edges = g.flatMap((node) => node.args.map((a) => [a, node.id] as [NodeId, NodeId]));

  const setVal = (k: keyof typeof inp, x: number) => setInp({ ...inp, [k]: x });
  const localText = (node: GNode, to: NodeId) => fmt(t[`local.${node.op}`] ?? "", { other: node.args.find((a) => a !== to) ?? "", node: node.id, to });

  return (
    <div className="viz card" ref={wrap}>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls" style={{ gap: "6px 16px" }}>
        {(["x", "w", "b", "y"] as const).map((k) => (
          <label key={k} style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span style={{ fontFamily: "var(--mono)" }}>{k}</span>
            <input type="range" min={-2} max={2} step={0.1} value={inp[k]} onChange={(e) => setVal(k, +e.target.value)} aria-label={t[`aria.${k}`]} style={{ width: 92 }} />
            <strong style={{ minWidth: 40, fontVariantNumeric: "tabular-nums", fontFamily: "var(--mono)", fontSize: 13 }}>{n(inp[k], 1)}</strong>
          </label>
        ))}
        <span className="seg" role="group" aria-label={t["act_aria"]}>
          <button aria-pressed={act === "tanh"} onClick={() => setAct("tanh")}>tanh</button>
          <button aria-pressed={act === "relu"} onClick={() => setAct("relu")}>ReLU</button>
        </span>
      </div>

      <div className="controls">
        <button className="btn" onClick={() => { setPlaying(false); setStep(Math.max(0, step - 1)); }} disabled={step === 0}>{t["back"]}</button>
        <button className="btn primary" onClick={() => { if (step === STEPS.length - 1) setStep(0); setPlaying(!playing); }}>{playing ? t["pause"] : step === STEPS.length - 1 ? t["replay"] : t["play"]}</button>
        <button className="btn" onClick={() => { setPlaying(false); setStep(Math.min(STEPS.length - 1, step + 1)); }} disabled={step === STEPS.length - 1}>{t["next"]}</button>
        <span style={{ display: "flex", gap: 4, flexWrap: "wrap" }} aria-label={fmt(t["step_of"], { i: step + 1, n: STEPS.length })}>
          {STEPS.map((x, i) => (
            <button key={x} onClick={() => { setPlaying(false); setStep(i); }} title={t[`step.${x}.title`]} aria-label={t[`step.${x}.title`]}
              style={{ width: 18, height: 6, borderRadius: 3, border: 0, padding: 0, cursor: "pointer", background: i <= step ? (i >= 6 && i < 11 ? "var(--pos)" : "var(--accent)") : "var(--border)" }} />
          ))}
        </span>
      </div>

      <svg viewBox={`0 0 ${L.W} ${L.H}`} width="100%" style={{ display: "block", maxWidth: L.W, margin: "4px auto 0", fontFamily: "var(--mono)", overflow: "visible" }} role="img" aria-label={t["graph_aria"]}>
        <defs>
          <marker id={`${uid}-a`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" />
          </marker>
          <marker id={`${uid}-g`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--pos)" />
          </marker>
        </defs>
        {edges.map(([a, b]) => (
          <path key={`${a}-${b}`} d={path(a, b)} fill="none" stroke="var(--border)" strokeWidth={1.6} markerEnd={`url(#${uid}-a)`}
            strokeDasharray={a === "x" && b === "o" ? "5 4" : undefined} />
        ))}
        {bstep && bstep.edges.map((e) => (
          <motion.path key={`${key}-${e.to}`} d={path(e.to, bstep.node, true)} fill="none" stroke="var(--pos)" strokeWidth={2.6} markerEnd={`url(#${uid}-g)`}
            initial={reduce ? false : { pathLength: 0, opacity: 0 }} animate={{ pathLength: 1, opacity: 1 }} transition={{ duration: 0.6 }} />
        ))}
        {g.map((node) => {
          const [cx, cy] = P[node.id];
          const isCur = cur === node.id;
          const isTarget = targets.has(node.id);
          const showVal = known.has(node.id);
          const gv = partial[node.id];
          const updated = s === "sgd" && (node.id === "w" || node.id === "b");
          const stroke = isCur ? (phase === "bwd" ? "var(--pos)" : "var(--accent)") : isTarget ? "var(--pos)" : updated ? "var(--accent)" : "var(--border)";
          const fill = isCur && phase === "fwd" ? "var(--accent-soft)" : isCur || isTarget ? "color-mix(in oklab, var(--pos) 12%, var(--surface))" : "var(--surface)";
          const leafLabel = node.op === "input" ? t[`leaf.${node.id}`] : title(node);
          const shownVal = s === "sgd" && (node.id === "w" || node.id === "b") ? upd.next[node.id] : v[node.id];
          return (
            <g key={node.id}>
              <rect x={cx - L.bw / 2} y={cy - L.bh / 2} width={L.bw} height={L.bh} rx={8} fill={fill} stroke={stroke} strokeWidth={isCur || isTarget || updated ? 2 : 1.2}
                strokeDasharray={isTarget && !isCur ? "4 3" : undefined} />
              <text x={cx} y={cy - 12} textAnchor="middle" fontSize={11.5} fill="var(--text)" fontWeight={600} style={{ fontFamily: "var(--font)" }}>{leafLabel}</text>
              <motion.text key={`${node.id}-${showVal}-${s === "sgd"}`} x={cx} y={cy + 5} textAnchor="middle" fontSize={12.5} fill={showVal ? "var(--text)" : "var(--muted)"}
                initial={reduce || !isCur ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.4 }} style={{ fontVariantNumeric: "tabular-nums" }}>
                {showVal ? n(shownVal) : "?"}
              </motion.text>
              {gv !== undefined && (
                <motion.text key={`${node.id}-g-${n(gv)}`} x={cx} y={cy + 21} textAnchor="middle" fontSize={11} fill="var(--pos)"
                  initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.4 }} style={{ fontVariantNumeric: "tabular-nums" }}>
                  ∂L/∂{node.id} = {n(gv)}
                </motion.text>
              )}
            </g>
          );
        })}
        <text x={P.L[0]} y={P.L[1] + L.bh / 2 + 15} textAnchor="middle" fontSize={11} fill="var(--muted)" style={{ fontFamily: "var(--font)" }}>{fmt(t["target"], { y: n(inp.y, 1) })}</text>
        {!narrow && <text x={400} y={30} textAnchor="middle" fontSize={10.5} fill="var(--muted)" style={{ fontFamily: "var(--font)" }}>{t["skip"]}</text>}
      </svg>

      <motion.div key={step} initial={reduce ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
        style={{ marginTop: 10, padding: "10px 12px", background: "var(--surface-2)", borderRadius: 8, minHeight: "6.5em" }} aria-live="polite">
        <div style={{ fontSize: 12, fontWeight: 600, letterSpacing: "0.04em", textTransform: "uppercase", color: phase === "bwd" ? "var(--pos)" : "var(--accent)" }}>{t[`phase.${phase}`]}</div>
        <p style={{ margin: "2px 0 6px" }}><strong>{step + 1}. {t[`step.${s}.title`]}.</strong> {t[`step.${s}.text`]}</p>
        <div style={{ fontFamily: "var(--mono)", fontSize: 13, lineHeight: 1.7, overflowWrap: "anywhere" }}>
          {s.startsWith("f.") && <div>{forwardLine(s.slice(2) as NodeId, v, inp.y, act)}</div>}
          {s === "in" && <div>x = {n(inp.x, 2)}, w = {n(inp.w, 2)}, b = {n(inp.b, 2)}, y = {n(inp.y, 2)}</div>}
          {bstep && (
            <>
              {bstep.node === "L" && <div>∂L/∂L = 1</div>}
              {bstep.edges.map((e) => {
                const node = g.find((x) => x.id === bstep.node)!;
                const again = bw.steps.slice(0, bIdx).some((st) => st.edges.some((x) => x.to === e.to)); // second use of this value
                return (
                  <div key={e.to} style={{ marginTop: 4 }}>
                    <div style={{ color: "var(--muted)", fontFamily: "var(--font)", fontSize: 13 }}>∂{bstep.node}/∂{e.to} = {localText(node, e.to)} = {n(e.local)}</div>
                    <div>∂L/∂{e.to} {again ? "+=" : "="} ∂L/∂{bstep.node} × ∂{bstep.node}/∂{e.to} = {np(bstep.upstream)} × {np(e.local)} = <strong style={{ color: "var(--pos)" }}>{n(e.add)}</strong></div>
                    {again && (
                      <div style={{ color: "var(--pos)", fontFamily: "var(--font)", fontSize: 13.5 }}>
                        {fmt(t["accum"], { to: e.to, before: n(e.before), add: n(e.add), after: n(e.after) })}
                      </div>
                    )}
                  </div>
                );
              })}
            </>
          )}
          {s === "sgd" && (
            <>
              <div>w ← w − lr·∂L/∂w = {n(inp.w)} − {LR} × {np(bw.grad.w)} = <strong>{n(upd.next.w)}</strong></div>
              <div>b ← b − lr·∂L/∂b = {n(inp.b)} − {LR} × {np(bw.grad.b)} = <strong>{n(upd.next.b)}</strong></div>
              <div style={{ fontFamily: "var(--font)", fontSize: 13.5, marginTop: 4 }}>
                {fmt(t["loss_change"], { before: n(upd.lossBefore), after: n(upd.lossAfter) })}{" "}
                {upd.lossAfter < upd.lossBefore ? t["loss_down"] : upd.lossAfter > upd.lossBefore ? t["loss_up"] : t["loss_same"]}
              </div>
            </>
          )}
        </div>
      </motion.div>
    </div>
  );
}
