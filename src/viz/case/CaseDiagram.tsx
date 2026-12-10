import { useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";

// Architecture diagram for a system-design case. Nodes sit on a 100 × 60 grid (scaled ×10 here).
// The stage being read (tracked by scrolling, or picked by clicking) highlights its nodes.

export interface Diagram {
  lanes: { id: string; y: number; h: number }[];
  nodes: { id: string; x: number; y: number; w: number }[];
  edges: [string, string][];
}
interface Props {
  diagram: Diagram;
  stages: { id: string; nodes: string[] }[];
  /** node.<id> and lane.<id> labels ("\n" = line break) and stage.<id> titles */
  labels: Record<string, string>;
  t: Record<string, string>; // ui.yaml "case." strings
}

const S = 10; // grid → SVG units
/** Shrink a label's font so it fits the box (≈0.58 em per character for UI sans fonts). */
const fit = (text: string, w: number, base: number) => Math.min(base, (w - 14) / (0.58 * Math.max(text.length, 1)));
const NODE_H = 90;

function clip(cx: number, cy: number, tx: number, ty: number, w: number, h: number): [number, number] {
  // point where the segment from the rect centre (cx,cy) towards (tx,ty) leaves the rect
  const dx = tx - cx, dy = ty - cy;
  const sx = dx === 0 ? Infinity : w / 2 / Math.abs(dx);
  const sy = dy === 0 ? Infinity : h / 2 / Math.abs(dy);
  const k = Math.min(sx, sy);
  return [cx + dx * k, cy + dy * k];
}

export default function CaseDiagram({ diagram, stages, labels, t }: Props) {
  const reduce = useReducedMotion();
  const [active, setActive] = useState(stages[0].id);

  // Follow the stage being read: the last section whose top has passed 45% of the screen height.
  useEffect(() => {
    // Cheap (7 rect reads), so it runs on every scroll event without throttling.
    const update = () => {
      const line = window.innerHeight * 0.45;
      let current = stages[0].id;
      for (const st of stages) {
        const el = document.getElementById(`stage-${st.id}`);
        if (el && el.getBoundingClientRect().top < line) current = st.id;
      }
      setActive(current);
    };
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    update();
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, [stages]);

  const lit = new Set(stages.find((s) => s.id === active)?.nodes ?? []);
  const byId = new Map(diagram.nodes.map((n) => [n.id, n]));
  const box = (id: string) => {
    const n = byId.get(id)!;
    return { x: n.x * S, y: n.y * S, w: n.w * S, h: NODE_H, cx: n.x * S + (n.w * S) / 2, cy: n.y * S + NODE_H / 2 };
  };
  const go = (id: string) => {
    setActive(id);
    document.getElementById(`stage-${id}`)?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  };
  // Plain CSS transitions: motion cannot interpolate CSS-variable colours on SVG attributes.
  const tr = reduce ? "none" : "fill .3s, stroke .3s, opacity .3s";

  return (
    <div className="viz card case-diagram">
      <p className="viz-title" style={{ marginBottom: 6 }}>{t["diagram_title"]}</p>
      <div className="controls" role="group" aria-label={t["stages_aria"]} style={{ margin: "4px 0 8px" }}>
        {stages.map((s, i) => (
          <button key={s.id} className="btn" onClick={() => go(s.id)} aria-pressed={active === s.id}
            style={active === s.id ? { background: "var(--accent)", color: "white", borderColor: "var(--accent)", padding: "3px 10px", fontSize: 13 } : { padding: "3px 10px", fontSize: 13 }}>
            {i + 1}. {labels[`stage.${s.id}`]}
          </button>
        ))}
      </div>
      <svg viewBox="0 0 1000 640" width="100%" role="img" aria-label={t["diagram_aria"]} style={{ display: "block", maxHeight: 360 }}>
        <defs>
          <marker id="case-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" />
          </marker>
          <marker id="case-arrow-lit" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
          </marker>
        </defs>
        {diagram.lanes.map((l) => (
          <g key={l.id}>
            <rect x={6} y={l.y * S} width={988} height={l.h * S} rx={14} fill="none" stroke="var(--border)" strokeDasharray="6 6" />
            <text x={20} y={l.y * S + 26} fontSize={20} fill="var(--muted)">{labels[`lane.${l.id}`]}</text>
          </g>
        ))}
        {diagram.edges.map(([a, b]) => {
          const A = box(a), B = box(b);
          const [x1, y1] = clip(A.cx, A.cy, B.cx, B.cy, A.w + 8, A.h + 8);
          const [x2, y2] = clip(B.cx, B.cy, A.cx, A.cy, B.w + 14, B.h + 14);
          const on = lit.has(a) && lit.has(b);
          return (
            <line key={`${a}-${b}`} x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth={on ? 3 : 2}
              style={{ stroke: on ? "var(--accent)" : "var(--muted)", opacity: on ? 1 : 0.45, transition: tr }}
              markerEnd={on ? "url(#case-arrow-lit)" : "url(#case-arrow)"} />
          );
        })}
        {diagram.nodes.map((n) => {
          const b = box(n.id);
          const on = lit.has(n.id);
          const lines = (labels[`node.${n.id}`] ?? n.id).split("\n");
          return (
            <g key={n.id}>
              <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={12} strokeWidth={on ? 3 : 1.5}
                style={{ fill: on ? "var(--accent-soft)" : "var(--surface-2)", stroke: on ? "var(--accent)" : "var(--border)", transition: tr }} />
              {lines.map((line, i) => (
                <text key={i} x={b.cx} y={b.cy + (i - (lines.length - 1) / 2) * 26 + 8} textAnchor="middle"
                  fontSize={fit(line, b.w, i === 0 ? 22 : 18)} fontWeight={i === 0 ? 600 : 400}
                  fill={on ? "var(--accent)" : i === 0 ? "var(--text)" : "var(--muted)"}>{line}</text>
              ))}
            </g>
          );
        })}
      </svg>
      <p className="viz-sub" style={{ margin: "6px 0 0" }}>{t["diagram_hint"]}</p>
    </div>
  );
}
