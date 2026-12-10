import { useReducedMotion } from "motion/react";
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { fmt } from "../../i18n/locales";
import { enclosing, intersection, iouParts, moveBox, resizeBox, type Box, type Corner } from "./logic";

// World: a 20 × 12 grid, 20 px per cell in the SVG viewBox. y grows downwards, as in images.
const GW = 20, GH = 12, PX = 20;
const BOUNDS = { w: GW, h: GH, min: 1, snap: 0.5 };
const PRESETS: Record<string, [Box, Box]> = {
  example: [{ x1: 2, y1: 1, x2: 8, y2: 7 }, { x1: 5, y1: 4, x2: 11, y2: 10 }],
  half: [{ x1: 3, y1: 3, x2: 9, y2: 9 }, { x1: 5, y1: 3, x2: 11, y2: 9 }],
  inside: [{ x1: 2, y1: 1, x2: 12, y2: 11 }, { x1: 5, y1: 4, x2: 9, y2: 8 }],
  apart: [{ x1: 1, y1: 2, x2: 6, y2: 7 }, { x1: 12, y1: 5, x2: 17, y2: 10 }],
};
type Format = "xyxy" | "xywh" | "cxcywh";
const CORNERS: Corner[] = ["nw", "ne", "sw", "se"];
const COLOR = ["var(--accent)", "var(--pos)"];

/** Trim to at most 2 decimals: 4 → "4", 2.25 → "2.25", 1/7 → "0.14". */
const n2 = (v: number) => String(+v.toFixed(2));
const n3 = (v: number) => v.toFixed(3);

function asFormat(b: Box, f: Format): string {
  const w = b.x2 - b.x1, h = b.y2 - b.y1;
  const v = f === "xyxy" ? [b.x1, b.y1, b.x2, b.y2] : f === "xywh" ? [b.x1, b.y1, w, h] : [b.x1 + w / 2, b.y1 + h / 2, w, h];
  return `(${v.map(n2).join(", ")})`;
}

type Drag = { box: 0 | 1; mode: "move" | Corner; start: { x: number; y: number }; from: Box } | null;

/** t = strings from src/i18n/viz/iou-nms.yaml under "iou." */
export default function IouPlayground({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const svg = useRef<SVGSVGElement>(null);
  const [boxes, setBoxes] = useState<[Box, Box]>(PRESETS.example);
  const [drag, setDrag] = useState<Drag>(null);
  const [showHull, setShowHull] = useState(false);
  const [format, setFormat] = useState<Format>("xyxy");

  // touch-action on SVG children is not reliable in every browser, so block page scrolling
  // ourselves when a touch starts on a box or a handle (React touch listeners are passive).
  useEffect(() => {
    const s = svg.current;
    if (!s) return;
    const stop = (e: TouchEvent) => { if ((e.target as Element).closest("[data-drag]")) e.preventDefault(); };
    s.addEventListener("touchstart", stop, { passive: false });
    return () => s.removeEventListener("touchstart", stop);
  }, []);

  const p = iouParts(boxes[0], boxes[1]);
  const inter = intersection(boxes[0], boxes[1]);
  const hull = enclosing(boxes[0], boxes[1]);
  const names = [t["box_a"], t["box_b"]];

  const toWorld = (e: PointerEvent) => {
    const s = svg.current!, pt = s.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const r = pt.matrixTransform(s.getScreenCTM()!.inverse());
    return { x: r.x / PX, y: r.y / PX };
  };
  const set = (i: 0 | 1, b: Box) => setBoxes((bs) => (i === 0 ? [b, bs[1]] : [bs[0], b]));
  const start = (e: PointerEvent, box: 0 | 1, mode: "move" | Corner) => {
    e.preventDefault();
    e.stopPropagation();
    svg.current!.setPointerCapture(e.pointerId);
    setDrag({ box, mode, start: toWorld(e), from: boxes[box] });
  };
  const onMove = (e: PointerEvent) => {
    if (!drag) return;
    const w = toWorld(e);
    if (drag.mode === "move") set(drag.box, moveBox(drag.from, w.x - drag.start.x, w.y - drag.start.y, BOUNDS));
    else set(drag.box, resizeBox(boxes[drag.box], drag.mode, w.x, w.y, BOUNDS));
  };
  const end = () => setDrag(null);
  const onKey = (e: KeyboardEvent, i: 0 | 1) => {
    const d = { ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0], ArrowUp: [0, -0.5], ArrowDown: [0, 0.5] }[e.key];
    if (!d) return;
    e.preventDefault();
    const b = boxes[i];
    set(i, e.shiftKey ? resizeBox(b, "se", b.x2 + d[0], b.y2 + d[1], BOUNDS) : moveBox(b, d[0], d[1], BOUNDS));
  };

  const W = GW * PX, H = GH * PX;
  const iw = inter ? inter.x2 - inter.x1 : 0, ih = inter ? inter.y2 - inter.y1 : 0;
  const tr = reduce || drag ? undefined : "all 0.15s ease-out";

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {Object.keys(PRESETS).map((k) => (
            <button key={k} aria-pressed={JSON.stringify(PRESETS[k]) === JSON.stringify(boxes)} onClick={() => setBoxes(PRESETS[k])}>{t[`preset.${k}`]}</button>
          ))}
        </span>
        <label style={{ color: "var(--muted)" }}><input type="checkbox" checked={showHull} onChange={(e) => setShowHull(e.target.checked)} /> {t["hull"]}</label>
      </div>

      <svg ref={svg} viewBox={`-22 -18 ${W + 30} ${H + 26}`} width="100%" style={{ maxWidth: 560, display: "block", userSelect: "none" }}
        role="img" aria-label={fmt(t["aria"], { iou: n3(p.iou) })}
        onPointerMove={onMove} onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end}>
        <defs>
          <pattern id="iou-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="var(--surface)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--text)" strokeWidth="2.2" opacity="0.55" />
          </pattern>
        </defs>
        <rect x={0} y={0} width={W} height={H} fill="var(--surface-2)" stroke="var(--border)" />
        {Array.from({ length: GW - 1 }, (_, i) => <line key={`v${i}`} x1={(i + 1) * PX} x2={(i + 1) * PX} y1={0} y2={H} stroke="var(--border)" strokeWidth={0.6} />)}
        {Array.from({ length: GH - 1 }, (_, i) => <line key={`h${i}`} y1={(i + 1) * PX} y2={(i + 1) * PX} x1={0} x2={W} stroke="var(--border)" strokeWidth={0.6} />)}
        {Array.from({ length: GW / 2 + 1 }, (_, i) => <text key={`tx${i}`} x={i * 2 * PX} y={-6} fontSize={10} textAnchor="middle" fill="var(--muted)">{i * 2}</text>)}
        {Array.from({ length: GH / 2 + 1 }, (_, i) => <text key={`ty${i}`} x={-5} y={i * 2 * PX + 3} fontSize={10} textAnchor="end" fill="var(--muted)">{i * 2}</text>)}

        {showHull && (
          <g>
            <rect x={hull.x1 * PX} y={hull.y1 * PX} width={(hull.x2 - hull.x1) * PX} height={(hull.y2 - hull.y1) * PX} fill="none" stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="5 4" />
            <text x={hull.x2 * PX - 4} y={hull.y2 * PX - 5} fontSize={11} textAnchor="end" fill="var(--muted)" fontWeight={600}>C</text>
          </g>
        )}

        {boxes.map((b, i) => (
          <rect key={`f${i}`} x={b.x1 * PX} y={b.y1 * PX} width={(b.x2 - b.x1) * PX} height={(b.y2 - b.y1) * PX}
            fill={`color-mix(in oklab, ${COLOR[i]} 16%, transparent)`} style={{ transition: tr }} />
        ))}
        {inter && <rect x={inter.x1 * PX} y={inter.y1 * PX} width={iw * PX} height={ih * PX} fill="url(#iou-hatch)" opacity={0.9} style={{ pointerEvents: "none", transition: tr }} />}

        {boxes.map((b, i) => {
          const bi = i as 0 | 1;
          const x = b.x1 * PX, y = b.y1 * PX, w = (b.x2 - b.x1) * PX, h = (b.y2 - b.y1) * PX;          return (
            <g key={`b${i}`}>
              <rect x={x} y={y} width={w} height={h} fill="transparent" stroke={COLOR[i]} strokeWidth={2.5}
                data-drag tabIndex={0} role="button" aria-label={fmt(t["box_aria"], { name: names[i] })}
                onPointerDown={(e) => start(e, bi, "move")} onKeyDown={(e) => onKey(e, bi)}
                style={{ cursor: drag ? "grabbing" : "grab", touchAction: "none", transition: tr, outlineOffset: 2 }} />
              <text x={x + 5} y={y + 14} fontSize={12} fontWeight={700} fill={COLOR[i]} style={{ pointerEvents: "none" }}>{names[i]}</text>
            </g>
          );
        })}
        {/* Handles go last, so a corner stays grabbable when it sits inside the other box. */}
        {boxes.map((b, i) => (
          <g key={`h${i}`} data-handles={names[i]}>
            {CORNERS.map((c) => {
              const cx = (c.endsWith("w") ? b.x1 : b.x2) * PX, cy = (c.startsWith("n") ? b.y1 : b.y2) * PX;
              return (
                <g key={c} data-drag onPointerDown={(e) => start(e, i as 0 | 1, c)} style={{ cursor: c === "nw" || c === "se" ? "nwse-resize" : "nesw-resize", touchAction: "none" }}>
                  <circle cx={cx} cy={cy} r={18} fill="transparent" />
                  <rect x={cx - 5} y={cy - 5} width={10} height={10} rx={2} fill="var(--surface)" stroke={COLOR[i]} strokeWidth={2} style={{ transition: tr }} />
                </g>
              );
            })}
          </g>
        ))}
      </svg>
      <p className="viz-sub" style={{ margin: "6px 0 0" }}>{t["hint"]}</p>

      <div className="controls" style={{ fontFamily: "var(--mono)", fontSize: 13 }}>
        <span className="seg" role="group" aria-label={t["format_aria"]} style={{ fontFamily: "var(--font)" }}>
          {(["xyxy", "xywh", "cxcywh"] as Format[]).map((f) => <button key={f} aria-pressed={f === format} onClick={() => setFormat(f)}>{f}</button>)}
        </span>
        {boxes.map((b, i) => <span key={i} style={{ color: COLOR[i] }}>{names[i]} = {asFormat(b, format)}</span>)}
      </div>

      <div className="stat-row" aria-live="polite">
        <div className="stat"><div className="k">{t["stat.inter"]}</div><div className="v" style={{ fontSize: 15 }}>{n2(iw)} × {n2(ih)} = {n2(p.inter)}</div></div>
        <div className="stat"><div className="k">{t["stat.union"]}</div><div className="v" style={{ fontSize: 15 }}>{n2(p.areaA)} + {n2(p.areaB)} − {n2(p.inter)} = {n2(p.union)}</div></div>
        <div className="stat"><div className="k">{t["stat.iou"]}</div><div className="v" style={{ fontSize: 15 }}>{n2(p.inter)} / {n2(p.union)} = <span style={{ color: "var(--accent)" }}>{n3(p.iou)}</span></div></div>
        {showHull && (
          <div className="stat"><div className="k">{t["stat.giou"]}</div><div className="v" style={{ fontSize: 15 }}>{n3(p.iou)} − ({n2(p.hull)} − {n2(p.union)}) / {n2(p.hull)} = <span style={{ color: "var(--accent)" }}>{n3(p.giou)}</span></div></div>
        )}
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{showHull ? t["note_giou"] : t["note"]}</p>
    </div>
  );
}
