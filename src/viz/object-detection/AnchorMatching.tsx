import { useReducedMotion } from "motion/react";
import { useMemo, useState, type KeyboardEvent } from "react";
import { fmt } from "../../i18n/locales";
import { ANCHOR_SCENE as SCENE, IMG, anchorCount, encode, generateAnchors, iou, matchAnchors, type Anchor, type Box } from "./logic";

const STRIDES = [16, 32, 64] as const;
const SIZES = [16, 32, 64, 128] as const;
const RATIOS = [0.5, 1, 2] as const;
const PRESETS = { retina: { pos: 0.5, neg: 0.4 }, rpn: { pos: 0.7, neg: 0.3 } } as const;
const PADL = 22, PADT = 12; // room for the axis labels inside the viewBox

const n1 = (v: number) => String(+v.toFixed(1));
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const toggle = <T,>(xs: readonly T[], all: readonly T[], x: T): T[] => {
  const next = xs.includes(x) ? xs.filter((y) => y !== x) : [...xs, x];
  return next.length ? all.filter((y) => next.includes(y)) : [...xs]; // never empty; keep the canonical order
};
const LABEL_COLOR = { 1: "var(--ok)", 0: "var(--muted)", [-1]: "var(--warn)" } as Record<number, string>;

/** Faint drawings under the boxes, so the scene reads as a car, a person and a ball. */
function Scene() {
  const s = { fill: "none", stroke: "var(--border)", strokeWidth: 4, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  const [car, person, ball] = SCENE.map((o) => o.box);
  const pcx = (person.x1 + person.x2) / 2;
  return (
    <g {...s} aria-hidden="true">
      <path d={`M${car.x1 + 6},${car.y2 - 16} L${car.x1 + 6},${car.y1 + 30} L${car.x1 + 34},${car.y1 + 30} L${car.x1 + 52},${car.y1 + 6} L${car.x2 - 40},${car.y1 + 6} L${car.x2 - 22},${car.y1 + 30} L${car.x2 - 4},${car.y1 + 32} L${car.x2 - 4},${car.y2 - 16} Z`} />
      <circle cx={car.x1 + 34} cy={car.y2 - 13} r={11} />
      <circle cx={car.x2 - 30} cy={car.y2 - 13} r={11} />
      <circle cx={pcx} cy={person.y1 + 12} r={9} />
      <line x1={pcx} y1={person.y1 + 22} x2={pcx} y2={person.y1 + 62} />
      <polyline points={`${person.x1 + 4},${person.y1 + 46} ${pcx},${person.y1 + 30} ${person.x2 - 4},${person.y1 + 46}`} />
      <polyline points={`${person.x1 + 7},${person.y2 - 3} ${pcx},${person.y1 + 62} ${person.x2 - 7},${person.y2 - 3}`} />
      <circle cx={(ball.x1 + ball.x2) / 2} cy={(ball.y1 + ball.y2) / 2} r={(ball.x2 - ball.x1) / 2 - 2} />
    </g>
  );
}

/** t = strings from src/i18n/viz/object-detection.yaml under "anc." */
export default function AnchorMatching({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [stride, setStride] = useState<number>(32);
  const [sizes, setSizes] = useState<number[]>([32, 64, 128]);
  const [ratios, setRatios] = useState<number[]>([0.5, 1, 2]);
  const [pos, setPos] = useState(0.5);
  const [neg, setNeg] = useState(0.4);
  const [rule, setRule] = useState(true);
  const [showNeg, setShowNeg] = useState(true);
  const [point, setPoint] = useState({ x: 100, y: 50 }); // a pixel inside the selected cell (starts on the ball)
  const [pick, setPick] = useState<number | null>(null); // index within the selected location, null = best one

  const fw = IMG / stride;
  const gts = useMemo(() => SCENE.map((o) => o.box), []);
  const anchors = useMemo(() => generateAnchors(fw, fw, stride, sizes, ratios), [fw, stride, sizes, ratios]);
  const m = useMemo(() => matchAnchors(anchors, gts, pos, neg, rule), [anchors, gts, pos, neg, rule]);
  const per = sizes.length * ratios.length;
  const names = SCENE.map((o) => t[`cls.${o.cls}`]);

  const ci = Math.min(fw - 1, Math.floor(point.y / stride)), cj = Math.min(fw - 1, Math.floor(point.x / stride));
  const base = (ci * fw + cj) * per;
  const local = anchors.slice(base, base + per);
  const bestLocal = local.reduce((b, _, k) => (m.maxIou[base + k] > m.maxIou[base + b] ? k : b), 0);
  const sel = pick !== null && pick < per ? pick : bestLocal;
  const ka = base + sel, a = anchors[ka];

  const nPos = m.labels.filter((l) => l === 1).length, nIgn = m.labels.filter((l) => l === -1).length;
  const nNeg = anchors.length - nPos - nIgn;
  const perGt = gts.map((_, g) => ({ all: m.matched.filter((x) => x === g).length, forced: m.matched.filter((x, k) => x === g && m.forced[k]).length }));

  const select = (x: number, y: number) => { setPoint({ x, y }); setPick(null); };
  const onKey = (e: KeyboardEvent) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d) return;
    e.preventDefault();
    const j = Math.max(0, Math.min(fw - 1, cj + d[0])), i = Math.max(0, Math.min(fw - 1, ci + d[1]));
    select((j + 0.5) * stride, (i + 0.5) * stride);
  };
  const setThr = (p: number, n: number) => { setPos(p); setNeg(Math.min(n, p)); };

  // Which anchors to draw as boxes: all positives and ignored ones, plus every anchor at the selected location.
  const drawn: number[] = [];
  anchors.forEach((_, k) => { if (m.labels[k] !== 0 && (k < base || k >= base + per)) drawn.push(k); });
  const negDots: { x: number; y: number }[] = [];
  if (showNeg)
    for (let i = 0; i < fw; i++)
      for (let j = 0; j < fw; j++) {
        const b = (i * fw + j) * per;
        if (b !== base && m.labels.slice(b, b + per).every((l) => l === 0)) negDots.push({ x: (j + 0.5) * stride, y: (i + 0.5) * stride });
      }
  const tr = reduce ? undefined : "stroke 0.2s, opacity 0.2s";

  // Details of the selected anchor.
  const ious = gts.map((g) => iou(a, g));
  const lab = m.labels[ka];
  const g = lab === 1 ? m.matched[ka] : m.argmax[ka];
  const reason = lab === 1
    ? (m.forced[ka] ? fmt(t["why.forced"], { name: names[g], v: f3(m.maxIou[ka]) }) : fmt(t["why.pos"], { v: f3(m.maxIou[ka]), pos: f2(pos) }))
    : lab === -1 ? fmt(t["why.ign"], { v: f3(m.maxIou[ka]), pos: f2(pos), neg: f2(neg) })
    : fmt(t["why.neg"], { v: f3(m.maxIou[ka]), neg: f2(neg) });
  const gb: Box = gts[g];
  const G = { cx: (gb.x1 + gb.x2) / 2, cy: (gb.y1 + gb.y2) / 2, w: gb.x2 - gb.x1, h: gb.y2 - gb.y1 };
  const d = encode(a, gb);

  // Caption: the most useful warning for the current settings.
  const lost = perGt.findIndex((p) => p.all === 0);
  const ruleOnly = perGt.findIndex((p) => p.all > 0 && p.all === p.forced);
  const caption = lost >= 0 ? fmt(t["cap.lost"], { name: names[lost] })
    : ruleOnly >= 0 ? fmt(t["cap.rule"], { name: names[ruleOnly], v: f3(Math.max(...anchors.map((x) => iou(x, gts[ruleOnly])))), pos: f2(pos) })
    : t["cap.ok"];

  const anchorRect = (x: Anchor, k: number, strong: boolean) => {
    const l = m.labels[k];
    return (
      <rect key={k} x={x.x1} y={x.y1} width={x.w} height={x.h} fill="none"
        stroke={k === ka ? "var(--accent)" : LABEL_COLOR[l]} strokeWidth={k === ka ? 2.6 : strong ? 1.6 : 1.3}
        strokeDasharray={l === -1 ? "4 3" : l === 0 ? "2 3" : undefined} opacity={k === ka ? 1 : l === -1 ? 0.6 : strong ? 0.95 : 0.75}
        style={{ transition: tr, pointerEvents: "none" }} />
    );
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span>{t["stride"]}</span>
        <span className="seg" role="group" aria-label={t["stride"]}>
          {STRIDES.map((s) => <button key={s} aria-pressed={s === stride} onClick={() => { setStride(s); setPick(null); }}>{s}</button>)}
        </span>
        <span>{t["sizes"]}</span>
        <span className="seg" role="group" aria-label={t["sizes"]}>
          {SIZES.map((s) => <button key={s} aria-pressed={sizes.includes(s)} onClick={() => { setSizes(toggle(sizes, SIZES, s)); setPick(null); }}>{s}</button>)}
        </span>
        <span>{t["ratios"]}</span>
        <span className="seg" role="group" aria-label={t["ratios"]}>
          {RATIOS.map((r) => <button key={r} aria-pressed={ratios.includes(r)} onClick={() => { setRatios(toggle(ratios, RATIOS, r)); setPick(null); }}>{r}</button>)}
        </span>
      </div>
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 300px", minWidth: 0 }}>
          {t["pos"]} <strong style={{ minWidth: 34, fontVariantNumeric: "tabular-nums", color: "var(--ok)" }}>{f2(pos)}</strong>
          <input style={{ flex: 1, minWidth: 90 }} type="range" min={0.3} max={0.8} step={0.05} value={pos} aria-label={t["pos"]}
            onChange={(e) => setThr(+e.target.value, neg)} />
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 300px", minWidth: 0 }}>
          {t["neg"]} <strong style={{ minWidth: 34, fontVariantNumeric: "tabular-nums" }}>{f2(neg)}</strong>
          <input style={{ flex: 1, minWidth: 90 }} type="range" min={0.1} max={0.8} step={0.05} value={neg} aria-label={t["neg"]}
            onChange={(e) => setThr(pos, +e.target.value)} />
        </label>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {(Object.keys(PRESETS) as (keyof typeof PRESETS)[]).map((k) => (
            <button key={k} aria-pressed={pos === PRESETS[k].pos && neg === PRESETS[k].neg} onClick={() => setThr(PRESETS[k].pos, PRESETS[k].neg)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
        <label style={{ color: "var(--muted)" }}><input type="checkbox" checked={rule} onChange={(e) => setRule(e.target.checked)} /> {t["rule"]}</label>
        <label style={{ color: "var(--muted)" }}><input type="checkbox" checked={showNeg} onChange={(e) => setShowNeg(e.target.checked)} /> {t["show_neg"]}</label>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "12px 22px", alignItems: "flex-start" }}>
        <svg viewBox={`${-PADL} ${-PADT} ${IMG + PADL + 8} ${IMG + PADT + 4}`} width="100%" style={{ maxWidth: 440, flex: "1 1 280px", display: "block", userSelect: "none", outlineOffset: 2 }}
          role="application" tabIndex={0} aria-label={fmt(t["aria"], { i: ci + 1, j: cj + 1 })} onKeyDown={onKey}>
          <rect x={0} y={0} width={IMG} height={IMG} fill="var(--surface-2)" stroke="var(--border)" />
          {Array.from({ length: fw - 1 }, (_, k) => (
            <g key={k}>
              <line x1={(k + 1) * stride} x2={(k + 1) * stride} y1={0} y2={IMG} stroke="var(--border)" strokeWidth={0.6} />
              <line y1={(k + 1) * stride} y2={(k + 1) * stride} x1={0} x2={IMG} stroke="var(--border)" strokeWidth={0.6} />
            </g>
          ))}
          {[0, 64, 128, 192, 256].map((v) => (
            <g key={v}>
              <text x={v} y={-4} fontSize={8} textAnchor="middle" fill="var(--muted)">{v}</text>
              <text x={-3} y={v + 3} fontSize={8} textAnchor="end" fill="var(--muted)">{v}</text>
            </g>
          ))}
          <Scene />
          <rect x={cj * stride} y={ci * stride} width={stride} height={stride} fill="color-mix(in oklab, var(--accent) 16%, transparent)" stroke="var(--accent)" strokeWidth={1} style={{ pointerEvents: "none" }} />
          {negDots.map((p, k) => <circle key={k} cx={p.x} cy={p.y} r={1.6} fill="var(--muted)" opacity={0.6} style={{ pointerEvents: "none" }} />)}
          {drawn.map((k) => anchorRect(anchors[k], k, true))}
          {SCENE.map((o, k) => (
            <g key={o.cls} style={{ pointerEvents: "none" }}>
              <rect x={o.box.x1} y={o.box.y1} width={o.box.x2 - o.box.x1} height={o.box.y2 - o.box.y1} fill="none" stroke="var(--text)" strokeWidth={2.2} />
            </g>
          ))}
          {local.map((x, k) => anchorRect(x, base + k, false))}
          {m.forced.map((f, k) => f ? (
            <text key={`f${k}`} x={anchors[k].cx} y={anchors[k].cy + 4} fontSize={12} textAnchor="middle" fill="var(--ok)" fontWeight={700} style={{ pointerEvents: "none" }}>★</text>
          ) : null)}
          <circle cx={a.cx} cy={a.cy} r={2.6} fill="var(--accent)" style={{ pointerEvents: "none" }} />
          {SCENE.map((o, k) => (
            <text key={`n${k}`} x={o.box.x1 + 2} y={o.box.y1 - 3} fontSize={10} fontWeight={700} fill="var(--text)"
              stroke="var(--surface-2)" strokeWidth={3} paintOrder="stroke" style={{ pointerEvents: "none" }}>{names[k]}</text>
          ))}
          {/* click targets: one transparent square per feature-map cell */}
          {Array.from({ length: fw * fw }, (_, k) => {
            const i = Math.floor(k / fw), j = k % fw;
            return <rect key={`c${k}`} x={j * stride} y={i * stride} width={stride} height={stride} fill="transparent" style={{ cursor: "pointer" }}
              onClick={() => select((j + 0.5) * stride, (i + 0.5) * stride)} />;
          })}
        </svg>

        <div style={{ flex: "1 1 260px", minWidth: 0, fontSize: 13.5 }}>
          <p style={{ margin: "0 0 6px", color: "var(--muted)" }}>{fmt(t["cell"], { i: ci, j: cj, x: n1(a.cx), y: n1(a.cy), n: per })}</p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginBottom: 8 }} role="group" aria-label={t["pick_aria"]}>
            {local.map((x, k) => {
              const l = m.labels[base + k];
              return (
                <button key={k} className="btn" aria-pressed={k === sel} onClick={() => setPick(k)}
                  style={{ padding: "2px 7px", fontSize: 12.5, borderColor: k === sel ? "var(--accent)" : LABEL_COLOR[l], color: LABEL_COLOR[l] === "var(--muted)" ? "var(--text)" : LABEL_COLOR[l], fontWeight: k === sel ? 700 : 400 }}>
                  {x.size}·{x.ratio}{m.forced[base + k] ? " ★" : ""}
                </button>
              );
            })}
          </div>
          <div style={{ fontFamily: "var(--mono)", fontSize: 12.5, lineHeight: 1.6, overflowWrap: "anywhere" }}>
            <div>{fmt(t["anchor"], { s: a.size, r: a.ratio, cx: n1(a.cx), cy: n1(a.cy), w: n1(a.w), h: n1(a.h) })}</div>
            {ious.map((v, k) => (
              <div key={k} style={{ color: k === g ? "var(--text)" : "var(--muted)", fontWeight: k === g ? 650 : 400 }}>IoU({names[k]}) = {f3(v)}</div>
            ))}
            <div style={{ color: LABEL_COLOR[lab], fontFamily: "var(--font)", fontSize: 13.5, margin: "4px 0" }}>{reason}</div>
            {lab === 1 ? (
              <>
                <div style={{ fontFamily: "var(--font)", color: "var(--muted)" }}>{fmt(t["deltas"], { name: names[g], cx: n1(G.cx), cy: n1(G.cy), w: n1(G.w), h: n1(G.h) })}</div>
                <div>dx = ({n1(G.cx)} − {n1(a.cx)}) / {n1(a.w)} = {f3(d.dx)}</div>
                <div>dy = ({n1(G.cy)} − {n1(a.cy)}) / {n1(a.h)} = {f3(d.dy)}</div>
                <div>dw = ln({n1(G.w)} / {n1(a.w)}) = {f3(d.dw)}</div>
                <div>dh = ln({n1(G.h)} / {n1(a.h)}) = {f3(d.dh)}</div>
              </>
            ) : (
              <div style={{ fontFamily: "var(--font)", color: "var(--muted)" }}>{t[lab === 0 ? "no_box.neg" : "no_box.ign"]}</div>
            )}
          </div>
        </div>
      </div>
      <p className="viz-sub" style={{ margin: "6px 0 8px" }}>{t["hint"]}</p>

      <div className="stat-row" aria-live="polite">
        <div className="stat"><div className="k">{t["stat.count"]}</div><div className="v" style={{ fontSize: 15 }}>({IMG}/{stride})² × {sizes.length} × {ratios.length} = {anchorCount(IMG, stride, sizes.length, ratios.length).toLocaleString("en-US")}</div></div>
        <div className="stat"><div className="k">{t["stat.labels"]}</div><div className="v" style={{ fontSize: 15 }}>
          <span style={{ color: "var(--ok)" }}>{nPos}</span> · <span style={{ color: "var(--warn)" }}>{nIgn}</span> · <span style={{ color: "var(--muted)" }}>{nNeg.toLocaleString("en-US")}</span>
        </div></div>
        <div className="stat"><div className="k">{t["stat.per_gt"]}</div><div className="v" style={{ fontSize: 14 }}>
          {perGt.map((p, k) => <span key={k} style={{ marginRight: 8, whiteSpace: "nowrap", color: p.all === 0 ? "var(--bad)" : undefined }}>{names[k]} {p.all}{p.forced ? ` (★${p.forced})` : ""}</span>)}
        </div></div>
        <div className="stat"><div className="k">{t["stat.640"]}</div><div className="v" style={{ fontSize: 15 }}>({640}/{stride})² × {per} = {anchorCount(640, stride, sizes.length, ratios.length).toLocaleString("en-US")}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10, color: lost >= 0 ? "var(--bad)" : undefined }}>{caption}</p>
      <p className="viz-sub" style={{ marginTop: 4 }}>{t["legend"]}</p>
    </div>
  );
}

