import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import { css, mix, readVars, useThemeTick, type RGB } from "./canvas";
import {
  ALL_ERRORS, CLASSES, INSTANCES, NC, NO_ERRORS, SH, SW, THINGS, segId, segPrediction, segReport, segScene, type SegErrors, type Segment,
} from "./logic";

type View = "image" | "semantic" | "instance" | "panoptic" | "errors";
const VIEWS: View[] = ["image", "semantic", "instance", "panoptic", "errors"];
const ERR_KEYS: (keyof SegErrors)[] = ["blur", "pole", "person", "merge"];
const POLE = CLASSES.indexOf("pole"), CAR = CLASSES.indexOf("car"), PERSON = CLASSES.indexOf("person");

interface Cfg { view: View; errors: SegErrors }
// Guided tour: each step is a full setting. Captions are computed from logic.ts for that setting.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "semantic", cfg: { view: "semantic", errors: ALL_ERRORS } },
  { key: "panoptic", cfg: { view: "panoptic", errors: ALL_ERRORS } },
  { key: "pixacc", cfg: { view: "errors", errors: { ...NO_ERRORS, blur: true, pole: true } } },
  { key: "merge", cfg: { view: "errors", errors: { ...NO_ERRORS, blur: true, pole: true, merge: true } } },
  { key: "missed", cfg: { view: "errors", errors: ALL_ERRORS } },
];

const VARS = ["surface", "surface-2", "border", "text", "muted", "accent", "pos", "neg", "mid", "lead", "warn", "bad"] as const;
type Pal = Record<(typeof VARS)[number], RGB>;
/** Class colours (semantic view) and instance colours (instance / panoptic views), all from theme variables. */
function palette(v: Pal) {
  const cls: RGB[] = [
    mix(v.neg, v.surface, 0.3), // sky
    mix(v.pos, v.surface, 0.26), // building
    mix(v.mid, v.surface, 0.6), // vegetation
    mix(v.muted, v.surface, 0.5), // road
    mix(v.text, v.surface, 0.8), // pole
    v.accent, // car
    v.pos, // person
  ];
  const inst: Record<number, RGB> = { 1: v.accent, 2: v.lead, 3: v.pos, 4: v.warn };
  return { cls, inst };
}

/** Table cells: the site-wide table style is roomy and left-aligned; these tables are compact and numeric. */
const TD = { padding: "3px 3px", textAlign: "right", verticalAlign: "middle", borderBottom: "1px solid var(--border)", whiteSpace: "nowrap" } as const;
const TDL = { ...TD, textAlign: "left", whiteSpace: "normal", hyphens: "auto" } as const;
const f3 = (x: number) => (Number.isNaN(x) ? "—" : x.toFixed(3));
const pc = (x: number) => (x * 100).toFixed(1);

/** t = strings from src/i18n/viz/segmentation.yaml under "tasks." */
export default function SegTasks({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(STEPS[0].cfg);
  const [tour, setTour] = useState<number | null>(0);
  const [hover, setHover] = useState<number | null>(null);
  const [wrap, w] = useWidth<HTMLDivElement>(420, 240);
  const canvas = useRef<HTMLCanvasElement>(null);
  const tick = useThemeTick();

  // ?step=N (1-based) opens a guided-tour step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const { view, errors } = cfg;
  const gt = segScene();
  const pred = useMemo(() => segPrediction(errors), [errors]);
  const rep = useMemo(() => segReport(errors), [errors]);
  const N = SW * SH;

  // ---------- drawing ----------
  const cellPx = Math.max(4, Math.floor(w / SW));
  const cw = cellPx * SW, ch = cellPx * SH;
  useEffect(() => {
    const c = canvas.current, ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    c.width = Math.round(cw * dpr); c.height = Math.round(ch * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const v = readVars(c, VARS) as Pal;
    const P = palette(v);
    const white: RGB = [255, 255, 255], black: RGB = [0, 0, 0];
    const useSem = view === "errors" ? pred.sem : gt.sem, useInst = view === "errors" ? pred.inst : gt.inst;
    for (let y = 0; y < SH; y++)
      for (let x = 0; x < SW; x++) {
        const k = y * SW + x, s = useSem[k], id = useInst[k];
        let col: RGB;
        if (view === "image") { const sh = gt.shade[k]; col = sh >= 0 ? mix(white, P.cls[s], sh * 0.7) : mix(black, P.cls[s], -sh * 0.7); }
        else if (view === "semantic") col = P.cls[s];
        else if (view === "instance") col = THINGS.has(s) ? P.inst[id] : mix(v.border, v["surface-2"], 0.5);
        else if (view === "panoptic") col = THINGS.has(s) ? P.inst[id] : P.cls[s];
        else col = pred.sem[k] !== gt.sem[k] ? v.bad : mix(THINGS.has(s) ? P.inst[id] : P.cls[s], v.surface, 0.42);
        ctx.fillStyle = css(col);
        ctx.fillRect(x * cellPx, y * cellPx, cellPx, cellPx);
        if (view === "errors" && pred.sem[k] !== gt.sem[k]) { // hatch the wrong pixels, so they read without colour too
          ctx.strokeStyle = css(mix(v.surface, v.bad, 0.55)); ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(x * cellPx, (y + 1) * cellPx); ctx.lineTo((x + 1) * cellPx, y * cellPx); ctx.stroke();
        }
      }
    // outlines between regions: classes (semantic), segments (instance / panoptic / prediction)
    if (view !== "image") {
      const key = (k: number) => (view === "semantic" ? useSem[k] : segId(useSem[k], THINGS.has(useSem[k]) ? useInst[k] : 0));
      const skipStuff = view === "instance";
      ctx.strokeStyle = css(view === "semantic" ? mix(v.text, v.surface, 0.35) : v.text);
      ctx.lineWidth = view === "semantic" ? 1 : Math.max(1.5, cellPx * 0.16);
      ctx.lineCap = "square";
      ctx.beginPath();
      for (let y = 0; y < SH; y++)
        for (let x = 0; x < SW; x++) {
          const k = y * SW + x;
          const thing = (j: number) => THINGS.has(useSem[j]);
          if (x + 1 < SW && key(k) !== key(k + 1) && (!skipStuff || thing(k) || thing(k + 1))) { ctx.moveTo((x + 1) * cellPx, y * cellPx); ctx.lineTo((x + 1) * cellPx, (y + 1) * cellPx); }
          if (y + 1 < SH && key(k) !== key(k + SW) && (!skipStuff || thing(k) || thing(k + SW))) { ctx.moveTo(x * cellPx, (y + 1) * cellPx); ctx.lineTo((x + 1) * cellPx, (y + 1) * cellPx); }
        }
      ctx.stroke();
    }
  }, [view, pred, gt, cw, ch, cellPx, tick]);

  // ---------- captions ----------
  const before = useMemo(() => segReport({ ...errors, merge: false }), [errors]);
  const noMiss = useMemo(() => segReport({ ...errors, person: false }), [errors]);
  const pan = rep.pan;
  const carPx = rep.classPixels[CAR];
  const stuffSegs = pan.gtSegs.filter((s) => !THINGS.has(s.cls)).length, thingSegs = pan.gtSegs.length - stuffSegs;
  const carM = pan.matches.find((m) => m.cls === CAR);
  const pcCar = pan.perClass[CAR], pcPer = pan.perClass[PERSON];
  const p2 = INSTANCES.find((i) => i.key === "person2")!;
  let p2px = 0;
  for (let k = 0; k < N; k++) if (gt.inst[k] === p2.id && gt.sem[k] === PERSON) p2px++;
  const present = pan.perClass.filter((p) => p.present).length;
  const worst = rep.ious.map((c, i) => ({ i, v: c.iou })).filter((c) => !Number.isNaN(c.v)).sort((a, b) => a.v - b.v)[0];
  const vars: Record<string, string | number> = {
    N, W: SW, H: SH, C: NC, carPx, nStuff: stuffSegs, nThings: thingSegs, nSeg: pan.gtSegs.length,
    acc: pc(rep.acc), wrong: rep.errorPixels, polePx: rep.classPixels[POLE], poleShare: pc(rep.classPixels[POLE] / N),
    poleIoU: f3(rep.ious[POLE].iou), miou: f3(rep.miou), carIoU: f3(rep.ious[CAR].iou), carIoUBefore: f3(before.ious[CAR].iou),
    miouBefore: f3(before.miou), mIoU: carM ? f3(carM.iou) : "—", tp: pcCar.tp, fp: pcCar.fp, fn: pcCar.fn, rq: f3(pcCar.rq),
    pqBefore: f3(before.pan.perClass[CAR].pq), pqAfter: f3(pcCar.pq), p2px, personIoU: f3(rep.ious[PERSON].iou), personIoUBefore: f3(noMiss.ious[PERSON].iou),
    personRQ: f3(pcPer.rq), pq: f3(pan.pq), sq: f3(pan.sq), rqAll: f3(pan.rq), nCls: present,
    worst: worst ? t[`cls.${CLASSES[worst.i]}`] : "—", worstV: worst ? f3(worst.v) : "—",
  };
  const caption = tour !== null ? fmt(t[`cap.${STEPS[tour].key}`], vars) : fmt(t["cap.free"], vars);

  // ---------- hover info ----------
  const nameOf = (s: number, id: number, isPred: boolean) => {
    if (!THINGS.has(s)) return t[`cls.${CLASSES[s]}`];
    if (isPred) return fmt(t["pred_inst"], { cls: t[`cls.${CLASSES[s]}`], id });
    return t[`inst.${INSTANCES.find((i) => i.id === id)?.key ?? "car1"}`];
  };
  const info = hover === null ? t["hover"] : (() => {
    const x = hover % SW, y = Math.floor(hover / SW);
    const g = nameOf(gt.sem[hover], gt.inst[hover], false), p = nameOf(pred.sem[hover], pred.inst[hover], true);
    return fmt(t[pred.sem[hover] === gt.sem[hover] ? "hover_ok" : "hover_bad"], { x, y, g, p });
  })();
  const onMove = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * SW), y = Math.floor(((e.clientY - r.top) / r.height) * SH);
    setHover(x >= 0 && y >= 0 && x < SW && y < SH ? y * SW + x : null);
  };

  // ---------- metric lists ----------
  const segName = (s: Segment, isPred: boolean) => nameOf(s.cls, s.id % 1000, isPred);
  const barColor = ["var(--neg)", "var(--pos)", "var(--mid)", "var(--muted)", "var(--text)", "var(--accent)", "var(--pos)"];
  const tr = reduce ? undefined : "width .3s ease";

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {t["sub"]}
      </p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {STEPS.map((s, i) => (
                <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${s.key}`]}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: t[`step.${s.key}`] })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEPS.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(STEPS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      <div className="controls" style={{ marginTop: 12 }}>
        <span>{t["view"]}</span>
        <span className="seg" role="group" aria-label={t["view"]}>
          {VIEWS.map((v) => <button key={v} aria-pressed={v === view} onClick={() => set({ view: v })}>{t[`view.${v}`]}</button>)}
        </span>
      </div>
      <div className="controls" role="group" aria-label={t["errors"]}>
        <span>{t["errors"]}</span>
        {ERR_KEYS.map((k) => (
          <label key={k} style={{ display: "inline-flex", alignItems: "center", gap: 5, color: errors[k] ? "var(--text)" : "var(--muted)" }}>
            <input type="checkbox" checked={errors[k]} onChange={(e) => set({ errors: { ...errors, [k]: e.target.checked } })} />
            {t[`err.${k}`]}
          </label>
        ))}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "14px 22px", alignItems: "flex-start" }}>
        <div ref={wrap} style={{ flex: "1.5 1 320px", minWidth: 0, maxWidth: 560 }}>
          <canvas ref={canvas} role="img" aria-label={fmt(t["canvas_aria"], { view: t[`view.${view}`] })}
            style={{ width: cw, maxWidth: "100%", height: "auto", aspectRatio: `${SW} / ${SH}`, display: "block", borderRadius: 6, border: "1px solid var(--border)", touchAction: "none" }}
            onPointerMove={onMove} onPointerDown={onMove} onPointerLeave={() => setHover(null)} />
          <p style={{ fontSize: 12.5, color: hover !== null && pred.sem[hover] !== gt.sem[hover] ? "var(--bad)" : "var(--muted)", margin: "6px 0 4px", minHeight: "2.6em" }}>{info}</p>
          <Legend view={view} t={t} />
        </div>

        <div style={{ flex: "1 1 240px", minWidth: 0, fontSize: 13.5 }}>
          <div className="stat-row">
            <div className="stat" style={{ flex: "1 1 80px", minWidth: 0 }}><div className="k">{t["stat.acc"]}</div><div className="v">{pc(rep.acc)}%</div></div>
            <div className="stat" style={{ flex: "1 1 80px", minWidth: 0 }}><div className="k">{t["stat.miou"]}</div><div className="v">{f3(rep.miou)}</div></div>
            <div className="stat" style={{ flex: "1 1 80px", minWidth: 0 }}><div className="k">{t["stat.pq"]}</div><div className="v">{f3(pan.pq)}</div>
              <div style={{ fontSize: 11.5, color: "var(--muted)" }}>{fmt(t["stat.pq_sub"], { th: f3(pan.pqThings), st: f3(pan.pqStuff) })}</div></div>
          </div>

          <p style={{ margin: "12px 0 4px", fontWeight: 600, fontSize: 13 }}>{t["iou_title"]}</p>
          <div role="list">
            {rep.ious.map((c, i) => (
              <div key={i} role="listitem" style={{ display: "grid", gridTemplateColumns: "minmax(70px, 40%) 1fr 44px", alignItems: "center", gap: 6, fontSize: 12.5, margin: "2px 0" }}>
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {t[`cls.${CLASSES[i]}`]}{THINGS.has(i) ? <span style={{ color: "var(--muted)" }}> · {t["thing"]}</span> : null}
                </span>
                <span style={{ height: 9, background: "var(--surface-2)", borderRadius: 3, overflow: "hidden" }}>
                  <span style={{ display: "block", height: "100%", width: `${Math.max(0, c.iou) * 100}%`, background: c.iou < 0.5 ? "var(--bad)" : barColor[i], opacity: 0.85, transition: tr }} />
                </span>
                <span style={{ fontVariantNumeric: "tabular-nums", textAlign: "right", color: c.iou < 0.5 ? "var(--bad)" : undefined }}>{f3(c.iou)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 22px", alignItems: "flex-start", marginTop: 6 }}>
        <div style={{ flex: "1 1 300px", minWidth: 0 }}>
          <p style={{ margin: "12px 0 4px", fontWeight: 600, fontSize: 13 }}>{t["pq_title"]}</p>
          <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, fontVariantNumeric: "tabular-nums" }}>
            <thead>
              <tr style={{ color: "var(--muted)", textAlign: "right" }}>
                <th style={{ ...TDL, fontWeight: 500, verticalAlign: "bottom" }}>{t["col.class"]}</th>
                <th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }} title={t["col.counts_title"]}>{t["col.counts"]}</th>
                <th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>SQ</th><th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>RQ</th><th style={{ ...TD, fontWeight: 500, whiteSpace: "normal", verticalAlign: "bottom" }}>PQ</th>
              </tr>
            </thead>
            <tbody>
              {pan.perClass.map((p, i) => p.present ? (
                <tr key={i} style={{ borderTop: "1px solid var(--border)", textAlign: "right", color: p.pq < 0.5 ? "var(--bad)" : undefined }}>
                  <td style={TDL}>{t[`cls.${CLASSES[i]}`]}</td>
                  <td style={TD}>{p.tp}/{p.fp}/{p.fn}</td><td style={TD}>{f3(p.sq)}</td><td style={TD}>{f3(p.rq)}</td><td style={{ ...TD, fontWeight: 650 }}>{f3(p.pq)}</td>
                </tr>
              ) : null)}
            </tbody>
          </table>
          </div>
          <p style={{ fontSize: 11.5, color: "var(--muted)", margin: "4px 0 0" }}>{fmt(t["pq_note"], { n: present })}</p>
        </div>
        <div style={{ flex: "1 1 220px", minWidth: 0 }}>
          <p style={{ margin: "12px 0 4px", fontWeight: 600, fontSize: 13 }}>{t["pairs_title"]}</p>
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, lineHeight: 1.55 }}>
            {pan.matches.filter((m) => THINGS.has(m.cls)).map((m) => (
              <li key={m.gt}>{fmt(t["pair.match"], {
                g: segName(pan.gtSegs.find((s) => s.id === m.gt)!, false), p: segName(pan.prSegs.find((s) => s.id === m.pr)!, true), iou: f3(m.iou),
              })}</li>
            ))}
            {pan.missed.map((s) => <li key={`m${s.id}`} style={{ color: "var(--bad)" }}>{fmt(t["pair.fn"], { g: segName(s, false), n: s.area })}</li>)}
            {pan.extra.map((s) => <li key={`e${s.id}`} style={{ color: "var(--warn)" }}>{fmt(t["pair.fp"], { p: segName(s, true), n: s.area })}</li>)}
            <li style={{ color: "var(--muted)" }}>{fmt(t["pair.stuff"], { n: pan.matches.filter((m) => !THINGS.has(m.cls)).length })}</li>
          </ul>
        </div>
      </div>
      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Swatch({ c, label }: { c: string; label: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <span aria-hidden="true" style={{ width: 12, height: 12, borderRadius: 2, background: c, border: "1px solid var(--border)", flex: "none" }} />{label}
    </span>
  );
}

/** Swatches use the same mixes as the canvas palette, written as CSS color-mix. */
function Legend({ view, t }: { view: View; t: Record<string, string> }) {
  const cls = [
    "color-mix(in srgb, var(--neg) 30%, var(--surface))", "color-mix(in srgb, var(--pos) 26%, var(--surface))",
    "color-mix(in srgb, var(--mid) 60%, var(--surface))", "color-mix(in srgb, var(--muted) 50%, var(--surface))",
    "color-mix(in srgb, var(--text) 80%, var(--surface))", "var(--accent)", "var(--pos)",
  ];
  const inst = ["var(--accent)", "var(--lead)", "var(--pos)", "var(--warn)"];
  const row = { display: "flex", flexWrap: "wrap", gap: "4px 12px", fontSize: 12.5, color: "var(--muted)" } as const;
  if (view === "instance")
    return <div style={row}>{INSTANCES.map((i, k) => <Swatch key={i.key} c={inst[k]} label={t[`inst.${i.key}`]} />)}<span>{t["legend.no_mask"]}</span></div>;
  if (view === "errors")
    return <div style={row}><Swatch c="var(--bad)" label={t["legend.wrong"]} /><span>{t["legend.outline"]}</span></div>;
  return (
    <div style={row}>
      {CLASSES.map((c, k) => (THINGS.has(k) && view === "panoptic" ? null : <Swatch key={c} c={cls[k]} label={t[`cls.${c}`]} />))}
      {view === "panoptic" && INSTANCES.map((i, k) => <Swatch key={i.key} c={inst[k]} label={t[`inst.${i.key}`]} />)}
    </div>
  );
}
