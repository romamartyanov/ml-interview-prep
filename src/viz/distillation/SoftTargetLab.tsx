import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  CLASSES, K, SEEDS, STUDENTS, STUDENT_KEYS, TEACHERS, TEACHER_LABEL, TOY, TOY_TS, T_GRID, accuracy, entropy, gradVsT, gridProbs, kl,
  l1, labelStats, softGrad, softmaxT, studentSetup, teacherTrainer, toyData, type Net, type StudentKey, type ToyData,
} from "./logic";
import { CLASS_STYLE, classFill, numFmt } from "./format";
import { useWidth } from "./useWidth";

type Part = "A" | "B";
type View = "teacher" | StudentKey;
const VIEWS: View[] = ["hard", "teacherHard", "soft", "softTransfer", "teacher"];
const TEACHER_KEYS = Object.keys(TEACHERS);
const STUDENT_PRESETS = Object.keys(STUDENTS);

interface Cfg { part: Part; teacher: string; T: number; student: number[]; seed: number; toyT: number; view: View }
const BASE: Cfg = { part: "A", teacher: "cat", T: 1, student: STUDENTS.hard, seed: 1, toyT: 2, view: "hard" };
// Guided tour. Every number in a caption is computed live from logic.ts for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "hard", cfg: BASE },
  { key: "hot", cfg: { ...BASE, T: 4 } },
  { key: "t2", cfg: { ...BASE, T: 4, student: STUDENTS.wrongRank } },
  { key: "toy", cfg: { ...BASE, part: "B", view: "hard" } },
  { key: "soft", cfg: { ...BASE, part: "B", view: "soft" } },
  { key: "transfer", cfg: { ...BASE, part: "B", view: "softTransfer" } },
];

// ---------- the toy run: trained in chunks so the page stays responsive; results are cached per seed and T ----------
interface TeacherRes { net: Net; d: ToyData; acc: number; labelNoise: number; teacherFixes: number }
type StudentRes = Record<StudentKey, { net: Net; acc: number }>;
const teacherCache = new Map<number, TeacherRes>();
const studentCache = new Map<string, StudentRes>();
const pause = () => new Promise<void>((r) => setTimeout(r, 0));

/** t = strings from src/i18n/viz/distillation.yaml under "soft." */
export default function SoftTargetLab({ t }: { t: Record<string, string> }) {
  const nf = numFmt(t);
  const f2 = (v: number) => nf.fixed(v, 2), f3 = (v: number) => nf.fixed(v, 3), pc = (v: number) => nf.pct(v, 1);
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [aRef, aw] = useWidth<HTMLDivElement>(640);
  const [bRef, bw] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step.
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };
  const cls = (i: number) => t[`class.${CLASSES[i]}`];

  // ---------- Part A numbers ----------
  const zt = TEACHERS[cfg.teacher], zs = cfg.student, y = TEACHER_LABEL[cfg.teacher];
  const pt = softmaxT(zt, cfg.T), ps = softmaxT(zs, cfg.T);
  const H = entropy(pt), Hmax = Math.log(CLASSES.length);
  const klv = kl(pt, ps);
  const raw = softGrad(zs, zt, cfg.T), scaled = raw.map((g) => cfg.T * cfg.T * g);
  const curve = useMemo(() => gradVsT(zs, zt), [zs, zt]);
  const order = pt.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);
  const p1 = softmaxT(zt, 1);

  // ---------- Part B: train (chunked) when part B is shown ----------
  const [prog, setProg] = useState<{ phase: string; done: number; total: number } | null>(null);
  const [res, setRes] = useState<{ te: TeacherRes; st: StudentRes } | null>(null);
  const { seed, toyT } = cfg;
  useEffect(() => {
    if (cfg.part !== "B") return;
    let cancelled = false;
    (async () => {
      let te = teacherCache.get(seed);
      if (!te) {
        setRes(null);
        const d = toyData(seed), { net, tr } = teacherTrainer(seed, d);
        while (tr.steps < TOY.teacherSteps) {
          tr.step(15);
          setProg({ phase: "teacher", done: tr.steps, total: TOY.teacherSteps });
          await pause();
          if (cancelled) return;
        }
        te = { net, d, acc: accuracy(net, d.test), ...labelStats(d, net) };
        teacherCache.set(seed, te);
      }
      const key = `${seed}|${toyT}`;
      let st = studentCache.get(key);
      if (!st) {
        setRes(null);
        const out = {} as StudentRes;
        for (const [i, k] of STUDENT_KEYS.entries()) {
          const s = studentSetup(k, seed, te.d, te.net, toyT);
          while (s.tr.steps < TOY.studentSteps) {
            s.tr.step(k === "softTransfer" ? 40 : 200);
            setProg({ phase: "students", done: i * TOY.studentSteps + s.tr.steps, total: STUDENT_KEYS.length * TOY.studentSteps });
            await pause();
            if (cancelled) return;
          }
          out[k] = { net: s.net, acc: accuracy(s.net, te.d.test) };
        }
        st = out;
        studentCache.set(key, st);
      }
      setProg(null);
      setRes({ te, st });
    })();
    return () => { cancelled = true; };
  }, [cfg.part, seed, toyT]);

  const accOf = (v: View) => (res ? (v === "teacher" ? res.te.acc : res.st[v].acc) : 0);
  const netOf = (v: View) => (res ? (v === "teacher" ? res.te.net : res.st[v].net) : null);
  const CELLS = 44;
  const probs = useMemo(() => { const n = netOf(cfg.view); return n ? gridProbs(n, CELLS) : null; }, [res, cfg.view]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- captions ----------
  const caption = (() => {
    if (cfg.part === "A") {
      const base = {
        T: nf.fixed(cfg.T, 1), H: f2(H), Hmax: f2(Hmax), kl: f3(klv), t2kl: f3(cfg.T * cfg.T * klv), g: f3(l1(raw)), gs: f3(l1(scaled)),
        top: cls(order[0].i), ptop: pc(order[0].p), n2: cls(order[1].i), p2: pc(order[1].p), n3: cls(order[2].i), p3: pc(order[2].p),
      };
      if (tour === null) return fmt(t["cap.free"], base);
      const key = STEPS[tour].key;
      if (key === "hard") {
        const veh = [4, 5, 6, 7].reduce((s, i) => s + p1[i], 0);
        return fmt(t["cap.hard"], { ...base, veh: nf.fixed(100 * veh, 2) });
      }
      if (key === "hot") {
        const veh = [4, 5, 6, 7].reduce((s, i) => s + pt[i], 0);
        return fmt(t["cap.hot"], { ...base, veh: pc(veh), H1: f2(entropy(p1)) });
      }
      if (key === "t2") {
        const at = (T: number) => curve.find((c) => c.T === T)!;
        return fmt(t["cap.t2"], {
          ...base, r1: f3(at(1).raw), r5: f3(at(5).raw), r10: f3(at(10).raw), ratio: nf.fixed(at(5).raw / at(10).raw, 1),
          s1: f2(at(1).scaled), s6: f2(at(6).scaled), s8: f2(at(8).scaled), s10: f2(at(10).scaled),
        });
      }
    }
    if (!res) return t["cap.wait"];
    const a = (v: View) => pc(accOf(v));
    const signed = (d: number) => (d >= 0 ? "+" : "") + nf.fixed(100 * d, 1);
    const base = {
      seed, T: toyT, hard: a("hard"), th: a("teacherHard"), soft: a("soft"), st: a("softTransfer"), teacher: a("teacher"),
      wrong: res.te.labelNoise, fixed: res.te.teacherFixes, nl: TOY.nLabelled, nu: TOY.nTransfer, nt: TOY.nTest,
      view: t[`view.${cfg.view}`], acc: a(cfg.view),
      d1: signed(accOf("soft") - accOf("teacherHard")), d2: signed(accOf("softTransfer") - accOf("soft")),
    };
    if (tour === null) return fmt(t["cap.toyfree"], base);
    return fmt(t[`cap.${STEPS[tour].key}`], base);
  })();

  // ---------- Part A geometry (1 SVG unit = 1 CSS px) ----------
  const W = Math.max(300, aw), padL = 34, padR = 6;
  const gw = (W - padL - padR) / CLASSES.length;
  const bH = 150, bTop = 14, bBot = 34;
  const by = (v: number) => bTop + bH * (1 - v);
  const barW = Math.max(4, Math.min(16, (gw - 8) / 3));
  const gH = 120, gMid = 14 + gH / 2;
  const gMax = Math.max(1e-6, ...scaled.map(Math.abs), ...raw.map(Math.abs)) * 1.1;
  const gy = (v: number) => gMid - (v / gMax) * (gH / 2);
  // gradient vs T (log scale)
  const cH = 130, cTop = 12, cBot = 26;
  const allG = curve.flatMap((c) => [c.raw, c.scaled]).filter((v) => v > 0);
  const lmin = Math.log10(Math.min(...allG)) - 0.2, lmax = Math.log10(Math.max(...allG)) + 0.2;
  const cx = (T: number) => padL + ((T - 1) / (T_GRID[T_GRID.length - 1] - 1)) * (W - padL - padR - 8);
  const cy = (v: number) => cTop + cH * (1 - (Math.log10(Math.max(v, 1e-12)) - lmin) / (lmax - lmin));
  const path = (k: "raw" | "scaled") => curve.map((c, i) => `${i ? "L" : "M"}${cx(c.T).toFixed(1)},${cy(c[k]).toFixed(1)}`).join("");

  // ---------- Part B geometry ----------
  const side = Math.max(260, Math.min(bw, 420));
  const lim = 2.3, px = (x: number) => ((x + lim) / (2 * lim)) * side, py = (v: number) => ((lim - v) / (2 * lim)) * side;
  const edge = (j: number) => Math.round((j * side) / CELLS); // whole-pixel cell edges: no overlaps, no gaps

  const tourBox = (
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
  );

  return (
    <div className="viz card kd-viz">
      <style>{CLASS_STYLE}</style>
      <p className="viz-title">{t["title"]}</p>
      <div className="controls" style={{ marginTop: 4 }}>
        <span className="seg" role="group" aria-label={t["part"]}>
          {(["A", "B"] as Part[]).map((p) => (
            <button key={p} aria-pressed={cfg.part === p} onClick={() => set({ part: p })}>{t[`part.${p}`]}</button>
          ))}
        </span>
      </div>
      {tourBox}

      {cfg.part === "A" && (
        <div ref={aRef} style={{ width: "100%", minWidth: 0 }}>
          <p className="viz-sub" style={{ marginTop: 10 }}>{t["a.sub"]}</p>
          <div className="controls">
            <span>{t["teacher"]}</span>
            <span className="seg" role="group" aria-label={t["teacher"]}>
              {TEACHER_KEYS.map((k) => <button key={k} aria-pressed={cfg.teacher === k} onClick={() => set({ teacher: k })}>{t[`teacher.${k}`]}</button>)}
            </span>
            <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
              <span style={{ flex: "none" }}>{t["temp"]}</span>
              <strong style={{ minWidth: 34, flex: "none", fontVariantNumeric: "tabular-nums" }}>{nf.fixed(cfg.T, 1)}</strong>
              <input style={{ flex: 1, minWidth: 0, maxWidth: 320 }} type="range" min={1} max={10} step={0.5} value={cfg.T}
                onChange={(e) => set({ T: +e.target.value })} aria-label={t["temp_aria"]} />
            </label>
          </div>
          <div className="controls">
            <span>{t["student"]}</span>
            <span className="seg" role="group" aria-label={t["student"]}>
              {STUDENT_PRESETS.map((k) => (
                <button key={k} aria-pressed={STUDENTS[k].every((v, i) => v === cfg.student[i])} onClick={() => set({ student: STUDENTS[k] })}>{t[`student.${k}`]}</button>
              ))}
            </span>
          </div>
          <details style={{ margin: "4px 0 8px" }}>
            <summary style={{ cursor: "pointer", fontSize: 13.5 }}>{t["nudge"]}</summary>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", marginTop: 6 }}>
              {CLASSES.map((c, i) => (
                <label key={c} style={{ display: "flex", alignItems: "center", gap: 6, flex: "1 1 150px", minWidth: 0, fontSize: 13 }}>
                  <span style={{ width: 58, flex: "none" }}>{cls(i)}</span>
                  <input style={{ flex: 1, minWidth: 0 }} type="range" min={-4} max={8} step={0.5} value={cfg.student[i]}
                    aria-label={fmt(t["nudge_aria"], { c: cls(i) })}
                    onChange={(e) => { const s = cfg.student.slice(); s[i] = +e.target.value; set({ student: s }); }} />
                  <span style={{ width: 30, flex: "none", fontVariantNumeric: "tabular-nums", textAlign: "right" }}>{nf.fixed(cfg.student[i], 1)}</span>
                </label>
              ))}
            </div>
          </details>

          {/* distributions */}
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "8px 0 4px" }}>{fmt(t["dist.title"], { T: nf.fixed(cfg.T, 1) })}</p>
          <svg viewBox={`0 0 ${W} ${bTop + bH + bBot}`} width={W} height={bTop + bH + bBot} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
            role="img" aria-label={fmt(t["dist.aria"], { T: nf.fixed(cfg.T, 1), H: f2(H) })}>
            {[0, 0.5, 1].map((v) => (
              <g key={v}>
                <line x1={padL - 4} x2={W - padR} y1={by(v)} y2={by(v)} stroke="var(--border)" strokeDasharray={v === 0 ? undefined : "2 3"} />
                <text x={padL - 7} y={by(v) + 3.5} textAnchor="end" fill="var(--muted)">{nf.fixed(v, 1)}</text>
              </g>
            ))}
            {CLASSES.map((c, i) => {
              const x0 = padL + i * gw + (gw - 3 * barW - 4) / 2;
              const bars = [
                { v: i === y ? 1 : 0, fill: "none", stroke: "var(--text)", k: "hard" },
                { v: pt[i], fill: "var(--accent)", stroke: "none", k: "teacher" },
                { v: ps[i], fill: "var(--pos)", stroke: "none", k: "student" },
              ];
              return (
                <g key={c}>
                  <title>{fmt(t["dist.tip"], { c: cls(i), pt: pc(pt[i]), ps: pc(ps[i]), h: i === y ? 1 : 0 })}</title>
                  {bars.map((b, j) => (
                    <rect key={b.k} x={x0 + j * (barW + 2)} y={by(b.v)} width={barW} height={Math.max(b.v > 0 ? 1 : 0, by(0) - by(b.v))}
                      fill={b.fill} stroke={b.stroke} strokeWidth={b.k === "hard" ? 1.3 : 0} strokeDasharray={b.k === "hard" ? "3 2" : undefined}
                      />
                  ))}
                  <text x={padL + i * gw + gw / 2} y={by(0) + 14} textAnchor="middle" fill="var(--text)" fontWeight={i === y ? 650 : 400}>{cls(i)}</text>
                  {pt[i] >= 0.005 && pt[i] < 0.1 && gw >= 44 && (
                    <text x={x0 + barW + 2 + barW / 2} y={by(pt[i]) - 3} textAnchor="middle" fill="var(--muted)" fontSize={9}>{nf.fixed(100 * pt[i], 0)}%</text>
                  )}
                </g>
              );
            })}
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
            <span><svg width={12} height={10} aria-hidden="true"><rect x={1} y={1} width={10} height={8} fill="none" stroke="var(--text)" strokeDasharray="3 2" /></svg> {t["legend.hard"]}</span>
            <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--accent)" /></svg> {fmt(t["legend.teacher"], { T: nf.fixed(cfg.T, 1) })}</span>
            <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--pos)" /></svg> {fmt(t["legend.student"], { T: nf.fixed(cfg.T, 1) })}</span>
          </div>

          <div className="stat-row" style={{ marginTop: 10 }}>
            {[
              { k: "H", v: `${f2(H)} / ${f2(Hmax)}` }, { k: "kl", v: f3(klv) }, { k: "t2kl", v: f3(cfg.T * cfg.T * klv) },
              { k: "g", v: f3(l1(raw)) }, { k: "gs", v: f3(l1(scaled)) },
            ].map((s) => (
              <div key={s.k} className="stat" style={{ flex: "1 1 110px", minWidth: 0 }}>
                <div className="k">{t[`stat.${s.k}`]}</div><div className="v">{s.v}</div>
              </div>
            ))}
          </div>

          {/* gradient per class */}
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{t["grad.title"]}</p>
          <svg viewBox={`0 0 ${W} ${gH + 42}`} width={W} height={gH + 42} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
            role="img" aria-label={fmt(t["grad.aria"], { g: f3(l1(raw)), gs: f3(l1(scaled)) })}>
            <line x1={padL - 4} x2={W - padR} y1={gMid} y2={gMid} stroke="var(--border)" />
            <text x={padL - 7} y={gMid + 3.5} textAnchor="end" fill="var(--muted)">0</text>
            {CLASSES.map((c, i) => {
              const x0 = padL + i * gw + (gw - 2 * barW - 2) / 2;
              const bar = (v: number, j: number, fill: string, op: number) => (
                <rect x={x0 + j * (barW + 2)} y={Math.min(gy(v), gMid)} width={barW} height={Math.max(0.8, Math.abs(gy(v) - gMid))} fill={fill} opacity={op} />
              );
              return (
                <g key={c}>
                  <title>{fmt(t["grad.tip"], { c: cls(i), raw: nf.fixed(raw[i], 4), scaled: f3(scaled[i]) })}</title>
                  {bar(raw[i], 0, "var(--muted)", 0.9)}
                  {bar(scaled[i], 1, "var(--accent)", 1)}
                  <text x={padL + i * gw + gw / 2} y={gH + 30} textAnchor="middle" fill="var(--text)">{cls(i)}</text>
                </g>
              );
            })}
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
            <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--muted)" /></svg> {fmt(t["legend.raw"], { T: nf.fixed(cfg.T, 1) })}</span>
            <span><svg width={12} height={10} aria-hidden="true"><rect width={12} height={10} fill="var(--accent)" /></svg> {t["legend.scaled"]}</span>
            <span>{t["legend.gradsign"]}</span>
          </div>

          {/* gradient size vs T */}
          <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{t["curve.title"]}</p>
          <svg viewBox={`0 0 ${W} ${cTop + cH + cBot}`} width={W} height={cTop + cH + cBot} style={{ display: "block", maxWidth: "100%", fontSize: 10.5 }}
            role="img" aria-label={fmt(t["curve.aria"], { r1: f3(curve[0].raw), r10: nf.fixed(curve[curve.length - 1].raw, 4), s1: f3(curve[0].scaled), s10: f3(curve[curve.length - 1].scaled) })}>
            {Array.from({ length: Math.floor(lmax) - Math.ceil(lmin) + 1 }, (_, i) => Math.ceil(lmin) + i).map((e) => (
              <g key={e}>
                <line x1={padL} x2={W - padR} y1={cy(10 ** e)} y2={cy(10 ** e)} stroke="var(--border)" strokeDasharray="2 3" />
                <text x={padL - 5} y={cy(10 ** e) + 3.5} textAnchor="end" fill="var(--muted)">{e >= 0 ? String(10 ** e) : nf.fixed(10 ** e, -e)}</text>
              </g>
            ))}
            {T_GRID.map((T) => <text key={T} x={cx(T)} y={cTop + cH + 16} textAnchor="middle" fill="var(--muted)">{T}</text>)}
            <path d={path("raw")} fill="none" stroke="var(--muted)" strokeWidth={2} strokeDasharray="5 3" />
            <path d={path("scaled")} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
            <line x1={cx(cfg.T)} x2={cx(cfg.T)} y1={cTop} y2={cTop + cH} stroke="var(--text)" opacity={0.5} />
            <circle cx={cx(cfg.T)} cy={cy(l1(raw))} r={3.5} fill="var(--muted)" />
            <circle cx={cx(cfg.T)} cy={cy(l1(scaled))} r={3.5} fill="var(--accent)" />
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)" }}>
            <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--muted)" strokeWidth={2} strokeDasharray="5 3" /></svg> {t["legend.curveraw"]}</span>
            <span><svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke="var(--accent)" strokeWidth={2.2} /></svg> {t["legend.curvescaled"]}</span>
            <span>{t["legend.axisT"]}</span>
          </div>
        </div>
      )}

      {cfg.part === "B" && (
        <div ref={bRef} style={{ width: "100%", minWidth: 0 }}>
          <p className="viz-sub" style={{ marginTop: 10 }}>
            <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
              {t["toy"]}
            </span>
            {fmt(t["b.sub"], { nt: TOY.nTeacher, nl: TOY.nLabelled, nu: TOY.nTransfer, ntest: TOY.nTest, noise: Math.round(TOY.noise * 100), ts: TOY.teacherSteps, ss: TOY.studentSteps, th: TOY.teacherSizes.slice(1, -1).join("×"), sh: TOY.studentSizes.slice(1, -1).join("×") })}
          </p>
          <div className="controls">
            <span>{t["seed"]}</span>
            <span className="seg" role="group" aria-label={t["seed"]}>
              {SEEDS.map((s) => <button key={s} aria-pressed={cfg.seed === s} onClick={() => set({ seed: s })}>{s}</button>)}
            </span>
            <span>{t["toyT"]}</span>
            <span className="seg" role="group" aria-label={t["toyT"]}>
              {TOY_TS.map((v) => <button key={v} aria-pressed={cfg.toyT === v} onClick={() => set({ toyT: v })}>{v}</button>)}
            </span>
          </div>
          <div className="controls">
            <span>{t["show"]}</span>
            <span className="seg" role="group" aria-label={t["show"]}>
              {VIEWS.map((v) => <button key={v} aria-pressed={cfg.view === v} onClick={() => set({ view: v })}>{t[`view.${v}`]}</button>)}
            </span>
          </div>

          {!res && (
            <p style={{ fontSize: 14, color: "var(--muted)" }} aria-live="polite">
              {prog ? fmt(t[`prog.${prog.phase}`], { done: prog.done, total: prog.total }) : t["prog.start"]}
            </p>
          )}

          {res && probs && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 14, alignItems: "flex-start" }}>
              <svg viewBox={`0 0 ${side} ${side}`} width={side} height={side} style={{ display: "block", maxWidth: "100%", borderRadius: 8, border: "1px solid var(--border)" }}
                role="img" aria-label={fmt(t["map.aria"], { view: t[`view.${cfg.view}`], acc: pc(accOf(cfg.view)) })}>
                <rect width={side} height={side} fill="var(--surface)" />
                {Array.from({ length: CELLS * CELLS }, (_, i) => {
                  let best = 0;
                  for (let j = 1; j < K; j++) if (probs[i * K + j] > probs[i * K + best]) best = j;
                  const conf = probs[i * K + best];
                  return (
                    <rect key={i} x={edge(i % CELLS)} y={edge(Math.floor(i / CELLS))} width={edge((i % CELLS) + 1) - edge(i % CELLS)}
                      height={edge(Math.floor(i / CELLS) + 1) - edge(Math.floor(i / CELLS))} shapeRendering="crispEdges"
                      fill={classFill(best)} fillOpacity={0.1 + 0.34 * Math.max(0, (conf - 1 / K) / (1 - 1 / K))} />
                  );
                })}
                {cfg.view === "softTransfer" && Array.from({ length: res.te.d.transfer.n }, (_, i) => (
                  <circle key={`u${i}`} cx={px(res.te.d.transfer.X[2 * i])} cy={py(res.te.d.transfer.X[2 * i + 1])} r={1.6} fill="var(--muted)" opacity={0.8} />
                ))}
                {cfg.view === "teacher" ? Array.from({ length: res.te.d.teacherSet.n }, (_, i) => (
                  <Mark key={`t${i}`} x={px(res.te.d.teacherSet.X[2 * i])} y={py(res.te.d.teacherSet.X[2 * i + 1])} c={res.te.d.teacherSet.y[i]} s={2.6}
                    wrong={res.te.d.teacherSet.y[i] !== res.te.d.teacherSet.clean[i]} />
                )) : Array.from({ length: res.te.d.labelled.n }, (_, i) => (
                  <Mark key={`l${i}`} x={px(res.te.d.labelled.X[2 * i])} y={py(res.te.d.labelled.X[2 * i + 1])} c={res.te.d.labelled.y[i]} s={4.2}
                    wrong={res.te.d.labelled.y[i] !== res.te.d.labelled.clean[i]} />
                ))}
              </svg>

              <div style={{ flex: "1 1 240px", minWidth: 0 }}>
                <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 6px" }}>{fmt(t["acc.title"], { nt: TOY.nTest })}</p>
                {VIEWS.map((v) => {
                  const a = accOf(v);
                  return (
                    <button key={v} onClick={() => set({ view: v })} aria-pressed={cfg.view === v}
                      style={{ display: "block", width: "100%", textAlign: "left", background: cfg.view === v ? "var(--accent-soft)" : "transparent", border: "1px solid " + (cfg.view === v ? "var(--accent)" : "transparent"), borderRadius: 6, padding: "4px 6px", marginBottom: 4, cursor: "pointer", color: "var(--text)" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}>
                        <span>{t[`view.${v}`]}</span><strong style={{ fontVariantNumeric: "tabular-nums" }}>{pc(a)}%</strong>
                      </div>
                      <div style={{ height: 7, background: "var(--surface-2)", borderRadius: 4, marginTop: 3 }}>
                        <div style={{ height: 7, width: `${Math.max(0, (a - 0.5) / 0.5) * 100}%`, background: v === "teacher" ? "var(--muted)" : "var(--accent)", borderRadius: 4 }} />
                      </div>
                    </button>
                  );
                })}
                <p style={{ fontSize: 12, color: "var(--muted)", margin: "4px 0 0" }}>{t["acc.axis"]}</p>
              </div>
            </div>
          )}
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 8 }}>
            {Array.from({ length: K }, (_, c) => (
              <span key={c} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <svg width={12} height={12} aria-hidden="true"><Mark x={6} y={6} c={c} s={4.5} wrong={false} /></svg>{fmt(t["legend.class"], { c: c + 1 })}
              </span>
            ))}
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <svg width={14} height={14} aria-hidden="true"><Mark x={7} y={7} c={0} s={4} wrong /></svg>{t["legend.wrong"]}
            </span>
            {cfg.view === "softTransfer" && <span>{t["legend.transfer"]}</span>}
          </div>
          <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["b.note"]}</p>
        </div>
      )}
    </div>
  );
}

/** A data point: the shape and colour show its (possibly wrong) label; a red ring marks a wrong label. */
function Mark({ x, y, c, s, wrong }: { x: number; y: number; c: number; s: number; wrong: boolean }) {
  const fill = classFill(c);
  const shape = c === 0 ? <circle cx={x} cy={y} r={s} fill={fill} stroke="var(--text)" strokeWidth={0.8} strokeOpacity={0.75} />
    : c === 1 ? <rect x={x - s * 0.85} y={y - s * 0.85} width={s * 1.7} height={s * 1.7} fill={fill} stroke="var(--text)" strokeWidth={0.8} strokeOpacity={0.75} />
    : <path d={`M${x},${y - s * 1.1} L${x + s},${y + s * 0.75} L${x - s},${y + s * 0.75} Z`} fill={fill} stroke="var(--text)" strokeWidth={0.8} strokeOpacity={0.75} />;
  return <g>{shape}{wrong && <circle cx={x} cy={y} r={s + 2.2} fill="none" stroke="var(--bad)" strokeWidth={1.4} />}</g>;
}
