import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  TOY_D, TOY_N, TOY_ROW, type LoopOrder, flashRun, maxAbsDiff, naiveAttention, naiveHbm, sramElems, tileMasked, tiledHbm,
  tiledHbmSteps, toyQKV,
} from "./logic";

const BLOCKS = [2, 4] as const;
const f3 = (x: number) => (x === -Infinity ? "−∞" : x.toFixed(3).replace("-", "−"));
const f2 = (x: number) => (x === -Infinity ? "−∞" : x.toFixed(2).replace("-", "−"));
const vec = (v: number[]) => `[${v.map(f2).join(", ")}]`;
const big = (x: number) => (x >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : x.toLocaleString("en-US"));

// SVG geometry: an 8 × 8 score grid with block bands on the left (Q) and top (K/V).
const CELL = 30, GL = 46, GT = 40, GW = GL + TOY_N * CELL + 6, GH = GT + TOY_N * CELL + 6;

/** t = strings from src/i18n/viz/efficient-attention.yaml under "flash." */
export default function FlashTiles({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [br, setBr] = useState<number>(2);
  const [bc, setBc] = useState<number>(2);
  const [causal, setCausal] = useState(false);
  const [order, setOrder] = useState<LoopOrder>("fa2");
  const [row, setRow] = useState(TOY_ROW);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [deep, setDeep] = useState<number | null>(null);
  // Fill transitions start with the first user action, so a deep link paints its step at once.
  const [anim, setAnim] = useState(false);

  // ?step=N (+ ?br=4, ?bc=4, ?causal=1, ?order=fa1, ?row=3) for screenshots and the fact-checker.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const b1 = Number(q.get("br")), b2 = Number(q.get("bc")), r = Number(q.get("row"));
    if (BLOCKS.includes(b1 as 2 | 4)) setBr(b1);
    if (BLOCKS.includes(b2 as 2 | 4)) setBc(b2);
    if (q.get("causal") === "1") setCausal(true);
    if (q.get("order") === "fa1") setOrder("fa1");
    if (q.has("row") && Number.isInteger(r) && r >= 0 && r < TOY_N) setRow(r);
    const n = Number(q.get("step"));
    if (q.has("step") && Number.isInteger(n) && n >= 0) setDeep(n);
  }, []);

  const toy = useMemo(() => toyQKV(), []);
  const run = useMemo(() => flashRun(toy.Q, toy.K, toy.V, br, bc, causal, order), [toy, br, bc, causal, order]);
  const ref = useMemo(() => naiveAttention(toy.Q, toy.K, toy.V, causal), [toy, causal]);
  const hbm = useMemo(() => tiledHbmSteps(run.tiles, TOY_N, TOY_D, br, bc, order), [run, br, bc, order]);
  const T = run.tiles.length;
  const last = T + 1; // the extra step that compares with naive attention

  // A deep link sets the step once the run for the linked settings exists.
  useEffect(() => {
    if (deep !== null) { setStep(Math.min(deep, last)); setDeep(null); }
  }, [deep, last]);
  // Changing a setting restarts the walk.
  const restart = (f: () => void) => { setAnim(true); setPlaying(false); f(); setStep(0); };

  useEffect(() => {
    if (!playing) return;
    if (step >= last) { setPlaying(false); return; }
    const id = setTimeout(() => setStep((s) => Math.min(last, s + 1)), reduce ? 1400 : 900);
    return () => clearTimeout(id);
  }, [playing, step, last, reduce]);

  const s = Math.min(step, last);
  const frame = run.frames[Math.min(s, T)];
  const cur = s >= 1 && s <= T ? run.tiles[s - 1] : null;
  const rowBlock = Math.floor(row / br);
  const evs = run.events[row].filter((e) => e.step <= Math.min(s, T));
  const ev = cur ? run.events[row].find((e) => e.step === s) ?? null : null;

  // cumulative HBM counters after s tiles
  const upto = Math.min(s, T);
  const reads = hbm.steps.slice(0, upto).reduce((a, x) => a + x.reads, 0);
  const writes = hbm.init + hbm.steps.slice(0, upto).reduce((a, x) => a + x.writes, 0);
  const nv = naiveHbm(TOY_N, TOY_D);
  const realN = 8192, realD = 128, realB = 128;
  const realNaive = naiveHbm(realN, realD), realTiled = tiledHbm(realN, realD, realB, realB, causal, order);
  const realRatio = (realNaive.reads + realNaive.writes) / (realTiled.reads + realTiled.writes);
  const allTiles = (TOY_N / br) * (TOY_N / bc);
  const diff = maxAbsDiff(run.O, ref.O);

  // ---------- caption ----------
  let say: string;
  if (s === 0) {
    say = fmt(t[causal ? "say.start.causal" : "say.start"], { T, all: allTiles, skip: allTiles - T, order: t[`order.${order}`] });
  } else if (s === last) {
    say = fmt(t["say.done"], { diff: diff.toExponential(1), row, o: vec(run.O[row]), ref: vec(ref.O[row]) });
  } else {
    const tl = cur!;
    const q0 = tl.i * br, q1 = q0 + br - 1, k0 = tl.j * bc, k1 = k0 + bc - 1;
    const head = fmt(t["say.tile"], { s, T, i: tl.i, j: tl.j, q0, q1, k0, k1 });
    let rowPart: string;
    if (!ev) rowPart = fmt(t["say.row.other"], { row, b: rowBlock });
    else if (ev.mOld === -Infinity) rowPart = fmt(t["say.row.first"], { row, m: f3(ev.mNew), l: f3(ev.lNew) });
    else if (ev.mNew > ev.mOld)
      rowPart = fmt(t["say.row.rise"], { row, tmax: f3(Math.max(...ev.s)), mOld: f3(ev.mOld), mNew: f3(ev.mNew), a: f3(ev.alpha), l: f3(ev.lNew) });
    else rowPart = fmt(t["say.row.same"], { row, m: f3(ev.mNew), tmax: f3(Math.max(...ev.s)), l: f3(ev.lNew) });
    const masked = causal && k1 > q0 ? " " + t["say.partmask"] : "";
    const end = order === "fa2" && (s === T || run.tiles[s].i !== tl.i) ? " " + fmt(t["say.blockend"], { i: tl.i }) : "";
    const fa1 = order === "fa1" ? " " + t["say.fa1"] : "";
    say = `${head} ${rowPart}${masked}${end}${fa1}`;
  }

  // ---------- grid ----------
  const cellState = (r: number, c: number) => {
    const i = Math.floor(r / br), j = Math.floor(c / bc);
    if (causal && c > r) return tileMasked(i, j, br, bc, TOY_N) ? "skip" : "mask";
    if (cur && cur.i === i && cur.j === j && s <= T) return "now";
    if (frame.done[i][j]) return "done";
    return "todo";
  };
  const fill: Record<string, string> = {
    now: "var(--accent)", done: "var(--accent-soft)", todo: "var(--surface)", mask: "var(--surface-2)", skip: "url(#ea-hatch)",
  };
  const trans = reduce || !anim ? undefined : { transition: "fill 0.25s ease" };
  const inSram = (r: number, c: number) => cur && s <= T && Math.floor(r / br) === cur.i && Math.floor(c / bc) === cur.j;

  const go = (n: number) => { setAnim(true); setPlaying(false); setStep(Math.max(0, Math.min(last, n))); };
  const seg = <V extends string | number | boolean>(vals: readonly V[], v: V, set: (x: V) => void, label: (x: V) => string, aria: string) => (
    <span className="seg" role="group" aria-label={aria}>
      {vals.map((x) => <button key={String(x)} aria-pressed={x === v} onClick={() => restart(() => set(x))}>{label(x)}</button>)}
    </span>
  );

  const showAcc = (acc: number[], l: number) => (order === "fa1" && l > 0 ? acc.map((x) => x / l) : acc);

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { n: TOY_N, d: TOY_D })}</p>

      <div className="controls">
        <span>{t["br"]}</span>{seg(BLOCKS, br as 2 | 4, (x) => setBr(x), String, t["br_aria"])}
        <span>{t["bc"]}</span>{seg(BLOCKS, bc as 2 | 4, (x) => setBc(x), String, t["bc_aria"])}
        <span>{t["mask"]}</span>{seg([false, true] as const, causal, (x) => setCausal(x), (x) => t[x ? "mask.causal" : "mask.none"], t["mask"])}
      </div>
      <div className="controls">
        <span>{t["order"]}</span>{seg(["fa2", "fa1"] as const, order, (x) => setOrder(x), (x) => t[`order.${x}`], t["order"])}
        <span>{t["row"]}</span>
        <span className="seg" role="group" aria-label={t["row_aria"]}>
          {Array.from({ length: TOY_N }, (_, r) => (
            <button key={r} aria-pressed={r === row} onClick={() => { setAnim(true); setRow(r); }}>{r}</button>
          ))}
        </span>
      </div>

      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
        <span style={{ flex: "none" }}>{t["step"]}</span>
        <strong style={{ width: 56, flex: "none", fontVariantNumeric: "tabular-nums" }}>{s} / {last}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={0} max={last} step={1} value={s}
          onChange={(e) => go(+e.target.value)} aria-label={t["step_aria"]} />
      </label>
      <div className="controls">
        <button className="btn" onClick={() => go(s - 1)} disabled={s === 0}>{t["prev"]}</button>
        <button className="btn" onClick={() => go(s + 1)} disabled={s === last}>{t["next"]}</button>
        <button className="btn" onClick={() => { setAnim(true); if (s >= last) go(0); else setPlaying((p) => !p); }}>{playing ? t["pause"] : t["play"]}</button>
        <button className="btn" onClick={() => go(0)}>{t["reset"]}</button>
      </div>
      <p aria-live="polite" style={{ margin: "6px 0 10px", fontSize: 14, lineHeight: 1.55 }}>{say}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
        <figure style={{ margin: 0, flex: "1 1 260px", minWidth: 0, maxWidth: 340 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["grid.title"]}</figcaption>
          <svg viewBox={`0 0 ${GW} ${GH}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["grid.aria"], { s, T, done: Math.min(s, T) })}>
            <defs>
              <pattern id="ea-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width="5" height="5" fill="var(--surface-2)" />
                <line x1="0" y1="0" x2="0" y2="5" stroke="var(--muted)" strokeWidth="1" opacity="0.6" />
              </pattern>
            </defs>
            {/* block bands */}
            {Array.from({ length: TOY_N / br }, (_, i) => (
              <g key={`qb${i}`}>
                <rect x={2} y={GT + i * br * CELL + 1} width={12} height={br * CELL - 2} rx={3}
                  fill={cur && cur.i === i && s <= T ? "var(--accent)" : "var(--surface-2)"} stroke="var(--border)" style={trans} />
                <text x={8} y={GT + (i + 0.5) * br * CELL + 3} textAnchor="middle" fontSize={8.5}
                  fill={cur && cur.i === i && s <= T ? "var(--surface)" : "var(--muted)"}>Q{i}</text>
              </g>
            ))}
            {Array.from({ length: TOY_N / bc }, (_, j) => (
              <g key={`kb${j}`}>
                <rect x={GL + j * bc * CELL + 1} y={2} width={bc * CELL - 2} height={12} rx={3}
                  fill={cur && cur.j === j && s <= T ? "var(--accent)" : "var(--surface-2)"} stroke="var(--border)" style={trans} />
                <text x={GL + (j + 0.5) * bc * CELL} y={11} textAnchor="middle" fontSize={8.5}
                  fill={cur && cur.j === j && s <= T ? "var(--surface)" : "var(--muted)"}>KV{j}</text>
              </g>
            ))}
            {Array.from({ length: TOY_N }, (_, c) => (
              <text key={`kc${c}`} x={GL + (c + 0.5) * CELL} y={GT - 6} textAnchor="middle" fill="var(--muted)">k{c}</text>
            ))}
            {Array.from({ length: TOY_N }, (_, r) => (
              <text key={`qr${r}`} x={GL - 5} y={GT + (r + 0.5) * CELL + 3.5} textAnchor="end"
                fill={r === row ? "var(--text)" : "var(--muted)"} fontWeight={r === row ? 700 : 400}>q{r}</text>
            ))}
            {/* cells */}
            {Array.from({ length: TOY_N }, (_, r) => Array.from({ length: TOY_N }, (_, c) => {
              const st = cellState(r, c);
              const showNum = r === row && (st === "done" || st === "now");
              return (
                <g key={`${r}-${c}`}>
                  <rect x={GL + c * CELL + 1} y={GT + r * CELL + 1} width={CELL - 2} height={CELL - 2} rx={2}
                    fill={fill[st]} stroke={inSram(r, c) ? "var(--text)" : "var(--border)"} strokeWidth={inSram(r, c) ? 1.2 : 0.6} style={trans}>
                    <title>{`q${r} · k${c}: ${st === "mask" || st === "skip" ? t["cell.masked"] : f3(run.S[r][c])}`}</title>
                  </rect>
                  {showNum && (
                    <text x={GL + (c + 0.5) * CELL} y={GT + (r + 0.5) * CELL + 3.5} textAnchor="middle" fontSize={8.5}
                      fill={st === "now" ? "var(--surface)" : "var(--text)"}>{f2(run.S[r][c])}</text>
                  )}
                </g>
              );
            }))}
            {/* highlighted row outline */}
            <rect x={GL} y={GT + row * CELL} width={TOY_N * CELL} height={CELL} fill="none" stroke="var(--warn)" strokeWidth={1.6} rx={3} />
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 12px", fontSize: 12, color: "var(--muted)", marginTop: 4 }}>
            {(["now", "done", "todo", ...(causal ? ["mask", "skip"] : [])] as string[]).map((k) => (
              <span key={k} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <svg width={12} height={12} aria-hidden="true">
                  <rect width={12} height={12} rx={2} fill={k === "skip" ? "var(--surface-2)" : fill[k]} stroke="var(--border)" />
                  {k === "skip" && <line x1={0} y1={12} x2={12} y2={0} stroke="var(--muted)" />}
                </svg>
                {t[`legend.${k}`]}
              </span>
            ))}
          </div>
        </figure>

        <div style={{ flex: "1 1 280px", minWidth: 0 }}>
          <div className="stat-row">
            <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}>
              <div className="k">{t["stat.tiles"]}</div>
              <div className="v">{Math.min(s, T)} / {T}</div>
              <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.tiles_sub"], { all: allTiles, skip: allTiles - T })}</div>
            </div>
            <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}>
              <div className="k">{t["stat.hbm"]}</div>
              <div className="v">{reads + writes}</div>
              <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.hbm_sub"], { r: reads, w: writes, naive: nv.reads + nv.writes })}</div>
            </div>
            <div className="stat" style={{ flex: "1 1 120px", minWidth: 0 }}>
              <div className="k">{t["stat.sram"]}</div>
              <div className="v">{sramElems(br, bc, TOY_D)}</div>
              <div style={{ fontSize: 12, color: "var(--muted)" }}>{t["stat.sram_sub"]}</div>
            </div>
          </div>
          {s === last && (
            <p style={{ fontSize: 14, margin: "8px 0 0", color: "var(--ok)" }}>{fmt(t["check"], { diff: diff.toExponential(1) })}</p>
          )}
        </div>
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{fmt(t[order === "fa1" ? "trace.title.fa1" : "trace.title"], { row })}</p>
      <div className="table-wrap">
        <table style={{ fontSize: 12.5, borderCollapse: "collapse", width: "100%", fontVariantNumeric: "tabular-nums" }}>
          <thead><tr>
            <th style={{ textAlign: "left" }}>{t["trace.step"]}</th>
            <th style={{ textAlign: "right" }}>{t["trace.tmax"]}</th>
            <th style={{ textAlign: "right" }}>m</th>
            <th style={{ textAlign: "right" }}>{t["trace.alpha"]}</th>
            <th style={{ textAlign: "right" }}>ℓ</th>
            <th style={{ textAlign: "left" }}>{order === "fa1" ? "O" : "Õ"}</th>
          </tr></thead>
          <tbody>
            <tr style={{ color: "var(--muted)" }}><td>0</td><td style={{ textAlign: "right" }}>—</td><td style={{ textAlign: "right" }}>−∞</td>
              <td style={{ textAlign: "right" }}>—</td><td style={{ textAlign: "right" }}>0</td><td>[0, 0, 0, 0]</td></tr>
            {evs.map((e) => (
              <tr key={e.step} style={{ background: e.step === s ? "var(--accent-soft)" : undefined }}>
                <td style={{ whiteSpace: "nowrap" }}>{e.step} <span style={{ color: "var(--muted)" }}>(k{e.keys[0]}–{e.keys[e.keys.length - 1]})</span></td>
                <td style={{ textAlign: "right" }}>{f3(Math.max(...e.s))}</td>
                <td style={{ textAlign: "right", fontWeight: e.mNew > e.mOld && e.mOld !== -Infinity ? 700 : 400 }}>{f3(e.mNew)}</td>
                <td style={{ textAlign: "right", color: e.alpha < 1 && e.mOld !== -Infinity ? "var(--warn)" : undefined }}>
                  {e.mOld === -Infinity ? "—" : f3(e.alpha)}</td>
                <td style={{ textAlign: "right" }}>{f3(e.lNew)}</td>
                <td style={{ whiteSpace: "nowrap" }}>{vec(showAcc(e.accNew, e.lNew))}</td>
              </tr>
            ))}
            {s === last && (
              <tr style={{ background: "var(--accent-soft)" }}>
                <td colSpan={5}>{t["trace.final"]}</td><td style={{ whiteSpace: "nowrap" }}>{vec(run.O[row])}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 10px" }}>{t[order === "fa1" ? "trace.note.fa1" : "trace.note"]}</p>

      <p style={{ fontSize: 13, margin: "12px 0 0" }}>
        {fmt(t["real"], {
          N: String(realN), d: realD, b: realB, naive: big(realNaive.reads + realNaive.writes),
          tiled: big(realTiled.reads + realTiled.writes), ratio: realRatio.toFixed(1), order: t[`order.${order}`],
          mask: t[causal ? "mask.causal" : "mask.none"],
        })}
      </p>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}
