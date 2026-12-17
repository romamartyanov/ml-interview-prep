import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { DECAYS, schedule, toyLrMax, toyRun, type Decay, type Sched } from "./logic";

const PEAKS = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 8e-3];
const TOTALS = [1000, 5000, 20000];
const W = 360, ml = 44, mr = 10, PH = 120, GAP = 40, mt = 18;
const H = mt + 2 * PH + GAP + 22;
const PW = W - ml - mr;
const LOG_LO = -5, LOG_HI = 3; // loss axis: 1e-5 … 1e3

const e1 = (v: number) => (v === 0 ? "0" : v.toExponential(1).replace("e-", "e−"));

/** t = strings from src/i18n/viz/optimizers.yaml under "sched." */
export default function LrSchedule({ t }: { t: Record<string, string> }) {
  const [decay, setDecay] = useState<Decay>("cosine");
  const [pi, setPi] = useState(7); // 3e-3
  const [wp, setWp] = useState(2); // warmup, % of total
  const [ti, setTi] = useState(0);
  const [minR, setMinR] = useState(0.1);
  const [cur, setCur] = useState(0.5); // cursor, fraction of total

  const total = TOTALS[ti], peak = PEAKS[pi];
  const warmup = Math.round((wp / 100) * total);
  const sched: Sched = { peak, warmup, total, decay, minRatio: minR };
  const cursor = Math.round(cur * total);

  // ?step=N puts the cursor at step N
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    if (q.has("step")) setCur(Math.min(1, Math.max(0, Number(q.get("step")) / TOTALS[0])));
  }, []);

  const lr = useMemo(() => schedule(sched), [peak, warmup, total, decay, minR]); // eslint-disable-line react-hooks/exhaustive-deps
  const toyWarm = useMemo(() => toyRun(lr), [lr]);
  const toyCold = useMemo(() => toyRun(schedule({ ...sched, warmup: 0 })), [peak, total, decay, minR]); // eslint-disable-line react-hooks/exhaustive-deps

  const sx = (k: number) => ml + (k / total) * PW;
  const y1 = (v: number) => mt + PH - (v / (peak * 1.08)) * PH;
  const y0b = mt + PH + GAP;
  const y2 = (loss: number) => {
    const l = Math.min(LOG_HI, Math.max(LOG_LO, Math.log10(Math.max(loss, 1e-300))));
    return y0b + PH - ((l - LOG_LO) / (LOG_HI - LOG_LO)) * PH;
  };
  // thin the polylines to at most ~600 points
  const every = Math.max(1, Math.floor(total / 600));
  const line = (vals: number[], y: (v: number) => number) =>
    vals.map((v, k) => (k % every === 0 || k === vals.length - 1 ? `${k ? "L" : "M"}${sx(k).toFixed(1)},${y(v).toFixed(1)}` : "")).join("");

  const toyStatus = (r: ReturnType<typeof toyRun>) =>
    r.divergedAt !== null ? { text: fmt(t["toy.div"], { n: r.divergedAt }), color: "var(--bad)" } : { text: t["toy.ok"], color: "var(--ok)" };
  const sw = toyStatus(toyWarm), sc = toyStatus(toyCold);
  const lossTicks = [-4, -2, 0, 2];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <div className="seg" role="group" aria-label={t["decay_aria"]}>
          {DECAYS.map((d) => <button key={d} aria-pressed={d === decay} onClick={() => setDecay(d)}>{t[`decay.${d}`]}</button>)}
        </div>
        <div className="seg" role="group" aria-label={t["min_aria"]}>
          {[0, 0.1].map((r) => <button key={r} aria-pressed={r === minR} onClick={() => setMinR(r)}>{fmt(t["min"], { p: r * 100 })}</button>)}
        </div>
      </div>
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          {t["peak"]} <strong style={{ minWidth: 52, fontVariantNumeric: "tabular-nums" }}>{e1(peak)}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={PEAKS.length - 1} step={1} value={pi} onChange={(e) => setPi(+e.target.value)} aria-label={t["peak_aria"]} />
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          {t["warmup"]} <strong style={{ minWidth: 70, fontVariantNumeric: "tabular-nums" }}>{fmt(t["warmup_v"], { p: wp, n: warmup })}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={20} step={1} value={wp} onChange={(e) => setWp(+e.target.value)} aria-label={t["warmup_aria"]} />
        </label>
      </div>
      <div className="controls">
        <div className="seg" role="group" aria-label={t["total_aria"]}>
          {TOTALS.map((n, i) => <button key={n} aria-pressed={i === ti} onClick={() => setTi(i)}>{fmt(t["total"], { n })}</button>)}
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 200px" }}>
          <span style={{ whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{fmt(t["cursor"], { i: cursor })}</span>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={0} max={1000} step={1} value={Math.round(cur * 1000)} onChange={(e) => setCur(+e.target.value / 1000)} aria-label={t["cursor_aria"]} />
        </label>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 620, fontSize: 11.5 }} role="img" aria-label={t["chart_aria"]}>
        {/* LR panel */}
        <text x={ml} y={mt - 6} fill="var(--text)" fontWeight={600}>{t["p1"]}</text>
        {warmup > 0 && <rect x={sx(0)} y={mt} width={sx(warmup) - sx(0)} height={PH} fill="var(--accent-soft)" />}
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={ml} x2={W - mr} y1={y1(peak * f)} y2={y1(peak * f)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={y1(peak * f) + 4} textAnchor="end" fill="var(--muted)">{e1(peak * f)}</text>
          </g>
        ))}
        <path d={line(lr, y1)} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        {/* toy loss panel */}
        <text x={ml} y={y0b - 6} fill="var(--text)" fontWeight={600}>{t["p2"]}</text>
        {lossTicks.map((l) => (
          <g key={l}>
            <line x1={ml} x2={W - mr} y1={y2(10 ** l)} y2={y2(10 ** l)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={y2(10 ** l) + 4} textAnchor="end" fill="var(--muted)">{`1e${l}`.replace("e-", "e−")}</text>
          </g>
        ))}
        <path d={line(toyCold.loss, y2)} fill="none" stroke="var(--pos)" strokeWidth={2} strokeDasharray="5 3" />
        <path d={line(toyWarm.loss, y2)} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
        {toyCold.divergedAt !== null && <text x={sx(toyCold.divergedAt) + 2} y={y0b + 12} fill="var(--pos)" fontSize={15} fontWeight={700}>✕</text>}
        {toyWarm.divergedAt !== null && <text x={sx(toyWarm.divergedAt) + 2} y={y0b + 26} fill="var(--accent)" fontSize={15} fontWeight={700}>✕</text>}
        {/* cursor */}
        <line x1={sx(cursor)} x2={sx(cursor)} y1={mt} y2={y0b + PH} stroke="var(--text)" opacity={0.35} />
        <circle cx={sx(cursor)} cy={y1(lr[cursor])} r={3.5} fill="var(--accent)" />
        <text x={ml} y={H - 4} fill="var(--muted)">{t["x.first"]}</text>
        <text x={W - mr} y={H - 4} textAnchor="end" fill="var(--muted)">{fmt(t["x.last"], { n: total })}</text>
      </svg>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 18, height: 3, background: "var(--accent)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.warm"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 0, borderTop: "2px dashed var(--pos)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.cold"]}</span>
        {warmup > 0 && <span><span style={{ display: "inline-block", width: 12, height: 10, background: "var(--accent-soft)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.wu"]}</span>}
      </div>

      <div className="stat-row">
        <div className="stat"><div className="k">{fmt(t["stat.lr"], { i: cursor })}</div><div className="v">{e1(lr[cursor])}</div></div>
        <div className="stat"><div className="k">{t["stat.end"]}</div><div className="v">{e1(lr[total])}</div></div>
        <div className="stat"><div className="k">{t["stat.warm"]}</div><div className="v" style={{ color: sw.color, fontSize: 15 }}>{sw.text}</div></div>
        <div className="stat"><div className="k">{t["stat.cold"]}</div><div className="v" style={{ color: sc.color, fontSize: 15 }}>{sc.text}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>
        {t[`note.${decay}`]}{" "}
        {fmt(t["toy.note"], { max: e1(toyLrMax) })}{" "}
        {warmup === 0 ? t["toy.nowu"] : peak > toyLrMax ? t["toy.too_big"] : toyWarm.divergedAt !== null ? t["toy.longer"] : toyCold.divergedAt !== null && toyWarm.divergedAt === null ? t["toy.saved"] : t["toy.both"]}
      </p>
    </div>
  );
}
