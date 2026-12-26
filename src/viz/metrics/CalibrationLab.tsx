import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { accuracyAt, brier, fitTemperature, logLoss, makeSet, reliability, rocAuc, withTemperature } from "./logic";

const VAL = makeSet(11, 2000);
const TEST = makeSet(12, 2000);
const BINS = [5, 10, 20, 50];
const W = 320, ml = 34, mr = 10, mt = 10, PH = 200, HH = 36, H = mt + PH + 26 + HH + 16;
const PW = W - ml - mr;

function raw() {
  const p = withTemperature(TEST.logit, 1);
  return { p, brier: brier(TEST.y, p), ll: logLoss(TEST.y, p) };
}
const RAW = raw();

/** t = strings from src/i18n/viz/metrics.yaml under "cal." */
export default function CalibrationLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const tr = reduce ? undefined : "y .25s ease, height .25s ease";
  const [T, setT] = useState(1);
  const [nBins, setNBins] = useState(10);
  const fitted = useMemo(() => fitTemperature(VAL.logit, VAL.y), []);

  const p = useMemo(() => withTemperature(TEST.logit, T), [T]);
  const rel = useMemo(() => reliability(TEST.y, p, nBins), [p, nBins]);
  const rawEce = useMemo(() => reliability(TEST.y, RAW.p, nBins).ece, [nBins]);
  const b = brier(TEST.y, p), ll = logLoss(TEST.y, p);
  const acc = accuracyAt(TEST.y, p), auc = useMemo(() => rocAuc(TEST.y, p), [p]);

  const sx = (v: number) => ml + v * PW, sy = (v: number) => mt + (1 - v) * PH;
  const maxCount = Math.max(...rel.bins.map((x) => x.count), 1);
  const hy = mt + PH + 26;

  const stat = (k: string, v: string, was: string) => (
    <div className="stat" style={{ flex: "1 1 110px" }}><div className="k">{t[`stat.${k}`]}</div><div className="v">{v}</div>
      <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["at_t1"], { v: was })}</div></div>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "8px 0", minWidth: 0 }}>
        <span style={{ flex: "none" }}>{t["temperature"]}</span>
        <strong style={{ width: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{T.toFixed(2)}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={0.5} max={5} step={0.01} value={T}
          onChange={(e) => setT(+e.target.value)} aria-label={t["temperature_aria"]} />
      </label>
      <div className="controls">
        <button className="btn primary" onClick={() => setT(fitted)}>{fmt(t["fit"], { T: fitted.toFixed(2) })}</button>
        <button className="btn" onClick={() => setT(1)}>{t["reset"]}</button>
        <span>{t["bins"]}</span>
        <span className="seg" role="group" aria-label={t["bins_aria"]}>
          {BINS.map((n) => <button key={n} aria-pressed={n === nBins} onClick={() => setNBins(n)}>{n}</button>)}
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxWidth: 480, fontSize: 10 }} role="img"
        aria-label={fmt(t["chart_aria"], { ece: rel.ece.toFixed(3), bins: nBins })}>
        <rect x={ml} y={mt} width={PW} height={PH} fill="none" stroke="var(--border)" />
        {[0.25, 0.5, 0.75].map((v) => (
          <g key={v}>
            <line x1={ml} x2={ml + PW} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray="2 4" />
            <text x={ml - 4} y={sy(v) + 3} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        {rel.bins.map((x, i) => x.count > 0 && (
          <g key={i}>
            <rect x={sx(x.lo) + 0.5} width={Math.max(0.5, sx(x.hi) - sx(x.lo) - 1)} y={sy(x.fracPos)} height={PH - (sy(x.fracPos) - mt)}
              fill="var(--accent-soft)" stroke="var(--accent)" strokeWidth={0.8} style={{ transition: tr }} />
            <line x1={sx(x.lo) + 1} x2={sx(x.hi) - 1} y1={sy(x.meanP)} y2={sy(x.meanP)} stroke="var(--pos)" strokeWidth={2.2} />
          </g>
        ))}
        <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="var(--muted)" strokeDasharray="4 3" />
        <text x={sx(0.03)} y={sy(0.93)} fill="var(--muted)">{t["diag"]}</text>
        <text x={ml} y={mt + PH + 12} fill="var(--muted)">0</text>
        <text x={ml + PW} y={mt + PH + 12} textAnchor="end" fill="var(--muted)">1</text>
        <text x={ml + PW / 2} y={mt + PH + 12} textAnchor="middle" fill="var(--muted)">{t["x"]}</text>
        <text x={9} y={mt + PH / 2} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 9 ${mt + PH / 2})`}>{t["y"]}</text>
        {rel.bins.map((x, i) => x.count > 0 && (
          <rect key={`h${i}`} x={sx(x.lo) + 0.5} width={Math.max(0.5, sx(x.hi) - sx(x.lo) - 1)} y={hy + HH - (x.count / maxCount) * HH}
            height={(x.count / maxCount) * HH} fill="var(--muted)" opacity={0.45} />
        ))}
        <line x1={ml} x2={ml + PW} y1={hy + HH} y2={hy + HH} stroke="var(--border)" />
        <text x={ml + PW} y={hy + HH + 12} textAnchor="end" fill="var(--muted)">{t["hist"]}</text>
      </svg>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 13, color: "var(--muted)", margin: "4px 0 10px" }}>
        <span><span style={{ display: "inline-block", width: 12, height: 10, background: "var(--accent-soft)", border: "1px solid var(--accent)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.bar"]}</span>
        <span><span style={{ display: "inline-block", width: 14, height: 3, background: "var(--pos)", verticalAlign: "middle", marginRight: 6 }} />{t["legend.tick"]}</span>
      </div>

      <div className="stat-row">
        {stat("ece", rel.ece.toFixed(3), rawEce.toFixed(3))}
        {stat("brier", b.toFixed(3), RAW.brier.toFixed(3))}
        {stat("ll", ll.toFixed(3), RAW.ll.toFixed(3))}
        {stat("acc", `${(acc * 100).toFixed(1)}%`, `${(acc * 100).toFixed(1)}%`)}
        {stat("auc", auc.toFixed(3), auc.toFixed(3))}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
