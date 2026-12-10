import { motion } from "motion/react";
import { useMemo, useState } from "react";
import { scalingExperiment } from "./logic";

const DKS = [4, 16, 64, 256, 1024];

function Bars({ p, title, accent, axis }: { p: number[]; title: string; accent: string; axis: string }) {
  const W = 260, H = 120, bw = W / p.length;
  return (
    <figure style={{ margin: 0 }}>
      <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4 }}>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H + 16}`} width={W} height={H + 16} style={{ maxWidth: "100%" }} role="img" aria-label={title}>
        <line x1={0} x2={W} y1={H} y2={H} stroke="var(--border)" />
        {p.map((v, i) => (
          <motion.rect key={i} x={i * bw + 2} width={bw - 4} rx={2} fill={accent}
            animate={{ y: H - v * H, height: Math.max(v * H, 0.5) }} transition={{ type: "spring", stiffness: 180, damping: 22 }} />
        ))}
        <text x={0} y={H + 13} fontSize={10.5} fill="var(--muted)">{axis}</text>
      </svg>
    </figure>
  );
}

/** t = strings from src/i18n/viz.yaml under "scaling." */
export default function ScalingViz({ t }: { t: Record<string, string> }) {
  const [i, setI] = useState(3);
  const [seed, setSeed] = useState(3);
  const dk = DKS[i];
  const e = useMemo(() => scalingExperiment(dk, 12, seed), [dk, seed]);
  const pct = (x: number) => `${Math.round((x / e.maxEntropy) * 100)}%`;
  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {t["dk"]} <strong style={{ minWidth: 38, fontVariantNumeric: "tabular-nums" }}>{dk}</strong>
          <input type="range" min={0} max={DKS.length - 1} step={1} value={i} onChange={(ev) => setI(+ev.target.value)} aria-label="d_k" />
        </label>
        <button className="btn" onClick={() => setSeed(seed + 1)}>{t["resample"]}</button>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 24 }}>
        <Bars p={e.raw} title={t["raw"]} accent="var(--pos)" axis={t["axis"]} />
        <Bars p={e.scaled} title={t["scaled"]} accent="var(--accent)" axis={t["axis"]} />
      </div>
      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.std"]}</div><div className="v">{e.logitStd.toFixed(1)} → {e.scaledStd.toFixed(2)}</div></div>
        <div className="stat"><div className="k">{t["stat.entropy"]}</div><div className="v">{pct(e.entropyRaw)} → {pct(e.entropyScaled)}</div></div>
        <div className="stat"><div className="k">{t["stat.grad"]}</div><div className="v">{e.gradRaw.toExponential(1)} → {e.gradScaled.toFixed(3)}</div></div>
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t["note"]}</p>
    </div>
  );
}
