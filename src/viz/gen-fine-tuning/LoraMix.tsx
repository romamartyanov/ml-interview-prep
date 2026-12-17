import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { cellStyle } from "../shared/Heatmap";
import { mix, scale, toyLoras, type Mat } from "./logic";

const N = 8;

/** t = strings from src/i18n/viz/gen-fine-tuning.yaml under "mix." */
export default function LoraMix({ t }: { t: Record<string, string> }) {
  const [s1, setS1] = useState(1);
  const [s2, setS2] = useState(0.8);
  const [overlap, setOverlap] = useState(false);

  const toy = useMemo(() => toyLoras(N, overlap), [overlap]);
  const res = useMemo(() => mix(toy.W, toy.subject, toy.style, s1, s2, toy.probe), [toy, s1, s2]);
  // one colour scale for all three maps: the largest entry at strength 1 (stronger settings saturate)
  const maxAbs = useMemo(() => {
    const full = mix(toy.W, toy.subject, toy.style, 1, 1, toy.probe);
    return Math.max(...full.update.flat().map(Math.abs));
  }, [toy]);

  const slider = (name: string, v: number, set: (x: number) => void) => (
    <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 200px", minWidth: 0 }}>
      <span>{name}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{v.toFixed(1)}</strong></span>
      <input style={{ width: "100%" }} type="range" min={0} max={1.5} step={0.1} value={v} onChange={(e) => set(+e.target.value)} aria-label={name} />
    </label>
  );

  const bleedPct = Number.isFinite(res.bleed) ? `${Math.round(res.bleed * 100)}%` : "∞";
  const say = s1 === 0 && s2 === 0 ? t["say.base"] : !overlap ? t["say.clean"] : res.bleed >= 0.3 ? t["say.bleed_high"] : t["say.bleed"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        {slider(t["s1"], s1, setS1)}
        {slider(t["s2"], s2, setS2)}
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["overlap_aria"]}>
          <button aria-pressed={!overlap} onClick={() => setOverlap(false)}>{t["disjoint"]}</button>
          <button aria-pressed={overlap} onClick={() => setOverlap(true)}>{t["overlap"]}</button>
        </span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 14, justifyContent: "center", margin: "6px 0 10px" }}>
        <Grid m={scale(res.d1, s1)} max={maxAbs} title={fmt(t["map.subject"], { s: s1.toFixed(1) })} />
        <Grid m={scale(res.d2, s2)} max={maxAbs} title={fmt(t["map.style"], { s: s2.toFixed(1) })} />
        <Grid m={res.update} max={maxAbs} title={t["map.sum"]} />
      </div>
      <p className="viz-sub" style={{ margin: "0 0 10px", textAlign: "center" }}>{t["map.legend"]}</p>

      <div className="stat-row">
        <Stat k={t["stat.rank"]} v={String(res.rank)} />
        <Stat k={t["stat.bleed"]} v={bleedPct} accent={overlap && res.bleed > 0} />
      </div>
      <p style={{ fontSize: 14, margin: "10px 0 0" }} aria-live="polite">{say}</p>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Grid({ m, max, title }: { m: Mat; max: number; title: string }) {
  const cell = 19;
  return (
    <figure style={{ margin: 0 }}>
      <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4, textAlign: "center" }}>{title}</figcaption>
      <div style={{ display: "grid", gridTemplateColumns: `repeat(${m[0].length}, ${cell}px)`, gap: 2 }} role="img" aria-label={title}>
        {m.flat().map((v, i) => (
          <div key={i} title={v.toFixed(3)} style={{ ...cellStyle(v, max, "diverging"), height: cell, borderRadius: 3, boxShadow: "inset 0 0 0 1px var(--border)", transition: "background .25s" }} />
        ))}
      </div>
    </figure>
  );
}

function Stat({ k, v, accent }: { k: string; v: string; accent?: boolean }) {
  return (
    <div className="stat"><div className="k">{k}</div>
      <div className="v" style={{ color: accent ? "var(--accent)" : undefined }}>{v}</div>
    </div>
  );
}
