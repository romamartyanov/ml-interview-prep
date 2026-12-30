import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { Heatmap } from "../shared/Heatmap";
import { clipLoss, cosineMatrix, hardestNegative, softmaxCols, softmaxRows, TOY } from "./logic";

type Dir = "i2t" | "t2i";
const N = TOY.img.length;
const TAU = { min: 0.01, max: 1, init: 0.07 };
const PRESETS = [0.01, 0.07, 1] as const;
const IMG = Array.from({ length: N }, (_, k) => `I${k + 1}`);
const TXT = Array.from({ length: N }, (_, k) => `T${k + 1}`);
const sig2 = (x: number) => Number(x.toPrecision(2));
const f2 = (x: number) => x.toFixed(2);

/** t = strings from src/i18n/viz/contrastive-clip.yaml under "clip." */
export default function ClipSimilarity({ t }: { t: Record<string, string> }) {
  const [tau, setTau] = useState<number>(TAU.init);
  const [dir, setDir] = useState<Dir>("i2t");
  const [sel, setSel] = useState(1); // puppy photo / "a photo of a puppy": the close pair

  const sim = useMemo(() => cosineMatrix(TOY.img, TOY.txt), []);
  const P = useMemo(() => (dir === "i2t" ? softmaxRows(sim, tau) : softmaxCols(sim, tau)), [sim, tau, dir]);
  const loss = useMemo(() => clipLoss(sim, tau), [sim, tau]);

  const imgLabel = (k: number) => `${IMG[k]} ${t[`img.${k}`]}`;
  const txtLabel = (k: number) => `${TXT[k]} “${t[`txt.${k}`]}”`;
  // The selected anchor's probabilities (a row for image→text, a column for text→image).
  const probs = dir === "i2t" ? P[sel] : P.map((r) => r[sel]);
  const sims = dir === "i2t" ? sim[sel] : sim.map((r) => r[sel]);
  const hn = hardestNegative(probs, sel);
  const anchor = dir === "i2t" ? imgLabel(sel) : txtLabel(sel);
  const neg = dir === "i2t" ? txtLabel(hn.index) : imgLabel(hn.index);
  const pct = hn.share >= 0.995 ? "> 99" : String(Math.round(hn.share * 100));
  const regime = tau < 0.04 ? "low" : tau <= 0.3 ? "mid" : "high";

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 240px", minWidth: 0 }}>
          τ = <strong style={{ minWidth: 40, fontVariantNumeric: "tabular-nums" }}>{sig2(tau)}</strong>
          <input style={{ flex: 1, minWidth: 0 }} type="range" min={Math.log10(TAU.min)} max={Math.log10(TAU.max)} step={0.01}
            value={Math.log10(tau)} onChange={(e) => setTau(sig2(10 ** +e.target.value))} aria-label={t["tau_aria"]} />
        </label>
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {PRESETS.map((p) => (
            <button key={p} aria-pressed={tau === p} onClick={() => setTau(p)}>{p === TAU.init ? fmt(t["preset.init"], { tau: p }) : p}</button>
          ))}
        </span>
      </div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["dir_aria"]}>
          <button aria-pressed={dir === "i2t"} onClick={() => setDir("i2t")}>{t["dir.i2t"]}</button>
          <button aria-pressed={dir === "t2i"} onClick={() => setDir("t2i")}>{t["dir.t2i"]}</button>
        </span>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "16px 28px", alignItems: "flex-start" }}>
        <Heatmap m={sim} rowLabels={IMG} colLabels={TXT} scheme="diverging" cell={44} digits={2} title={t["sim_title"]}
          highlightRow={dir === "i2t" ? sel : undefined} highlightCol={dir === "t2i" ? sel : undefined} />
        <Heatmap m={P} rowLabels={IMG} colLabels={TXT} scheme="weights" cell={44} digits={2} animKey={dir}
          title={t[`prob_title.${dir}`]}
          highlightRow={dir === "i2t" ? sel : undefined} highlightCol={dir === "t2i" ? sel : undefined}
          onCell={(i, j) => setSel(dir === "i2t" ? i : j)} />
        <ul style={{ margin: 0, padding: 0, listStyle: "none", fontSize: 13, lineHeight: 1.55, color: "var(--muted)", minWidth: 0, flex: "1 1 200px" }}>
          {IMG.map((_, k) => <li key={`i${k}`}>{imgLabel(k)}</li>)}
          {TXT.map((_, k) => <li key={`t${k}`}>{txtLabel(k)}</li>)}
          <li style={{ marginTop: 4 }}>{t["legend.diag"]}</li>
        </ul>
      </div>

      <p style={{ fontSize: 13.5, margin: "10px 0", overflowWrap: "anywhere" }}>
        {fmt(t["detail"], {
          anchor, p: f2(probs[sel]), ce: f2(-Math.log(probs[sel])), neg,
          cneg: f2(sims[hn.index]), cpos: f2(sims[sel]), gap: f2((sims[sel] - sims[hn.index]) / tau),
        })}
      </p>
      <p className="viz-sub" style={{ margin: "0 0 10px" }}>{t["click_hint"]}</p>

      <div className="stat-row">
        <div className="stat"><div className="k">{t["stat.i2t"]}</div><div className="v">{loss.i2t.toFixed(3)}</div></div>
        <div className="stat"><div className="k">{t["stat.t2i"]}</div><div className="v">{loss.t2i.toFixed(3)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.sym"], { lnN: Math.log(N).toFixed(2) })}</div><div className="v">{loss.sym.toFixed(3)}</div></div>
        <div className="stat"><div className="k">{t["stat.scale"]}</div><div className="v">{(1 / tau).toFixed(1)}</div></div>
        <div className="stat"><div className="k">{t["stat.acc"]}</div><div className="v">{Math.round(loss.accI2t * N)}/{N} · {Math.round(loss.accT2i * N)}/{N}</div></div>
      </div>

      <p className="viz-sub" style={{ marginTop: 10 }} aria-live="polite">{fmt(t[`caption.${regime}`], { share: pct, anchor, neg, scale: (1 / tau).toFixed(0), lnN: Math.log(N).toFixed(2) })}</p>
      <p className="viz-sub" style={{ marginTop: 6 }}>{t["note"]}</p>
    </div>
  );
}
