import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  type Kind, type Pt, accuracy, contour, features, fitLogReg, fitSvm, knnShare, makeDataset, sigmoid, supportVectors, svmScore,
} from "./logic";

type Model = "logreg" | "linsvm" | "rbfsvm" | "knn";
const KINDS: Kind[] = ["blobs", "xor", "circles"];
const MODELS: Model[] = ["logreg", "linsvm", "rbfsvm", "knn"];
const CS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100];
const GAMMAS = [0.1, 0.3, 1, 3, 10, 30, 100];
const N_TRAIN = 100, N_TEST = 400;
const LO = -2, HI = 2, NG = 41;
const S = 320, pad = 4, P = S - 2 * pad;
const GX = Array.from({ length: NG }, (_, i) => LO + ((HI - LO) * i) / (NG - 1));

type Fitted = {
  /** signed score: > 0 means class 1. For drawing, `level` holds the 0-boundary and `margins` the ±1 lines. */
  score: (x: number, y: number) => number;
  /** 0…1 strength used for shading */
  strength: (s: number) => number;
  sv: number[];
  margins: boolean;
};

/** t = strings from src/i18n/viz/classic-ml.yaml under "db." */
export default function DecisionBoundary({ t }: { t: Record<string, string> }) {
  const [kind, setKind] = useState<Kind>("blobs");
  const [model, setModel] = useState<Model>("logreg");
  const [quad, setQuad] = useState(false);
  const [ci, setCi] = useState(4);
  const [gi, setGi] = useState(2);
  const [k, setK] = useState(5);

  // ?model=rbfsvm&data=circles deep-links a state, e.g. for screenshots.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const m = q.get("model"), d = q.get("data");
    if (m && (MODELS as string[]).includes(m)) setModel(m as Model);
    if (d && (KINDS as string[]).includes(d)) setKind(d as Kind);
  }, []);

  const train = useMemo(() => makeDataset(kind, 101, N_TRAIN), [kind]);
  const test = useMemo(() => makeDataset(kind, 202, N_TEST), [kind]);

  const fit: Fitted = useMemo(() => {
    if (model === "logreg") {
      const m = fitLogReg(train.map((p) => features(p, quad)), train.map((p) => p.c));
      const z = (x: number, y: number) => features({ x, y }, quad).reduce((s, v, i) => s + v * m.w[i], m.b);
      return { score: z, strength: (s) => Math.abs(sigmoid(s) - 0.5) * 2, sv: [], margins: false };
    }
    if (model === "knn") {
      return { score: (x, y) => knnShare(train, k, x, y) - 0.5, strength: (s) => Math.abs(s) * 2, sv: [], margins: false };
    }
    const kern = model === "linsvm" ? ({ type: "linear" } as const) : ({ type: "rbf", gamma: GAMMAS[gi] } as const);
    const m = fitSvm(train.map((p) => [p.x, p.y]), train.map((p) => (p.c ? 1 : -1)), CS[ci], kern);
    return { score: (x, y) => svmScore(m, [x, y]), strength: (s) => Math.min(1, Math.abs(s) / 1.5), sv: supportVectors(m), margins: true };
  }, [model, train, quad, k, ci, gi]);

  const grid = useMemo(() => GX.map((y) => GX.map((x) => fit.score(x, y))), [fit]);
  const lines = useMemo(() => ({
    zero: contour(grid, GX, GX, 0),
    plus: fit.margins ? contour(grid, GX, GX, 1) : [],
    minus: fit.margins ? contour(grid, GX, GX, -1) : [],
  }), [grid, fit]);

  const sc = (p: Pt) => fit.score(p.x, p.y);
  const trainAcc = accuracy(train, sc, 0);
  const testAcc = accuracy(test, sc, 0);
  const wrong = new Set(train.flatMap((p, i) => ((sc(p) >= 0 ? 1 : 0) !== p.c ? [i] : [])));

  const px = (x: number) => pad + ((x - LO) / (HI - LO)) * P;
  const py = (y: number) => pad + ((HI - y) / (HI - LO)) * P;
  const cell = P / (NG - 1);

  const seg = (segs: [number, number, number, number][], color: string, w: number, dash?: string, key = "") =>
    segs.map((s, i) => <line key={key + i} x1={px(s[0])} y1={py(s[1])} x2={px(s[2])} y2={py(s[3])} stroke={color} strokeWidth={w} strokeDasharray={dash} strokeLinecap="round" />);

  const slider = (label: string, aria: string, shown: string, v: number, set: (n: number) => void, min: number, max: number, step = 1) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
      <span style={{ flex: "none", minWidth: 92 }}>{label}</span>
      <strong style={{ width: 44, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={min} max={max} step={step} value={v}
        onChange={(e) => set(+e.target.value)} aria-label={aria} />
    </label>
  );
  const stat = (key: string, v: string) => (
    <div className="stat" style={{ flex: "1 1 100px" }}><div className="k">{t[`stat.${key}`]}</div><div className="v">{v}</div></div>
  );
  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { n: N_TRAIN, m: N_TEST })}</p>

      <div className="controls">
        <span>{t["data"]}</span>
        <span className="seg" role="group" aria-label={t["data_aria"]}>
          {KINDS.map((x) => <button key={x} aria-pressed={x === kind} onClick={() => setKind(x)}>{t[`kind.${x}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        <span>{t["model"]}</span>
        <span className="seg" role="group" aria-label={t["model_aria"]}>
          {MODELS.map((x) => <button key={x} aria-pressed={x === model} onClick={() => setModel(x)}>{t[`m.${x}`]}</button>)}
        </span>
      </div>
      {model === "logreg" && (
        <label className="controls" style={{ gap: 8 }}>
          <input type="checkbox" checked={quad} onChange={(e) => setQuad(e.target.checked)} />
          <span>{t["quad"]}</span>
        </label>
      )}
      {(model === "linsvm" || model === "rbfsvm") && slider(t["C"], t["C_aria"], String(CS[ci]), ci, setCi, 0, CS.length - 1)}
      {model === "rbfsvm" && slider(t["gamma"], t["gamma_aria"], String(GAMMAS[gi]), gi, setGi, 0, GAMMAS.length - 1)}
      {model === "knn" && slider(t["k"], t["k_aria"], String(k), k, setK, 1, 51, 2)}

      <svg viewBox={`0 0 ${S} ${S}`} width="100%" role="img" style={{ display: "block", maxWidth: 460, margin: "6px 0" }}
        aria-label={fmt(t["chart_aria"], { model: t[`m.${model}`], data: t[`kind.${kind}`], train: pct(trainAcc), test: pct(testAcc) })}>
        <rect x={pad} y={pad} width={P} height={P} fill="var(--surface)" stroke="var(--border)" />
        {grid.map((row, j) => row.map((s, i) => (
          <rect key={`${i}-${j}`} x={px(GX[i]) - cell / 2} y={py(GX[j]) - cell / 2} width={cell + 0.6} height={cell + 0.6}
            style={{ fill: `color-mix(in oklab, ${s >= 0 ? "var(--pos)" : "var(--neg)"} ${Math.round(6 + 30 * fit.strength(s))}%, var(--surface))` }} />
        )))}
        {seg(lines.plus, "var(--text)", 1, "3 3", "p")}
        {seg(lines.minus, "var(--text)", 1, "3 3", "m")}
        {seg(lines.zero, "var(--text)", 2, undefined, "z")}
        {train.map((p, i) => {
          const x = px(p.x), y = py(p.y);
          return (
            <g key={i}>
              {fit.sv.includes(i) && <circle cx={x} cy={y} r={6.5} fill="none" stroke="var(--text)" strokeWidth={1.1} />}
              {p.c ? <circle cx={x} cy={y} r={3.6} fill="var(--pos)" stroke="var(--surface)" strokeWidth={1} />
                : <rect x={x - 3.3} y={y - 3.3} width={6.6} height={6.6} fill="var(--neg)" stroke="var(--surface)" strokeWidth={1} />}
              {wrong.has(i) && <path d={`M${x - 4},${y - 4}L${x + 4},${y + 4}M${x - 4},${y + 4}L${x + 4},${y - 4}`} stroke="var(--text)" strokeWidth={1.6} />}
            </g>
          );
        })}
      </svg>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", margin: "2px 0 10px" }}>
        <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={5} cy={5} r={4} fill="var(--pos)" /></svg>{t["legend.c1"]}</span>
        <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><rect x={1} y={1} width={8} height={8} fill="var(--neg)" /></svg>{t["legend.c0"]}</span>
        <span><svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><line x1={0} x2={22} y1={4} y2={4} stroke="var(--text)" strokeWidth={2} /></svg>{t["legend.boundary"]}</span>
        {fit.margins && <span><svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><line x1={0} x2={22} y1={4} y2={4} stroke="var(--text)" strokeWidth={1} strokeDasharray="3 3" /></svg>{t["legend.margin"]}</span>}
        {fit.margins && <span><svg width={14} height={14} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={7} cy={7} r={6} fill="none" stroke="var(--text)" /></svg>{t["legend.sv"]}</span>}
        <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><path d="M1,1L9,9M1,9L9,1" stroke="var(--text)" strokeWidth={1.6} /></svg>{t["legend.wrong"]}</span>
      </div>

      <div className="stat-row">
        {stat("train", pct(trainAcc))}
        {stat("test", pct(testAcc))}
        {fit.margins ? stat("sv", `${fit.sv.length} / ${N_TRAIN}`) : model === "knn" ? stat("stored", `${N_TRAIN}`) : stat("params", String((quad ? 5 : 2) + 1))}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t[`note.${model}`]}</p>
    </div>
  );
}
