import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import {
  CLS_SEED, CLS_TEST, CLS_TRAIN, MAX_TREE_DEPTH, type Crit, type TNode, allNodes, depthCurve, growTree, leaves, makeClsData,
  treeAccuracy,
} from "./logic";

const S = 320, pad = 4, P = S - 2 * pad;
const TW = 340, LEVELS = 4, ROW = 52, TH = LEVELS * ROW + 6;
const CW = 340, cl = 34, cr = 8, ct = 8, CH = 130, CHT = ct + CH + 30, CPW = CW - cl - cr;
const A_LO = 0.4, A_HI = 1;

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const f2 = (v: number) => v.toFixed(2);
const featName = (f: 0 | 1) => (f === 0 ? "x₁" : "x₂");
const rule = (t: TNode) => `${featName(t.split!.feature)} ≤ ${f2(t.split!.thr)}`;

/** t = strings from src/i18n/viz/gradient-boosting.yaml under "tree." */
export default function TreeExplorer({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [depth, setDepth] = useState(1);
  const [crit, setCrit] = useState<Crit>("gini");

  // ?step=N deep-links a depth (0…10), e.g. for screenshots.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    if (!q.has("step")) return;
    const n = Number(q.get("step"));
    if (Number.isInteger(n) && n >= 0 && n <= MAX_TREE_DEPTH) setDepth(n);
  }, []);

  const train = useMemo(() => makeClsData(CLS_SEED, CLS_TRAIN), []);
  const test = useMemo(() => makeClsData(CLS_SEED + 1000, CLS_TEST), []);
  const tree = useMemo(() => growTree(train, depth, crit), [train, depth, crit]);
  const curve = useMemo(() => depthCurve(train, test, crit), [train, test, crit]);
  const nodes = allNodes(tree);
  const lv = leaves(tree);
  const trainAcc = treeAccuracy(tree, train), testAcc = treeAccuracy(tree, test);
  const fresh = nodes.filter((n) => n.split && n.depth === depth - 1);
  const top = fresh.reduce<TNode | null>((a, b) => (!a || b.split!.gain * (b.n0 + b.n1) > a.split!.gain * (a.n0 + a.n1) ? b : a), null);
  const maxImp = crit === "gini" ? 0.5 : 1;
  const tr = reduce ? undefined : "fill 0.35s ease, opacity 0.35s ease";

  // ---- region plot
  const px = (x: number) => pad + x * P;
  const py = (y: number) => pad + (1 - y) * P;
  const classColor = (c: 0 | 1) => (c ? "var(--pos)" : "var(--neg)");

  // ---- tree diagram (first LEVELS levels)
  const pos = (n: TNode) => {
    const k = n.id.split("").reduce((s, ch) => s * 2 + (ch === "R" ? 1 : 0), 0);
    const w = TW / 2 ** n.depth;
    return { x: (k + 0.5) * w, y: 4 + n.depth * ROW, w: Math.min(92, w - 4) };
  };
  const shown = nodes.filter((n) => n.depth < LEVELS);
  const hidden = nodes.filter((n) => n.depth >= LEVELS).length;

  // ---- accuracy chart
  const cx = (d: number) => cl + (d / MAX_TREE_DEPTH) * CPW;
  const cy = (a: number) => ct + ((A_HI - Math.max(A_LO, a)) / (A_HI - A_LO)) * CH;
  const path = (k: "train" | "test") => "M" + curve.map((c) => `${cx(c.d).toFixed(1)},${cy(c[k]).toFixed(1)}`).join("L");

  const go = (d: number) => setDepth(Math.max(0, Math.min(MAX_TREE_DEPTH, d)));
  const stat = (key: string, v: string) => (
    <div className="stat" style={{ flex: "1 1 92px" }}><div className="k">{t[`stat.${key}`]}</div><div className="v">{v}</div></div>
  );
  const sw = (color: string, dash?: string) => (
    <svg width={22} height={8} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true">
      <line x1={0} x2={22} y1={4} y2={4} stroke={color} strokeWidth={2.5} strokeDasharray={dash} />
    </svg>
  );

  let say: string;
  if (depth === 0) say = fmt(t["say.root"], { n: train.length, n1: tree.n1, imp: f2(tree.imp) });
  else if (!top) say = fmt(t["say.none"], { d: depth });
  else
    say = fmt(t[depth === 1 ? "say.one" : fresh.length === 1 ? "say.single" : "say.many"], {
      d: depth, k: fresh.length, rule: rule(top), n: top.n0 + top.n1,
      before: f2(top.imp), after: f2(top.imp - top.split!.gain), gain: f2(top.split!.gain),
    });

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{fmt(t["sub"], { n: CLS_TRAIN, m: CLS_TEST })}</p>

      <div className="controls">
        <span>{t["crit"]}</span>
        <span className="seg" role="group" aria-label={t["crit_aria"]}>
          {(["gini", "entropy"] as const).map((c) => (
            <button key={c} aria-pressed={c === crit} onClick={() => setCrit(c)}>{t[`crit.${c}`]}</button>
          ))}
        </span>
      </div>
      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
        <span style={{ flex: "none", minWidth: 92 }}>{t["depth"]}</span>
        <strong style={{ width: 28, flex: "none", fontVariantNumeric: "tabular-nums" }}>{depth}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={0} max={MAX_TREE_DEPTH} step={1} value={depth}
          onChange={(e) => setDepth(+e.target.value)} aria-label={t["depth_aria"]} />
      </label>
      <div className="controls">
        <button className="btn" onClick={() => go(depth - 1)} disabled={depth === 0}>{t["prev"]}</button>
        <button className="btn" onClick={() => go(depth + 1)} disabled={depth === MAX_TREE_DEPTH}>{t["next"]}</button>
        <button className="btn" onClick={() => go(0)}>{t["reset"]}</button>
      </div>
      <p aria-live="polite" style={{ margin: "6px 0 10px", fontSize: 14 }}>{say}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 14 }}>
        <figure style={{ margin: 0, flex: "1 1 280px", minWidth: 0, maxWidth: 440 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["regions.title"]}</figcaption>
          <svg viewBox={`0 0 ${S} ${S + 14}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
            aria-label={fmt(t["regions.aria"], { d: depth, leaves: lv.length, train: pct(trainAcc), test: pct(testAcc) })}>
            {lv.map((l) => {
              const purity = 1 - l.imp / maxImp;
              return (
                <rect key={l.id} x={px(l.box[0])} y={py(l.box[3])} width={px(l.box[1]) - px(l.box[0])} height={py(l.box[2]) - py(l.box[3])}
                  style={{ fill: `color-mix(in oklab, ${classColor(l.pred)} ${Math.round(10 + 28 * purity)}%, var(--surface))`, transition: tr }} />
              );
            })}
            <rect x={pad} y={pad} width={P} height={P} fill="none" stroke="var(--border)" />
            {nodes.filter((n) => n.split).map((n) => {
              const [x0, x1, y0, y1] = n.box, s = n.split!;
              const isNew = n.depth === depth - 1;
              const pts = s.feature === 0 ? [px(s.thr), py(y0), px(s.thr), py(y1)] : [px(x0), py(s.thr), px(x1), py(s.thr)];
              return <line key={n.id} x1={pts[0]} y1={pts[1]} x2={pts[2]} y2={pts[3]} stroke={isNew ? "var(--accent)" : "var(--text)"}
                strokeWidth={isNew ? 2.6 : 1.2} opacity={isNew ? 1 : 0.7} />;
            })}
            {train.map((p, i) => {
              const x = px(p.x), y = py(p.y);
              return p.c ? <circle key={i} cx={x} cy={y} r={3.3} fill="var(--pos)" stroke="var(--surface)" strokeWidth={1} />
                : <rect key={i} x={x - 3} y={y - 3} width={6} height={6} fill="var(--neg)" stroke="var(--surface)" strokeWidth={1} />;
            })}
            <text x={S / 2} y={S + 11} textAnchor="middle" fill="var(--muted)">x₁ →</text>
            <text x={pad} y={S + 11} fill="var(--muted)">↑ x₂</text>
          </svg>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
            <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><circle cx={5} cy={5} r={4} fill="var(--pos)" /></svg>{t["legend.c1"]}</span>
            <span><svg width={10} height={10} style={{ verticalAlign: "middle", marginRight: 6 }} aria-hidden="true"><rect x={1} y={1} width={8} height={8} fill="var(--neg)" /></svg>{t["legend.c0"]}</span>
            <span>{sw("var(--accent)")}{t["legend.new"]}</span>
            <span>{sw("var(--text)")}{t["legend.old"]}</span>
          </div>
        </figure>

        <figure style={{ margin: 0, flex: "1 1 300px", minWidth: 0, maxWidth: 520 }}>
          <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{fmt(t[`tree.title.${crit}`], { L: LEVELS })}</figcaption>
          <svg viewBox={`0 0 ${TW} ${TH}`} width="100%" role="img" style={{ display: "block" }}
            aria-label={fmt(t["tree.aria"], { d: depth, nodes: nodes.length, leaves: lv.length })}>
            {shown.filter((n) => n.split && n.depth < LEVELS - 1).map((n) => {
              const a = pos(n);
              return [n.left!, n.right!].map((c) => {
                const b = pos(c);
                return <line key={c.id} x1={a.x} y1={a.y + 40} x2={b.x} y2={b.y} stroke="var(--border)" strokeWidth={1.2} />;
              });
            })}
            {shown.map((n) => {
              const a = pos(n), share = (n.n1 / Math.max(1, n.n0 + n.n1));
              const isNew = depth > 0 && n.depth === depth;
              const fs = n.depth >= 3 ? 7.6 : 9;
              return (
                <g key={n.id}>
                  <rect x={a.x - a.w / 2} y={a.y} width={a.w} height={40} rx={4}
                    style={{ fill: `color-mix(in oklab, var(--pos) ${Math.round(share * 34)}%, color-mix(in oklab, var(--neg) ${Math.round((1 - share) * 34)}%, var(--surface)))`, transition: tr }}
                    stroke={isNew ? "var(--accent)" : "var(--border)"} strokeWidth={isNew ? 2 : 1} />
                  <text x={a.x} y={a.y + 12} textAnchor="middle" fontSize={fs} fill="var(--text)" fontWeight={600}>
                    {n.split && n.depth < depth ? rule(n) : t["tree.leaf"]}
                  </text>
                  <text x={a.x} y={a.y + 23} textAnchor="middle" fontSize={fs} fill="var(--muted)">{`${t[`tree.imp.${crit}`]} ${f2(n.imp)}`}</text>
                  <text x={a.x} y={a.y + 34} textAnchor="middle" fontSize={fs} fill="var(--muted)">{`${n.n1}/${n.n0 + n.n1}`}</text>
                  {n.split && n.depth === LEVELS - 1 && <text x={a.x} y={a.y + 48} textAnchor="middle" fontSize={9} fill="var(--muted)">…</text>}
                </g>
              );
            })}
          </svg>
          <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "2px 0 0" }}>
            {hidden > 0 ? fmt(t["tree.hidden"], { k: hidden, L: LEVELS }) : t["tree.key"]}
          </p>
        </figure>
      </div>

      <figure style={{ margin: "12px 0 0", maxWidth: 440 }}>
        <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>{t["acc.title"]}</figcaption>
        <svg viewBox={`0 0 ${CW} ${CHT}`} width="100%" role="img" style={{ display: "block", fontSize: 10 }}
          aria-label={fmt(t["acc.aria"], { best: curve.reduce((a, b) => (b.test > a.test ? b : a)).d })}>
          <rect x={cl} y={ct} width={CPW} height={CH} fill="none" stroke="var(--border)" />
          {[0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => (
            <g key={v}>
              <line x1={cl} x2={cl + CPW} y1={cy(v)} y2={cy(v)} stroke="var(--border)" strokeDasharray={v === 0.9 ? "1 3" : "2 4"} />
              <text x={cl - 4} y={cy(v) + 3} textAnchor="end" fill="var(--muted)">{`${v * 100}%`}</text>
            </g>
          ))}
          <text x={cl + CPW - 4} y={cy(0.9) + 11} textAnchor="end" fill="var(--muted)">{t["acc.ceiling"]}</text>
          {curve.map((c) => (
            <text key={c.d} x={cx(c.d)} y={ct + CH + 12} textAnchor="middle" fill={c.d === depth ? "var(--text)" : "var(--muted)"} fontWeight={c.d === depth ? 700 : 400}>{c.d}</text>
          ))}
          <text x={cl + CPW / 2} y={ct + CH + 25} textAnchor="middle" fill="var(--muted)">{t["acc.x"]}</text>
          <line x1={cx(depth)} x2={cx(depth)} y1={ct} y2={ct + CH} stroke="var(--text)" opacity={0.35} />
          <path d={path("train")} fill="none" stroke="var(--neg)" strokeWidth={2} />
          <path d={path("test")} fill="none" stroke="var(--pos)" strokeWidth={2.4} />
          <circle cx={cx(depth)} cy={cy(curve[depth].train)} r={3.5} fill="var(--surface)" stroke="var(--neg)" strokeWidth={2} />
          <circle cx={cx(depth)} cy={cy(curve[depth].test)} r={3.5} fill="var(--surface)" stroke="var(--pos)" strokeWidth={2} />
        </svg>
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 12.5, color: "var(--muted)", marginTop: 2 }}>
          <span>{sw("var(--neg)")}{t["legend.train"]}</span>
          <span>{sw("var(--pos)")}{t["legend.test"]}</span>
        </div>
      </figure>

      <div className="stat-row" style={{ marginTop: 12 }}>
        {stat("depth", String(depth))}
        {stat("leaves", String(lv.length))}
        {stat("train", pct(trainAcc))}
        {stat("test", pct(testAcc))}
      </div>
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
