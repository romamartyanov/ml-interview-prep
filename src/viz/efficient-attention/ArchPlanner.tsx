import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../moe/useWidth";
import {
  type Arch, CONTEXTS, GiB, PUBLISHED, USERS, attnFlopsPerCacheByte, bodyArchs, cacheBudget, crossing, decodeBytesPerToken,
  fmtBytes, fmtTokens, prefillLinearFlops, prefillMixerFlops, seqBytes, seqParts,
} from "./logic";

// Six categorical hues in fixed order (the site's validated palette, light and dark steps chosen separately).
// Every line also has its own dash pattern and a direct label or legend entry, so colour is never the only cue.
const LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"];
const DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"];
const vars = (c: string[]) => c.map((h, i) => `--ea-c${i + 1}: ${h};`).join(" ");
const STYLE =
  `.ea-plan { ${vars(LIGHT)} }\n` +
  `@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .ea-plan { ${vars(DARK)} } }\n` +
  `:root[data-theme="dark"] .ea-plan { ${vars(DARK)} }`;
const DASH = ["", "7 4", "2 3", "10 3 2 3", "5 5", "1 4"];
const color = (i: number) => `var(--ea-c${i + 1})`;

type Mode = "body" | "published";
const BODY_WEIGHTS = 16e9; // 8B parameters in BF16
const ONE_GPU = 80 * GiB;

/** Max context that still fits (crossing − 1), or null when it fits up to 1M. */
function maxFit(a: Arch, B: number, bytes: number, budget: number) {
  const c = crossing(a, B, bytes, budget);
  if (c === null) return { kind: "all" as const };
  if (c === 1024 && B * seqBytes(a, 1024, bytes) > budget) return { kind: "none" as const };
  return { kind: "n" as const, n: c - 1 };
}
const kTok = (n: number) => (n >= 1 << 20 ? "1M" : `${Math.floor(n / 1024)}k`);

/** t = strings from src/i18n/viz/efficient-attention.yaml under "plan." */
export default function ArchPlanner({ t }: { t: Record<string, string> }) {
  const [mode, setMode] = useState<Mode>("body");
  const [k, setK] = useState(4);
  const [ci, setCi] = useState(7); // 128k
  const [B, setB] = useState(32);
  const [bytes, setBytes] = useState(2);
  const [hover, setHover] = useState<number | null>(null);
  const [ref, w] = useWidth<HTMLDivElement>(640, 280);

  const archs = useMemo(() => (mode === "body" ? bodyArchs(k) : PUBLISHED), [mode, k]);
  const budget = mode === "body" ? cacheBudget(80, BODY_WEIGHTS) : ONE_GPU;
  const n = CONTEXTS[ci];
  const name = (a: Arch) => (a.id === "hybrid" ? fmt(t["arch.hybrid"], { r: k - 1, a: Math.round(32 / k), s: 32 - Math.round(32 / k) }) : t[`arch.${a.id}`]);
  const short = (a: Arch) => (a.id === "hybrid" ? fmt(t["short.hybrid"], { r: k - 1 }) : t[`short.${a.id}`]);

  // ---------- chart geometry ----------
  const wide = w >= 540;
  const H = w < 420 ? 250 : 300;
  const ML = 62, MR = wide ? 112 : 14, MT = 14, MB = 40;
  const PW = w - ML - MR, PH = H - MT - MB;
  const totals = archs.map((a) => CONTEXTS.map((c) => B * seqBytes(a, c, bytes)));
  const all = totals.flat().concat([budget]);
  const lo2 = Math.floor(Math.log2(Math.min(...all))), hi2 = Math.ceil(Math.log2(Math.max(...all)));
  const span = Math.max(1, hi2 - lo2);
  const tickStep = [1, 2, 3, 4, 5, 10].find((s) => span / s <= 6) ?? 10;
  const y0 = Math.floor(lo2 / tickStep) * tickStep, y1 = Math.ceil(hi2 / tickStep) * tickStep;
  const X = (i: number) => ML + (i / (CONTEXTS.length - 1)) * PW;
  const Y = (b: number) => MT + PH - ((Math.log2(b) - y0) / (y1 - y0)) * PH;
  const yTicks = Array.from({ length: (y1 - y0) / tickStep + 1 }, (_, i) => 2 ** (y0 + i * tickStep));
  const xTicks = CONTEXTS.map((_, i) => i).filter((i) => (w < 420 ? i % 2 === 1 : true));

  // direct labels at the right end, pushed apart so they never overlap
  const ends = archs.map((_, i) => ({ i, y: Y(totals[i][CONTEXTS.length - 1]) })).sort((p, q) => p.y - q.y);
  for (let s = 1; s < ends.length; s++) if (ends[s].y - ends[s - 1].y < 13) ends[s].y = ends[s - 1].y + 13;
  const labelY = new Map(ends.map((e) => [e.i, e.y]));

  const hi = hover ?? ci;
  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const r = (e.currentTarget as SVGRectElement).getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width;
    setHover(Math.max(0, Math.min(CONTEXTS.length - 1, Math.round(fx * (CONTEXTS.length - 1)))));
  };

  const seg = <V extends string | number>(vals: readonly V[], v: V, set: (x: V) => void, label: (x: V) => string, aria: string) => (
    <span className="seg" role="group" aria-label={aria}>
      {vals.map((x) => <button key={String(x)} aria-pressed={x === v} onClick={() => set(x)}>{label(x)}</button>)}
    </span>
  );

  const rows = archs.map((a, i) => {
    const parts = seqParts(a, n, bytes);
    const mix = prefillMixerFlops(a, n), lin = prefillLinearFlops(a, n);
    const fpb = attnFlopsPerCacheByte(a, n, bytes);
    return {
      a, i, per: parts.cache + parts.state, state: parts.state, total: B * (parts.cache + parts.state),
      fit: maxFit(a, B, bytes, budget), decode: decodeBytesPerToken(a, n, B, bytes, 2), fpb, share: mix / (mix + lin),
    };
  });
  const fitText = (f: ReturnType<typeof maxFit>) =>
    f.kind === "all" ? t["fit.all"] : f.kind === "none" ? t["fit.none"] : fmt(t["fit.n"], { n: kTok(f.n) });

  return (
    <div className="viz card ea-plan">
      <style>{STYLE}</style>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span>{t["mode"]}</span>
        {seg(["body", "published"] as const, mode, setMode, (x) => t[`mode.${x}`], t["mode"])}
        {mode === "body" && <><span>{t["ratio"]}</span>{seg([4, 8] as const, k as 4 | 8, (x) => setK(x), (x) => `1:${x - 1}`, t["ratio"])}</>}
      </div>
      <div className="controls">
        <span>{t["users"]}</span>
        {seg(USERS, B, setB, String, t["users"])}
        <span>{t["dtype"]}</span>
        {seg([2, 1] as const, bytes as 1 | 2, (x) => setBytes(x), (x) => t[x === 2 ? "dtype.bf16" : "dtype.fp8"], t["dtype"])}
      </div>
      <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 14, margin: "6px 0", minWidth: 0 }}>
        <span style={{ flex: "none" }}>{t["context"]}</span>
        <strong style={{ width: 40, flex: "none", fontVariantNumeric: "tabular-nums" }}>{fmtTokens(n)}</strong>
        <input style={{ flex: 1, minWidth: 0, maxWidth: 420 }} type="range" min={0} max={CONTEXTS.length - 1} step={1} value={ci}
          onChange={(e) => setCi(+e.target.value)} aria-label={t["context_aria"]} aria-valuetext={fmtTokens(n)} />
      </label>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "8px 0 2px" }}>{fmt(t["chart.title"], { B, dtype: t[bytes === 2 ? "dtype.bf16" : "dtype.fp8"] })}</p>
      <div ref={ref} style={{ position: "relative", width: "100%" }}>
        <svg viewBox={`0 0 ${w} ${H}`} width={w} height={H} role="img" style={{ display: "block", fontSize: 11, maxWidth: "100%" }}
          aria-label={fmt(t["chart.aria"], { B })}>
          {yTicks.map((v) => (
            <g key={v}>
              <line x1={ML} x2={ML + PW} y1={Y(v)} y2={Y(v)} stroke="var(--border)" strokeWidth={0.7} />
              <text x={ML - 6} y={Y(v) + 3.5} textAnchor="end" fill="var(--muted)">{fmtBytes(v)}</text>
            </g>
          ))}
          {xTicks.map((i) => (
            <text key={i} x={X(i)} y={MT + PH + 15} textAnchor="middle" fill="var(--muted)">{fmtTokens(CONTEXTS[i])}</text>
          ))}
          <text x={ML + PW / 2} y={H - 6} textAnchor="middle" fill="var(--muted)">{t["chart.x"]}</text>
          <line x1={ML} x2={ML} y1={MT} y2={MT + PH} stroke="var(--border)" />
          {/* budget */}
          <line x1={ML} x2={ML + PW} y1={Y(budget)} y2={Y(budget)} stroke="var(--text)" strokeWidth={1.2} strokeDasharray="3 3" />
          <text x={ML + 4} y={Y(budget) - 5} fill="var(--text)" fontSize={10.5}>
            {fmt(t[mode === "body" ? "chart.budget.body" : "chart.budget.pub"], { b: fmtBytes(budget) })}
          </text>
          {/* selected context */}
          <line x1={X(hi)} x2={X(hi)} y1={MT} y2={MT + PH} stroke="var(--muted)" strokeWidth={1} opacity={0.6} />
          {archs.map((a, i) => (
            <polyline key={a.id} fill="none" stroke={color(i)} strokeWidth={2} strokeDasharray={DASH[i]} strokeLinejoin="round"
              points={totals[i].map((v, c) => `${X(c)},${Y(v)}`).join(" ")} />
          ))}
          {archs.map((a, i) => (
            <circle key={a.id} cx={X(hi)} cy={Y(totals[i][hi])} r={4} fill={color(i)} stroke="var(--surface)" strokeWidth={2} />
          ))}
          {wide && archs.map((a, i) => (
            <g key={a.id}>
              <line x1={ML + PW + 3} x2={ML + PW + 14} y1={labelY.get(i)!} y2={labelY.get(i)!} stroke={color(i)} strokeWidth={2} strokeDasharray={DASH[i]} />
              <text x={ML + PW + 17} y={labelY.get(i)! + 3.5} fill="var(--text)">{short(a)}</text>
            </g>
          ))}
          <rect x={ML} y={MT} width={PW} height={PH} fill="transparent" style={{ cursor: "crosshair", touchAction: "pan-y" }}
            onPointerMove={onMove} onPointerLeave={() => setHover(null)} onClick={() => hover !== null && setCi(hover)} />
        </svg>
        {hover !== null && (
          <div role="status" style={{
            position: "absolute", top: MT + 4, [X(hover) > w / 2 ? "right" : "left"]: X(hover) > w / 2 ? w - X(hover) + 10 : X(hover) + 10,
            background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 6, padding: "6px 8px", fontSize: 12,
            boxShadow: "var(--shadow)", pointerEvents: "none", maxWidth: 220,
          }}>
            <div style={{ fontWeight: 600, marginBottom: 2 }}>{fmt(t["tip.head"], { n: fmtTokens(CONTEXTS[hover]), B })}</div>
            {archs.map((a, i) => ({ a, i, v: totals[i][hover] })).sort((p, q) => q.v - p.v).map(({ a, i, v }) => (
              <div key={a.id} style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <svg width={14} height={8} aria-hidden="true"><line x1={0} x2={14} y1={4} y2={4} stroke={color(i)} strokeWidth={2} strokeDasharray={DASH[i]} /></svg>
                <span style={{ flex: 1 }}>{short(a)}</span><strong style={{ fontVariantNumeric: "tabular-nums" }}>{fmtBytes(v)}</strong>
              </div>
            ))}
          </div>
        )}
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, margin: "4px 0 10px" }}>
        {archs.map((a, i) => (
          <span key={a.id} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <svg width={18} height={8} aria-hidden="true"><line x1={0} x2={18} y1={4} y2={4} stroke={color(i)} strokeWidth={2} strokeDasharray={DASH[i]} /></svg>
            {name(a)}
          </span>
        ))}
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "4px 0 2px" }}>{fmt(t["table.title"], { n: fmtTokens(n), B })}</p>
      <div className="table-wrap">
        <table style={{ fontSize: 13, fontVariantNumeric: "tabular-nums" }}>
          <thead><tr>
            <th style={{ textAlign: "left" }}>{t["col.model"]}</th>
            <th>{t["col.per"]}</th>
            <th>{fmt(t["col.total"], { B })}</th>
            <th>{fmt(t["col.fit"], { B })}</th>
            <th>{t["col.decode"]}</th>
            <th>{t["col.fpb"]}</th>
            <th>{t["col.share"]}</th>
          </tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.a.id}>
                <td style={{ textAlign: "left" }}>
                  <svg width={14} height={8} aria-hidden="true" style={{ marginRight: 6 }}><line x1={0} x2={14} y1={4} y2={4} stroke={color(r.i)} strokeWidth={2} strokeDasharray={DASH[r.i]} /></svg>
                  {short(r.a)}
                </td>
                <td style={{ textAlign: "right" }}>
                  {fmtBytes(r.per)}
                  {r.state > 0 && r.state < r.per && <div style={{ fontSize: 11.5, color: "var(--muted)" }}>{fmt(t["state.part"], { s: fmtBytes(r.state) })}</div>}
                </td>
                <td style={{ textAlign: "right" }}>
                  {fmtBytes(r.total)}
                  <div style={{ fontSize: 11.5, color: "var(--muted)" }}>{r.total > budget ? `✗ ${t["fits.no"]}` : `✓ ${t["fits.yes"]}`}</div>
                </td>
                <td style={{ textAlign: "right" }}>{fitText(r.fit)}</td>
                <td style={{ textAlign: "right" }}>{fmtBytes(r.decode)}</td>
                <td style={{ textAlign: "right" }}>{r.fpb === null ? "—" : r.fpb.toFixed(r.fpb < 10 ? 1 : 0)}</td>
                <td style={{ textAlign: "right" }}>{(r.share * 100).toFixed(r.share < 0.01 ? 2 : 0)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="viz-sub" style={{ marginTop: 8 }}>{t["cols.note"]}</p>
      <p className="viz-sub" style={{ marginTop: 4 }}>{t[mode === "body" ? "assume.body" : "assume.pub"]}</p>
      <p className="viz-sub" style={{ marginTop: 4, marginBottom: 0 }}>{t["assume.all"]}</p>
    </div>
  );
}
