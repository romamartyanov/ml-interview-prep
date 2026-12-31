import { useEffect, useRef, useState } from "react";
import { fmt } from "../../i18n/locales";
import { LAB, labSlices, runLab, type LabPoint, type LabResult } from "./logic";
import { SERIES_STYLE, seriesColor } from "./palette";
import { useWidth } from "./useWidth";
import { numFmt } from "./numfmt";

type SeriesKey = "ivf" | "hnsw" | "pq" | "pqRerank";
const SERIES: { key: SeriesKey; param: string; marker: "circle" | "square" | "triangle" | "diamond"; dash?: string }[] = [
  { key: "ivf", param: "nprobe", marker: "circle" },
  { key: "hnsw", param: "ef", marker: "square" },
  { key: "pq", param: "m", marker: "triangle", dash: "5 3" },
  { key: "pqRerank", param: "m", marker: "diamond" },
];
const TARGET = 0.95;

function Marker({ kind, x, y, color, size = 4.5 }: { kind: string; x: number; y: number; color: string; size?: number }) {
  const s = size;
  const common = { fill: color, stroke: "var(--surface)", strokeWidth: 1.6 };
  if (kind === "square") return <rect x={x - s} y={y - s} width={2 * s} height={2 * s} rx={1} {...common} />;
  if (kind === "triangle") return <path d={`M${x},${y - s * 1.2}L${x + s * 1.1},${y + s * 0.8}L${x - s * 1.1},${y + s * 0.8}Z`} {...common} />;
  if (kind === "diamond") return <path d={`M${x},${y - s * 1.25}L${x + s * 1.25},${y}L${x},${y + s * 1.25}L${x - s * 1.25},${y}Z`} {...common} />;
  return <circle cx={x} cy={y} r={s} {...common} />;
}


/** Cheapest point of a series that reaches the target recall, or null. */
function cheapestAt(points: LabPoint[], target: number): LabPoint | null {
  const ok = points.filter((p) => p.recall >= target);
  return ok.length ? ok.reduce((a, b) => (b.ops < a.ops ? b : a)) : null;
}

/** t = strings from src/i18n/viz/vector-search.yaml under "lab." */
export default function AnnRecallLab({ t }: { t: Record<string, string> }) {
  const [res, setRes] = useState<LabResult | null>(null);
  const [done, setDone] = useState(0);
  const [hover, setHover] = useState<{ s: SeriesKey; i: number } | null>(null);
  const [ref, w] = useWidth<HTMLDivElement>(640);
  const nf = numFmt(t);
  const f2 = (v: number) => nf.fixed(v, 2);
  const fint = (v: number) => nf.int(v);
  const total = useRef(labSlices());

  // Run the experiment in slices of ~25 ms with setTimeout, so the page never freezes.
  useEffect(() => {
    let cancelled = false;
    const g = runLab();
    let n = 0;
    const slice = () => {
      if (cancelled) return;
      const t0 = performance.now();
      while (performance.now() - t0 < 25) {
        const s = g.next();
        if (s.done) { setRes(s.value); setDone(total.current); return; }
        n++;
      }
      setDone(n);
      setTimeout(slice, 0);
    };
    const id = setTimeout(slice, 30);
    return () => { cancelled = true; clearTimeout(id); };
  }, []);

  const { n, d, k, nlist, M, rerank, nq } = LAB;
  const W = Math.max(280, w), H = Math.round(Math.min(360, Math.max(250, W * 0.55)));
  const padL = 44, padR = 16, padT = 12, padB = 40;
  const xMin = 2e3, xMax = 2.5e5, yMin = 0.3, yMax = 1.0;
  const sx = (v: number) => padL + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * (W - padL - padR);
  const sy = (v: number) => padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);
  const xTicks = [3e3, 1e4, 3e4, 1e5];
  const yTicks = [0.4, 0.6, 0.8, 0.9, 1.0];

  const summary = res && (() => {
    const iv = cheapestAt(res.ivf, TARGET), hn = cheapestAt(res.hnsw, TARGET), pr = cheapestAt(res.pqRerank, TARGET);
    const x = (p: LabPoint | null) => (p ? f2(res.exactOps / p.ops) : "—");
    return fmt(t["summary"], {
      target: f2(TARGET), ivfP: iv?.param ?? "—", ivfX: x(iv), hnswP: hn?.param ?? "—", hnswX: x(hn), pqP: pr?.param ?? "—", pqX: x(pr),
      pq16: f2(res.pq[res.pq.length - 1].recall), pq16r: f2(res.pqRerank[res.pqRerank.length - 1].recall), rerank, k,
    });
  })();

  const memRow: Record<SeriesKey, string> = {
    ivf: fmt(t["mem.ivf"], { b: 4 * d + 8 }),
    hnsw: fmt(t["mem.hnsw"], { b: 4 * d + 2 * M * 4, links: res ? res.hnswLinksPerNode.toFixed(1) : "…", M2: 2 * M }),
    pq: fmt(t["mem.pq"], {}),
    pqRerank: fmt(t["mem.pqRerank"], { full: 4 * d }),
  };

  return (
    <div className="viz card vs-viz">
      <style>{SERIES_STYLE}</style>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["toy"]}
        </span>
        {fmt(t["sub"], { n: fint(n), d, nq, k, nlist, M, rerank })}
      </p>

      {!res && (
        <div role="status" aria-live="polite" style={{ margin: "8px 0" }}>
          <div style={{ fontSize: 13.5, color: "var(--muted)", marginBottom: 4 }}>{fmt(t["running"], { pct: Math.round((100 * done) / total.current) })}</div>
          <div style={{ height: 6, background: "var(--surface-2)", borderRadius: 3, overflow: "hidden" }}>
            <div style={{ height: 6, width: `${(100 * done) / total.current}%`, background: "var(--accent)", transition: "width .2s linear" }} />
          </div>
        </div>
      )}

      <div ref={ref} style={{ width: "100%", minWidth: 0 }}>
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} style={{ display: "block", maxWidth: "100%", height: "auto", fontSize: 11 }}
          role="img" aria-label={t["aria"]} onMouseLeave={() => setHover(null)}>
          {/* grid and axes */}
          {yTicks.map((v) => (
            <g key={v}>
              <line x1={padL} x2={W - padR} y1={sy(v)} y2={sy(v)} stroke="var(--border)" strokeDasharray={v === 1 ? undefined : "2 3"} />
              <text x={padL - 6} y={sy(v) + 4} textAnchor="end" fill="var(--muted)">{nf.fixed(v, 1)}</text>
            </g>
          ))}
          {xTicks.map((v) => (
            <g key={v}>
              <line x1={sx(v)} x2={sx(v)} y1={padT} y2={H - padB} stroke="var(--border)" strokeDasharray="2 3" />
              <text x={sx(v)} y={H - padB + 15} textAnchor="middle" fill="var(--muted)">{`${v / 1e3}k`}</text>
            </g>
          ))}
          <line x1={padL} x2={W - padR} y1={sy(TARGET)} y2={sy(TARGET)} stroke="var(--muted)" strokeWidth={1.2} strokeDasharray="6 3" />
          <text x={W - padR - 2} y={sy(TARGET) - 4} textAnchor="end" fill="var(--muted)">{fmt(t["target"], { r: f2(TARGET) })}</text>
          <text x={(padL + W - padR) / 2} y={H - 6} textAnchor="middle" fill="var(--muted)">{t["xlabel"]}</text>
          <text x={12} y={padT + (H - padT - padB) / 2} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 12 ${padT + (H - padT - padB) / 2})`}>{fmt(t["ylabel"], { k })}</text>

          {res && (
            <>
              {/* exact search */}
              <line x1={sx(res.exactOps)} x2={sx(res.exactOps)} y1={padT} y2={H - padB} stroke="var(--text)" strokeOpacity={0.5} strokeDasharray="1 3" />
              <circle cx={sx(res.exactOps)} cy={sy(1)} r={5} fill="var(--text)" stroke="var(--surface)" strokeWidth={1.6}>
                <title>{fmt(t["tip.exact"], { ops: fint(res.exactOps) })}</title>
              </circle>
              <text x={sx(res.exactOps) - 8} y={sy(1) + 16} textAnchor="end" fill="var(--text)" fontWeight={600}>{t["exact"]}</text>
              {SERIES.map((s, si) => {
                const pts = res[s.key];
                const dPath = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.ops).toFixed(1)},${sy(Math.max(yMin, p.recall)).toFixed(1)}`).join("");
                return (
                  <g key={s.key}>
                    <path d={dPath} fill="none" stroke={seriesColor(si)} strokeWidth={2} strokeDasharray={s.dash} strokeLinejoin="round" />
                    {pts.map((p, i) => (
                      <g key={i} onMouseEnter={() => setHover({ s: s.key, i })} onFocus={() => setHover({ s: s.key, i })} tabIndex={0}>
                        <circle cx={sx(p.ops)} cy={sy(Math.max(yMin, p.recall))} r={11} fill="transparent" />
                        <Marker kind={s.marker} x={sx(p.ops)} y={sy(Math.max(yMin, p.recall))} color={seriesColor(si)} />
                        <title>{fmt(t["tip"], { name: t[`series.${s.key}`], param: s.param, v: p.param, r: f2(p.recall), ops: fint(p.ops), x: f2(res.exactOps / p.ops) })}</title>
                      </g>
                    ))}
                    {/* direct label at the series' first point (left end), where the series are apart */}
                    <text x={sx(pts[0].ops) + 8} y={sy(Math.max(yMin, pts[0].recall)) + (s.key === "pqRerank" ? 16 : 4)}
                      fill="var(--text)" fontWeight={600} fontSize={11}>{t[`short.${s.key}`]}</text>
                  </g>
                );
              })}
            </>
          )}
        </svg>
      </div>

      {/* legend */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
        {SERIES.map((s, si) => (
          <span key={s.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={22} height={14} aria-hidden="true">
              <line x1={1} x2={21} y1={7} y2={7} stroke={seriesColor(si)} strokeWidth={2} strokeDasharray={s.dash} />
              <Marker kind={s.marker} x={11} y={7} color={seriesColor(si)} size={4} />
            </svg>
            {fmt(t[`legend.${s.key}`], { rerank })}
          </span>
        ))}
      </div>

      <p style={{ fontSize: 14, lineHeight: 1.55, margin: "10px 0 0", minHeight: "3em" }} aria-live="polite">
        {hover && res ? (() => {
          const s = SERIES.find((x) => x.key === hover.s)!, p = res[hover.s][hover.i];
          return fmt(t["tip"], { name: t[`series.${s.key}`], param: s.param, v: p.param, r: f2(p.recall), ops: fint(p.ops), x: f2(res.exactOps / p.ops) });
        })() : summary ?? ""}
      </p>

      {/* table view of the same numbers */}
      {res && (
        <details style={{ marginTop: 8 }}>
          <summary style={{ cursor: "pointer", fontSize: 13.5 }}>{t["table"]}</summary>
          <div className="table-wrap" style={{ overflowX: "auto" }}>
            <table style={{ fontSize: 13, fontVariantNumeric: "tabular-nums" }}>
              <thead><tr><th>{t["th.method"]}</th><th>{t["th.param"]}</th><th>{fmt(t["th.recall"], { k })}</th><th>{t["th.ops"]}</th><th>{t["th.mem"]}</th></tr></thead>
              <tbody>
                <tr><td>{t["exact"]}</td><td>—</td><td>{f2(1)}</td><td>{fint(res.exactOps)}</td><td>{fmt(t["mem.flat"], { b: 4 * d })}</td></tr>
                {SERIES.flatMap((s) => res[s.key].map((p, i) => (
                  <tr key={`${s.key}${i}`}>
                    <td>{i === 0 ? t[`series.${s.key}`] : ""}</td><td>{`${s.param} = ${p.param}`}</td><td>{f2(p.recall)}</td>
                    <td>{fint(p.ops)}</td><td>{i === 0 ? memRow[s.key] : ""}</td>
                  </tr>
                )))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{fmt(t["note"], { d })}</p>
    </div>
  );
}
