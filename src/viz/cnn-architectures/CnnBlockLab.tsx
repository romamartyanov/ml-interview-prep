import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { BLOCKS, EFF, blockLayers, compound, rfCompare, type BlockCfg, type BlockResult, type BlockType, type LayerRow } from "./logic";
import { bytes as fmtBytes, cmp, n0, pct, sig } from "./format";
import { useWidth } from "./useWidth";

const CS = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
const HWS = [7, 14, 28, 56, 112, 224];
const RS = [4, 8, 16, 32];

interface Cfg { type: BlockType; c: number; hw: number; stride: 1 | 2; t: number; se: boolean; r: number; bytes: 2 | 4; phi: number }
const BASE: Cfg = { type: "bottleneck", c: 256, hw: 56, stride: 1, t: 6, se: false, r: 16, bytes: 4, phi: 1 };

// Guided tour: each step is a full setting of the controls. Captions are computed from logic.ts for these settings.
const STEPS: { key: string; cfg: Cfg }[] = [
  { key: "bneck", cfg: BASE },
  { key: "rf", cfg: { ...BASE, type: "plain", c: 64 } },
  { key: "dw", cfg: { ...BASE, type: "inverted", c: 24, t: 6, bytes: 2 } },
  { key: "se", cfg: { ...BASE, se: true, r: 16 } },
  { key: "scale", cfg: { ...BASE, phi: 3 } },
];

const toBlock = (c: Cfg, o: Partial<BlockCfg> = {}): BlockCfg => ({
  type: c.type, c: c.c, h: c.hw, w: c.hw, stride: c.stride, t: c.t, se: c.se, r: c.r, bytes: c.bytes, ...o,
});

/** fill of a layer box by kind (colour is never the only cue: every box is also labelled) */
const fillOf = (r: LayerRow) =>
  r.kind === "conv" ? "var(--neg)"
  : r.kind === "pw" ? "color-mix(in oklab, var(--neg) 45%, var(--surface))"
  : r.kind === "dw" ? "var(--pos)"
  : r.kind === "fc" ? "var(--lead)"
  : "var(--surface)";

// Per-layer table: CSS (not the measured width) decides the narrow layout, so it is right before hydration too.
const TABLE_CSS =
  ".cnn-tbl, .cnn-cs { font-size: 12.5px } .cnn-tbl td.num { padding: 3px 5px } .cnn-tbl td.nm { white-space: nowrap }\n" +
  "@media (max-width: 480px) { .cnn-tbl, .cnn-cs { font-size: 11.5px } .cnn-tbl td.num { padding: 3px 3px } .cnn-tbl td.nm { white-space: normal } .cnn-tbl th { padding: 4px 3px !important } }";
const cap1 = (x: string) => x.charAt(0).toUpperCase() + x.slice(1);

/** t = strings from src/i18n/viz/cnn-architectures.yaml under "blocks." */
export default function CnnBlockLab({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [cfg, setCfg] = useState<Cfg>(BASE);
  const [tour, setTour] = useState<number | null>(0);
  const [wrap, w] = useWidth<HTMLDivElement>(640);

  // ?step=N (1-based) opens a guided-tour step (numbers beyond this tour belong to the other chart on the page).
  useEffect(() => {
    const n = Number(new URLSearchParams(location.search).get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= STEPS.length) { setCfg(STEPS[n - 1].cfg); setTour(n - 1); }
  }, []);
  const go = (i: number) => { setTour(i); setCfg(STEPS[i].cfg); };
  const set = (c: Partial<Cfg>) => { setCfg((o) => ({ ...o, ...c })); setTour(null); };

  const res = useMemo(() => blockLayers(toBlock(cfg)), [cfg]);
  const cs = useMemo(() => compound(cfg.phi), [cfg.phi]);
  const U = { b: t["u.b"], kb: t["u.kb"], mb: t["u.mb"], gb: t["u.gb"] };
  const B = (v: number) => fmtBytes(v, U);
  const name = (r: LayerRow) => t[`row.${r.id}`];
  const tot = res.totals;

  // ---------- captions (every number from logic) ----------
  const caption = useMemo(() => {
    const key = tour === null ? "free" : STEPS[tour].key;
    const row = (b: BlockResult, id: string) => b.rows.find((x) => x.id === id)!;
    if (key === "bneck") {
      const basic = blockLayers(toBlock(cfg, { type: "basic" }));
      const basic64 = blockLayers(toBlock(cfg, { type: "basic", c: Math.round(cfg.c / 4) }));
      return fmt(t["cap.bneck"], {
        C: cfg.c, mid: res.inner, p1: n0(row(res, "reduce").params), p2: n0(row(res, "conv3").params), p3: n0(row(res, "expand4").params),
        params: n0(tot.params), macs: cmp(tot.macs), basic: n0(basic.totals.params), ratio: (basic.totals.params / tot.params).toFixed(1),
        basicMacs: cmp(basic.totals.macs), basic64: n0(basic64.totals.params), mid2: Math.round(cfg.c / 4),
      });
    }
    if (key === "rf") {
      const [two, three] = rfCompare(cfg.c);
      return fmt(t["cap.rf"], {
        C: cfg.c, params: n0(tot.params), macs: cmp(tot.macs), five: n0(two.single), save5: pct(1 - two.ratio),
        seven: n0(three.single), three: n0(three.stacked), save7: pct(1 - three.ratio),
      });
    }
    if (key === "dw") {
      const dw = row(res, "dw"), ex = row(res, "expand");
      return fmt(t["cap.dw"], {
        C: cfg.c, t: res.cfg.t, inner: res.inner, share: pct(dw.macs / tot.macs), pshare: pct(dw.params / tot.params), dwI: sig(dw.intensity),
        exI: sig(ex.intensity), flops: cmp(dw.flops), moved: B(dw.bytesMoved), wB: B(dw.weightBytes), inB: B(dw.inBytes), outB: B(dw.outBytes),
        dtype: t[`dtype.${cfg.bytes}`],
      });
    }
    if (key === "se") {
      const plain = blockLayers(toBlock(cfg, { se: false }));
      const sc = row(res, "se_scale");
      return fmt(t["cap.se"], {
        C: res.seOn, sq: res.seSqueeze, r: cfg.r, dp: n0(tot.params - plain.totals.params), dpp: pct(tot.params / plain.totals.params - 1),
        dm: n0(tot.macs - plain.totals.macs), dmp: pct(tot.macs / plain.totals.macs - 1), b0: B(plain.totals.bytesMoved), b1: B(tot.bytesMoved),
        dbp: pct(tot.bytesMoved / plain.totals.bytesMoved - 1), scB: B(sc.bytesMoved), hw: `${sc.hOut}×${sc.wOut}`,
      });
    }
    if (key === "scale") {
      return fmt(t["cap.scale"], {
        phi: cfg.phi, d: cs.d.toFixed(2), w: cs.w.toFixed(2), r: cs.r.toFixed(2), base: cs.base.toFixed(2), F: cs.flops.toFixed(2),
        pow2: cs.pow2, wOnly: cs.widthOnly.toFixed(2), dOnly: cs.depthOnly.toFixed(2),
      });
    }
    const convs = res.rows.filter((r) => r.macs > 0);
    const top = convs.reduce((a, b) => (b.macs > a.macs ? b : a));
    const low = convs.reduce((a, b) => (b.intensity < a.intensity ? b : a));
    return fmt(t["cap.free"], {
      block: cap1(t[`type.${cfg.type}`]), params: n0(tot.params), macs: cmp(tot.macs), peak: B(tot.actPeak), top: name(top), topShare: pct(top.macs / tot.macs),
      low: name(low), lowI: sig(low.intensity), I: sig(tot.intensity),
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tour, cfg, res, cs, t]);

  // ---------- block diagram (vertical, 1 SVG unit = 1 CSS px) ----------
  const nodes = res.rows.filter((r) => r.branch !== "short");
  const shortRow = res.rows.find((r) => r.branch === "short");
  const rowH = 38, top = 6;
  const skipX = 17, seX = 39;
  const boxL = res.cfg.se ? 52 : 40;
  const maxBox = Math.max(64, Math.min(150, w * (w < 420 ? 0.22 : 0.28)));
  const cx = boxL + maxBox / 2;
  const labelX = boxL + maxBox + 12;
  const wide = w >= 520;
  const yOf = (i: number) => top + i * rowH + rowH / 2; // i = 0 input, 1…n rows, n+1 output
  const H = yOf(nodes.length + 1) + rowH / 2 + 2;
  const chOf = (r: LayerRow) => r.cout;
  const maxCh = Math.max(cfg.c, ...nodes.map(chOf));
  const bw = (ch: number) => 10 + (maxBox - 10) * (ch / maxCh);
  const addIdx = nodes.findIndex((r) => r.kind === "add") + 1;
  const poolIdx = nodes.findIndex((r) => r.id === "se_pool") + 1;
  const scaleIdx = nodes.findIndex((r) => r.id === "se_scale") + 1;
  const tr = reduce ? undefined : "transform .35s ease";
  // boxes are drawn at full width and squeezed with scaleX, so a CSS transition can animate the change of width
  const boxStyle = (ch: number) => ({ transform: `scaleX(${bw(ch) / maxBox})`, transformBox: "fill-box" as const, transformOrigin: "center", transition: tr });
  const actName = (r: LayerRow) => {
    const parts: string[] = [];
    if (r.norm !== "none") parts.push(t[`norm.${r.norm}`]);
    if (r.actAfter !== "none") parts.push(t[`act.${r.actAfter}`]);
    else if (res.cfg.type === "inverted" && r.id === "proj") parts.push(t["act.linear"]);
    if (res.cfg.type === "convnext" && r.id === "pw2") parts.push(t["d.ls"]);
    return parts.join(", ");
  };
  const detail = (r: LayerRow) => {
    if (r.kind === "pool") return fmt(t["d.pool"], { c: r.cin, h: r.hIn, w: r.wIn });
    if (r.kind === "scale") return fmt(t["d.scale"], { c: r.cout });
    if (r.kind === "add") return [res.skip === "projection" ? t["d.add_proj"] : t["d.add"], actName(r)].filter(Boolean).join(" · ");
    const ch = r.kind === "dw" ? fmt(t["d.dw"], { c: r.cout }) : `${r.cin}→${r.cout}`;
    const st = r.stride > 1 ? fmt(t["d.stride"], { s: r.stride }) : "";
    return [ch + st, actName(r)].filter(Boolean).join(" · ");
  };
  const tip = (r: LayerRow) => fmt(t["tip"], {
    name: name(r), out: `${r.hOut}×${r.wOut}×${r.cout}`, params: n0(r.params), macs: n0(r.macs), mem: B(r.outBytes), I: sig(r.intensity),
  });

  // ---------- table ----------
  const maxOf = (f: (r: LayerRow) => number) => Math.max(1e-9, ...res.rows.map(f));
  const mx = { p: maxOf((r) => r.params), m: maxOf((r) => r.macs), a: maxOf((r) => r.outBytes), i: maxOf((r) => r.intensity) };
  const cell = (v: number, m: number, text: string, color = "var(--accent)") => (
    <td className="num" style={{ textAlign: "right", whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums",
      background: `linear-gradient(to right, color-mix(in oklab, ${color} 17%, transparent) ${(100 * v) / m}%, transparent ${(100 * v) / m}%)` }}>{text}</td>
  );

  const range = (label: string, value: string, idx: number, len: number, on: (i: number) => void, aria: string, disabled = false) => (
    <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 190px", minWidth: 0, opacity: disabled ? 0.45 : 1 }}>
      <span style={{ flex: "none" }}>{label}</span>
      <strong style={{ minWidth: 34, flex: "none", fontVariantNumeric: "tabular-nums" }}>{value}</strong>
      <input style={{ flex: 1, minWidth: 0, maxWidth: 260 }} type="range" min={0} max={len - 1} step={1} value={idx} disabled={disabled}
        onChange={(e) => on(+e.target.value)} aria-label={aria} />
    </label>
  );
  const rf = cfg.type === "plain" || cfg.type === "basic" ? rfCompare(cfg.c) : null;

  return (
    <div className="viz card">
      <style>{TABLE_CSS}</style>
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px" }}>
          <strong style={{ fontSize: 13.5 }}>{t["tour"]}</strong>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={tour === 0}
              onClick={() => go(tour === null ? 0 : Math.max(0, tour - 1))}>◀</button>
            <span className="seg" role="group" aria-label={t["tour"]}>
              {STEPS.map((s, i) => (
                <button key={s.key} aria-pressed={tour === i} onClick={() => go(i)} title={t[`step.${s.key}`]}
                  aria-label={fmt(t["step_of"], { i: i + 1, n: STEPS.length, name: t[`step.${s.key}`] })}>{i + 1}</button>
              ))}
            </span>
            <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={tour === STEPS.length - 1}
              onClick={() => go(tour === null ? 0 : Math.min(STEPS.length - 1, tour + 1))}>▶</button>
          </span>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "6.2em" }} aria-live="polite">
          <strong>{tour === null ? t["yours"] : `${tour + 1}. ${t[`step.${STEPS[tour].key}`]}.`}</strong> {caption}
        </p>
      </div>

      {/* ---------- controls ---------- */}
      <div className="controls" style={{ marginTop: 12 }}>
        <span className="seg" role="group" aria-label={t["type_aria"]}>
          {BLOCKS.map((b) => <button key={b} aria-pressed={cfg.type === b} onClick={() => set({ type: b })}>{t[`type.${b}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        {range(t["c"], String(cfg.c), Math.max(0, CS.indexOf(cfg.c)), CS.length, (i) => set({ c: CS[i] }), t["c_aria"])}
        {range(t["hw"], `${cfg.hw}×${cfg.hw}`, Math.max(0, HWS.indexOf(cfg.hw)), HWS.length, (i) => set({ hw: HWS[i] }), t["hw_aria"])}
        {range(t["t"], String(cfg.t), cfg.t - 1, 8, (i) => set({ t: i + 1 }), t["t_aria"], cfg.type !== "inverted")}
      </div>
      <div className="controls">
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6, opacity: cfg.type === "convnext" ? 0.45 : 1 }}>
          <span>{t["stride"]}</span>
          <span className="seg" role="group" aria-label={t["stride"]}>
            {([1, 2] as const).map((s) => (
              <button key={s} aria-pressed={res.cfg.stride === s} disabled={cfg.type === "convnext"} onClick={() => set({ stride: s })}>{s}</button>
            ))}
          </span>
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span className="seg" role="group" aria-label={t["dtype_aria"]}>
            {([4, 2] as const).map((b) => <button key={b} aria-pressed={cfg.bytes === b} onClick={() => set({ bytes: b })}>{t[`dtype.${b}`]}</button>)}
          </span>
        </span>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 8, flexWrap: "wrap", opacity: cfg.type === "convnext" ? 0.45 : 1 }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={res.cfg.se} disabled={cfg.type === "convnext"} onChange={(e) => set({ se: e.target.checked })} /> {t["se"]}
          </label>
          {res.cfg.se && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span>r</span>
              <span className="seg" role="group" aria-label={t["r_aria"]}>
                {RS.map((r) => <button key={r} aria-pressed={cfg.r === r} onClick={() => set({ r })}>{r}</button>)}
              </span>
            </span>
          )}
        </span>
      </div>
      {cfg.type === "convnext" && <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "0 0 8px" }}>{t["convnext_note"]}</p>}
      {cfg.type === "inverted" && cfg.stride === 2 && <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "0 0 8px" }}>{t["inv_s2_note"]}</p>}

      {/* ---------- diagram ---------- */}
      <div ref={wrap} style={{ width: "100%", minWidth: 0, marginTop: 4 }}>
        <svg viewBox={`0 0 ${w} ${H}`} width="100%" style={{ display: "block", fontSize: 11.5 }} role="img"
          aria-label={fmt(t["diagram_aria"], { block: t[`type.${cfg.type}`], n: res.rows.length, params: n0(tot.params) })}>
          <defs>
            <marker id="cnn-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M0,0.5 L7.5,4 L0,7.5 z" fill="var(--muted)" />
            </marker>
          </defs>
          {/* main path connectors */}
          {Array.from({ length: nodes.length + 1 }, (_, i) => (
            <line key={`c${i}`} x1={cx} x2={cx} y1={yOf(i) + 11} y2={yOf(i + 1) - 12} stroke="var(--muted)" strokeWidth={1.3} markerEnd="url(#cnn-arrow)" />
          ))}
          {/* skip connection: input → add */}
          {addIdx > 0 && (
            <g>
              <path d={`M${cx - bw(cfg.c) / 2},${yOf(0)} H${skipX} V${yOf(addIdx)} H${cx - 11}`} fill="none" stroke="var(--ok)" strokeWidth={2.2} markerEnd="url(#cnn-arrow)" />
              {shortRow && (
                <g>
                  <rect x={skipX - 14} y={(yOf(0) + yOf(addIdx)) / 2 - 10} width={28} height={20} rx={4} fill="color-mix(in oklab, var(--neg) 45%, var(--surface))" stroke="var(--ok)" strokeWidth={1.5}>
                    <title>{tip(shortRow)}</title>
                  </rect>
                  <text x={skipX} y={(yOf(0) + yOf(addIdx)) / 2 + 3.5} textAnchor="middle" fontSize={9.5} fontWeight={650} fill="var(--text)">1×1</text>
                </g>
              )}
            </g>
          )}
          {/* SE: the feature map also goes around the squeeze branch to the scale step */}
          {poolIdx > 0 && (
            <path d={`M${cx},${(yOf(poolIdx - 1) + yOf(poolIdx)) / 2} H${seX} V${yOf(scaleIdx)} H${cx - 11}`} fill="none" stroke="var(--lead)" strokeWidth={1.4} strokeDasharray="4 3" markerEnd="url(#cnn-arrow)" />
          )}
          {/* input and output tensors */}
          {[0, nodes.length + 1].map((i) => {
            const ch = cfg.c, isOut = i > 0;
            const hh = isOut ? res.hOut : cfg.hw;
            return (
              <g key={`t${i}`}>
                <rect x={cx - bw(ch) / 2} y={yOf(i) - 9} width={bw(ch)} height={18} rx={3} fill="var(--surface-2)" stroke="var(--text)" strokeWidth={1.2} />
                <text x={labelX} y={yOf(i) + 4} fill="var(--text)" fontWeight={650}>
                  {t[isOut ? "d.output" : "d.input"]} <tspan fill="var(--muted)" fontWeight={400}>{`${hh}×${hh}×${ch}`}</tspan>
                </text>
              </g>
            );
          })}
          {nodes.map((r, j) => {
            const i = j + 1, y = yOf(i);
            const elem = r.kind === "add" || r.kind === "scale" || r.kind === "pool";
            return (
              <g key={r.id}>
                <title>{tip(r)}</title>
                {elem ? (
                  <g>
                    <circle cx={cx} cy={y} r={10} fill="var(--surface)" stroke={r.kind === "add" ? "var(--ok)" : "var(--lead)"} strokeWidth={1.8} />
                    <text x={cx} y={y + (r.kind === "pool" ? 3.5 : 4.5)} textAnchor="middle" fontSize={r.kind === "pool" ? 8.5 : 14} fontWeight={700}
                      fill="var(--text)">{r.kind === "add" ? "+" : r.kind === "scale" ? "×" : "avg"}</text>
                  </g>
                ) : (
                  <rect x={cx - maxBox / 2} y={y - 11} width={maxBox} height={22} rx={3} fill={fillOf(r)} style={boxStyle(chOf(r))} />
                )}
                <text x={labelX} y={y - 2.5} fill="var(--text)" fontWeight={600}>{name(r)}</text>
                <text x={labelX} y={y + 11} fill="var(--muted)" fontSize={10.5}>{detail(r)}</text>
                {wide && r.kind !== "add" && r.kind !== "scale" && (
                  <text x={w - 4} y={y + 4} textAnchor="end" fill="var(--muted)" fontSize={10.5}>{`${r.hOut}×${r.wOut}×${r.cout}`}</text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
        {res.rows.some((r) => r.kind === "conv") && <Sw fill="var(--neg)" label={t["leg.conv"]} />}
        {res.rows.some((r) => r.kind === "pw") && <Sw fill="color-mix(in oklab, var(--neg) 45%, var(--surface))" label={t["leg.pw"]} />}
        {res.rows.some((r) => r.kind === "dw") && <Sw fill="var(--pos)" label={t["leg.dw"]} />}
        {res.cfg.se && <Sw fill="var(--lead)" label={t["leg.se"]} />}
        {res.skip !== "none" && (
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <svg width={16} height={10} aria-hidden="true"><line x1={0} x2={16} y1={5} y2={5} stroke="var(--ok)" strokeWidth={2.2} /></svg>{t["leg.skip"]}
          </span>
        )}
        <span>{t["leg.width"]}</span>
      </div>

      {/* ---------- per-layer table ---------- */}
      <p style={{ fontSize: 13, color: "var(--muted)", margin: "14px 0 4px" }}>{fmt(t["table.title"], { dtype: t[`dtype.${cfg.bytes}`] })}</p>
      <div className="table-wrap" style={{ border: "1px solid var(--border)", borderRadius: 8 }}>
        <table className="cnn-tbl" style={{ borderCollapse: "collapse", width: "100%" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid var(--border)", color: "var(--muted)" }}>
              <th style={{ textAlign: "left", padding: "4px 6px", fontWeight: 600, verticalAlign: "bottom" }}>{t["table.layer"]}</th>
              <th style={{ textAlign: "right", padding: "4px 6px", fontWeight: 600, verticalAlign: "bottom" }}>{t["table.params"]}</th>
              <th style={{ textAlign: "right", padding: "4px 6px", fontWeight: 600, verticalAlign: "bottom" }}>MACs</th>
              <th style={{ textAlign: "right", padding: "4px 6px", fontWeight: 600, verticalAlign: "bottom" }}>{t["table.mem"]}</th>
              <th style={{ textAlign: "right", padding: "4px 6px", fontWeight: 600, verticalAlign: "bottom" }}>{t["table.int"]}</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r) => (
              <tr key={r.id} style={{ borderBottom: "1px solid var(--border)" }}>
                <td className="nm" style={{ padding: "3px 5px", lineHeight: 1.25 }} title={tip(r)}>{name(r)}</td>
                {cell(r.params, mx.p, r.params ? cmp(r.params) : "0")}
                {cell(r.macs, mx.m, r.macs ? cmp(r.macs) : "—")}
                {cell(r.outBytes, mx.a, B(r.outBytes), "var(--pos)")}
                {cell(r.intensity, mx.i, sig(r.intensity), "var(--ok)")}
              </tr>
            ))}
            <tr style={{ fontWeight: 650 }}>
              <td style={{ padding: "4px 6px" }}>{t["table.total"]}</td>
              <td style={{ textAlign: "right", padding: "4px 5px", whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{cmp(tot.params)}</td>
              <td style={{ textAlign: "right", padding: "4px 5px", whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{cmp(tot.macs)}</td>
              <td style={{ textAlign: "right", padding: "4px 5px", whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{B(tot.actTotal)}</td>
              <td style={{ textAlign: "right", padding: "4px 5px", whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{sig(tot.intensity)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "4px 0 0" }}>{t["table.note"]}</p>

      {/* ---------- totals ---------- */}
      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.params"]}</div><div className="v">{n0(tot.params)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t[cfg.type === "convnext" ? "stat.params_sub_ln" : "stat.params_sub"], { norm: n0(tot.normParams), buf: n0(tot.bnBuffers) })}</div></div>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">MACs</div><div className="v">{cmp(tot.macs)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.macs_sub"], { flops: cmp(2 * tot.macs) })}</div></div>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.peak"]}</div><div className="v">{B(tot.actPeak)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t[res.skip === "none" ? "stat.peak_sub_noskip" : "stat.peak_sub"], { input: B(tot.inputBytes) })}</div></div>
        <div className="stat" style={{ flex: "1 1 130px", minWidth: 0 }}><div className="k">{t["stat.int"]}</div><div className="v">{sig(tot.intensity)}</div>
          <div style={{ fontSize: 12, color: "var(--muted)" }}>{fmt(t["stat.int_sub"], { flops: cmp(tot.flops), moved: B(tot.bytesMoved) })}</div></div>
      </div>
      {rf && (
        <p style={{ fontSize: 13, margin: "10px 0 0" }}>
          {fmt(t["rf.line"], { C: cfg.c, two: n0(rf[0].stacked), five: n0(rf[0].single), three: n0(rf[1].stacked), seven: n0(rf[1].single) })}
        </p>
      )}

      {/* ---------- compound scaling ---------- */}
      <div style={{ border: `1px solid ${tour === 4 ? "var(--accent)" : "var(--border)"}`, borderRadius: 8, padding: "8px 10px", marginTop: 14, background: "var(--surface-2)" }}>
        <p style={{ margin: "0 0 2px", fontWeight: 650, fontSize: 14 }}>{t["cs.title"]}</p>
        <p style={{ margin: "0 0 6px", fontSize: 13, color: "var(--muted)" }}>{fmt(t["cs.sub"], { a: EFF.alpha, b: EFF.beta, g: EFF.gamma, base: cs.base.toFixed(4) })}</p>
        <div className="controls" style={{ margin: "4px 0" }}>
          <label style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 220px", minWidth: 0 }}>
            <span style={{ flex: "none" }}>φ</span>
            <strong style={{ minWidth: 16, flex: "none", fontVariantNumeric: "tabular-nums" }}>{cfg.phi}</strong>
            <input type="range" min={0} max={7} step={1} value={cfg.phi} onChange={(e) => set({ phi: +e.target.value })} aria-label={t["cs.phi_aria"]}
              style={{ flex: 1, minWidth: 0, maxWidth: 300 }} />
          </label>
        </div>
        <p style={{ margin: "2px 0 8px", fontSize: 13.5, fontFamily: "var(--mono)", overflowWrap: "anywhere" }}>
          {fmt(t["cs.formula"], { phi: cfg.phi, d: cs.d.toFixed(2), w: cs.w.toFixed(2), r: cs.r.toFixed(2), F: cs.flops.toFixed(2), pow2: cs.pow2 })}
        </p>
        <div className="table-wrap">
          <table className="cnn-cs" style={{ borderCollapse: "collapse", width: "100%" }}>
            <thead><tr style={{ color: "var(--muted)", borderBottom: "1px solid var(--border)" }}>
              <th style={{ textAlign: "left", padding: "3px 4px", fontWeight: 600, verticalAlign: "bottom" }}>{t["cs.how"]}</th>
              <th style={{ textAlign: "right", padding: "3px 4px", fontWeight: 600, verticalAlign: "bottom" }}>{t["cs.d"]}</th>
              <th style={{ textAlign: "right", padding: "3px 4px", fontWeight: 600, verticalAlign: "bottom" }}>{t["cs.w"]}</th>
              <th style={{ textAlign: "right", padding: "3px 4px", fontWeight: 600, verticalAlign: "bottom" }}>{t["cs.r"]}</th>
            </tr></thead>
            <tbody>
              {([
                ["compound", cs.d, cs.w, cs.r],
                ["depth", cs.depthOnly, 1, 1],
                ["width", 1, cs.widthOnly, 1],
                ["res", 1, 1, cs.resOnly],
              ] as const).map(([k, d, ww, r]) => (
                <tr key={k} style={{ borderBottom: "1px solid var(--border)", fontWeight: k === "compound" ? 650 : 400 }}>
                  <td style={{ padding: "3px 6px" }}>{t[`cs.row.${k}`]}</td>
                  {[d, ww, r].map((v, i) => (
                    <td key={i} style={{ textAlign: "right", padding: "3px 4px", fontVariantNumeric: "tabular-nums", color: v === 1 ? "var(--muted)" : "var(--text)" }}>×{v.toFixed(2)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "6px 0 0" }}>{fmt(t["cs.note"], { F: cs.flops.toFixed(2) })}</p>
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Sw({ fill, label }: { fill: string; label: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <svg width={12} height={12} aria-hidden="true"><rect width={12} height={12} rx={2} fill={fill} stroke="var(--border)" /></svg>{label}
    </span>
  );
}
