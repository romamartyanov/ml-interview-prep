import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { encode, FORMATS, FORMAT_IDS, maxValue, minSubnormal, stepNearOne, totalBits, type NumFormat } from "./logic";

const PRESETS = ["0.1", "3.3", "-1.75", "300", "1000", "0.0003"];

/** Short human-readable number: plain for ordinary sizes, a×10^b for very big or very small. */
export function fmtNum(x: number, sig = 8): string {
  if (x === 0) return "0";
  if (!Number.isFinite(x)) return String(x);
  const a = Math.abs(x);
  if (a >= 1e6 || a < 1e-4) {
    const [m, e] = x.toExponential(Math.min(sig, 4) - 1).split("e");
    return `${m.replace(/\.?0+$/, "")} × 10^${Number(e)}`;
  }
  return String(Number(x.toPrecision(sig)));
}

const COLORS = { sign: "var(--warn)", exp: "var(--accent)", mant: "var(--ok)", int: "var(--ok)" };

/** t = strings from src/i18n/viz/quantization.yaml under "bits." */
export default function BitLayoutExplorer({ t }: { t: Record<string, string> }) {
  const [fid, setFid] = useState("bf16");
  const [raw, setRaw] = useState("3.3");
  const f: NumFormat = FORMATS[fid];
  const x = Number(raw.trim().replace(",", "."));
  const valid = raw.trim() !== "" && Number.isFinite(x);
  const enc = useMemo(() => (valid ? encode(x, f) : null), [x, f, valid]);
  const n = totalBits(f);

  // one cell per bit, coloured by field
  const kinds: (keyof typeof COLORS)[] = f.type === "int"
    ? ["sign", ...Array(f.bits - 1).fill("int")]
    : ["sign", ...Array(f.e).fill("exp"), ...Array(f.m).fill("mant")];
  const cw = 22, ch = 30, gap = 2;
  const W = n * (cw + gap);

  const err = enc ? enc.value - x : 0;
  const rel = enc && x !== 0 ? Math.abs(err / x) * 100 : 0;

  let formula = "";
  if (enc && f.type === "float") {
    const s = `(−1)^${enc.sign}`;
    if (enc.value === 0) formula = t["formula.zero"];
    else if (enc.subnormal) formula = `${s} × 2^(1 − ${f.bias}) × (${enc.mantField}/${2 ** f.m}) = ${fmtNum(enc.value, 10)}`;
    else formula = `${s} × 2^(${enc.expField} − ${f.bias}) × (1 + ${enc.mantField}/${2 ** f.m}) = ${fmtNum(enc.value, 10)}`;
  } else if (enc && f.type === "int") {
    formula = fmt(t["formula.int"], { n: f.bits, v: enc.value });
  }

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["format_aria"]}>
          {FORMAT_IDS.map((k) => <button key={k} aria-pressed={k === fid} onClick={() => setFid(k)}>{t[`fmt.${k}`]}</button>)}
        </span>
      </div>
      <div className="controls">
        <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span>{t["input"]}</span>
          <input type="text" inputMode="decimal" value={raw} onChange={(e) => setRaw(e.target.value)} aria-label={t["input"]}
            style={{ width: 120, padding: "4px 8px", border: "1px solid var(--border)", borderRadius: 6, background: "var(--surface)", color: "var(--text)", font: "inherit" }} />
        </label>
        <span style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {PRESETS.map((p) => <button key={p} className="btn" style={{ padding: "2px 8px", fontSize: 13 }} onClick={() => setRaw(p)}>{p}</button>)}
        </span>
      </div>

      {/* bit cells */}
      <svg viewBox={`0 0 ${W} ${ch + 22}`} width="100%" style={{ display: "block", maxWidth: W * 1.25, margin: "8px 0 4px", fontFamily: "var(--mono, monospace)" }}
        role="img" aria-label={enc ? fmt(t["bits_aria"], { bits: enc.bits }) : t["invalid"]}>
        {kinds.map((k, i) => {
          const b = enc ? enc.bits[i] : "·";
          return (
            <g key={i}>
              <rect x={i * (cw + gap)} y={0} width={cw} height={ch} rx={3}
                style={{ fill: `color-mix(in oklab, ${COLORS[k]} ${b === "1" ? 55 : 16}%, var(--surface))`, stroke: COLORS[k], strokeWidth: 1, transition: "fill .2s" }} />
              <text x={i * (cw + gap) + cw / 2} y={ch / 2 + 5} textAnchor="middle" fontSize={14} fontWeight={b === "1" ? 700 : 400} fill="var(--text)">{b}</text>
            </g>
          );
        })}
        {/* field brackets */}
        {(f.type === "int"
          ? [["sign", 0, 1], ["int", 1, n]]
          : [["sign", 0, 1], ["exp", 1, 1 + f.e], ["mant", 1 + f.e, n]]
        ).filter(([, a, b]) => (b as number) > (a as number)).map(([k, a, b]) => {
          const x0 = (a as number) * (cw + gap), x1 = (b as number) * (cw + gap) - gap;
          const label = (b as number) - (a as number) >= 4 ? t[`field.${k}`] : t[`field.${k}.short`];
          return (
            <g key={k as string}>
              <line x1={x0} x2={x1} y1={ch + 5} y2={ch + 5} stroke={COLORS[k as keyof typeof COLORS]} strokeWidth={2} />
              <text x={(x0 + x1) / 2} y={ch + 19} textAnchor="middle" fontSize={11} fill="var(--muted)">{label}</text>
            </g>
          );
        })}
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginBottom: 8 }}>
        <span><Swatch c={COLORS.sign} /> {t["field.sign"]} (1)</span>
        {f.type === "float" ? (
          <>
            <span><Swatch c={COLORS.exp} /> {fmt(t["legend.exp"], { n: f.e })}</span>
            <span><Swatch c={COLORS.mant} /> {fmt(t["legend.mant"], { n: f.m })}</span>
          </>
        ) : <span><Swatch c={COLORS.int} /> {fmt(t["legend.int"], { n: f.bits - 1 })}</span>}
      </div>

      {enc ? (
        <>
          <p style={{ fontSize: 13.5, margin: "4px 0 10px", overflowWrap: "anywhere", fontVariantNumeric: "tabular-nums" }}>{formula}</p>
          <div className="stat-row">
            <div className="stat"><div className="k">{t["stat.stored"]}</div><div className="v" style={{ color: "var(--accent)", overflowWrap: "anywhere" }}>{fmtNum(enc.value, 10)}</div></div>
            <div className="stat"><div className="k">{t["stat.err"]}</div><div className="v" style={{ overflowWrap: "anywhere" }}>{fmtNum(err, 3)}{x !== 0 && <span style={{ fontSize: 13, color: "var(--muted)" }}> ({rel < 0.01 && rel > 0 ? "<0.01" : fmtNum(rel, 3)}%)</span>}</div></div>
            <div className="stat"><div className="k">{t["stat.max"]}</div><div className="v">{fmtNum(maxValue(f), 4)}</div></div>
            <div className="stat"><div className="k">{t["stat.step"]}</div><div className="v">{fmtNum(stepNearOne(f), 4)}</div></div>
            {f.type === "float" && <div className="stat"><div className="k">{t["stat.tiny"]}</div><div className="v">{fmtNum(minSubnormal(f), 3)}</div></div>}
          </div>
          <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }} aria-live="polite">
            {enc.overflow ? t["note.overflow"]
              : enc.underflow ? t["note.underflow"]
              : enc.subnormal ? t["note.subnormal"]
              : f.type === "int" ? t["note.int"]
              : t[`note.${fid}`]}
          </p>
        </>
      ) : <p className="viz-sub" style={{ color: "var(--bad)" }}>{t["invalid"]}</p>}
    </div>
  );
}

function Swatch({ c }: { c: string }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, background: `color-mix(in oklab, ${c} 55%, var(--surface))`, border: `1px solid ${c}`, verticalAlign: -1, marginRight: 2 }} />;
}
