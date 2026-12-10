import { motion, useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { ADAM_BYTES, fmtBytes, fmtCount, fmtPct, fullParams, LLAMA2_7B, loraParams, modelLora, trainMemory, type Targets } from "./logic";

// Matrix presets (keys are i18n ids mat.preset.<key>). Shapes are from Llama 2 7B: d = out features, k = in features.
const PRESETS = { attn: { d: 4096, k: 4096 }, mlp: { d: 11008, k: 4096 } } as const;
type Preset = keyof typeof PRESETS | "custom";
const TARGETS: Targets[] = ["qv", "attn", "all"];
const DIM = { min: 256, max: 16384, step: 256 };

// SVG layout. W is drawn with its longer side = BOX; B and A use the same scale, with a minimum thickness so
// that r = 1 is still visible (the real strip would be thinner than a pixel).
const VW = 480, VH = 250, BOX = 190, MIN_T = 4, TOP = 30;

/** t = strings from src/i18n/viz/lora.yaml under "mat." */
export default function LoraMatrices({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [preset, setPreset] = useState<Preset>("attn");
  const [d, setD] = useState(4096);
  const [k, setK] = useState(4096);
  const [logR, setLogR] = useState(3);
  const [targets, setTargets] = useState<Targets>("qv");
  const r = Math.min(2 ** logR, d, k);

  const full = fullParams(d, k);
  const lora = loraParams(d, k, r);
  const model = useMemo(() => modelLora(LLAMA2_7B, targets, r), [targets, r]);
  const mem = trainMemory(LLAMA2_7B.totalParams, model.trainable);

  const pick = (p: Preset) => { setPreset(p); if (p !== "custom") { setD(PRESETS[p].d); setK(PRESETS[p].k); } };

  // geometry
  const s = BOX / Math.max(d, k);
  const wW = k * s, wH = d * s;
  const bW = Math.max(MIN_T, r * s), aH = Math.max(MIN_T, r * s);
  const gap = 44;
  const x0 = Math.max(14, (VW - (2 * wW + gap + bW + 26)) / 2); // centre the drawing
  const xB = x0 + wW + gap, xA = xB + bW + 26;
  const yW = TOP + (BOX - wH) / 2;
  const vw = Math.max(VW, xA + wW + 12); // only grows for tiny matrices with a large r
  const tr = reduce ? { duration: 0 } : { type: "spring" as const, stiffness: 140, damping: 22 };
  const label = (x: number, y: number, txt: string, color = "var(--text)") => (
    <text x={x} y={y} textAnchor="middle" fontSize={20} fontWeight={650} fill={color} style={{ fontFamily: "var(--mono)" }}>{txt}</text>
  );

  const slider = (name: string, value: number, set: (v: number) => void) => (
    <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 200px", minWidth: 0 }}>
      <span>{name}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{value.toLocaleString("en-US")}</strong></span>
      <input style={{ width: "100%" }} type="range" min={DIM.min} max={DIM.max} step={DIM.step} value={value}
        onChange={(e) => { set(+e.target.value); setPreset("custom"); }} aria-label={name} />
    </label>
  );

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {(["attn", "mlp", "custom"] as Preset[]).map((p) => (
            <button key={p} aria-pressed={preset === p} onClick={() => pick(p)}>{t[`preset.${p}`]}</button>
          ))}
        </span>
      </div>
      <div className="controls">
        {slider(t["d"], d, setD)}
        {slider(t["k"], k, setK)}
        <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 200px", minWidth: 0 }}>
          <span>{t["r"]}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{r}</strong></span>
          <input style={{ width: "100%" }} type="range" min={0} max={8} step={1} value={logR} onChange={(e) => setLogR(+e.target.value)} aria-label={t["r"]} />
        </label>
      </div>

      <svg viewBox={`0 0 ${vw} ${VH}`} width="100%" style={{ display: "block", maxWidth: 520, margin: "0 auto" }} role="img"
        aria-label={fmt(t["svg_aria"], { d, k, r })}>
        {/* W, frozen */}
        <motion.rect initial={false} animate={{ x: x0, y: yW, width: wW, height: wH }} transition={tr} rx={4}
          style={{ fill: "color-mix(in oklab, var(--muted) 22%, var(--surface))", stroke: "var(--muted)", strokeWidth: 1.5 }} />
        <motion.g initial={false} animate={{ x: x0 + wW / 2, y: yW + wH / 2 }} transition={tr}>
          <text textAnchor="middle" fontSize={22} fontWeight={650} dy={-2} fill="var(--text)" style={{ fontFamily: "var(--mono)" }}>W</text>
          <text textAnchor="middle" fontSize={16} dy={20} fill="var(--muted)">{t["frozen"]}</text>
        </motion.g>

        <motion.g initial={false} animate={{ x: x0 + wW + gap / 2, y: TOP + BOX / 2 + 7 }} transition={tr}>
          {label(0, 0, "+", "var(--muted)")}
        </motion.g>

        {/* B (d × r) */}
        <motion.rect initial={false} animate={{ x: xB, y: yW, width: bW, height: wH }} transition={tr} rx={2}
          style={{ fill: "color-mix(in oklab, var(--pos) 55%, var(--surface))", stroke: "var(--pos)", strokeWidth: 1.2 }} />
        <motion.g initial={false} animate={{ x: xB + bW / 2, y: yW + wH + 22 }} transition={tr}>{label(0, 0, "B", "var(--pos)")}</motion.g>

        <motion.g initial={false} animate={{ x: xB + bW + 13, y: TOP + BOX / 2 + 7 }} transition={tr}><text textAnchor="middle" fontSize={34} fontWeight={700} dy={4} fill="var(--muted)">·</text></motion.g>

        {/* A (r × k) */}
        <motion.rect initial={false} animate={{ x: xA, y: yW, width: wW, height: aH }} transition={tr} rx={2}
          style={{ fill: "color-mix(in oklab, var(--neg) 55%, var(--surface))", stroke: "var(--neg)", strokeWidth: 1.2 }} />
        <motion.g initial={false} animate={{ x: xA + wW / 2, y: yW + aH + 24 }} transition={tr}>{label(0, 0, "A", "var(--neg)")}</motion.g>

        {/* ghost of the full-size update B·A, to show that the product has W's shape */}
        <motion.rect initial={false} animate={{ x: xA, y: yW, width: wW, height: wH }} transition={tr} rx={4}
          style={{ fill: "none", stroke: "var(--border)", strokeWidth: 1.2, strokeDasharray: "5 5" }} />
        <motion.g initial={false} animate={{ x: xA + wW / 2, y: yW + wH - 12 }} transition={tr}>
          <text textAnchor="middle" fontSize={15} fill="var(--muted)">{t["product"]}</text>
        </motion.g>
      </svg>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 13, color: "var(--muted)", margin: "2px 0 10px", fontVariantNumeric: "tabular-nums" }}>
        <span><Swatch c="var(--muted)" /> W: {d.toLocaleString("en-US")} × {k.toLocaleString("en-US")}</span>
        <span><Swatch c="var(--pos)" /> B: {d.toLocaleString("en-US")} × {r} ({t["b_init"]})</span>
        <span><Swatch c="var(--neg)" /> A: {r} × {k.toLocaleString("en-US")} ({t["a_init"]})</span>
      </div>
      <p className="viz-sub" style={{ margin: "0 0 10px", overflowWrap: "anywhere" }}>
        {fmt(t["formula"], { r, d: d.toLocaleString("en-US"), k: k.toLocaleString("en-US"), n: lora.toLocaleString("en-US") })}
      </p>

      <div className="stat-row">
        <Stat k={t["stat.full"]} v={fmtCount(full)} />
        <Stat k={t["stat.lora"]} v={fmtCount(lora)} />
        <Stat k={t["stat.share"]} v={fmtPct(lora / full)} accent />
        <Stat small k={t["stat.adam"]} v={`${fmtBytes(ADAM_BYTES * full)} → ${fmtBytes(ADAM_BYTES * lora)}`} />
      </div>

      <div style={{ borderTop: "1px solid var(--border)", marginTop: 16, paddingTop: 12 }}>
        <p className="viz-title" style={{ fontSize: 15 }}>{fmt(t["model.title"], { r })}</p>
        <p className="viz-sub" style={{ marginBottom: 6 }}>{t["model.sub"]}</p>
        <div className="controls">
          <span className="seg" role="group" aria-label={t["model.targets_aria"]}>
            {TARGETS.map((x) => <button key={x} aria-pressed={targets === x} onClick={() => setTargets(x)}>{t[`model.targets.${x}`]}</button>)}
          </span>
        </div>
        <div className="stat-row">
          <Stat k={t["model.trainable"]} v={fmtCount(model.trainable)} />
          <Stat k={t["model.share"]} v={fmtPct(model.share)} accent />
          <Stat small k={t["model.adam"]} v={`${fmtBytes(model.adamFull)} → ${fmtBytes(model.adamLora)}`} />
          <Stat k={t["model.file"]} v={fmtBytes(model.adapterBytes)} />
        </div>
        <p style={{ fontSize: 13.5, margin: "10px 0 0" }}>
          {fmt(t["model.memory"], { full: fmtBytes(mem.full), lora: fmtBytes(mem.lora), n: fmtCount(model.trainable) })}
        </p>
      </div>

      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Stat({ k, v, accent, small }: { k: string; v: string; accent?: boolean; small?: boolean }) {
  return (
    <div className="stat"><div className="k">{k}</div>
      <div className="v" style={{ color: accent ? "var(--accent)" : undefined, fontSize: small ? 15 : undefined, whiteSpace: small ? "nowrap" : undefined }}>{v}</div>
    </div>
  );
}

function Swatch({ c }: { c: string }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, verticalAlign: -1, marginRight: 4, background: `color-mix(in oklab, ${c} 55%, var(--surface))`, border: `1px solid ${c}` }} />;
}
