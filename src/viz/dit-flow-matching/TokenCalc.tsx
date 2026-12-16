import { useState } from "react";
import { fmt } from "../../i18n/locales";
import { BASELINE_TOKENS, PRESETS, attnFlops, tokenCount, type TokenSettings } from "./logic";

const D_MODEL = 3072; // width used for the FLOP line (SD3-2B-class is smaller; FLUX.1, HunyuanVideo use 3072)
const FPS = [8, 16, 24];
const nf = (v: number) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");
const big = (v: number) => (v >= 100 ? nf(v) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
const same = (a: TokenSettings, b: TokenSettings) => (Object.keys(a) as (keyof TokenSettings)[]).every((k) => a[k] === b[k]);

function Seg({ label, vals, cur, set, show = String }: { label: string; vals: number[]; cur: number; set: (v: number) => void; show?: (v: number) => string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, maxWidth: "100%" }}>
      {label}
      <span className="seg" role="group" aria-label={label}>
        {vals.map((v) => <button key={v} aria-pressed={cur === v} onClick={() => set(v)}>{show(v)}</button>)}
      </span>
    </span>
  );
}

function Slider({ label, value, min, max, step, aria, onChange, shown }: {
  label: string; value: number; min: number; max: number; step: number; aria: string; onChange: (v: number) => void; shown: string;
}) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
      <span style={{ width: 70, flex: "none" }}>{label}</span>
      <strong style={{ width: 74, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      <input style={{ flex: 1, minWidth: 0 }} type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(+e.target.value)} aria-label={aria} />
    </label>
  );
}

/** Log-scale bar: 1× at the left, 10⁵× at the right. */
function Bar({ label, ratio, color }: { label: string; ratio: number; color: string }) {
  const max = 5;
  const w = Math.max(0, Math.min(1, Math.log10(Math.max(ratio, 1e-9)) / max));
  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(90px, auto) minmax(0, 1fr) 80px", gap: 8, alignItems: "center", fontSize: 13 }}>
      <span>{label}</span>
      <div style={{ position: "relative", height: 14, background: "var(--surface-2)", borderRadius: 4, overflow: "hidden" }}>
        <div style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: `${w * 100}%`, background: color, borderRadius: 4, transition: "width .25s ease" }} />
      </div>
      <strong style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{ratio < 1 ? ratio.toFixed(2) : big(ratio)}×</strong>
    </div>
  );
}

/** t = strings from src/i18n/viz/dit-flow-matching.yaml under "tokens." */
export default function TokenCalc({ t }: { t: Record<string, string> }) {
  const [s, setS] = useState<TokenSettings>(PRESETS.hunyuan);
  const [fps, setFps] = useState(24);
  const set = (patch: Partial<TokenSettings>) => setS({ ...s, ...patch });
  const c = tokenCount(s);
  const lin = c.tokens / BASELINE_TOKENS;
  const att = lin * lin;
  const tf = attnFlops(c.tokens, D_MODEL) / 1e12;
  const video = s.frames > 1;
  const preset = Object.entries(PRESETS).find(([, v]) => same(v, s))?.[0];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]} style={{ flexWrap: "wrap" }}>
          {Object.entries(PRESETS).map(([k, v]) => (
            <button key={k} aria-pressed={preset === k} onClick={() => setS(v)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
      </div>
      {preset && <p className="viz-sub" style={{ margin: "0 0 8px" }}>{t[`src.${preset}`]}</p>}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))", gap: "8px 24px", fontSize: 14, margin: "8px 0" }}>
        <Slider label={t["width"]} value={s.width} min={256} max={1920} step={16} aria={t["width_aria"]} shown={`${s.width} px`} onChange={(v) => set({ width: v })} />
        <Slider label={t["height"]} value={s.height} min={256} max={1088} step={16} aria={t["height_aria"]} shown={`${s.height} px`} onChange={(v) => set({ height: v })} />
        <Slider label={t["frames"]} value={s.frames} min={1} max={257} step={4} aria={t["frames_aria"]}
          shown={video ? `${s.frames}` : t["image"]} onChange={(v) => set({ frames: v })} />
        {video && <span style={{ alignSelf: "center", color: "var(--muted)" }}>{fmt(t["seconds"], { s: (s.frames / fps).toFixed(1), fps })}</span>}
      </div>
      <div className="controls">
        <Seg label={t["vae_s"]} vals={[8, 16, 32]} cur={s.vaeS} set={(v) => set({ vaeS: v })} show={(v) => `×${v}`} />
        <Seg label={t["vae_t"]} vals={[1, 4, 8]} cur={s.vaeT} set={(v) => set({ vaeT: v })} show={(v) => `×${v}`} />
      </div>
      <div className="controls">
        <Seg label={t["patch_s"]} vals={[1, 2, 4]} cur={s.patchS} set={(v) => set({ patchS: v })} />
        <Seg label={t["patch_t"]} vals={[1, 2]} cur={s.patchT} set={(v) => set({ patchT: v })} />
        {video && <Seg label={t["fps"]} vals={FPS} cur={fps} set={setFps} />}
      </div>

      <div style={{ marginTop: 10, padding: "10px 12px", background: "var(--surface-2)", borderRadius: 8, fontSize: 13.5, fontFamily: "var(--mono)", overflowWrap: "anywhere" }}>
        {video && s.vaeT > 1 && <div>{fmt(t["f.lat_t"], { f: s.frames, ct: s.vaeT, lt: c.latT })}</div>}
        <div>{fmt(t["f.lat_hw"], { h: s.height, w: s.width, cs: s.vaeS, lh: c.latH, lw: c.latW })}</div>
        <div>{fmt(t["f.grid"], { lt: c.latT, lh: c.latH, lw: c.latW, pt: s.patchT, ps: s.patchS, gt: c.gT, gh: c.gH, gw: c.gW })}</div>
        <div><strong>{fmt(t["f.tokens"], { gt: c.gT, gh: c.gH, gw: c.gW, n: nf(c.tokens) })}</strong></div>
        {!c.exact && <div style={{ color: "var(--warn)", fontFamily: "var(--font)", marginTop: 4 }}>{t["not_exact"]}</div>}
      </div>

      <div className="stat-row" style={{ marginTop: 12 }}>
        <div className="stat"><div className="k">{t["stat.tokens"]}</div><div className="v">{nf(c.tokens)}</div></div>
        <div className="stat"><div className="k">{t["stat.per_frame"]}</div><div className="v">{nf(c.perFrame)}</div></div>
        <div className="stat"><div className="k">{fmt(t["stat.flops"], { d: D_MODEL })}</div><div className="v">{tf >= 1 ? `${big(tf)} TFLOP` : `${(tf * 1000).toFixed(1)} GFLOP`}</div></div>
      </div>

      <p className="viz-sub" style={{ margin: "12px 0 6px" }}>{t["vs_base"]}</p>
      <div style={{ display: "grid", gap: 6 }} role="img" aria-label={fmt(t["bars_aria"], { lin: big(lin), att: big(att) })}>
        <Bar label={t["bar.lin"]} ratio={lin} color="var(--accent)" />
        <Bar label={t["bar.att"]} ratio={att} color="var(--bad)" />
      </div>
      <p className="viz-sub" style={{ marginTop: 10 }}>{t["note"]}</p>
    </div>
  );
}
