import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { TOY_LOGITS as L, TOY_PROMPT, TOY_TOKENS as TOK, entropyBits, pipeline, sampleMany, type Settings } from "./logic";

const N = TOK.length;
const PRESETS: Record<string, Settings> = {
  greedy: { temperature: 0, topK: N, topP: 1, minP: 0 },
  precise: { temperature: 0.2, topK: N, topP: 1, minP: 0 },
  balanced: { temperature: 0.7, topK: N, topP: 0.9, minP: 0 },
  creative: { temperature: 1.2, topK: N, topP: 1, minP: 0.05 },
  raw: { temperature: 1, topK: N, topP: 1, minP: 0 },
};
const pct = (v: number) => (v === 0 ? "0%" : v < 0.001 ? "<0.1%" : v < 0.1 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`);
const same = (a: Settings, b: Settings) => a.temperature === b.temperature && a.topK === b.topK && a.topP === b.topP && a.minP === b.minP;

function Slider({ label, value, shown, min, max, step, aria, onChange }: {
  label: string; value: number; shown: string; min: number; max: number; step: number; aria: string; onChange: (v: number) => void;
}) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
      <span style={{ width: 84, flex: "none" }}>{label}</span>
      <strong style={{ width: 78, flex: "none", fontVariantNumeric: "tabular-nums" }}>{shown}</strong>
      <input style={{ flex: 1, minWidth: 0 }} type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(+e.target.value)} aria-label={aria} />
    </label>
  );
}

/** t = strings from src/i18n/viz/decoding.yaml under "play." */
export default function SamplingPlayground({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [s, setS] = useState<Settings>(PRESETS.raw);
  const [seed, setSeed] = useState<number | null>(null);
  const r = useMemo(() => pipeline(L, s), [s]);
  const samples = useMemo(() => (seed == null ? null : sampleMany(r.final, 20, seed)), [r, seed]);
  const counts = useMemo(() => {
    const c = Array(N).fill(0);
    samples?.forEach((i) => c[i]++);
    return c;
  }, [samples]);

  const set = (patch: Partial<Settings>) => setS({ ...s, ...patch });
  const scale = Math.max(...r.p0, ...r.final, ...r.pT.filter((_, i) => r.cut[i]));
  const w = (v: number) => `${(v / scale) * 100}%`;
  const tr = reduce ? undefined : "width .25s ease";
  const off = t["off"];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["preset_aria"]}>
          {Object.entries(PRESETS).map(([k, v]) => (
            <button key={k} aria-pressed={same(s, v)} onClick={() => setS(v)}>{t[`preset.${k}`]}</button>
          ))}
        </span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "8px 24px", fontSize: 14, margin: "12px 0 10px" }}>
        <Slider label={t["temperature"]} value={s.temperature} min={0} max={2} step={0.05} aria={t["aria.temperature"]}
          shown={s.temperature === 0 ? t["greedy_value"] : s.temperature.toFixed(2)} onChange={(v) => set({ temperature: v })} />
        <Slider label={t["top_k"]} value={Math.min(s.topK, N)} min={1} max={N} step={1} aria={t["aria.top_k"]}
          shown={s.topK >= N ? off : String(s.topK)} onChange={(v) => set({ topK: v })} />
        <Slider label={t["top_p"]} value={s.topP} min={0.05} max={1} step={0.05} aria={t["aria.top_p"]}
          shown={s.topP >= 1 ? off : s.topP.toFixed(2)} onChange={(v) => set({ topP: v })} />
        <Slider label={t["min_p"]} value={s.minP} min={0} max={0.5} step={0.01} aria={t["aria.min_p"]}
          shown={s.minP <= 0 ? off : s.minP.toFixed(2)} onChange={(v) => set({ minP: v })} />
      </div>
      <p className="viz-sub" style={{ margin: "0 0 8px" }}>{t["order"]}</p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginBottom: 6 }}>
        <span><span style={{ display: "inline-block", width: 18, height: 4, borderRadius: 2, background: "var(--muted)", opacity: 0.55, verticalAlign: "middle", marginRight: 5 }} />{t["legend.orig"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 9, borderRadius: 2, background: "var(--accent)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.final"]}</span>
        <span><span style={{ display: "inline-block", width: 18, height: 9, borderRadius: 2, border: "1.5px dashed var(--bad)", verticalAlign: "middle", marginRight: 5 }} />{t["legend.cut"]}</span>
      </div>

      <div role="img" aria-label={fmt(t["chart_aria"], { k: r.kept })}
        style={{ fontFamily: "var(--mono)", fontSize: 13, display: "grid", gridTemplateColumns: "minmax(58px, auto) minmax(0, 1fr) 48px 26px", columnGap: 8, rowGap: 3, alignItems: "center" }}>
        <span style={{ gridColumn: "1 / -1", color: "var(--muted)", fontSize: 12.5, marginBottom: 2 }}>“{TOY_PROMPT} …”</span>
        {TOK.map((tok, i) => {
          const c = r.cut[i];
          return (
            <div key={tok} style={{ display: "contents" }} aria-label={fmt(t["row_aria"], { token: tok, p0: pct(r.p0[i]), final: pct(r.final[i]) })}>
              <span style={{ color: c ? "var(--muted)" : "var(--text)", textDecoration: c ? "line-through" : undefined, whiteSpace: "nowrap" }}>{tok}</span>
              <div style={{ position: "relative", height: 18, overflow: "hidden" }}>
                <div style={{ position: "absolute", left: 0, top: 0, height: 4, borderRadius: 2, background: "var(--muted)", opacity: 0.55, width: w(r.p0[i]), transition: tr }} />
                {c ? (
                  <>
                    <div style={{ position: "absolute", left: 0, top: 6, height: 11, boxSizing: "border-box", borderRadius: 2, border: "1.5px dashed var(--bad)", width: w(r.pT[i]), minWidth: 3, transition: tr }} />
                    <span style={{ position: "absolute", left: `calc(${w(r.pT[i])} + 6px)`, top: 3, fontSize: 11, color: "var(--bad)", fontFamily: "var(--font)", whiteSpace: "nowrap" }}>{t[`cut.${c}`]}</span>
                  </>
                ) : (
                  <div style={{ position: "absolute", left: 0, top: 6, height: 11, borderRadius: 2, background: "var(--accent)", width: w(r.final[i]), minWidth: 2, transition: tr }} />
                )}
              </div>
              <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums", color: c ? "var(--muted)" : "var(--text)", fontWeight: c ? 400 : 600 }}>{pct(r.final[i])}</span>
              <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums", color: "var(--accent)", fontSize: 12 }}>{samples && counts[i] ? `×${counts[i]}` : ""}</span>
            </div>
          );
        })}
      </div>

      <div className="stat-row" style={{ marginTop: 14 }}>
        <div className="stat"><div className="k">{t["stat.kept"]}</div><div className="v">{r.kept} / {N}</div></div>
        <div className="stat"><div className="k">{t["stat.entropy"]}</div><div className="v">{entropyBits(r.p0).toFixed(2)} → {entropyBits(r.final).toFixed(2)}</div></div>
        <div className="stat"><div className="k">{t["stat.removed"]}</div><div className="v">{pct(r.removedMass)}</div></div>
        <div className="stat"><div className="k">{t["stat.top"]}</div><div className="v">{pct(r.p0[0])} → {pct(r.final[0])}</div></div>
      </div>

      <div className="controls" style={{ marginTop: 14 }}>
        <button className="btn primary" onClick={() => setSeed((seed ?? 0) + 1)}>{seed == null ? t["sample"] : t["sample_again"]}</button>
        {seed != null && <span style={{ fontSize: 13, color: "var(--muted)" }}>{fmt(t["seed"], { seed })}</span>}
      </div>
      {samples && (
        <div aria-label={t["samples_aria"]} style={{ display: "flex", flexWrap: "wrap", gap: 5, fontFamily: "var(--mono)", fontSize: 13 }}>
          {samples.map((i, j) => {
            const rare = r.final[i] < 0.05;
            return (
              <span key={j} title={rare ? t["rare"] : undefined}
                style={{ padding: "2px 8px", borderRadius: 6, background: i === 0 ? "var(--accent-soft)" : "var(--surface-2)", color: i === 0 ? "var(--accent)" : "var(--text)", border: `1px solid ${rare ? "var(--warn)" : "transparent"}` }}>
                {TOK[i]}
              </span>
            );
          })}
        </div>
      )}
      {samples?.some((i) => r.final[i] < 0.05) && (
        <p style={{ fontSize: 12.5, color: "var(--muted)", margin: "6px 0 0" }}>
          <span style={{ display: "inline-block", width: 14, height: 10, borderRadius: 3, border: "1px solid var(--warn)", verticalAlign: "middle", marginRight: 5 }} />{t["rare"]}
        </p>
      )}
      <p className="viz-sub" style={{ marginTop: 12 }}>{t["note"]}</p>
    </div>
  );
}
