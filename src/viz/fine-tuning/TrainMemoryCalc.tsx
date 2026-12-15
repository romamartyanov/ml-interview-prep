import { useReducedMotion } from "motion/react";
import { useMemo, useState } from "react";
import { fmt } from "../../i18n/locales";
import { fmtCount, fmtGB, MODELS, trainMemory, type Method, type Optim, type Precision, type Shard } from "./logic";

type ModelKey = keyof typeof MODELS;
const METHODS: Method[] = ["full", "lora", "qlora"];
const OPTIMS: Optim[] = ["adam", "adam8"];
const PRECISIONS: Precision[] = ["mixed", "fp32"];
const SHARDS: Shard[] = ["none", "z1", "z2", "z3"];
const GPU_COUNTS = [1, 2, 4, 8, 16, 64];
const GPU_SIZES = [24, 48, 80];
const RANKS = [8, 16, 64];
const LOG_B = { min: 0, max: 6 }; // 1 … 64
const LOG_S = { min: 9, max: 15 }; // 512 … 32k

/** t = strings from src/i18n/viz/fine-tuning.yaml under "mem." */
export default function TrainMemoryCalc({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [model, setModel] = useState<ModelKey>("7b");
  const [method, setMethod] = useState<Method>("full");
  const [optim, setOptim] = useState<Optim>("adam");
  const [precision, setPrecision] = useState<Precision>("mixed");
  const [shard, setShard] = useState<Shard>("none");
  const [gpus, setGpus] = useState(1);
  const [ckpt, setCkpt] = useState(true);
  const [rank, setRank] = useState(16);
  const [gpuGB, setGpuGB] = useState(80);
  const [logB, setLogB] = useState(0);
  const [logS, setLogS] = useState(11);
  const microBatch = 2 ** logB;
  const seq = 2 ** logS;
  const m = MODELS[model];
  const r = useMemo(
    () => trainMemory({ model: m, method, optim, precision, shard, gpus, checkpointing: ckpt, microBatch, seq, rank, gpuGB }),
    [m, method, optim, precision, shard, gpus, ckpt, microBatch, seq, rank, gpuGB],
  );

  const scale = Math.max(r.gpu, r.total);
  const segs = [
    { key: "weights", v: r.weights, bg: "var(--neg)" },
    { key: "grads", v: r.grads, bg: "var(--ok)" },
    { key: "optim", v: r.optimizer, bg: "var(--pos)" },
    { key: "act", v: r.activations, bg: "repeating-linear-gradient(45deg, var(--accent) 0 4px, var(--accent-soft) 4px 7px)" },
  ];
  const gpuX = (r.gpu / scale) * 100;
  const verdictColor = r.verdict === "fits" ? "var(--ok)" : r.verdict === "tight" ? "var(--warn)" : "var(--bad)";

  const seg = <T extends string | number>(label: string, opts: T[], value: T, set: (v: T) => void, name: (v: T) => string) => (
    <label style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <span className="seg" role="group" aria-label={label}>
        {opts.map((o) => <button key={String(o)} aria-pressed={value === o} onClick={() => set(o)}>{name(o)}</button>)}
      </span>
    </label>
  );
  const slider = (label: string, shown: string, value: number, lim: { min: number; max: number }, set: (v: number) => void) => (
    <label style={{ display: "flex", flexDirection: "column", gap: 2, flex: "1 1 220px", minWidth: 0 }}>
      <span>{label}: <strong style={{ fontVariantNumeric: "tabular-nums" }}>{shown}</strong></span>
      <input style={{ width: "100%" }} type="range" min={lim.min} max={lim.max} step={1} value={value} onChange={(e) => set(+e.target.value)} aria-label={label} />
    </label>
  );

  const shardNote = shard === "none" || gpus === 1 ? t["shard_note.none"] : t[`shard_note.${shard}`];

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        {seg(t["model"], Object.keys(MODELS) as ModelKey[], model, setModel, (k) => t[`model.${k}`])}
        {seg(t["method"], METHODS, method, setMethod, (k) => t[`method.${k}`])}
        {method !== "full" && seg(t["rank"], RANKS, rank, setRank, (k) => String(k))}
      </div>
      <div className="controls">
        {seg(t["optim"], OPTIMS, optim, setOptim, (k) => t[`optim.${k}`])}
        {seg(t["precision"], PRECISIONS, precision, setPrecision, (k) => t[`precision.${k}`])}
        {seg(t["ckpt"], [1, 0], ckpt ? 1 : 0, (v) => setCkpt(v === 1), (v) => (v ? t["on"] : t["off"]))}
      </div>
      <div className="controls">
        {seg(t["shard"], SHARDS, shard, setShard, (k) => t[`shard.${k}`])}
        {seg(t["gpus"], GPU_COUNTS, gpus, setGpus, (k) => String(k))}
        {seg(t["gpu_size"], GPU_SIZES, gpuGB, setGpuGB, (k) => `${k} GB`)}
      </div>
      <div className="controls">
        {slider(t["batch"], String(microBatch), logB, LOG_B, setLogB)}
        {slider(t["seq"], seq >= 1024 ? `${seq / 1024}k` : String(seq), logS, LOG_S, setLogS)}
      </div>

      <div className="stat-row" style={{ marginTop: 6 }}>
        <div className="stat"><div className="k">{t["stat.trainable"]}</div><div className="v">{fmtCount(r.trainable)}</div></div>
        <div className="stat"><div className="k">{t["stat.bytes"]}</div><div className="v">{r.bytesPerTrainable}</div></div>
        <div className="stat"><div className="k">{t["stat.states"]}</div><div className="v">{fmtGB(r.weights + r.grads + r.optimizer)}</div></div>
        <div className="stat"><div className="k">{t["stat.total"]}</div><div className="v" style={{ color: verdictColor }}>{fmtGB(r.total)}</div></div>
      </div>

      <div style={{ marginTop: 16 }}>
        <div style={{ position: "relative", height: 30, display: "flex", gap: 2, background: "var(--surface-2)", borderRadius: 6 }}
          role="img" aria-label={fmt(t["bar_aria"], { total: fmtGB(r.total), gpu: `${gpuGB} GB` })}>
          {segs.map((s) => s.v > 0 && (
            <div key={s.key} title={`${t[`legend.${s.key}`]}: ${fmtGB(s.v)}`}
              style={{ width: `calc(${(s.v / scale) * 100}% - 2px)`, minWidth: 2, background: s.bg, transition: reduce ? "none" : "width .3s", borderRadius: 3 }} />
          ))}
          <div title={t["gpu_line"]} style={{ position: "absolute", left: `calc(${gpuX}% - 1px)`, top: -6, bottom: -6, width: 2, background: "var(--text)" }} />
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px", fontSize: 12.5, color: "var(--muted)", marginTop: 8 }}>
          {segs.map((s) => (
            <span key={s.key}><Swatch bg={s.bg} /> {t[`legend.${s.key}`]}: <strong style={{ color: "var(--text)" }}>{fmtGB(s.v)}</strong></span>
          ))}
          <span><span style={{ display: "inline-block", width: 2, height: 12, background: "var(--text)", verticalAlign: -1, marginRight: 4 }} />{fmt(t["legend.gpu"], { gpu: gpuGB })}</span>
        </div>
        <p style={{ margin: "10px 0 0", fontSize: 14, fontWeight: 600, color: verdictColor }} aria-live="polite">
          {r.verdict === "fits" ? `✓ ${t["fits"]}` : r.verdict === "tight" ? `! ${t["tight"]}` : `✗ ${fmt(t["no_fit"], { over: fmtGB(r.total - r.gpu) })}`}
        </p>
      </div>

      <p style={{ fontSize: 13, color: "var(--muted)", margin: "10px 0 0", overflowWrap: "anywhere" }}>
        {fmt(t[`explain.${method}`], { n: fmtCount(r.trainable), b: r.bytesPerTrainable })} {fmt(shardNote, { n: gpus })}
      </p>
      <p className="viz-sub" style={{ marginTop: 8, marginBottom: 0 }}>{t["note"]}</p>
    </div>
  );
}

function Swatch({ bg }: { bg: string }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, background: bg, verticalAlign: -1, marginRight: 2, border: "1px solid var(--border)" }} />;
}
