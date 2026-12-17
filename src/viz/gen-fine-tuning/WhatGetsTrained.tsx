import { useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { fmt } from "../../i18n/locales";
import { fileBytes, fmtBytes, fmtCount, METHODS, partState, shareOfBase, trainableParams, type Base, type Method, type Part } from "./logic";

const RANKS = [4, 16, 64, 128];
const VW = 580, VH_FULL = 345, VH_SHORT = 248;

type Box = { x: number; y: number; w: number; h: number };
// Diagram layout (viewBox units). Parts that a method can train have a Part id; the rest are plain inputs/outputs.
const L = {
  prompt: { x: 6, y: 14, w: 92, h: 56 },
  emb: { x: 112, y: 10, w: 132, h: 64 },
  textenc: { x: 258, y: 14, w: 140, h: 56 },
  latent: { x: 6, y: 140, w: 92, h: 60 },
  den: { x: 112, y: 108, w: 306, h: 124 },
  resnet: { x: 122, y: 140, w: 134, h: 80 },
  attn: { x: 266, y: 140, w: 142, h: 80 },
  vae: { x: 432, y: 140, w: 68, h: 60 },
  img: { x: 508, y: 140, w: 66, h: 60 },
  cond: { x: 6, y: 270, w: 92, h: 60 },
  ctrl: { x: 112, y: 266, w: 160, h: 68 },
  imgenc: { x: 300, y: 266, w: 120, h: 68 },
  ref: { x: 432, y: 270, w: 142, h: 60 },
} satisfies Record<string, Box>;
const midY = (b: Box) => b.y + b.h / 2;
const right = (b: Box) => b.x + b.w;

/** t = strings from src/i18n/viz/gen-fine-tuning.yaml under "what." */
export default function WhatGetsTrained({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [m, setM] = useState<Method>("lora");
  const [r, setR] = useState(4);
  const [base, setBase] = useState<Base>("sd15");

  // ?step=N opens method N (0 = textual inversion … 5 = IP-Adapter), for links and screenshots.
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    const n = Number(q.get("step"));
    if (q.has("step") && n >= 0 && n < METHODS.length) setM(METHODS[n]);
  }, []);

  const b: Base = m === "lora" ? base : "sd15";
  const params = trainableParams(m, r, b);
  const share = shareOfBase(params, b);
  const tr = reduce ? "none" : "fill .35s, stroke .35s, opacity .35s";

  const st = (p: Part) => partState(m, p);
  const look = (s: ReturnType<typeof st>) => {
    if (s === "trained") return { fill: "color-mix(in oklab, var(--accent) 30%, var(--surface))", stroke: "var(--accent)", dash: undefined, op: 1 };
    if (s === "new") return { fill: "color-mix(in oklab, var(--pos) 30%, var(--surface))", stroke: "var(--pos)", dash: undefined, op: 1 };
    if (s === "optional") return { fill: "color-mix(in oklab, var(--accent) 10%, var(--surface))", stroke: "var(--accent)", dash: "6 4", op: 1 };
    if (s === "hidden") return { fill: "var(--surface)", stroke: "var(--border)", dash: undefined, op: 0 };
    return { fill: "var(--surface-2)", stroke: "var(--border)", dash: undefined, op: 1 };
  };

  const rect = (bx: Box, s: ReturnType<typeof st> | "io", rx = 8) => {
    const lk = s === "io" ? { fill: "var(--surface)", stroke: "var(--muted)", dash: "3 3", op: 1 } : look(s);
    return <rect x={bx.x} y={bx.y} width={bx.w} height={bx.h} rx={rx}
      style={{ fill: lk.fill, stroke: lk.stroke, strokeWidth: 1.6, strokeDasharray: lk.dash, opacity: lk.op, transition: tr }} />;
  };
  const label = (bx: Box, key: string, op = 1, dy = 0) => {
    const lines = (t[key] ?? key).split("|");
    const cy = bx.y + bx.h / 2 + dy - ((lines.length - 1) * 17) / 2;
    return (
      <text x={bx.x + bx.w / 2} textAnchor="middle" fontSize={14.5} fill="var(--text)" style={{ opacity: op, transition: tr }}>
        {lines.map((ln, i) => <tspan key={i} x={bx.x + bx.w / 2} y={cy + i * 17 + 5}>{ln}</tspan>)}
      </text>
    );
  };
  const arrow = (x1: number, y1: number, x2: number, y2: number, op = 1, color = "var(--muted)") => (
    <line x1={x1} y1={y1} x2={x2} y2={y2} markerEnd="url(#gft-arrow)" style={{ stroke: color, strokeWidth: 1.6, opacity: op, transition: tr }} />
  );

  const ctrlOn = m === "controlnet" || m === "t2i";
  const ipOn = m === "ip";
  const ctrlBox: Box = m === "t2i" ? { ...L.ctrl, w: 130 } : L.ctrl;

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">{t["sub"]}</p>

      <div className="controls">
        <span className="seg" role="group" aria-label={t["method_aria"]}>
          {METHODS.map((x) => <button key={x} aria-pressed={m === x} onClick={() => setM(x)}>{t[`m.${x}`]}</button>)}
        </span>
      </div>
      {m === "lora" && (
        <div className="controls">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span style={{ color: "var(--muted)", fontSize: 14 }}>{t["base"]}</span>
            <span className="seg" role="group" aria-label={t["base"]}>
              {(["sd15", "flux"] as Base[]).map((x) => <button key={x} aria-pressed={base === x} onClick={() => setBase(x)}>{t[`base.${x}`]}</button>)}
            </span>
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span style={{ color: "var(--muted)", fontSize: 14 }}>{t["rank"]}</span>
            <span className="seg" role="group" aria-label={t["rank"]}>
              {RANKS.map((x) => <button key={x} aria-pressed={r === x} onClick={() => setR(x)}>{x}</button>)}
            </span>
          </span>
        </div>
      )}

      <svg viewBox={`0 0 ${VW} ${ctrlOn || ipOn ? VH_FULL : VH_SHORT}`} width="100%" style={{ display: "block", maxWidth: 660, margin: "4px auto 6px" }} role="img"
        aria-label={fmt(t["svg_aria"], { method: t[`m.${m}`] })}>
        <defs>
          <marker id="gft-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" style={{ fill: "var(--muted)" }} />
          </marker>
        </defs>

        {/* text path */}
        {rect(L.prompt, "io")}{label(L.prompt, "p.prompt")}
        {arrow(right(L.prompt), midY(L.prompt), L.emb.x - 2, midY(L.prompt))}
        {rect(L.emb, st("emb"))}
        {[0, 1, 2, 3].map((i) => {
          const sel = i === 2 && m === "ti";
          return <rect key={i} x={L.emb.x + 10} y={L.emb.y + 28 + i * 7} width={L.emb.w - 20} height={5} rx={1.5}
            style={{ fill: sel ? "var(--accent)" : "color-mix(in oklab, var(--muted) 30%, var(--surface))", transition: tr }} />;
        })}
        <text x={L.emb.x + L.emb.w / 2} y={L.emb.y + 20} textAnchor="middle" fontSize={14.5} fill="var(--text)">{t["p.emb"]}</text>
        {m === "ti" && <text x={L.emb.x + L.emb.w - 4} y={L.emb.y + L.emb.h + 16} textAnchor="end" fontSize={13.5} fontWeight={650} fill="var(--accent)">{t["p.emb_new"]}</text>}
        {arrow(right(L.emb), midY(L.prompt), L.textenc.x - 2, midY(L.prompt))}
        {rect(L.textenc, st("textenc"))}{label(L.textenc, "p.textenc")}
        {/* text → cross-attention */}
        {arrow(337, L.textenc.y + L.textenc.h, 337, L.attn.y - 2)}
        <text x={343} y={100} fontSize={12.5} fill="var(--muted)">{t["p.tokens"]}</text>

        {/* denoiser */}
        {rect(L.latent, "io")}{label(L.latent, "p.latent")}
        {arrow(right(L.latent), midY(L.latent), L.den.x - 2, midY(L.latent))}
        <rect x={L.den.x} y={L.den.y} width={L.den.w} height={L.den.h} rx={10} style={{ fill: "none", stroke: "var(--border)", strokeWidth: 1.6 }} />
        <text x={L.den.x + 10} y={L.den.y + 20} fontSize={14} fontWeight={650} fill="var(--text)">{t["p.den"]}</text>
        {rect(L.resnet, st("resnet"))}{label(L.resnet, "p.resnet")}
        {rect(L.attn, st("attn"))}{label(L.attn, "p.attn", 1, m === "lora" || m === "ip" ? -12 : 0)}
        {/* LoRA: thin B·A strips on the attention projections */}
        <g style={{ opacity: st("lora") === "hidden" ? 0 : 1, transition: tr }}>
          <rect x={L.attn.x + 30} y={L.attn.y + 52} width={6} height={20} rx={1.5} style={{ fill: "color-mix(in oklab, var(--pos) 60%, var(--surface))", stroke: "var(--pos)" }} />
          <rect x={L.attn.x + 40} y={L.attn.y + 59} width={24} height={6} rx={1.5} style={{ fill: "color-mix(in oklab, var(--pos) 60%, var(--surface))", stroke: "var(--pos)" }} />
          <text x={L.attn.x + 70} y={L.attn.y + 67} fontSize={13} fontWeight={650} fill="var(--pos)">{t["p.lora"]}</text>
        </g>
        {arrow(right(L.den), midY(L.vae), L.vae.x - 2, midY(L.vae))}
        {rect(L.vae, st("vae"))}{label(L.vae, "p.vae")}
        {arrow(right(L.vae), midY(L.vae), L.img.x - 2, midY(L.vae))}
        {rect(L.img, "io")}{label(L.img, "p.img")}

        {/* control branch: ControlNet / T2I-Adapter */}
        <g style={{ opacity: ctrlOn ? 1 : 0, transition: tr }}>
          {rect(L.cond, "io")}{label(L.cond, "p.cond")}
          {arrow(right(L.cond), midY(L.cond), L.ctrl.x - 2, midY(L.cond))}
          {rect(ctrlBox, "new")}{label(ctrlBox, m === "t2i" ? "p.adapter" : "p.ctrl")}
          {arrow(ctrlBox.x + ctrlBox.w / 2, ctrlBox.y, ctrlBox.x + ctrlBox.w / 2, L.resnet.y + L.resnet.h + 2, 1, "var(--pos)")}
          <text x={ctrlBox.x + ctrlBox.w / 2 + 6} y={252} fontSize={12.5} fill="var(--pos)">{t[m === "t2i" ? "p.add" : "p.zero"]}</text>
        </g>

        {/* image-prompt branch: IP-Adapter */}
        <g style={{ opacity: ipOn ? 1 : 0, transition: tr }}>
          {rect(L.ref, "io")}{label(L.ref, "p.ref")}
          {arrow(L.ref.x, midY(L.ref), right(L.imgenc) + 2, midY(L.ref))}
          {rect(L.imgenc, "frozen")}{label(L.imgenc, "p.imgenc")}
          {arrow(L.imgenc.x + L.imgenc.w / 2, L.imgenc.y, L.imgenc.x + L.imgenc.w / 2, L.attn.y + L.attn.h + 2, 1, "var(--pos)")}
          <rect x={L.attn.x + 70} y={L.attn.y + 50} width={68} height={24} rx={5} style={{ fill: "color-mix(in oklab, var(--pos) 30%, var(--surface))", stroke: "var(--pos)", strokeWidth: 1.4 }} />
          <text x={L.attn.x + 104} y={L.attn.y + 67} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="var(--pos)">{t["p.ipkv"]}</text>
        </g>
      </svg>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 13, color: "var(--muted)", margin: "0 0 10px" }}>
        <span><Swatch c="var(--accent)" /> {t["legend.trained"]}</span>
        <span><Swatch c="var(--pos)" /> {t["legend.new"]}</span>
        <span><Swatch c="var(--accent)" dashed /> {t["legend.optional"]}</span>
        <span><Swatch c="var(--border)" /> {t["legend.frozen"]}</span>
      </div>

      <p style={{ fontSize: 14.5, margin: "0 0 10px" }}><strong>{t[`m.${m}`]}.</strong> {t[`how.${m}`]}</p>

      <div className="stat-row">
        <Stat k={t["stat.params"]} v={fmtCount(Math.round(params))} accent />
        <Stat k={fmt(t["stat.share"], { base: t[`base.${b}`] })} v={pct(share)} />
        <Stat k={t["stat.file"]} v={fmtBytes(fileBytes(params, 2))} />
      </div>
      <div className="stat-row" style={{ marginTop: 10 }}>
        <Stat small k={t["stat.data"]} v={t[`data.${m}`]} />
        <Stat small k={t["stat.time"]} v={t[`time.${m}`]} />
        <Stat small k={t["stat.good"]} v={t[`good.${m}`]} />
      </div>
      <p className="viz-sub" style={{ marginTop: 10, marginBottom: 0 }}>{t[m === "lora" ? "note.lora" : "note"]}</p>
    </div>
  );
}

function pct(x: number): string {
  const p = x * 100;
  if (p >= 10) return `${Math.round(p)}%`;
  if (p >= 0.1) return `${p.toFixed(1)}%`;
  if (p >= 0.001) return `${p.toPrecision(2)}%`;
  return `${p.toExponential(1)}%`;
}

function Stat({ k, v, accent, small }: { k: string; v: string; accent?: boolean; small?: boolean }) {
  return (
    <div className="stat" style={small ? { flexBasis: 180 } : undefined}><div className="k">{k}</div>
      <div className="v" style={{ color: accent ? "var(--accent)" : undefined, fontSize: small ? 14 : undefined, fontWeight: small ? 500 : undefined, lineHeight: small ? 1.35 : undefined }}>{v}</div>
    </div>
  );
}

function Swatch({ c, dashed }: { c: string; dashed?: boolean }) {
  return <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 3, verticalAlign: -1, marginRight: 4, background: `color-mix(in oklab, ${c} 30%, var(--surface))`, border: `1.5px ${dashed ? "dashed" : "solid"} ${c}` }} />;
}
