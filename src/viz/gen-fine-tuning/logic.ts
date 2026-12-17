// Pure maths for the gen-fine-tuning visualisations. No React, no strings: unit-tested in logic.test.ts.
import { fmtBytes, fmtCount, gauss, rng, svd, type Mat } from "../lora/logic";

export { fmtBytes, fmtCount };
export type { Mat };

// ---------------- 1. what gets trained: parameter counts ----------------

/** Trainable numbers of one LoRA adapter on a d_out × d_in linear layer. */
export const loraLinear = (dOut: number, dIn: number, r: number) => r * (dOut + dIn);

/**
 * Stable Diffusion 1.x U-Net: where the attention (transformer) blocks sit and their widths.
 * Down path: 2 blocks at each of 320, 640, 1280 channels; middle: 1 at 1280; up path: 3 at each of 1280, 640, 320.
 * That is 16 transformer blocks. The text tokens (CLIP ViT-L/14 text encoder) have width 768.
 */
export const SD15_BLOCK_WIDTHS = [320, 320, 640, 640, 1280, 1280, 1280, 1280, 1280, 1280, 640, 640, 640, 320, 320, 320];
export const SD15_TEXT_DIM = 768;
/** U-Net parameters of SD 1.x (about 860M, the commonly quoted figure). */
export const SD15_UNET = 860e6;

/**
 * LoRA on every attention projection of the SD 1.x U-Net (the diffusers default targets to_q, to_k, to_v, to_out.0).
 * Each block has self-attention (q, k, v, out: all d → d) and cross-attention (q, out: d → d; k, v: 768 → d).
 */
export function sd15LoraParams(r: number): number {
  let n = 0;
  for (const d of SD15_BLOCK_WIDTHS) {
    n += 4 * loraLinear(d, d, r); // self-attention
    n += 2 * loraLinear(d, d, r) + 2 * loraLinear(d, SD15_TEXT_DIM, r); // cross-attention
  }
  return n;
}

/**
 * FLUX.1-dev (12B DiT): 19 double-stream and 38 single-stream blocks, width 3072.
 * LoRA on the image-stream attention projections: to_q, to_k, to_v, to_out.0 in double blocks,
 * to_q, to_k, to_v in single blocks (they have no separate to_out). This is the setup of the
 * Hugging Face Flux QLoRA blog post, which reports 4,669,440 trainable parameters at r = 4.
 */
export const FLUX = { double: 19, single: 38, width: 3072, total: 11_906_077_760 };
export function fluxLoraParams(r: number): number {
  const p = loraLinear(FLUX.width, FLUX.width, r);
  return FLUX.double * 4 * p + FLUX.single * 3 * p;
}

export type Method = "ti" | "db" | "lora" | "controlnet" | "t2i" | "ip";
export const METHODS: Method[] = ["ti", "db", "lora", "controlnet", "t2i", "ip"];
export type Base = "sd15" | "flux";

/**
 * Trainable parameters per method, on SD 1.5 unless the base is Flux (only LoRA has a Flux preset).
 * ti: one new token vector of width 768 (more vectors per concept are possible).
 * db: the whole U-Net (the text encoder optionally on top).
 * controlnet: ~361M, a trainable copy of the encoder half + zero convs (third-party count, consistent with the 1.45 GB fp32 file).
 * t2i: ~77M (T2I-Adapter paper). ip: ~22M (IP-Adapter paper).
 */
export function trainableParams(m: Method, r = 4, base: Base = "sd15", tiVectors = 1): number {
  switch (m) {
    case "ti": return tiVectors * SD15_TEXT_DIM;
    case "db": return SD15_UNET;
    case "lora": return base === "flux" ? fluxLoraParams(r) : sd15LoraParams(r);
    case "controlnet": return 361e6;
    case "t2i": return 77e6;
    case "ip": return 22e6;
  }
}

/** File size of the trained part when stored with `bytes` per number (2 = fp16/bf16, 4 = fp32). */
export const fileBytes = (params: number, bytes = 2) => params * bytes;

/** Share of the base denoiser that is trained (or added). */
export const shareOfBase = (params: number, base: Base = "sd15") => params / (base === "flux" ? FLUX.total : SD15_UNET);

/** Which parts of the pipeline diagram a method trains (T), adds as new trainable modules (N), or may train (O). */
export type Part = "emb" | "textenc" | "attn" | "resnet" | "lora" | "ctrl" | "adapter" | "ipkv" | "imgenc" | "vae";
export function partState(m: Method, p: Part): "trained" | "new" | "optional" | "frozen" | "hidden" {
  const extra: Record<Method, Part[]> = { ti: [], db: [], lora: ["lora"], controlnet: ["ctrl"], t2i: ["adapter"], ip: ["ipkv", "imgenc"] };
  if ((["lora", "ctrl", "adapter", "ipkv", "imgenc"] as Part[]).includes(p)) {
    if (!extra[m].includes(p)) return "hidden";
    return p === "imgenc" ? "frozen" : "new";
  }
  if (m === "ti") return p === "emb" ? "trained" : "frozen";
  if (m === "db") return p === "attn" || p === "resnet" ? "trained" : p === "textenc" ? "optional" : "frozen";
  if (m === "lora") return p === "textenc" ? "optional" : "frozen";
  return "frozen";
}

// ---------------- 2. mixing two LoRAs ----------------

const zeros = (m: number, n: number): Mat => Array.from({ length: m }, () => new Array(n).fill(0));
export const matmul = (X: Mat, Y: Mat): Mat => X.map((row) => Y[0].map((_, j) => row.reduce((s, x, k) => s + x * Y[k][j], 0)));
export const add = (X: Mat, Y: Mat, s = 1): Mat => X.map((r, i) => r.map((x, j) => x + s * Y[i][j]));
export const scale = (X: Mat, s: number): Mat => X.map((r) => r.map((x) => s * x));
export const matvec = (X: Mat, v: number[]) => X.map((r) => r.reduce((s, x, j) => s + x * v[j], 0));
export const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const flat = (X: Mat) => X.flat();

/** Cosine similarity of two matrices seen as long vectors. 0 = they change unrelated weights. */
export function cosine(X: Mat, Y: Mat): number {
  const a = flat(X), b = flat(Y);
  const dot = a.reduce((s, x, i) => s + x * b[i], 0);
  const n = norm(a) * norm(b);
  return n === 0 ? 0 : dot / n;
}

/** Numerical rank: singular values above tol × the largest one. */
export function numRank(M: Mat, tol = 1e-9): number {
  const { S } = svd(M);
  if (!S.length || S[0] === 0) return 0;
  return S.filter((s) => s > tol * S[0]).length;
}

export interface Lora { A: Mat; B: Mat } // A: r × n (reads inputs), B: n × r (writes outputs)

/** ΔW = B · A (the α / r factor is folded into B here). */
export const delta = (l: Lora): Mat => matmul(l.B, l.A);

/** Rows of A that read only the given input coordinates. */
function readRows(n: number, cols: number[][], g: () => number): Mat {
  return cols.map((cs) => {
    const row = new Array(n).fill(0);
    for (const c of cs) row[c] = g();
    return row;
  });
}

/**
 * Two toy rank-2 LoRAs on an n × n weight. The "subject" LoRA reads input coordinates 0–2.
 * The "style" LoRA reads 5–7 when the two are disjoint, or 1–3 when they overlap (they share inputs 1 and 2).
 */
export function toyLoras(n = 8, overlap = false, seed = 11): { W: Mat; subject: Lora; style: Lora; probe: number[] } {
  const g = gauss(rng(seed));
  const W = Array.from({ length: n }, () => Array.from({ length: n }, () => 0.35 * g()));
  const subject: Lora = {
    A: readRows(n, [[0, 1], [1, 2]], g),
    B: Array.from({ length: n }, () => [g(), g()]),
  };
  const styleCols = overlap ? [[1, 2], [2, 3]] : [[5, 6], [6, 7]];
  const style: Lora = { A: readRows(n, styleCols, g), B: Array.from({ length: n }, () => [g(), g()]) };
  // probe: a "subject-only" input, e.g. a prompt that mentions only the subject token
  const probe = new Array(n).fill(0);
  probe[0] = 1; probe[1] = 1; probe[2] = 1;
  return { W, subject, style, probe };
}

/**
 * W' = W + s1 · ΔW1 + s2 · ΔW2, and what it does.
 * bleed = how much the style LoRA changes the output for a subject-only input, relative to the subject LoRA's own change.
 * 0 means no bleeding: the style LoRA does not react to the subject's inputs.
 */
export function mix(W: Mat, l1: Lora, l2: Lora, s1: number, s2: number, probe: number[]) {
  const d1 = delta(l1), d2 = delta(l2);
  const update = add(scale(d1, s1), d2, s2);
  const merged = add(W, update);
  const own = norm(matvec(scale(d1, s1), probe));
  const other = norm(matvec(scale(d2, s2), probe));
  return {
    d1, d2, update, merged,
    rank: numRank(update, 1e-8),
    cos: cosine(d1, d2),
    bleed: own === 0 ? (other === 0 ? 0 : Infinity) : other / own,
  };
}

/** Undo a merge: W = W' − Σ s_i ΔW_i. Exact in float64; in fp16 / bf16 it is not, which is why you keep the base. */
export const unmix = (merged: Mat, l1: Lora, l2: Lora, s1: number, s2: number): Mat =>
  add(add(merged, delta(l1), -s1), delta(l2), -s2);

export { zeros };
