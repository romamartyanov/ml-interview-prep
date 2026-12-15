// Pure maths for the transformer visualisations: parameter counts, FLOPs per token, and the
// step-by-step tensor shapes of one decoder block. No DOM here, so it is unit-tested.

export type Ffn = "gelu" | "swiglu";
export type NormKind = "layernorm" | "rmsnorm";
export type NormPos = "pre" | "post";
export type PosKind = "learned" | "rope";

export interface ArchConfig {
  vocab: number;
  d: number; // d_model
  layers: number;
  heads: number; // query heads
  kvHeads: number; // = heads for MHA, fewer for GQA, 1 for MQA
  dFF: number; // FFN hidden size
  ffn: Ffn;
  norm: NormKind;
  pos: PosKind;
  maxPos: number; // rows of the learned position table (only used when pos = "learned")
  bias: boolean; // biases in the linear layers (GPT-2: yes, Llama: no)
  tied: boolean; // output head shares the token-embedding matrix
}

// Shapes from the public configs: GPT-2 small (124M), Llama 2 7B, Llama 3 8B.
export const PRESETS = {
  gpt2: { vocab: 50257, d: 768, layers: 12, heads: 12, kvHeads: 12, dFF: 3072, ffn: "gelu", norm: "layernorm", pos: "learned", maxPos: 1024, bias: true, tied: true },
  llama2: { vocab: 32000, d: 4096, layers: 32, heads: 32, kvHeads: 32, dFF: 11008, ffn: "swiglu", norm: "rmsnorm", pos: "rope", maxPos: 4096, bias: false, tied: false },
  llama3: { vocab: 128256, d: 4096, layers: 32, heads: 32, kvHeads: 8, dFF: 14336, ffn: "swiglu", norm: "rmsnorm", pos: "rope", maxPos: 8192, bias: false, tied: false },
} as const satisfies Record<string, ArchConfig>;
export type PresetKey = keyof typeof PRESETS;
/** Default context length shown for each preset (its training context). */
export const PRESET_CTX: Record<PresetKey, number> = { gpt2: 1024, llama2: 4096, llama3: 8192 };

/** Llama's rule for the SwiGLU hidden size: 2/3 of 4d, rounded up to a multiple of 256. */
export function swigluHidden(d: number, multipleOf = 256): number {
  const h = Math.floor((2 * 4 * d) / 3);
  return multipleOf * Math.ceil(h / multipleOf);
}

export const headDim = (c: Pick<ArchConfig, "d" | "heads">) => c.d / c.heads;

/** Parameters in one block, split by part. */
export function layerParams(c: ArchConfig) {
  const dh = headDim(c);
  const kvW = c.kvHeads * dh; // width of K and of V
  const attnW = c.d * c.d * 2 + c.d * kvW * 2; // W_Q, W_O (d×d) + W_K, W_V (d×kvW)
  const attnB = c.bias ? 2 * c.d + 2 * kvW : 0;
  const ffnW = (c.ffn === "swiglu" ? 3 : 2) * c.d * c.dFF;
  const ffnB = c.bias ? (c.ffn === "swiglu" ? 2 * c.dFF : c.dFF) + c.d : 0;
  const norm = c.norm === "layernorm" ? 2 * c.d : c.d; // LayerNorm has γ and β, RMSNorm only γ
  return { attn: attnW + attnB, attnW, ffn: ffnW + ffnB, ffnW, norms: 2 * norm, oneNorm: norm, total: attnW + attnB + ffnW + ffnB + 2 * norm };
}

/** Whole-model parameter count, split into the parts the calculator shows. */
export function paramCount(c: ArchConfig) {
  const l = layerParams(c);
  const tok = c.vocab * c.d;
  const pos = c.pos === "learned" ? c.maxPos * c.d : 0;
  const head = c.tied ? 0 : c.vocab * c.d;
  const attn = c.layers * l.attn;
  const ffn = c.layers * l.ffn;
  const norms = c.layers * l.norms + l.oneNorm; // + the final norm
  const total = tok + pos + attn + ffn + norms + head;
  return { embed: tok + pos, tok, pos, attn, ffn, norms, head, total, perLayer: l.total, nonEmbedding: attn + ffn + norms };
}

/** The 12·d² rule: 4d² attention + 8d² FFN (MHA, FFN 4d, no biases or norms). */
export const rule12 = (d: number, layers: number) => 12 * layers * d * d;

/**
 * Forward FLOPs to process ONE token that attends to n tokens (a decode step at context n).
 * 2 FLOPs (multiply + add) per weight used in a matmul, including the output head (it is a matmul
 * even when tied). Attention scores QKᵀ and the weighted sum A·V cost 2·n·d each per layer.
 * Biases, norms, softmax and activations are ignored (they are small).
 */
export function flopsPerToken(c: ArchConfig, n: number) {
  const l = layerParams(c);
  const matmul = 2 * (c.layers * (l.attnW + l.ffnW) + c.vocab * c.d);
  const attn = 4 * c.layers * n * c.heads * headDim(c);
  const total = matmul + attn;
  return {
    matmul,
    attn,
    total,
    attnShare: attn / total,
    train: 3 * total, // forward + backward ≈ 3× forward  (the "6N" rule)
    crossoverN: matmul / (4 * c.layers * c.d), // context where attention FLOPs = matmul FLOPs
  };
}

// ---------- block explorer: tensor shapes, step by step ----------

export type NodeId = "tokens" | "embed" | "norm1" | "attn" | "add1" | "norm2" | "ffn" | "add2" | "final" | "head" | "out";

export interface Tensor { name: string; sym: string; dims: number[] }
export interface Step {
  key: string; // i18n key suffix: step.<key>.title / .text
  nodes: NodeId[]; // diagram nodes to highlight
  tensors: Tensor[];
  params: number; // parameters used in this step (for one block, unless noted)
}

/** Effective config when the explorer toggles override the preset's own choices. */
export function withToggles(base: ArchConfig, ffn: Ffn): ArchConfig {
  if (ffn === base.ffn) return { ...base };
  return { ...base, ffn, dFF: ffn === "gelu" ? 4 * base.d : swigluHidden(base.d) };
}

/** Nodes of the diagram, top to bottom, for each norm placement. */
export function diagramNodes(normPos: NormPos): NodeId[] {
  return normPos === "pre"
    ? ["tokens", "embed", "norm1", "attn", "add1", "norm2", "ffn", "add2", "final", "head", "out"]
    : ["tokens", "embed", "attn", "add1", "norm1", "ffn", "add2", "norm2", "head", "out"];
}

export function blockSteps(c: ArchConfig, n: number, normPos: NormPos): Step[] {
  const { d, vocab: V, heads: h, kvHeads: hkv, dFF } = c;
  const dh = headDim(c);
  const l = layerParams(c);
  const p = paramCount(c);
  const kvW = hkv * dh;
  const X: Tensor = { name: "x", sym: "(n, d)", dims: [n, d] };
  const wq = d * d, wkv = 2 * d * kvW, wo = d * d;
  const bq = c.bias ? d + 2 * kvW : 0, bo = c.bias ? d : 0;
  const ffnUpW = (c.ffn === "swiglu" ? 2 : 1) * d * dFF, ffnDownW = dFF * d;
  const ffnUpB = c.bias ? (c.ffn === "swiglu" ? 2 : 1) * dFF : 0, ffnDownB = c.bias ? d : 0;

  const tokens: Step = { key: "tokens", nodes: ["tokens"], tensors: [{ name: "ids", sym: "(n)", dims: [n] }], params: 0 };
  const embed: Step = { key: c.pos === "learned" ? "embed_learned" : "embed_rope", nodes: ["embed"], tensors: [X], params: p.embed };
  const norm = (which: 1 | 2): Step => ({ key: `norm${which}_${normPos}`, nodes: [which === 1 ? "norm1" : "norm2"], tensors: [X], params: l.oneNorm });
  const qkv: Step = {
    key: c.pos === "rope" ? "qkv_rope" : "qkv",
    nodes: ["attn"],
    tensors: [
      { name: "Q", sym: "(h, n, d_h)", dims: [h, n, dh] },
      { name: "K", sym: "(h_kv, n, d_h)", dims: [hkv, n, dh] },
      { name: "V", sym: "(h_kv, n, d_h)", dims: [hkv, n, dh] },
    ],
    params: wq + wkv + bq,
  };
  const scores: Step = {
    key: "scores", nodes: ["attn"],
    tensors: [{ name: "A", sym: "(h, n, n)", dims: [h, n, n] }, { name: "A·V", sym: "(h, n, d_h)", dims: [h, n, dh] }],
    params: 0,
  };
  const attnOut: Step = { key: "attn_out", nodes: ["attn", "add1"], tensors: [{ name: "concat", sym: "(n, h·d_h) = (n, d)", dims: [n, d] }, X], params: wo + bo };
  const ffnUp: Step = c.ffn === "swiglu"
    ? { key: "ffn_up_swiglu", nodes: ["ffn"], tensors: [{ name: "gate", sym: "(n, d_ff)", dims: [n, dFF] }, { name: "up", sym: "(n, d_ff)", dims: [n, dFF] }], params: ffnUpW + ffnUpB }
    : { key: "ffn_up_gelu", nodes: ["ffn"], tensors: [{ name: "hidden", sym: "(n, d_ff)", dims: [n, dFF] }], params: ffnUpW + ffnUpB };
  const ffnDown: Step = { key: "ffn_down", nodes: ["ffn", "add2"], tensors: [X], params: ffnDownW + ffnDownB };
  const stack: Step = { key: "stack", nodes: normPos === "pre" ? ["norm1", "attn", "add1", "norm2", "ffn", "add2"] : ["attn", "add1", "norm1", "ffn", "add2", "norm2"], tensors: [X], params: c.layers * l.total };
  const final: Step = { key: "final", nodes: ["final"], tensors: [X], params: l.oneNorm };
  const head: Step = { key: c.tied ? "head_tied" : "head", nodes: ["head"], tensors: [{ name: "logits", sym: "(n, V)", dims: [n, V] }], params: p.head };
  const out: Step = { key: "out", nodes: ["out"], tensors: [{ name: "p", sym: "(V)", dims: [V] }], params: 0 };

  return normPos === "pre"
    ? [tokens, embed, norm(1), qkv, scores, attnOut, norm(2), ffnUp, ffnDown, stack, final, head, out]
    : [tokens, embed, qkv, scores, attnOut, norm(1), ffnUp, ffnDown, norm(2), stack, head, out];
}

/** Compact number: 124439808 → "124.4M". */
export function fmtNum(x: number, digits = 1): string {
  const units: [number, string][] = [[1e15, "P"], [1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]];
  for (const [v, u] of units) if (Math.abs(x) >= v) return `${(x / v).toFixed(digits)}${u}`;
  return String(Math.round(x));
}

/** Token counts: 1024 → "1k", 131072 → "128k", 1048576 → "1M". */
export function fmtTokens(n: number): string {
  if (n >= 1048576) return `${+(n / 1048576).toFixed(1)}M`;
  if (n >= 1024) return `${+(n / 1024).toFixed(1)}k`;
  return String(n);
}

/** Divisors of d that make sensible head counts (head dim ≥ 16, at most 128 heads). */
export function headOptions(d: number): number[] {
  const out: number[] = [];
  for (let h = 1; h <= 128; h++) if (d % h === 0 && d / h >= 16) out.push(h);
  return out;
}
export const divisors = (x: number) => Array.from({ length: x }, (_, i) => i + 1).filter((k) => x % k === 0);
