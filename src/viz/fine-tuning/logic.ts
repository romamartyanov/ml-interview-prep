// Pure maths for the fine-tuning visualisations. No React, no strings: unit-tested in logic.test.ts.

// ---------------- training memory calculator ----------------

/** Shape of a Llama-style decoder. kvDim = KV heads × head dim (smaller than hidden with GQA). */
export interface ModelShape {
  params: number; // total parameter count
  layers: number;
  hidden: number;
  ffn: number; // MLP inner width (gate/up/down)
  kvDim: number; // output width of the k and v projections
  vocab: number;
  embedParams: number; // embedding + output head (one copy if tied); stays 16-bit in QLoRA
}

// Shapes from the public model configs.
export const MODELS: Record<string, ModelShape> = {
  // Llama 3.2 1B: tied embeddings, so one 128256 × 2048 matrix
  "1b": { params: 1.236e9, layers: 16, hidden: 2048, ffn: 8192, kvDim: 512, vocab: 128256, embedParams: 128256 * 2048 },
  // Llama 2 7B: multi-head attention, 32k vocabulary
  "7b": { params: 6.74e9, layers: 32, hidden: 4096, ffn: 11008, kvDim: 4096, vocab: 32000, embedParams: 2 * 32000 * 4096 },
  // Llama 3 8B: GQA with 8 KV heads × 128, 128k vocabulary
  "8b": { params: 8.03e9, layers: 32, hidden: 4096, ffn: 14336, kvDim: 1024, vocab: 128256, embedParams: 2 * 128256 * 4096 },
  // Llama 3 70B
  "70b": { params: 70.6e9, layers: 80, hidden: 8192, ffn: 28672, kvDim: 1024, vocab: 128256, embedParams: 2 * 128256 * 8192 },
};

/** LoRA parameters with adapters on all 7 linear layers of every block: r × (d_in + d_out) each. */
export function loraParams(m: ModelShape, r: number): number {
  const h = m.hidden;
  const perLayer = (h + h) + (h + m.kvDim) * 2 + (h + h) + 3 * (h + m.ffn); // q, k, v, o, gate, up, down
  return m.layers * r * perLayer;
}

export type Method = "full" | "lora" | "qlora";
export type Optim = "adam" | "adam8";
export type Precision = "mixed" | "fp32";
export type Shard = "none" | "z1" | "z2" | "z3";

export interface TrainInput {
  model: ModelShape;
  method: Method;
  optim: Optim;
  precision: Precision;
  shard: Shard;
  gpus: number;
  checkpointing: boolean;
  microBatch: number;
  seq: number;
  rank: number;
  gpuGB: number;
}

/** NF4 with double quantisation: about 4.127 bits per parameter (QLoRA paper). */
export const NF4_BYTES = 4.127 / 8;

/**
 * Per-GPU memory in bytes. Weights, gradients and optimizer states follow the ZeRO accounting:
 * mixed precision keeps 16-bit weights (2) + 16-bit grads (2) + fp32 master copy (4) + Adam m, v (8) = 16 bytes per
 * trainable parameter. 8-bit Adam stores m and v in 1 byte each (2 instead of 8).
 * Activations are a rough estimate and are never sharded by ZeRO/FSDP (each GPU runs its own micro-batch).
 */
export function trainMemory(p: TrainInput) {
  const m = p.model;
  const wB = p.precision === "mixed" ? 2 : 4;
  const gB = wB;
  const masterB = p.precision === "mixed" ? 4 : 0;
  const optB = p.optim === "adam" ? 8 : 2;
  const trainable = p.method === "full" ? m.params : loraParams(m, p.rank);

  let frozen = 0;
  if (p.method === "lora") frozen = m.params * wB;
  if (p.method === "qlora") frozen = (m.params - m.embedParams) * NF4_BYTES + m.embedParams * wB;

  let weights = trainable * wB + frozen;
  let grads = trainable * gB;
  let optimizer = trainable * (masterB + optB);
  const n = Math.max(1, p.gpus);
  if (p.shard !== "none") optimizer /= n;
  if (p.shard === "z2" || p.shard === "z3") grads /= n;
  if (p.shard === "z3") weights /= n;

  const act = activationBytes(p);
  const total = weights + grads + optimizer + act.total;
  const gpu = p.gpuGB * 1e9;
  const verdict: "fits" | "tight" | "no" = total <= 0.9 * gpu ? "fits" : total <= gpu ? "tight" : "no";
  const bytesPerTrainable = wB + gB + masterB + optB;
  return { trainable, frozen, weights, grads, optimizer, activations: act.total, actLayers: act.layers, actLogits: act.logits, total, gpu, verdict, bytesPerTrainable };
}

/**
 * Rough activation memory for one micro-batch.
 * Per layer, about 34 × s × b × h bytes in 16-bit (Korthikanti et al., 2022, with the attention matrix not stored,
 * as with FlashAttention). With full gradient checkpointing we keep only each layer's input (2 × s × b × h bytes)
 * plus one layer's full activations during its recompute. Logits for the loss are kept in fp32: b × s × vocab × 4.
 */
export function activationBytes(p: Pick<TrainInput, "model" | "precision" | "checkpointing" | "microBatch" | "seq">) {
  const { model: m, microBatch: b, seq: s } = p;
  const scale = p.precision === "mixed" ? 1 : 2; // fp32 activations are twice as big
  const perLayer = 34 * s * b * m.hidden * scale;
  const layers = p.checkpointing ? m.layers * 2 * s * b * m.hidden * scale + perLayer : m.layers * perLayer;
  const logits = b * s * m.vocab * 4;
  return { layers, logits, total: layers + logits };
}

export function fmtGB(bytes: number): string {
  const g = bytes / 1e9;
  if (g >= 100) return `${Math.round(g)} GB`;
  if (g >= 10) return `${g.toFixed(1)} GB`;
  if (g >= 0.1) return `${g.toFixed(2)} GB`;
  return `${Math.round(bytes / 1e6)} MB`;
}

export function fmtCount(n: number): string {
  if (n >= 1e9) return `${+(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${+(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${+(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}

// ---------------- DPO ----------------

export const sigmoid = (x: number) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
/** log(1 + e^x) without overflow. */
export const softplus = (x: number) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));

export interface DpoInput {
  piChosen: number; // log π_θ(y_w | x), summed over response tokens
  piRejected: number;
  refChosen: number; // log π_ref(y_w | x)
  refRejected: number;
  beta: number;
}

/**
 * DPO for one pair. Implicit reward r = β (log π_θ − log π_ref). Loss = −log σ(r_w − r_l) = softplus(−margin).
 * d loss / d log π_θ(y_w) = −β σ(−margin); d loss / d log π_θ(y_l) = +β σ(−margin).
 */
export function dpo(p: DpoInput) {
  const rewardChosen = p.beta * (p.piChosen - p.refChosen);
  const rewardRejected = p.beta * (p.piRejected - p.refRejected);
  const margin = rewardChosen - rewardRejected;
  const loss = softplus(-margin);
  const weight = sigmoid(-margin);
  return {
    rewardChosen,
    rewardRejected,
    margin,
    loss,
    weight,
    prob: sigmoid(margin), // the model's implied P(chosen preferred over rejected)
    gradChosen: -p.beta * weight,
    gradRejected: p.beta * weight,
  };
}

/** Points (margin, loss) of the DPO loss curve for plotting. */
export function lossCurve(min: number, max: number, n: number): [number, number][] {
  return Array.from({ length: n }, (_, i) => {
    const m = min + ((max - min) * i) / (n - 1);
    return [m, softplus(-m)];
  });
}
