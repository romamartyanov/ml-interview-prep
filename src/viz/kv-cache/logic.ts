// Pure maths for the KV-cache visualisations. No React, no strings: unit-tested in logic.test.ts.

export const KiB = 1024;
export const MiB = 1024 ** 2;
export const GiB = 1024 ** 3;

// ---------------- generation stepper ----------------

/**
 * Work for generating `newTokens` tokens after a `prompt`-token prompt, counted as
 * "K/V vector pairs computed" for one layer and one head (every layer and head scales the same way).
 * Step 0 is prefill: it processes the whole prompt and produces the first new token.
 * Decode step i (i ≥ 1) feeds token number prompt + i and produces the next one.
 */
export function kvWork(prompt: number, newTokens: number) {
  if (prompt < 1 || newTokens < 1) throw new Error("prompt and newTokens must be ≥ 1");
  const steps = newTokens; // one forward pass per produced token
  // Sequence length seen by step i: prompt + i.
  const lens = Array.from({ length: steps }, (_, i) => prompt + i);
  const withCache = prompt + (steps - 1); // prefill computes all prompt K/V, then 1 per decode step
  const withoutCache = lens.reduce((a, b) => a + b, 0); // every step recomputes the whole prefix
  return { steps, lens, withCache, withoutCache };
}

/** Cumulative K/V computations after step `s` (0 = prefill), with and without the cache. */
export function kvWorkUpTo(prompt: number, s: number) {
  let withCache = 0, withoutCache = 0;
  for (let i = 0; i <= s; i++) {
    withCache += i === 0 ? prompt : 1;
    withoutCache += prompt + i;
  }
  return { withCache, withoutCache, cacheLen: prompt + s };
}

// ---------------- memory calculator ----------------

export interface ModelShape {
  layers: number;
  kvHeads: number;
  headDim: number;
  params: number; // total parameter count
}

/** Bytes of KV cache per token: 2 (K and V) × layers × KV heads × head dim × bytes per number. */
export const kvBytesPerToken = (m: ModelShape, kvBytes: number) => 2 * m.layers * m.kvHeads * m.headDim * kvBytes;

export const weightBytes = (m: ModelShape, wBytes: number) => m.params * wBytes;

export interface MemoryInput {
  model: ModelShape;
  kvBytes: number; // 2 = bf16, 1 = fp8/int8, 0.5 = int4 (scales ignored)
  wBytes: number; // same scale for the weights
  context: number; // tokens per sequence (prompt + output)
  batch: number; // concurrent sequences
  gpuGiB: number;
  overheadShare?: number; // part of GPU memory kept for CUDA context, activations, buffers
}

export function memoryPlan(p: MemoryInput) {
  const overheadShare = p.overheadShare ?? 0.1;
  const gpu = p.gpuGiB * GiB;
  const overhead = gpu * overheadShare;
  const weights = weightBytes(p.model, p.wBytes);
  const perToken = kvBytesPerToken(p.model, p.kvBytes);
  const perSeq = perToken * p.context;
  const kv = perSeq * p.batch;
  const total = weights + kv + overhead;
  const kvBudget = Math.max(0, gpu - overhead - weights);
  const weightsFit = weights + overhead <= gpu;
  const maxSeqs = weightsFit ? Math.floor(kvBudget / perSeq) : 0;
  return { gpu, overhead, weights, perToken, perSeq, kv, total, kvBudget, weightsFit, maxSeqs, fits: total <= gpu };
}

/** Upper bound on decode speed if the step only reads memory: bytes read per step / bandwidth. */
export function decodeStepTime(p: { weights: number; kvRead: number; bandwidth: number }) {
  return (p.weights + p.kvRead) / p.bandwidth;
}

export function fmtBytes(b: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (b >= 1024 && i < units.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(b >= 100 || i === 0 ? 0 : 1)} ${units[i]}`;
}

export function fmtTokens(n: number): string {
  if (n >= 1024 * 1024) return `${+(n / (1024 * 1024)).toFixed(1)}M`;
  if (n >= 1024) return `${+(n / 1024).toFixed(1)}k`;
  return String(Math.round(n));
}
