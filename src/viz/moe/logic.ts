// Pure maths for the mixture-of-experts visualisations. No React, no strings: unit-tested in logic.test.ts.
//
// Sources for the formulas:
// - Switch Transformer (Fedus et al., arXiv 2101.03961): top-1 gate y = p_i(x)·E_i(x), expert capacity
//   (tokens / experts) × capacity factor, auxiliary loss α·N·Σ f_i·P_i with f_i = share of tokens sent to expert i and
//   P_i = mean router probability of expert i (eq. 4–6).
// - Mixtral in Hugging Face transformers (MixtralTopKRouter): softmax over all experts, top-k, renormalise the k weights.
// - Megatron-Core get_capacity(num_tokens · topk, experts, cf) = ceil(T·k/N · cf): capacity counted in assignments.
// - DeepSeek-V3 (arXiv 2412.19437, §2.1.2): a per-expert bias added to the scores only to pick the top-k; after each step
//   it moves by −γ for overloaded and +γ for underloaded experts.
// - Parameter counts: the official config.json files (see PRESETS) and the HF modelling code for each architecture.

// ---------------- seeded random numbers ----------------

/** mulberry32: a small seeded PRNG, so the toy data and the training run are the same on every load. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sample (Box–Muller). */
export function gauss(r: () => number) {
  const u = Math.max(1e-12, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------- routing primitives ----------------

export function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Indices of the k largest scores, largest first. Ties: the lower index wins (same rule as the drill). */
export function topk(scores: number[], k: number): number[] {
  return scores
    .map((v, i) => [v, i] as const)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, k)
    .map((x) => x[1]);
}

export interface Route { idx: number[]; weights: number[]; probs: number[] }

/**
 * Route one token. probs = softmax over all N logits. The k experts are picked by (logits + selectBias) — the bias is
 * only for choosing, as in DeepSeek-V3. Weights: the chosen probabilities, renormalised to sum to 1 if `renorm`
 * (Mixtral, Qwen with norm_topk_prob), or the raw probabilities if not (Switch top-1, Qwen1.5-MoE).
 * Softmax → top-k → renormalise gives exactly the same weights as top-k → softmax over the k chosen logits.
 */
export function route(logits: number[], k: number, renorm: boolean, selectBias?: number[]): Route {
  const probs = softmax(logits);
  const idx = topk(selectBias ? logits.map((v, i) => v + selectBias[i]) : logits, k);
  const chosen = idx.map((i) => probs[i]);
  const s = chosen.reduce((a, b) => a + b, 0);
  return { idx, weights: renorm ? chosen.map((p) => p / s) : chosen, probs };
}

/** Expert capacity in assignments: ceil(CF · k · T / N) (Megatron-Core; Switch's formula is the k = 1 case). */
export function capacity(tokens: number, experts: number, k: number, cf: number): number {
  return Math.ceil(cf * k * tokens / experts - 1e-9);
}

export interface Dispatch { kept: boolean[][]; counts: number[]; load: number[]; dropped: number }

/**
 * Keep at most `cap` assignments per expert, in token order (token 0 first; inside a token, its first choice first).
 * A toy policy: GShard fills all first choices before any second choice; Megatron-Core's default drops the
 * lowest-probability assignments (moe_token_drop_policy="probs").
 * load = what the router asked for, counts = what each expert actually processes, dropped = assignments over capacity.
 */
export function dispatch(idx: number[][], experts: number, cap: number): Dispatch {
  const counts = new Array(experts).fill(0), load = new Array(experts).fill(0);
  let dropped = 0;
  const kept = idx.map((row) => row.map((e) => {
    load[e]++;
    if (counts[e] < cap) { counts[e]++; return true; }
    dropped++;
    return false;
  }));
  return { kept, counts, load, dropped };
}

/**
 * Switch auxiliary loss without α: N · Σ_i f_i · P_i. f_i = assignments to expert i / (T·k) (every one of the k choices
 * counts; for k = 1 this is the paper's eq. 5), P_i = mean over tokens of the router probability p_i (eq. 6).
 * Equals 1 when routing is uniform; grows when load and probability pile onto the same experts.
 */
export function switchAux(probs: number[][], idx: number[][], experts: number): number {
  const T = probs.length, k = idx[0]?.length ?? 1;
  const f = new Array(experts).fill(0), P = new Array(experts).fill(0);
  for (const row of idx) for (const e of row) f[e] += 1 / (T * k);
  for (const p of probs) p.forEach((v, i) => { P[i] += v / T; });
  return experts * f.reduce((a, fi, i) => a + fi * P[i], 0);
}

/** Max load / mean load. Mean = T·k / N. 1 = perfectly even; N/k = everything on k experts (the worst possible). */
export function maxMean(load: number[]): number {
  const mean = load.reduce((a, b) => a + b, 0) / load.length;
  return mean > 0 ? Math.max(...load) / mean : 0;
}

/** Mean router entropy per token, divided by ln N: 1 = the router is unsure (uniform), 0 = one expert with p = 1. */
export function routerEntropy(probs: number[][]): number {
  const N = probs[0]?.length ?? 1;
  if (N < 2) return 0;
  let h = 0;
  for (const p of probs) for (const v of p) if (v > 0) h -= v * Math.log(v);
  return h / probs.length / Math.log(N);
}

/** ST-MoE router z-loss (without its coefficient): mean over tokens of (log Σ_j e^{z_j})². */
export function zLoss(logits: number[][]): number {
  let s = 0;
  for (const z of logits) {
    const m = Math.max(...z);
    const lse = m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0));
    s += lse * lse;
  }
  return s / logits.length;
}

// ---------------- toy data and a real training run ----------------

export const TOY = {
  tokens: 96, // T: 8 token types × 12 tokens
  types: 8, // clusters ("token types")
  dim: 8, // token vector size
  noise: 0.6, // spread inside a type (type centres are standard normal)
  steps: 300,
  lrRouter: 1,
  lrExpert: 0.05,
  init: 0.1, // std of the router and expert initial weights
  // Seed 1 is mid-range for the collapse run (logic.test.ts checks the same pattern on seeds 1–8). At step 0 it is the
  // most uneven of seeds 1–12 (max / mean 2.38; the others 1.38–2.21), so the step-0 caption avoids general numbers.
  seed: 1,
} as const;

export interface Toy { X: number[][]; y: number[]; type: number[] }

/**
 * T token vectors in `types` clusters. Each type has its own target function y = w_type · x, so experts that specialise
 * per type do well, and one expert alone cannot fit everything. Token t belongs to type t mod types.
 */
export function makeToy(seed: number = TOY.seed, T: number = TOY.tokens): Toy {
  const r = rng(seed);
  const D = TOY.dim, C = TOY.types;
  const mu = Array.from({ length: C }, () => Array.from({ length: D }, () => gauss(r)));
  const w = Array.from({ length: C }, () => Array.from({ length: D }, () => gauss(r) / Math.sqrt(D)));
  const X: number[][] = [], y: number[] = [], type: number[] = [];
  for (let t = 0; t < T; t++) {
    const c = t % C;
    const x = mu[c].map((m) => m + TOY.noise * gauss(r));
    X.push(x); type.push(c);
    y.push(w[c].reduce((a, wi, j) => a + wi * x[j], 0));
  }
  return { X, y, type };
}

export type Balance = "none" | "aux" | "bias";

export interface TrainCfg {
  experts: number; // N
  k: number;
  cf: number; // capacity factor
  mode: Balance;
  alpha: number; // Switch aux-loss weight (mode "aux")
  gamma: number; // bias update speed (mode "bias")
  steps?: number;
  seed?: number;
}

export interface StepRecord {
  step: number;
  idx: number[][]; // chosen experts per token
  kept: boolean[][]; // false = dropped over capacity
  load: number[]; // assignments requested per expert
  maxMean: number;
  dropRate: number; // dropped assignments / (T·k)
  entropy: number; // normalised router entropy
  aux: number; // N Σ f P (1 = uniform), measured in every mode
  taskLoss: number; // MSE of the MoE output
  bias: number[]; // selection bias (mode "bias"; zeros otherwise)
}

export interface TrainResult { cap: number; steps: StepRecord[]; toy: Toy }

/**
 * Train a linear router and N linear experts with full-batch gradient descent on the toy regression task.
 * MoE output: ŷ = Σ_{kept i in top-k} g_i · E_i(x), E_i(x) = θ_i · x + β_i. Task loss: mean (ŷ − y)².
 * Gates: Switch-style g = p_i for k = 1; Mixtral-style renormalised over the k chosen for k ≥ 2.
 * Dropped assignments add nothing and get no gradient (the token keeps only its residual path).
 * mode "aux": adds α · N Σ f_i P_i (f is not differentiable; its gradient goes through P only).
 * mode "bias": DeepSeek-V3 style — a bias added to the router logits only for picking the top-k;
 *   after each step b_i −= γ · sign(load_i − mean load). (V3 adds it to sigmoid scores; here logits, to keep softmax.)
 * Why it collapses without balancing: an expert that gets more tokens learns its part faster, the router gradient then
 * prefers it, and it gets even more tokens.
 */
export interface StepCfg { k: number; cap: number; mode: Balance; alpha: number }

export interface StepOut {
  routes: Route[];
  disp: Dispatch;
  taskLoss: number;
  aux: number; // N Σ f P without α
  loss: number; // taskLoss (+ α · aux in mode "aux")
  dW: number[][]; // ∂loss/∂W, D × N
  dth: number[][]; // ∂loss/∂θ, N × (D + 1)
}

/**
 * One forward and backward pass over the batch. W: router weights (D × N). th: expert i = [θ_i (D values), β_i].
 * The top-k choice and the capacity cut are treated as fixed (they are piecewise constant), so the gradient is exact
 * almost everywhere; logic.test.ts checks it against finite differences.
 */
export function moeStep(X: number[][], y: number[], W: number[][], th: number[][], c: StepCfg, bias?: number[]): StepOut {
  const T = X.length, D = X[0].length, N = W[0].length, k = c.k, renorm = k > 1;
  const logits = X.map((x) => Array.from({ length: N }, (_, i) => x.reduce((a, xj, j) => a + xj * W[j][i], 0)));
  const routes = logits.map((z) => route(z, k, renorm, c.mode === "bias" ? bias : undefined));
  const disp = dispatch(routes.map((q) => q.idx), N, c.cap);
  const E = (i: number, x: number[]) => x.reduce((a, xj, j) => a + th[i][j] * xj, 0) + th[i][D];
  const yh = X.map((x, t) => routes[t].idx.reduce((a, e, j) => a + (disp.kept[t][j] ? routes[t].weights[j] * E(e, x) : 0), 0));
  const taskLoss = yh.reduce((a, v, t) => a + (v - y[t]) ** 2, 0) / T;
  const aux = switchAux(routes.map((q) => q.probs), routes.map((q) => q.idx), N);
  const loss = taskLoss + (c.mode === "aux" ? c.alpha * aux : 0);
  const f = disp.load.map((l) => l / (T * k));

  const dW = Array.from({ length: D }, () => new Array(N).fill(0));
  const dth = th.map(() => new Array(D + 1).fill(0));
  for (let t = 0; t < T; t++) {
    const x = X[t], { idx: S, weights: g, probs: p } = routes[t];
    const dy = (2 * (yh[t] - y[t])) / T;
    const dg = S.map((e, j) => (disp.kept[t][j] ? dy * E(e, x) : 0)); // ∂L/∂g_j
    S.forEach((e, j) => {
      if (!disp.kept[t][j]) return;
      const cg = g[j] * dy;
      for (let q = 0; q < D; q++) dth[e][q] += cg * x[q];
      dth[e][D] += cg;
    });
    const dp = new Array(N).fill(0); // ∂L/∂p_i
    if (!renorm) dp[S[0]] += dg[0];
    else {
      // g_j = p_j / s over the chosen set: ∂g_j/∂p_m = (δ_jm − g_j) / s
      const sum = S.reduce((a, e) => a + p[e], 0), dot = dg.reduce((a, v, j) => a + v * g[j], 0);
      S.forEach((e, j) => { dp[e] += (dg[j] - dot) / sum; });
    }
    if (c.mode === "aux") for (let i = 0; i < N; i++) dp[i] += (c.alpha * N * f[i]) / T; // ∂(αN Σ f P)/∂p_ti
    const pd = p.reduce((a, v, i) => a + v * dp[i], 0);
    for (let i = 0; i < N; i++) {
      const dz = p[i] * (dp[i] - pd); // softmax backward
      for (let q = 0; q < D; q++) dW[q][i] += x[q] * dz;
    }
  }
  return { routes, disp, taskLoss, aux, loss, dW, dth };
}

/** Initial router (D × N) and experts (N × (D + 1)), small random weights from the seed. */
export function initWeights(seed: number, D: number, N: number) {
  const r = rng(seed * 7919 + 17);
  const W = Array.from({ length: D }, () => Array.from({ length: N }, () => TOY.init * gauss(r)));
  const th = Array.from({ length: N }, () => [...Array.from({ length: D }, () => TOY.init * gauss(r)), 0]);
  return { W, th };
}

export function trainRouter(cfg: TrainCfg): TrainResult {
  const N = cfg.experts, k = Math.min(cfg.k, cfg.experts), steps = cfg.steps ?? TOY.steps, seed = cfg.seed ?? TOY.seed;
  const toy = makeToy(seed);
  const { X, y } = toy, T = X.length, D = X[0].length;
  const { W, th } = initWeights(seed, D, N);
  const bias = new Array(N).fill(0);
  const cap = capacity(T, N, k, cfg.cf);
  const sc: StepCfg = { k, cap, mode: cfg.mode, alpha: cfg.alpha };
  const out: StepRecord[] = [];
  for (let s = 0; s <= steps; s++) {
    const o = moeStep(X, y, W, th, sc, bias);
    const idx = o.routes.map((q) => q.idx);
    out.push({
      step: s, idx, kept: o.disp.kept, load: o.disp.load, maxMean: maxMean(o.disp.load), dropRate: o.disp.dropped / (T * k),
      entropy: routerEntropy(o.routes.map((q) => q.probs)), aux: o.aux, taskLoss: o.taskLoss, bias: [...bias],
    });
    if (s === steps) break;
    for (let i = 0; i < N; i++) {
      for (let q = 0; q < D; q++) W[q][i] -= TOY.lrRouter * o.dW[q][i];
      for (let q = 0; q <= D; q++) th[i][q] -= TOY.lrExpert * o.dth[i][q];
    }
    if (cfg.mode === "bias") {
      const mean = (T * k) / N;
      for (let i = 0; i < N; i++) bias[i] -= cfg.gamma * Math.sign(o.disp.load[i] - mean);
    }
  }
  return { cap, steps: out, toy };
}

/** Mean of a metric over the last n steps of a run (single steps are noisy with 96 tokens). */
export function tailMean(res: TrainResult, key: "maxMean" | "dropRate" | "entropy" | "taskLoss" | "aux", n = 30): number {
  const tail = res.steps.slice(-n);
  return tail.reduce((a, s) => a + s[key], 0) / tail.length;
}

// ---------------- parameter counts ----------------

export type Attn =
  | { kind: "gqa"; heads: number; kvHeads: number; headDim: number; qkNorm?: boolean }
  | { kind: "mla"; heads: number; qLora: number; kvLora: number; qkNope: number; qkRope: number; vHead: number };

export interface MoeShape {
  d: number; // hidden size
  layers: number; // all transformer layers
  denseLayers: number; // layers whose FFN is a dense FFN (DeepSeek-V3: first 3)
  denseFf: number; // intermediate size of those dense FFNs
  experts: number; // routed experts per MoE layer
  topk: number;
  shared: number; // shared (always-on) experts per MoE layer
  expertFf: number; // intermediate size of one expert
  vocab: number;
  tied: boolean; // input embedding = output head
  attn: Attn;
}

/** Attention weights per layer. GQA: Q, K, V, O projections (no biases). MLA: the DeepSeek-V2/V3 low-rank layout. */
export function attnParams(d: number, a: Attn): number {
  if (a.kind === "gqa") {
    const q = a.heads * a.headDim, kv = a.kvHeads * a.headDim;
    return d * q + 2 * d * kv + q * d + (a.qkNorm ? 2 * a.headDim : 0);
  }
  const qHead = a.qkNope + a.qkRope;
  return d * a.qLora + a.qLora // q_a_proj + q_a_layernorm
    + a.qLora * a.heads * qHead // q_b_proj
    + d * (a.kvLora + a.qkRope) + a.kvLora // kv_a_proj_with_mqa + kv_a_layernorm
    + a.kvLora * a.heads * (a.qkNope + a.vHead) // kv_b_proj
    + a.heads * a.vHead * d; // o_proj
}

/** One SwiGLU FFN (gate, up, down): 3 · d · ff. */
export const ffnParams = (d: number, ff: number) => 3 * d * ff;

export interface Count {
  total: number;
  active: number;
  embed: number; // input embedding table
  head: number; // output head (0 if tied)
  attn: number; // all layers
  dense: number; // dense FFN layers
  routed: number; // all routed experts
  routedActive: number; // the k chosen per token, all layers
  shared: number;
  router: number;
  norms: number;
  expert: number; // one expert
  moeLayers: number;
}

export function countParams(m: MoeShape): Count {
  const moeLayers = m.layers - m.denseLayers;
  const expert = ffnParams(m.d, m.expertFf);
  const embed = m.vocab * m.d, head = m.tied ? 0 : m.vocab * m.d;
  const attn = m.layers * attnParams(m.d, m.attn);
  const dense = m.denseLayers * ffnParams(m.d, m.denseFf);
  const routed = moeLayers * m.experts * expert;
  const routedActive = moeLayers * m.topk * expert;
  const shared = moeLayers * m.shared * expert;
  const router = moeLayers * m.experts * m.d;
  const norms = (2 * m.layers + 1) * m.d;
  const always = embed + head + attn + dense + shared + router + norms;
  return { total: always + routed, active: always + routedActive, embed, head, attn, dense, routed, routedActive, shared, router, norms, expert, moeLayers };
}

/** Forward FLOPs per token ≈ 2 × the active weights used in matrix products (the embedding lookup is not a product). */
export function flopsPerToken(m: MoeShape): number {
  const c = countParams(m);
  return 2 * (c.active - (m.tied ? 0 : c.embed));
}

/** Expected number of distinct experts one MoE layer touches for B tokens, if each token picks k of N uniformly and
 *  tokens are independent: N · (1 − (1 − k/N)^B). B = 1 → k; large B → N. Skewed routing touches fewer (Jensen). */
export function distinctExperts(N: number, k: number, B: number): number {
  return N * (1 - Math.pow(1 - k / N, B));
}

export interface DecodeRead { distinct: number; expertBytes: number; otherBytes: number; total: number; perToken: number }

/** Weight bytes read in one decode step for a batch of B tokens, under uniform routing (an assumption). */
export function decodeRead(m: MoeShape, B: number, bytesPerParam: number): DecodeRead {
  const c = countParams(m);
  const distinct = distinctExperts(m.experts, m.topk, B);
  const expertBytes = c.moeLayers * distinct * c.expert * bytesPerParam;
  const otherBytes = (c.total - c.routed) * bytesPerParam;
  const total = expertBytes + otherBytes;
  return { distinct, expertBytes, otherBytes, total, perToken: total / B };
}

// ---------------- presets from official config.json files ----------------

export interface Preset { id: string; shape: MoeShape; published: { total: number; active: number } }

export const PRESETS: Preset[] = [
  {
    // https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json ; Mistral: 46.7B total, 12.9B per token
    id: "mixtral",
    shape: { d: 4096, layers: 32, denseLayers: 0, denseFf: 0, experts: 8, topk: 2, shared: 0, expertFf: 14336, vocab: 32000, tied: false,
      attn: { kind: "gqa", heads: 32, kvHeads: 8, headDim: 128 } },
    published: { total: 46.7e9, active: 12.9e9 },
  },
  {
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json ; report: 671B total, 37B activated
    id: "dsv3",
    shape: { d: 7168, layers: 61, denseLayers: 3, denseFf: 18432, experts: 256, topk: 8, shared: 1, expertFf: 2048, vocab: 129280, tied: false,
      attn: { kind: "mla", heads: 128, qLora: 1536, kvLora: 512, qkNope: 128, qkRope: 64, vHead: 128 } },
    published: { total: 671e9, active: 37e9 },
  },
  {
    // https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json ; model card: 235B total, 22B activated
    id: "qwen3",
    shape: { d: 4096, layers: 94, denseLayers: 0, denseFf: 0, experts: 128, topk: 8, shared: 0, expertFf: 1536, vocab: 151936, tied: false,
      attn: { kind: "gqa", heads: 64, kvHeads: 4, headDim: 128, qkNorm: true } },
    published: { total: 235e9, active: 22e9 },
  },
  {
    // https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json ; K2 report: 1.04T total, 32.6B activated
    id: "kimi",
    shape: { d: 7168, layers: 61, denseLayers: 1, denseFf: 18432, experts: 384, topk: 8, shared: 1, expertFf: 2048, vocab: 163840, tied: false,
      attn: { kind: "mla", heads: 64, qLora: 1536, kvLora: 512, qkNope: 128, qkRope: 64, vHead: 128 } },
    published: { total: 1.04e12, active: 32.6e9 },
  },
];

/** A dense model with the same active parameters: same FLOPs per token, memory = active × bytes. */
export function denseEquivalent(m: MoeShape, bytesPerParam: number) {
  const c = countParams(m);
  return { params: c.active, bytes: c.active * bytesPerParam, moeBytes: c.total * bytesPerParam, ratio: c.total / c.active };
}

/** GPUs needed just to hold the weights (no KV cache, no activations): ceil(bytes / usable bytes per GPU). */
export const gpusToHold = (bytes: number, gpuBytes: number) => Math.ceil(bytes / gpuBytes - 1e-9);
