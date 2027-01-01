// Pure maths for the efficient-attention visualisations (src/viz/efficient-attention/). No React, no strings:
// unit-tested in logic.test.ts.

export type Mat = number[][];
export const KiB = 1024;
export const MiB = 1024 ** 2;
export const GiB = 1024 ** 3;
export const TiB = 1024 ** 4;

// =====================================================================================================
// 1. FlashAttention tile stepper
// =====================================================================================================

/** mulberry32: small seeded generator, so the toy is the same on every load. */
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
function randn(r: () => number): number {
  const u = Math.max(r(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}
const randMat = (rows: number, cols: number, r: () => number, std: number): Mat =>
  Array.from({ length: rows }, () => Array.from({ length: cols }, () => Math.round(randn(r) * std * 100) / 100));

export const TOY_N = 8;
export const TOY_D = 4;
export const TOY_SEED = 13;
/** The highlighted query row when the page opens. */
export const TOY_ROW = 5;

/** Seeded Q, K, V (8 × 4 each), rounded to 2 decimals so the numbers are easy to read. */
export function toyQKV(seed = TOY_SEED) {
  const r = rng(seed);
  return { Q: randMat(TOY_N, TOY_D, r, 1.3), K: randMat(TOY_N, TOY_D, r, 1.3), V: randMat(TOY_N, TOY_D, r, 1) };
}

/** Scaled scores S = Q Kᵀ / √d (no mask). */
export function scores(Q: Mat, K: Mat): Mat {
  const s = 1 / Math.sqrt(Q[0].length);
  return Q.map((q) => K.map((k) => q.reduce((a, x, i) => a + x * k[i], 0) * s));
}

/** Plain softmax attention: the reference the tiled version must match. Causal: key j is visible to query i iff j ≤ i. */
export function naiveAttention(Q: Mat, K: Mat, V: Mat, causal: boolean) {
  const S = scores(Q, K);
  const P = S.map((row, i) => {
    const vis = row.map((x, j) => (causal && j > i ? -Infinity : x));
    const m = Math.max(...vis);
    const e = vis.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)));
    const l = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / l);
  });
  const O = P.map((p) => V[0].map((_, c) => p.reduce((a, w, j) => a + w * V[j][c], 0)));
  return { S, P, O };
}

export type LoopOrder = "fa1" | "fa2";
export interface Tile { i: number; j: number } // Q block i, K/V block j

/** A tile is skipped under the causal mask when its smallest key index is above its largest query index. */
export const tileMasked = (i: number, j: number, br: number, bc: number, n: number) =>
  j * bc > Math.min(n, (i + 1) * br) - 1;

/**
 * The tiles in the order the kernel visits them.
 * FA-2: outer loop over Q blocks (one thread block per Q block), inner loop over K/V blocks.
 * FA-1: outer loop over K/V blocks, inner loop over Q blocks (Algorithm 1 of the FlashAttention paper).
 */
export function tileOrder(n: number, br: number, bc: number, causal: boolean, order: LoopOrder): Tile[] {
  const tr = Math.ceil(n / br), tc = Math.ceil(n / bc);
  const out: Tile[] = [];
  if (order === "fa2") {
    for (let i = 0; i < tr; i++) for (let j = 0; j < tc; j++) if (!(causal && tileMasked(i, j, br, bc, n))) out.push({ i, j });
  } else {
    for (let j = 0; j < tc; j++) for (let i = 0; i < tr; i++) if (!(causal && tileMasked(i, j, br, bc, n))) out.push({ i, j });
  }
  return out;
}

/**
 * HBM traffic in elements (one number = one element), with a stated simple model: every load of a tile from HBM
 * counts once, nothing is served from a cache in between.
 * Naive (Algorithm 0 of the paper): read Q, K, write S; read S, write P; read P and V, write O.
 *   reads 2N² + 3Nd, writes 2N² + Nd. The causal mask does not change it: the full N × N matrices are stored.
 * FA-2: per Q block read Q_i once; per visited tile read K_j and V_j; per Q block write O_i and the logsumexp L_i.
 * FA-1: write the initial O, ℓ, m; per K/V block read K_j, V_j; per visited tile read Q_i, O_i, ℓ_i, m_i and
 *   write O_i, ℓ_i, m_i back.
 */
export function naiveHbm(n: number, d: number) {
  return { reads: 2 * n * n + 3 * n * d, writes: 2 * n * n + n * d };
}

export interface HbmStep { reads: number; writes: number }

/** Reads and writes caused by each step of `tiles` (same length as tiles), plus FA-1's initial writes. */
export function tiledHbmSteps(tiles: Tile[], n: number, d: number, br: number, bc: number, order: LoopOrder) {
  const rows = (i: number) => Math.min(br, n - i * br);
  const colsOf = (j: number) => Math.min(bc, n - j * bc);
  const steps: HbmStep[] = [];
  const init = order === "fa1" ? n * d + 2 * n : 0;
  tiles.forEach((t, s) => {
    let reads = 0, writes = 0;
    if (order === "fa2") {
      const first = s === 0 || tiles[s - 1].i !== t.i;
      const last = s === tiles.length - 1 || tiles[s + 1].i !== t.i;
      if (first) reads += rows(t.i) * d;
      reads += 2 * colsOf(t.j) * d;
      if (last) writes += rows(t.i) * d + rows(t.i);
    } else {
      const first = s === 0 || tiles[s - 1].j !== t.j;
      if (first) reads += 2 * colsOf(t.j) * d;
      reads += 2 * rows(t.i) * d + 2 * rows(t.i);
      writes += rows(t.i) * d + 2 * rows(t.i);
    }
    steps.push({ reads, writes });
  });
  return { init, steps };
}

/** Total tiled traffic for any size (used for the "at real size" line). */
export function tiledHbm(n: number, d: number, br: number, bc: number, causal: boolean, order: LoopOrder) {
  const tiles = tileOrder(n, br, bc, causal, order);
  const { init, steps } = tiledHbmSteps(tiles, n, d, br, bc, order);
  const reads = steps.reduce((a, s) => a + s.reads, 0);
  const writes = init + steps.reduce((a, s) => a + s.writes, 0);
  return { reads, writes, tiles: tiles.length, allTiles: Math.ceil(n / br) * Math.ceil(n / bc) };
}

/** Elements held on chip while one tile is processed: Q_i, K_j, V_j, the score tile, the output accumulator, m and ℓ. */
export const sramElems = (br: number, bc: number, d: number) => br * d + 2 * bc * d + br * bc + br * d + 2 * br;

/** What happened to one query row during one tile. */
export interface RowEvent {
  step: number; // 1-based step number
  tile: Tile;
  keys: number[]; // key indices in this tile
  s: number[]; // scaled scores of this row for those keys (-Infinity where masked)
  mOld: number; mNew: number; alpha: number; // alpha = exp(mOld − mNew), the rescale factor of the old sums
  lOld: number; lNew: number;
  accOld: number[]; accNew: number[]; // FA-2 un-normalised accumulator Õ (divided by ℓ only at the end)
}

export interface FlashFrame {
  step: number; // tiles done
  m: number[]; l: number[]; acc: Mat; // per-row running state after `step` tiles
  done: boolean[][]; // done[i][j] for tiles
}

/**
 * Runs the tiled forward pass with the online softmax, one tile per step, and records the state after every step.
 * Per row and tile: m_new = max(m, rowmax(S_tile)); ℓ_new = e^{m − m_new} ℓ + Σ e^{S − m_new};
 * Õ_new = e^{m − m_new} Õ + Σ e^{S − m_new} V. At the end O = Õ / ℓ.
 */
export function flashRun(Q: Mat, K: Mat, V: Mat, br: number, bc: number, causal: boolean, order: LoopOrder) {
  const n = Q.length, dv = V[0].length;
  const S = scores(Q, K);
  const tiles = tileOrder(n, br, bc, causal, order);
  const m = new Array(n).fill(-Infinity), l = new Array(n).fill(0);
  const acc: Mat = Array.from({ length: n }, () => new Array(dv).fill(0));
  const tr = Math.ceil(n / br), tc = Math.ceil(n / bc);
  const done = Array.from({ length: tr }, () => new Array(tc).fill(false));
  const snap = (step: number): FlashFrame => ({ step, m: [...m], l: [...l], acc: acc.map((r) => [...r]), done: done.map((r) => [...r]) });
  const frames: FlashFrame[] = [snap(0)];
  const events: RowEvent[][] = Array.from({ length: n }, () => []);
  tiles.forEach((t, si) => {
    const keys = Array.from({ length: Math.min(bc, n - t.j * bc) }, (_, c) => t.j * bc + c);
    for (let r = t.i * br; r < Math.min(n, (t.i + 1) * br); r++) {
      const s = keys.map((k) => (causal && k > r ? -Infinity : S[r][k]));
      const tileMax = Math.max(...s);
      const mOld = m[r], lOld = l[r], accOld = [...acc[r]];
      const mNew = Math.max(mOld, tileMax);
      if (mNew === -Infinity) continue; // this row sees nothing yet (cannot happen on the diagonal-or-earlier tiles)
      const alpha = mOld === -Infinity ? 0 : Math.exp(mOld - mNew);
      const p = s.map((x) => (x === -Infinity ? 0 : Math.exp(x - mNew)));
      const lNew = alpha * lOld + p.reduce((a, b) => a + b, 0);
      const accNew = accOld.map((a, c) => alpha * a + p.reduce((q, w, kk) => q + w * V[keys[kk]][c], 0));
      m[r] = mNew; l[r] = lNew; acc[r] = accNew;
      events[r].push({ step: si + 1, tile: t, keys, s, mOld, mNew, alpha, lOld, lNew, accOld, accNew });
    }
    done[t.i][t.j] = true;
    frames.push(snap(si + 1));
  });
  const O = acc.map((row, r) => row.map((x) => x / l[r]));
  const lse = m.map((mm, r) => mm + Math.log(l[r]));
  return { S, tiles, frames, events, O, lse };
}

export const maxAbsDiff = (a: Mat, b: Mat) => Math.max(...a.map((r, i) => Math.max(...r.map((x, j) => Math.abs(x - b[i][j])))));

// =====================================================================================================
// 2. Architecture memory and compute planner
// =====================================================================================================

/** Softmax attention layers (MHA when kvHeads = qHeads, GQA when fewer). KV per token per layer = kvHeads·(dqk + dv). */
export interface AttnMix { kind: "attn"; layers: number; qHeads: number; kvHeads: number; dqk: number; dv: number; window: number | null }
/**
 * Multi-head latent attention. The cache holds the latent c_KV (d_c) and the shared RoPE key (d_R) per token per layer.
 * Prefill / training runs in "MHA mode": per head, query–key width dNope + d_R and value width dv.
 * Decode runs with W_UK and W_UV absorbed: scores over d_c + d_R numbers per cached token, output in d_c.
 */
export interface MlaMix { kind: "mla"; layers: number; qHeads: number; dc: number; dr: number; dNope: number; dv: number }
/** Fixed-size recurrent state (SSM or linear attention): `state` + `conv` elements per layer per sequence. */
export interface StateMix { kind: "state"; layers: number; state: number; conv: number }
export type Mix = AttnMix | MlaMix | StateMix;

export interface Arch {
  id: string;
  mixers: Mix[];
  totalParams: number; // for the weights in memory
  activeParams: number; // for the 2·N_active FLOPs per token of the weight matmuls
}

const gqa = (layers: number, qHeads: number, kvHeads: number, head: number, window: number | null = null): AttnMix =>
  ({ kind: "attn", layers, qHeads, kvHeads, dqk: head, dv: head, window });

/** Mamba-2 layer: heads × head_dim × d_state, conv state (kernel − 1) × (d_inner + 2·groups·d_state). */
export const mamba2State = (heads: number, headDim: number, dState: number, groups: number, convK = 4) => ({
  state: heads * headDim * dState,
  conv: (convK - 1) * (heads * headDim + 2 * groups * dState),
});
/** Mamba-1 layer: d_inner × d_state, conv state (kernel − 1) × d_inner. */
export const mamba1State = (dInner: number, dState: number, convK = 4) => ({ state: dInner * dState, conv: (convK - 1) * dInner });

// Nemotron-H-8B Mamba-2 layer (paper Table 1 + config.json): 128 heads × 64, d_state 128, 8 groups, conv kernel 4.
const NEMO_M2 = mamba2State(128, 64, 128, 8);

/** The 8B body (Llama-3-8B shape: 32 layers, 32 query heads, head dim 128), with the token mixer swapped. */
export const BODY_PARAMS = 8e9;
export function bodyArchs(hybridK: number): Arch[] {
  const L = 32, P = BODY_PARAMS;
  const a = Math.round(L / hybridK);
  return [
    { id: "mha", mixers: [gqa(L, 32, 32, 128)], totalParams: P, activeParams: P },
    { id: "gqa", mixers: [gqa(L, 32, 8, 128)], totalParams: P, activeParams: P },
    { id: "mla", mixers: [{ kind: "mla", layers: L, qHeads: 32, dc: 512, dr: 64, dNope: 128, dv: 128 }], totalParams: P, activeParams: P },
    { id: "swa", mixers: [gqa(L, 32, 8, 128, 4096)], totalParams: P, activeParams: P },
    { id: "ssm", mixers: [{ kind: "state", layers: L, ...NEMO_M2 }], totalParams: P, activeParams: P },
    { id: "hybrid", mixers: [gqa(a, 32, 8, 128), { kind: "state", layers: L - a, ...NEMO_M2 }], totalParams: P, activeParams: P },
  ];
}

/** Published shapes, from the official config.json files and reports (see the captions for sources). */
export const PUBLISHED: Arch[] = [
  // Llama 3.1 8B: 32 layers, 32 q heads, 8 KV heads, head dim 128.
  { id: "llama", mixers: [gqa(32, 32, 8, 128)], totalParams: 8e9, activeParams: 8e9 },
  // Mistral 7B v0.1: same attention shape, sliding window 4,096 in every layer (rolling buffer cache); v0.3's config has no window.
  { id: "mistral", mixers: [gqa(32, 32, 8, 128, 4096)], totalParams: 7.3e9, activeParams: 7.3e9 },
  // DeepSeek-V3: 61 MLA layers, 128 heads, d_c 512, d_R 64, nope 128, v 128; 671B total, 37B active.
  { id: "dsv3", mixers: [{ kind: "mla", layers: 61, qHeads: 128, dc: 512, dr: 64, dNope: 128, dv: 128 }], totalParams: 671e9, activeParams: 37e9 },
  // Jamba v0.1: 32 layers, attention every 8th (4 layers, 8 KV heads × 128), 28 Mamba-1 layers (d_inner 8192, d_state 16).
  { id: "jamba", mixers: [gqa(4, 32, 8, 128), { kind: "state", layers: 28, ...mamba1State(8192, 16) }], totalParams: 52e9, activeParams: 12e9 },
  // Nemotron-H-8B: 52 layers = 4 attention (8 KV heads × 128) + 24 Mamba-2 + 24 FFN.
  { id: "nemotron", mixers: [gqa(4, 32, 8, 128), { kind: "state", layers: 24, ...NEMO_M2 }], totalParams: 8e9, activeParams: 8e9 },
  // Qwen3-Next-80B-A3B: 48 layers = 12 gated attention (16 q / 2 KV heads × 256) + 36 Gated DeltaNet
  // (32 value heads × 128 × 128 state; conv over q, k, v: 16·128 + 16·128 + 32·128 = 8,192 channels).
  { id: "qwen3next", mixers: [gqa(12, 16, 2, 256), { kind: "state", layers: 36, state: 32 * 128 * 128, conv: 3 * 8192 }], totalParams: 80e9, activeParams: 3e9 },
];

const visible = (n: number, w: number | null) => (w === null ? n : Math.min(n, w));

/** Cache + state bytes of ONE sequence at context n. Attention grows with n (capped at the window); state does not. */
export function seqBytes(a: Arch, n: number, bytes: number): number {
  let e = 0;
  for (const m of a.mixers) {
    if (m.kind === "attn") e += m.layers * m.kvHeads * (m.dqk + m.dv) * visible(n, m.window);
    else if (m.kind === "mla") e += m.layers * (m.dc + m.dr) * n;
    else e += m.layers * (m.state + m.conv);
  }
  return e * bytes;
}

/** Parts of seqBytes: the growing cache and the constant state. */
export function seqParts(a: Arch, n: number, bytes: number) {
  const state = a.mixers.reduce((s, m) => (m.kind === "state" ? s + m.layers * (m.state + m.conv) : s), 0) * bytes;
  return { cache: seqBytes(a, n, bytes) - state, state };
}

/** Bytes read per generated token for one sequence: its cache/state once, plus the active weights shared by B sequences. */
export function decodeBytesPerToken(a: Arch, n: number, B: number, cacheBytes: number, weightBytes: number) {
  return seqBytes(a, n, cacheBytes) + (a.activeParams * weightBytes) / B;
}

/** Number of (query, key) pairs a causal pass over n tokens computes, when each query sees at most w keys (itself included). */
export function causalPairs(n: number, w: number | null): number {
  if (w === null || n <= w) return (n * (n + 1)) / 2;
  return (w * (w + 1)) / 2 + (n - w) * w;
}

/**
 * Token-mixer FLOPs of a causal prefill of n tokens (1 multiply-add = 2 FLOPs).
 * Attention: per pair and head, a q·k dot product (2·dqk) and a weighted add of v (2·dv).
 * MLA in MHA mode: dqk = dNope + d_R.
 * State layers: about 4 FLOPs per state element per token (read-update and read-out). This is an estimate for the
 * recurrent form; chunked training kernels do extra intra-chunk work.
 */
export function prefillMixerFlops(a: Arch, n: number): number {
  let f = 0;
  for (const m of a.mixers) {
    if (m.kind === "attn") f += m.layers * 2 * m.qHeads * (m.dqk + m.dv) * causalPairs(n, m.window);
    else if (m.kind === "mla") f += m.layers * 2 * m.qHeads * (m.dNope + m.dr + m.dv) * causalPairs(n, null);
    else f += m.layers * 4 * m.state * n;
  }
  return f;
}
/** Weight-matmul FLOPs of the same prefill: 2 × active parameters per token. */
export const prefillLinearFlops = (a: Arch, n: number) => 2 * a.activeParams * n;

/**
 * Token-mixer FLOPs for ONE new token at context n (decode).
 * MLA with absorbed weights: per head and cached token, a dot product over d_c + d_R and an add over d_c.
 */
export function decodeMixerFlops(a: Arch, n: number): number {
  let f = 0;
  for (const m of a.mixers) {
    if (m.kind === "attn") f += m.layers * 2 * m.qHeads * (m.dqk + m.dv) * visible(n, m.window);
    else if (m.kind === "mla") f += m.layers * 2 * m.qHeads * (m.dc + m.dr + m.dc) * n;
    else f += m.layers * 4 * m.state;
  }
  return f;
}

/** FLOPs per byte of cache read at decode, for the attention-type layers only (MHA ≈ 1, GQA-8 ≈ 4 at 2 bytes). */
export function attnFlopsPerCacheByte(a: Arch, n: number, bytes: number): number | null {
  let f = 0, b = 0;
  for (const m of a.mixers) {
    if (m.kind === "attn") {
      f += m.layers * 2 * m.qHeads * (m.dqk + m.dv) * visible(n, m.window);
      b += m.layers * m.kvHeads * (m.dqk + m.dv) * visible(n, m.window) * bytes;
    } else if (m.kind === "mla") {
      f += m.layers * 2 * m.qHeads * (m.dc + m.dr + m.dc) * n;
      b += m.layers * (m.dc + m.dr) * n * bytes;
    }
  }
  return b === 0 ? null : f / b;
}

/** Memory left for the cache on one GPU: total × (1 − overhead) − weights. Same recipe as the KV-cache page. */
export const cacheBudget = (gpuGiB: number, weights: number, overhead = 0.1) => Math.max(0, gpuGiB * GiB * (1 - overhead) - weights);

/**
 * Smallest context n in [lo, hi] at which B sequences need more than `budget` bytes, or null if they never do in that
 * range. Returns lo if they already do at lo. seqBytes is non-decreasing in n, so a binary search works.
 */
export function crossing(a: Arch, B: number, bytes: number, budget: number, lo = 1024, hi = 1 << 20): number | null {
  const over = (n: number) => B * seqBytes(a, n, bytes) > budget;
  if (over(lo)) return lo;
  if (!over(hi)) return null;
  let l = lo, h = hi;
  while (h - l > 1) {
    const mid = Math.floor((l + h) / 2);
    if (over(mid)) h = mid; else l = mid;
  }
  return h;
}

/** Context lengths on the slider and the chart: 1k, 2k, …, 1M. */
export const CONTEXTS = Array.from({ length: 11 }, (_, i) => 1024 * 2 ** i);
export const USERS = [1, 4, 16, 32, 64, 128, 256];

export function fmtBytes(b: number): string {
  if (b >= TiB) return `${(b / TiB).toFixed(b >= 10 * TiB ? 0 : 1)} TiB`;
  if (b >= GiB) return `${(b / GiB).toFixed(b >= 100 * GiB ? 0 : b >= 10 * GiB ? 1 : 2)} GiB`;
  if (b >= MiB) return `${(b / MiB).toFixed(b >= 100 * MiB ? 0 : 1)} MiB`;
  if (b >= KiB) return `${(b / KiB).toFixed(b >= 100 * KiB ? 0 : 1)} KiB`;
  return `${Math.round(b)} B`;
}
export function fmtTokens(n: number): string {
  if (n >= 1 << 20) return `${n / (1 << 20)}M`;
  if (n >= 1024) return `${Math.round(n / 1024)}k`;
  return String(n);
}
export function fmtFlops(f: number): string {
  const u: [number, string][] = [[1e18, "E"], [1e15, "P"], [1e12, "T"], [1e9, "G"], [1e6, "M"]];
  for (const [v, s] of u) if (f >= v) return `${(f / v).toFixed(f / v >= 100 ? 0 : f / v >= 10 ? 1 : 2)} ${s}FLOP`;
  return `${Math.round(f)} FLOP`;
}
