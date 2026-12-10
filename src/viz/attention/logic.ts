// Pure maths for the self-attention visualisations. No DOM here, so it is unit-tested.

export type Mat = number[][];

export function rng(seed: number) {
  // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(r: () => number): number {
  const u = Math.max(r(), 1e-12);
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const randMat = (rows: number, cols: number, r: () => number, std = 1): Mat =>
  Array.from({ length: rows }, () => Array.from({ length: cols }, () => randn(r) * std));

export function matmul(a: Mat, b: Mat): Mat {
  const n = a.length, k = b.length, m = b[0].length;
  if (a[0].length !== k) throw new Error(`matmul shape mismatch ${a[0].length} vs ${k}`);
  const out: Mat = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++)
    for (let p = 0; p < k; p++) {
      const x = a[i][p];
      for (let j = 0; j < m; j++) out[i][j] += x * b[p][j];
    }
  return out;
}

export const transpose = (a: Mat): Mat => a[0].map((_, j) => a.map((row) => row[j]));
export const scale = (a: Mat, s: number): Mat => a.map((r) => r.map((x) => x * s));
export const cols = (a: Mat, from: number, to: number): Mat => a.map((r) => r.slice(from, to));

/** Numerically stable softmax over one row; -Infinity entries get weight 0. */
export function softmax(row: number[]): number[] {
  const max = Math.max(...row);
  if (max === -Infinity) return row.map(() => 0); // fully masked row
  const e = row.map((x) => Math.exp(x - max));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}
export const softmaxRows = (a: Mat): Mat => a.map(softmax);

export const causalMask = (a: Mat): Mat => a.map((r, i) => r.map((x, j) => (j > i ? -Infinity : x)));

export function entropy(p: number[]): number {
  return -p.reduce((s, x) => (x > 0 ? s + x * Math.log(x) : s), 0);
}

export interface AttentionTrace {
  X: Mat; Q: Mat; K: Mat; V: Mat;
  S: Mat;        // raw scores Q Kᵀ
  Ss: Mat;       // scaled by 1/√d_k
  Sm: Mat;       // after mask
  A: Mat;        // softmax weights
  O: Mat;        // A V
  dk: number;
}

export interface Weights { Wq: Mat; Wk: Mat; Wv: Mat }

/** Single-head trace on head slice [h*dk, (h+1)*dk) of the projected Q/K/V. */
export function attentionTrace(
  X: Mat, w: Weights, opts: { causal: boolean; scaled: boolean; head: number; heads: number },
): AttentionTrace {
  const dModel = w.Wq[0].length;
  const dk = dModel / opts.heads;
  const lo = opts.head * dk, hi = lo + dk;
  const Q = cols(matmul(X, w.Wq), lo, hi);
  const K = cols(matmul(X, w.Wk), lo, hi);
  const V = cols(matmul(X, w.Wv), lo, hi);
  const S = matmul(Q, transpose(K));
  const Ss = opts.scaled ? scale(S, 1 / Math.sqrt(dk)) : S;
  const Sm = opts.causal ? causalMask(Ss) : Ss;
  const A = softmaxRows(Sm);
  const O = matmul(A, V);
  return { X, Q, K, V, S, Ss, Sm, A, O, dk };
}

/** Deterministic toy model: token embeddings + projection weights. */
export function toyModel(tokens: string[], dModel: number, seed = 7) {
  const r = rng(seed);
  const vocab = new Map<string, number[]>();
  const X = tokens.map((t, pos) => {
    if (!vocab.has(t)) vocab.set(t, Array.from({ length: dModel }, () => randn(r)));
    // add a small sinusoidal position signal so repeated words differ
    return vocab.get(t)!.map((x, i) => x + 0.5 * (i % 2 ? Math.cos(pos / 10 ** (i / dModel)) : Math.sin(pos / 10 ** (i / dModel))));
  });
  const std = 1 / Math.sqrt(dModel);
  const w: Weights = { Wq: randMat(dModel, dModel, r, std * 1.6), Wk: randMat(dModel, dModel, r, std * 1.6), Wv: randMat(dModel, dModel, r, std) };
  return { X, w };
}

/**
 * Why scale by 1/√d_k: for q, k with i.i.d. N(0,1) entries, q·k has variance d_k.
 * Returns the softmax over `n` keys for one query, with and without scaling.
 */
export function scalingExperiment(dk: number, n = 12, seed = 3) {
  const r = rng(seed * 1000 + dk);
  const q = Array.from({ length: dk }, () => randn(r));
  const keys = Array.from({ length: n }, () => Array.from({ length: dk }, () => randn(r)));
  const logits = keys.map((k) => k.reduce((s, x, i) => s + x * q[i], 0));
  const raw = softmax(logits);
  const scaled = softmax(logits.map((x) => x / Math.sqrt(dk)));
  const std = (xs: number[]) => {
    const m = xs.reduce((a, b) => a + b, 0) / xs.length;
    return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length);
  };
  return {
    raw, scaled,
    logitStd: std(logits),
    scaledStd: std(logits.map((x) => x / Math.sqrt(dk))),
    entropyRaw: entropy(raw), entropyScaled: entropy(scaled), maxEntropy: Math.log(n),
    // softmax Jacobian diag term p(1-p) at the argmax: gradient that flows back to the winning logit
    gradRaw: Math.max(...raw) * (1 - Math.max(...raw)),
    gradScaled: Math.max(...scaled) * (1 - Math.max(...scaled)),
  };
}

/** Back-of-envelope transformer costs (standard GPT block, MLP 4x, ignoring embeddings). */
export function attentionCost(p: { d: number; layers: number; n: number; heads: number; bytes: number; batch: number }) {
  const { d, layers: L, n, heads, bytes, batch } = p;
  const params = 12 * L * d * d;
  const matmulFlopsPerToken = 2 * params; // forward: 2 FLOPs per parameter per token
  const attnFlopsPerTokenFull = 4 * L * n * d; // QKᵀ and A·V, each 2·n·d per layer
  const attnFlopsPerTokenCausal = attnFlopsPerTokenFull / 2; // average context n/2
  const scoreMatBytesPerLayer = batch * heads * n * n * bytes; // naive (non-fused) attention
  return {
    params,
    matmulFlopsPerToken,
    attnFlopsPerTokenFull,
    attnFlopsPerTokenCausal,
    attnShareCausal: attnFlopsPerTokenCausal / (attnFlopsPerTokenCausal + matmulFlopsPerToken),
    crossoverFull: 6 * d, // 4nd = 24d²  →  n = 6d
    crossoverCausal: 12 * d,
    scoreMatBytesPerLayer,
  };
}

export function fmt(x: number, digits = 2): string {
  const units: [number, string][] = [[1e15, "P"], [1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "k"]];
  for (const [v, u] of units) if (Math.abs(x) >= v) return `${(x / v).toFixed(digits)}${u}`;
  return x.toFixed(digits);
}
export function fmtBytes(b: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (b >= 1024 && i < units.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(b >= 100 ? 0 : 1)} ${units[i]}`;
}
