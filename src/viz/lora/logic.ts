// Pure maths for the LoRA visualisations. No React, no strings: unit-tested in logic.test.ts.

// ---------------- 1. parameter and memory counts ----------------

/** Weights in a full d_out × d_in matrix. */
export const fullParams = (dOut: number, dIn: number) => dOut * dIn;

/** Trainable weights of a LoRA adapter on that matrix: B is d_out × r, A is r × d_in. */
export const loraParams = (dOut: number, dIn: number, r: number) => r * (dOut + dIn);

/** Adam keeps two fp32 numbers (m and v) per trainable parameter. */
export const ADAM_BYTES = 8;
/** Rule of thumb for mixed-precision training with Adam: 2 (bf16 weight) + 2 (grad) + 4 (fp32 master) + 8 (Adam). */
export const TRAIN_BYTES = 16;

export interface Linear { name: string; dOut: number; dIn: number }

export interface ModelShape {
  layers: number;
  dModel: number;
  dFF: number; // MLP inner width
  totalParams: number;
}

/** Llama 2 7B: 32 layers, width 4096, MLP 11008, full multi-head attention (q, k, v, o are all 4096 × 4096). */
export const LLAMA2_7B: ModelShape = { layers: 32, dModel: 4096, dFF: 11008, totalParams: 6_738_415_616 };

export type Targets = "qv" | "attn" | "all";

/** The linear layers that get an adapter, in ONE transformer block. */
export function targetModules(m: ModelShape, targets: Targets): Linear[] {
  const sq = (name: string): Linear => ({ name, dOut: m.dModel, dIn: m.dModel });
  const qv = [sq("q_proj"), sq("v_proj")];
  if (targets === "qv") return qv;
  const attn = [sq("q_proj"), sq("k_proj"), sq("v_proj"), sq("o_proj")];
  if (targets === "attn") return attn;
  return [
    ...attn,
    { name: "gate_proj", dOut: m.dFF, dIn: m.dModel },
    { name: "up_proj", dOut: m.dFF, dIn: m.dModel },
    { name: "down_proj", dOut: m.dModel, dIn: m.dFF },
  ];
}

export function modelLora(m: ModelShape, targets: Targets, r: number) {
  const mods = targetModules(m, targets);
  const perLayer = mods.reduce((s, l) => s + loraParams(l.dOut, l.dIn, r), 0);
  const trainable = perLayer * m.layers;
  const covered = mods.reduce((s, l) => s + fullParams(l.dOut, l.dIn), 0) * m.layers; // frozen weights that got adapters
  return {
    modules: mods.length,
    perLayer,
    trainable,
    covered,
    share: trainable / m.totalParams,
    adamFull: ADAM_BYTES * m.totalParams,
    adamLora: ADAM_BYTES * trainable,
    adapterBytes: 2 * trainable, // adapter file in bf16
  };
}

/** Training memory before activations: full fine-tuning vs LoRA on a bf16 frozen base. */
export function trainMemory(totalParams: number, trainable: number, frozenBytesPerParam = 2) {
  return {
    full: TRAIN_BYTES * totalParams,
    lora: frozenBytesPerParam * totalParams + TRAIN_BYTES * trainable,
  };
}

/** Decimal units (1 GB = 10⁹ bytes), to match "7 × 10⁹ × 16 bytes = 112 GB" in the text. */
export function fmtBytes(b: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (b >= 1000 && i < units.length - 1) { b /= 1000; i++; }
  return `${b >= 100 || i === 0 ? Math.round(b) : b.toFixed(1)} ${units[i]}`;
}

/** Percent with enough digits to show tiny shares: 0.062%, 0.59%, 12%. */
export function fmtPct(x: number): string {
  const p = x * 100;
  if (p >= 10) return `${Math.round(p)}%`;
  if (p >= 1) return `${p.toFixed(1)}%`;
  if (p >= 0.1) return `${p.toFixed(2)}%`;
  return `${p.toPrecision(2)}%`;
}

/** 4194304 → "4.19M", 65536 → "65.5k". */
export function fmtCount(n: number): string {
  if (n >= 1e9) return `${+(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${+(n / 1e6).toFixed(2)}M`;
  if (n >= 1e4) return `${+(n / 1e3).toFixed(1)}k`;
  return String(n);
}

// ---------------- 2. low-rank approximation ----------------

/** Small seeded PRNG (mulberry32), so the "weight update" is the same on every visit. */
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

/** Standard normal numbers (Box–Muller). */
export function gauss(rand: () => number) {
  return () => {
    const u = Math.max(rand(), 1e-12), v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

export type Mat = number[][];

const zeros = (m: number, n: number): Mat => Array.from({ length: m }, () => new Array(n).fill(0));

/**
 * A synthetic "weight update": a sum of `strengths.length` rank-1 parts with falling strength,
 * plus Gaussian noise of size `noise` in every entry. So it is close to low rank, but not exactly.
 */
export function syntheticUpdate(n: number, strengths: number[], noise: number, seed = 7): Mat {
  const g = gauss(rng(seed));
  const M = zeros(n, n);
  for (const s of strengths) {
    const u = Array.from({ length: n }, g), v = Array.from({ length: n }, g);
    const nu = Math.hypot(...u), nv = Math.hypot(...v);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i][j] += (s * u[i] * v[j]) / (nu * nv);
  }
  const gn = gauss(rng(seed + 1000));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i][j] += noise * gn();
  return M;
}

/** Pure noise with the same Frobenius norm as `like`: a matrix with no low-rank structure. */
export function noiseLike(like: Mat, seed = 99): Mat {
  const n = like.length, m = like[0].length;
  const g = gauss(rng(seed));
  const N = Array.from({ length: n }, () => Array.from({ length: m }, g));
  const k = frob(like) / frob(N);
  return N.map((row) => row.map((x) => x * k));
}

export const frob = (M: Mat) => Math.sqrt(M.reduce((s, row) => s + row.reduce((t, x) => t + x * x, 0), 0));

/**
 * Thin SVD by one-sided Jacobi rotations: M (m × n, m ≥ n) = U · diag(S) · Vᵀ.
 * Singular values come back sorted from largest to smallest. Fine for the small matrices here.
 */
export function svd(M: Mat): { U: Mat; S: number[]; V: Mat } {
  const m = M.length, n = M[0].length;
  if (m < n) throw new Error("svd: expects m ≥ n");
  const A = M.map((r) => r.slice()); // columns get rotated until they are orthogonal
  const V = zeros(n, n);
  for (let i = 0; i < n; i++) V[i][i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let a = 0, b = 0, c = 0;
        for (let i = 0; i < m; i++) { a += A[i][p] ** 2; b += A[i][q] ** 2; c += A[i][p] * A[i][q]; }
        if (Math.abs(c) <= 1e-15 * Math.sqrt(a * b) || c === 0) continue;
        off = Math.max(off, Math.abs(c) / Math.sqrt(a * b));
        const zeta = (b - a) / (2 * c);
        const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
        for (let i = 0; i < m; i++) { const x = A[i][p], y = A[i][q]; A[i][p] = cs * x - sn * y; A[i][q] = sn * x + cs * y; }
        for (let i = 0; i < n; i++) { const x = V[i][p], y = V[i][q]; V[i][p] = cs * x - sn * y; V[i][q] = sn * x + cs * y; }
      }
    }
    if (off < 1e-13) break;
  }
  const S0 = Array.from({ length: n }, (_, j) => Math.sqrt(A.reduce((s, r) => s + r[j] ** 2, 0)));
  const order = S0.map((_, j) => j).sort((x, y) => S0[y] - S0[x]);
  const S = order.map((j) => S0[j]);
  const U = A.map((r) => order.map((j) => (S0[j] > 0 ? r[j] / S0[j] : 0)));
  const Vs = V.map((r) => order.map((j) => r[j]));
  return { U, S, V: Vs };
}

/** Best rank-r approximation (Eckart–Young): keep the r largest singular directions. */
export function rankApprox(d: { U: Mat; S: number[]; V: Mat }, r: number): Mat {
  const m = d.U.length, n = d.V.length;
  const out = zeros(m, n);
  for (let k = 0; k < Math.min(r, d.S.length); k++) {
    const s = d.S[k];
    for (let i = 0; i < m; i++) {
      const us = d.U[i][k] * s;
      for (let j = 0; j < n; j++) out[i][j] += us * d.V[j][k];
    }
  }
  return out;
}

/** Relative error ‖M − M_r‖ / ‖M‖ for every r = 0 … n, from the singular values alone. */
export function errorCurve(S: number[]): number[] {
  const total = S.reduce((s, x) => s + x * x, 0);
  const out: number[] = [];
  let tail = total;
  for (let r = 0; r <= S.length; r++) {
    out.push(Math.sqrt(Math.max(0, tail) / total));
    if (r < S.length) tail -= S[r] * S[r];
  }
  return out;
}

export const sub = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((x, j) => x - B[i][j]));
