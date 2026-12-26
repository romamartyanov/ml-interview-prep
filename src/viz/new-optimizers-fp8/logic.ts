// Maths for the new-optimizers-fp8 visualisations:
// 1. Muon's Newton–Schulz orthogonalisation of a small gradient matrix (coefficients from Keller Jordan's Muon write-up, 2024).
// 2. FP8 / FP4 rounding of a tensor with outliers under different scaling schemes
//    (per-tensor, delayed, MX-style power-of-two blocks of 32, NVFP4-style blocks of 16 with an E4M3 scale).
// Float rounding (round to nearest even, subnormals, saturation to ±max) reuses the tested encoder of the quantization page.
import { encode, FORMATS, maxValue, minSubnormal, type FloatFormat } from "../quantization/logic";
import { gauss, rng, svd, frob, type Mat } from "../lora/logic";

export type { Mat };

// ---------------------------------------------------------------- 1. Newton–Schulz

export interface Coeffs { a: number; b: number; c: number }
/** The tuned quintic used by Muon: fast growth of small singular values, no exact convergence to 1. */
export const MUON: Coeffs = { a: 3.4445, b: -4.775, c: 2.0315 };
/** The simple baseline from the same write-up: converges to exactly 1, but more slowly. */
export const BASELINE: Coeffs = { a: 2, b: -1.5, c: 0.5 };
export const COEFFS = { muon: MUON, baseline: BASELINE } as const;
export type CoeffId = keyof typeof COEFFS;

/** What one iteration does to each singular value: φ(x) = a·x + b·x³ + c·x⁵. */
export const phi = (x: number, k: Coeffs) => k.a * x + k.b * x ** 3 + k.c * x ** 5;

export const transpose = (M: Mat): Mat => M[0].map((_, j) => M.map((r) => r[j]));
export function matmul(A: Mat, B: Mat): Mat {
  const n = A.length, m = B[0].length, k = B.length;
  const out: Mat = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++)
    for (let p = 0; p < k; p++) {
      const a = A[i][p];
      if (a === 0) continue;
      for (let j = 0; j < m; j++) out[i][j] += a * B[p][j];
    }
  return out;
}
const scale = (M: Mat, s: number): Mat => M.map((r) => r.map((x) => x * s));
const add = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((x, j) => x + B[i][j]));

/** One iteration on a wide matrix X (rows ≤ cols): A = X Xᵀ, X ← a·X + (b·A + c·A²)·X. */
export function nsStep(X: Mat, k: Coeffs): Mat {
  const A = matmul(X, transpose(X));
  const B = add(scale(A, k.b), scale(matmul(A, A), k.c));
  return add(scale(X, k.a), matmul(B, X));
}

/** Iterates X₀ … X_steps, in the shape of G. X₀ = G / ‖G‖_F, so every singular value starts in [0, 1].
 *  A tall G is transposed first so the small Gram matrix X Xᵀ is used, as in Muon's reference code. */
export function newtonSchulz(G: Mat, steps: number, k: Coeffs = MUON): Mat[] {
  const tall = G.length > G[0].length;
  let X = scale(tall ? transpose(G) : G, 1 / (frob(G) + 1e-12));
  const out = [X];
  for (let s = 0; s < steps; s++) { X = nsStep(X, k); out.push(X); }
  return tall ? out.map(transpose) : out;
}

/** Singular values, largest first. */
export function singularValues(M: Mat): number[] {
  return svd(M.length >= M[0].length ? M : transpose(M)).S;
}

/** The exact orthogonalisation U Vᵀ (the matrix Muon approximates). */
export function polar(M: Mat): Mat {
  const tall = M.length >= M[0].length;
  const d = svd(tall ? M : transpose(M));
  const P = matmul(d.U, transpose(d.V));
  return tall ? P : transpose(P);
}

/** Relative distance to U Vᵀ: ‖X − U Vᵀ‖_F / ‖U Vᵀ‖_F. */
export function orthoError(X: Mat, G: Mat): number {
  const P = polar(G);
  return frob(add(X, scale(P, -1))) / frob(P);
}

/** Orthonormal columns (Gram–Schmidt) of an m × n Gaussian matrix, m ≥ n. */
function orthonormal(m: number, n: number, seed: number): Mat {
  const g = gauss(rng(seed));
  const cols: number[][] = [];
  for (let j = 0; j < n; j++) {
    let v = Array.from({ length: m }, g);
    for (const c of cols) {
      const d = v.reduce((s, x, i) => s + x * c[i], 0);
      v = v.map((x, i) => x - d * c[i]);
    }
    const nv = Math.hypot(...v);
    cols.push(v.map((x) => x / nv));
  }
  return Array.from({ length: m }, (_, i) => cols.map((c) => c[i]));
}

/** Singular values of the demo gradient: one dominant direction, then a fast fall (like a real momentum update). */
export const DEMO_SV = [12, 4, 1.5, 0.6, 0.25, 0.1];
/** An 8 × 6 "momentum update" G = U · diag(DEMO_SV) · Vᵀ with random orthonormal U, V (seeded). */
export function demoGradient(sv: number[] = DEMO_SV, rows = 8, seed = 5): Mat {
  const U = orthonormal(rows, sv.length, seed), V = orthonormal(sv.length, sv.length, seed + 1);
  return matmul(U.map((r) => r.map((x, j) => x * sv[j])), transpose(V));
}

/** Positive fixed points of φ (φ(x) = x, x > 0), i.e. roots of a − 1 + b·x² + c·x⁴ = 0. */
export function fixedPoints(k: Coeffs): number[] {
  const disc = k.b * k.b - 4 * k.c * (k.a - 1);
  if (disc < 0) return [];
  return [(-k.b - Math.sqrt(disc)) / (2 * k.c), (-k.b + Math.sqrt(disc)) / (2 * k.c)]
    .filter((y) => y > 0).map(Math.sqrt).sort((p, q) => p - q);
}

/** Smallest and largest value reached by φ^steps over starting values in [lo, 1] (grid search). */
export function band(k: Coeffs, steps: number, lo = 1e-3, n = 20000): [number, number] {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i <= n; i++) {
    let x = lo + ((1 - lo) * i) / n;
    for (let s = 0; s < steps; s++) x = phi(x, k);
    mn = Math.min(mn, x); mx = Math.max(mx, x);
  }
  return [mn, mx];
}

// ---------------------------------------------------------------- 2. FP8 / FP4 scaling

export const ELEM_FORMATS = ["e4m3", "e5m2", "e2m1"] as const;
export type ElemFmt = (typeof ELEM_FORMATS)[number];
export const SCALE_MODES = ["none", "tensor", "delayed", "mx32", "nv16"] as const;
export type ScaleMode = (typeof SCALE_MODES)[number];

const F = (f: ElemFmt) => FORMATS[f] as FloatFormat;
export const fmtMax = (f: ElemFmt) => maxValue(F(f));
export const fmtMinSub = (f: ElemFmt) => minSubnormal(F(f));
/** Round to the nearest representable value (ties to even), clamping to ±max: what FP8 training recipes do. */
export const roundTo = (x: number, f: ElemFmt) => encode(x, F(f)).value;

/** Rows of the strip chart: 8 blocks of 32 values. */
export const N_VALUES = 256, ROW = 32;
export const OUTLIER_POS = [37, 150, 201];

export const TENSORS = ["act", "grad"] as const;
export type TensorKind = (typeof TENSORS)[number];

/** A seeded 256-value tensor with random signs and log-normal magnitudes.
 *  act:  "activations", typical size 0.02 (ln-spread 1.3), plus 3 outliers of size `outlier` × (largest ordinary value);
 *        outlier = 0 means none.
 *  grad: "gradients", typical size 1e-5 with a much wider spread (ln-spread 3.0), no outliers. */
export function demoTensor(kind: TensorKind, outlier: number, seed = 3): number[] {
  const g = gauss(rng(seed)), u = rng(seed + 7);
  const [mid, spread] = kind === "act" ? [0.02, 1.3] : [1e-5, 3.0];
  const x = Array.from({ length: N_VALUES }, () => (u() < 0.5 ? -1 : 1) * Math.exp(Math.log(mid) + spread * g()));
  const bulk = Math.max(...x.map(Math.abs));
  if (kind === "act" && outlier > 0) OUTLIER_POS.forEach((p, i) => { x[p] = (i % 2 ? -1 : 1) * bulk * outlier * [1, 0.6, 0.35][i]; });
  return x;
}

export const amax = (x: number[]) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

export interface QuantOut {
  deq: number[]; // dequantised values
  scale: number[]; // per value: the multiplier s, so the format sees x·s and dequantisation is q / s
  saturated: boolean[]; // |x·s| was above the format's max and got clamped
  zeroed: boolean[]; // x ≠ 0 but became 0
  blockSize: number; // size of a scaling block (256 for per-tensor modes)
  relErr: number; // ‖x − x̂‖ / ‖x‖
  medRelErr: number; // median of |x − x̂| / |x| over non-zero x
  nSat: number;
  nZero: number;
}

/** Largest power of two s with amax·s ≤ max (MX-style scale that never clips the block max). */
export const pow2Scale = (blockAmax: number, max: number) => (blockAmax > 0 ? 2 ** Math.floor(Math.log2(max / blockAmax)) : 1);

/**
 * Quantise and dequantise a tensor.
 * - none: no scale (s = 1).
 * - tensor: s = max / amax (one FP32 scale, computed now: "current scaling").
 * - delayed: s = max / amaxPrev, where amaxPrev = prevRatio × amax (the scale comes from an earlier step).
 * - mx32: blocks of 32, power-of-two scale per block (MXFP8 / MXFP4 style).
 * - nv16: blocks of 16; one FP32 scale per tensor g = amax / (max · 448) and one E4M3 scale per block,
 *   d = round_E4M3(blockAmax / max / g); the value seen by the format is x / (d · g) (NVFP4 style).
 */
export function quantize(x: number[], f: ElemFmt, mode: ScaleMode, prevRatio = 1): QuantOut {
  const max = fmtMax(f), n = x.length;
  const s = new Array<number>(n).fill(1);
  let blockSize = n;
  const A = amax(x);
  if (mode === "tensor" && A > 0) s.fill(max / A);
  if (mode === "delayed" && A > 0) s.fill(max / (A * prevRatio));
  if (mode === "mx32" || mode === "nv16") {
    blockSize = mode === "mx32" ? 32 : 16;
    const g = A / (max * 448);
    for (let b = 0; b < n; b += blockSize) {
      const ba = amax(x.slice(b, b + blockSize));
      let sb = 1;
      if (mode === "mx32") sb = pow2Scale(ba, max);
      else if (ba > 0) {
        const d = roundTo(ba / max / g, "e4m3");
        sb = d > 0 ? 1 / (d * g) : Infinity; // a block scale that rounds to 0 wipes the block
      }
      for (let i = b; i < Math.min(n, b + blockSize); i++) s[i] = sb;
    }
  }
  const deq: number[] = [], saturated: boolean[] = [], zeroed: boolean[] = [];
  let se = 0, sx = 0;
  const rel: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = x[i] * s[i];
    const q = Number.isFinite(v) ? roundTo(v, f) : 0;
    const d = Number.isFinite(s[i]) ? q / s[i] : 0;
    deq.push(d);
    saturated.push(Number.isFinite(v) && Math.abs(v) > max);
    zeroed.push(x[i] !== 0 && d === 0);
    se += (x[i] - d) ** 2; sx += x[i] ** 2;
    if (x[i] !== 0) rel.push(Math.abs(x[i] - d) / Math.abs(x[i]));
  }
  rel.sort((a, b) => a - b);
  const medRelErr = rel.length ? (rel.length % 2 ? rel[(rel.length - 1) / 2] : (rel[rel.length / 2 - 1] + rel[rel.length / 2]) / 2) : 0;
  return {
    deq, scale: s, saturated, zeroed, blockSize,
    relErr: sx > 0 ? Math.sqrt(se / sx) : 0, medRelErr,
    nSat: saturated.filter(Boolean).length, nZero: zeroed.filter(Boolean).length,
  };
}

/** The range of |x| a value with multiplier s can hold without clamping or flushing to zero:
 *  [half the smallest subnormal, max] / s (below half the smallest subnormal, round-to-nearest gives 0). */
export function window(f: ElemFmt, s: number): [number, number] {
  return [fmtMinSub(f) / 2 / s, fmtMax(f) / s];
}
