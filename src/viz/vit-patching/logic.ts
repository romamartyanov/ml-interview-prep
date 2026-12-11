// Pure maths for the ViT patching visualisations. No DOM here, so it is unit-tested.
// Images are flat Float32Arrays in (H, W, C) order, values 0…1, row-major: index = (y * W + x) * C + c.

export type RGB = [number, number, number];

// ---------- token counts and cost ----------

export interface TokenCount {
  perSide: number; // patches along one side (floor, like a conv with kernel = stride = P and no padding)
  patches: number; // perSide²
  total: number; // patches (+1 with [CLS])
  remainder: number; // pixels left over on each side when size % P ≠ 0
  divisible: boolean;
  attention: number; // entries of one attention matrix (one head, one layer) = total²
}

export function tokenCount(size: number, p: number, cls = true): TokenCount {
  const perSide = Math.floor(size / p);
  const patches = perSide * perSide;
  const total = patches + (cls ? 1 : 0);
  const remainder = size - perSide * p;
  return { perSide, patches, total, remainder, divisible: remainder === 0, attention: total * total };
}

/** Multiply-adds of one ViT forward pass: 12·N·D² per layer for the linear layers (QKV, output, 4×-wide MLP)
 *  and 2·N²·D per layer for attention (Q·Kᵀ and weights·V). Ignores softmax, LayerNorm and the patch embedding. */
export function vitMacs(n: number, d: number, layers: number) {
  const linear = layers * 12 * n * d * d;
  const attention = layers * 2 * n * n * d;
  return { linear, attention, total: linear + attention, attnShare: attention / (linear + attention) };
}

// ---------- the procedural scene (no external images) ----------

const SKY_TOP: RGB = [0.45, 0.68, 0.93];
const SKY_LOW: RGB = [0.82, 0.9, 0.98];
const SUN: RGB = [0.98, 0.8, 0.28];
const HILL: RGB = [0.33, 0.58, 0.34];
const GRASS: RGB = [0.47, 0.73, 0.36];
const WALL: RGB = [0.93, 0.87, 0.74];
const ROOF: RGB = [0.78, 0.29, 0.24];
const DOOR: RGB = [0.45, 0.29, 0.18];
const GLASS: RGB = [0.55, 0.78, 0.96];
const TRUNK: RGB = [0.42, 0.28, 0.16];
const LEAVES: RGB = [0.18, 0.46, 0.24];

const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const inRect = (u: number, v: number, x1: number, y1: number, x2: number, y2: number) => u >= x1 && u < x2 && v >= y1 && v < y2;
const inCircle = (u: number, v: number, cx: number, cy: number, r: number) => (u - cx) ** 2 + (v - cy) ** 2 < r * r;

/** Colour of the scene at (u, v) ∈ [0, 1)², u to the right, v downwards: sky, sun, hills, a house and a tree. */
export function sceneColor(u: number, v: number): RGB {
  let c: RGB = mix(SKY_TOP, SKY_LOW, Math.min(1, v / 0.62));
  if (inCircle(u, v, 0.79, 0.19, 0.085)) c = SUN;
  if (v > 0.57 + 0.05 * Math.sin(u * 7 + 0.6)) c = HILL;
  if (v > 0.72 + 0.025 * Math.sin(u * 11 + 2)) c = GRASS;
  if (inRect(u, v, 0.66, 0.5, 0.7, 0.82)) c = TRUNK;
  if (inCircle(u, v, 0.68, 0.46, 0.1) || inCircle(u, v, 0.62, 0.52, 0.07) || inCircle(u, v, 0.74, 0.53, 0.07)) c = LEAVES;
  if (inRect(u, v, 0.16, 0.52, 0.44, 0.8)) c = WALL;
  // roof: triangle with apex (0.3, 0.33) and base from (0.12, 0.53) to (0.48, 0.53)
  if (v >= 0.33 && v < 0.53 && Math.abs(u - 0.3) < ((v - 0.33) / 0.2) * 0.18) c = ROOF;
  if (inRect(u, v, 0.26, 0.64, 0.34, 0.8)) c = DOOR;
  if (inRect(u, v, 0.19, 0.58, 0.24, 0.64) || inRect(u, v, 0.37, 0.58, 0.42, 0.64)) c = GLASS;
  return c;
}

/** The scene rasterised at size × size, sampled at pixel centres. (H, W, 3) flat, values 0…1. */
export function renderScene(size: number): Float32Array {
  const img = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const c = sceneColor((x + 0.5) / size, (y + 0.5) / size);
      const k = (y * size + x) * 3;
      img[k] = c[0]; img[k + 1] = c[1]; img[k + 2] = c[2];
    }
  return img;
}

// ---------- patchify ----------

/** One patch (row, col) of an (h, w, c) image, flattened in (p, p, c) order: index = (i * p + j) * c + ch. */
export function patchVector(img: Float32Array, w: number, c: number, p: number, row: number, col: number): Float32Array {
  const out = new Float32Array(p * p * c);
  for (let i = 0; i < p; i++)
    for (let j = 0; j < p; j++)
      for (let ch = 0; ch < c; ch++) out[(i * p + j) * c + ch] = img[((row * p + i) * w + col * p + j) * c + ch];
  return out;
}

/** All patches in raster order (row by row, left to right): N = (h/p)·(w/p) vectors of length p·p·c.
 *  Throws when h or w is not divisible by p. */
export function patchify(img: Float32Array, h: number, w: number, c: number, p: number): Float32Array[] {
  if (h % p || w % p) throw new Error(`image ${h}×${w} is not divisible by patch ${p}`);
  const out: Float32Array[] = [];
  for (let r = 0; r < h / p; r++) for (let q = 0; q < w / p; q++) out.push(patchVector(img, w, c, p, r, q));
  return out;
}

/** Exact inverse of patchify. */
export function unpatchify(patches: Float32Array[], h: number, w: number, c: number, p: number): Float32Array {
  const img = new Float32Array(h * w * c);
  const gw = w / p;
  patches.forEach((v, n) => {
    const row = Math.floor(n / gw), col = n % gw;
    for (let i = 0; i < p; i++)
      for (let j = 0; j < p; j++)
        for (let ch = 0; ch < c; ch++) img[((row * p + i) * w + col * p + j) * c + ch] = v[(i * p + j) * c + ch];
  });
  return img;
}

// ---------- linear projection = strided convolution ----------

/** Small deterministic PRNG (mulberry32), so the "random" weights are the same on every render. */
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

/** A (rows, cols) weight matrix with roughly normal entries, std = scale. Row-major. */
export function randomMatrix(rows: number, cols: number, scale: number, seed: number): Float32Array {
  const r = rng(seed);
  const m = new Float32Array(rows * cols);
  for (let k = 0; k < m.length; k++) m[k] = (r() + r() + r() - 1.5) * 2 * scale; // sum of 3 uniforms ≈ normal, std ≈ scale
  return m;
}

/** x (K) · W (K, D) + b (D). */
export function project(x: Float32Array, W: Float32Array, b: Float32Array): Float32Array {
  const d = b.length, k = x.length;
  const out = Float32Array.from(b);
  for (let i = 0; i < k; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    for (let j = 0; j < d; j++) out[j] += xi * W[i * d + j];
  }
  return out;
}

/** Conv2d with kernel = stride = p, no padding. Weight in PyTorch layout (D, C, p, p). Output (gh, gw, D) flat. */
export function convPatchEmbed(img: Float32Array, h: number, w: number, c: number, p: number, weight: Float32Array, bias: Float32Array): Float32Array {
  const d = bias.length, gh = Math.floor(h / p), gw = Math.floor(w / p);
  const out = new Float32Array(gh * gw * d);
  for (let r = 0; r < gh; r++)
    for (let q = 0; q < gw; q++)
      for (let o = 0; o < d; o++) {
        let s = bias[o];
        for (let ch = 0; ch < c; ch++)
          for (let i = 0; i < p; i++)
            for (let j = 0; j < p; j++) s += weight[((o * c + ch) * p + i) * p + j] * img[((r * p + i) * w + q * p + j) * c + ch];
        out[(r * gw + q) * d + o] = s;
      }
  return out;
}

/** Conv weight (D, C, p, p) → linear weight (p·p·C, D) that matches the (p, p, C) flatten order. */
export function convToLinear(weight: Float32Array, d: number, c: number, p: number): Float32Array {
  const W = new Float32Array(p * p * c * d);
  for (let o = 0; o < d; o++)
    for (let ch = 0; ch < c; ch++)
      for (let i = 0; i < p; i++)
        for (let j = 0; j < p; j++) W[((i * p + j) * c + ch) * d + o] = weight[((o * c + ch) * p + i) * p + j];
  return W;
}

// ---------- sin-cos position embeddings ----------

/** 1D sin-cos embedding of the given positions, dim even. Layout per position: [sin(pos·ω_0 … ω_{dim/2−1}), cos(same)],
 *  ω_k = 1 / 10000^(k / (dim/2)). */
export function sincos1d(positions: number[], dim: number): Float64Array[] {
  if (dim % 2) throw new Error("dim must be even");
  const half = dim / 2;
  const omega = Array.from({ length: half }, (_, k) => 1 / 10000 ** (k / half));
  return positions.map((pos) => {
    const e = new Float64Array(dim);
    for (let k = 0; k < half; k++) { e[k] = Math.sin(pos * omega[k]); e[half + k] = Math.cos(pos * omega[k]); }
    return e;
  });
}

/** Fixed 2D sin-cos embeddings for a gh × gw patch grid, one per patch in raster order: shape (gh·gw, dim), dim % 4 = 0.
 *  Layout: the first dim/2 numbers encode the row (1D sin-cos of y), the last dim/2 encode the column (x). */
export function sincos2d(gh: number, gw: number, dim: number): Float64Array[] {
  if (dim % 4) throw new Error("dim must be divisible by 4");
  const ys: number[] = [], xs: number[] = [];
  for (let r = 0; r < gh; r++) for (let q = 0; q < gw; q++) { ys.push(r); xs.push(q); }
  const ey = sincos1d(ys, dim / 2), ex = sincos1d(xs, dim / 2);
  return ey.map((a, n) => { const e = new Float64Array(dim); e.set(a, 0); e.set(ex[n], dim / 2); return e; });
}

/** 1D sin-cos over the raster index n = row·gw + col: the grid is treated as one long line. */
export function sincosRaster(gh: number, gw: number, dim: number): Float64Array[] {
  return sincos1d(Array.from({ length: gh * gw }, (_, n) => n), dim);
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0, aa = 0, bb = 0;
  for (let k = 0; k < a.length; k++) { ab += a[k] * b[k]; aa += a[k] * a[k]; bb += b[k] * b[k]; }
  return aa && bb ? ab / Math.sqrt(aa * bb) : 0;
}

/** Cosine similarity of embedding `idx` to every embedding (raster order). */
export const similarityTo = (emb: ArrayLike<number>[], idx: number) => emb.map((e) => cosine(emb[idx], e));
