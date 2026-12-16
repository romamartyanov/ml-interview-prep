// Pure maths for the DiT / flow-matching visualisations:
//  1. "Paths from noise to data": exact (closed-form) velocity fields for a 2D Gaussian-mixture target,
//     for a straight rectified-flow path and a curved diffusion-style (variance-preserving) path,
//     with Euler sampling and a fine RK4 reference.
//  2. "Token count calculator": tokens per sample after a (3D) VAE and patchify, and the N² attention cost.
//
// Convention used on the whole page (as in the Stable Diffusion 3 paper): t = 0 is data, t = 1 is noise,
//   x_t = a(t)·x0 + b(t)·ε.
//   "rf"   straight (rectified flow):   a = 1 − t, b = t
//   "ddpm" diffusion, variance preserving (a² + b² = 1) with the continuous version of DDPM's linear
//          β schedule, β from 0.1 to 20 (the VP-SDE of Song et al.; the "diffusion path" Lipman et al. compare with):
//          a = exp(−¼·t²·(β_max − β_min) − ½·t·β_min), b = √(1 − a²)
//   "cos"  diffusion, variance preserving, cosine-like: a = cos(πt/2), b = sin(πt/2)
// The velocity is dx_t/dt = a'(t)·x0 + b'(t)·ε. For the straight path that is ε − x0.

export type Vec = [number, number];
export type PathKind = "rf" | "ddpm" | "cos";
/** One isotropic Gaussian component of the data: mean mu, standard deviation s, weight w. */
export type Mode = { mu: Vec; s: number; w: number };

/**
 * Toy 2D data: three small blobs. Made-up positions, scaled so the data has roughly unit spread,
 * as real latents are normalised to. The noise is a standard 2D Gaussian.
 */
export const MODES: Mode[] = [
  { mu: [1.32, 0.96], s: 0.18, w: 1 / 3 },
  { mu: [-1.32, 0.96], s: 0.18, w: 1 / 3 },
  { mu: [0, -1.44], s: 0.18, w: 1 / 3 },
];

const B_MIN = 0.1, B_MAX = 20;

/**
 * a, b, their time derivatives, and bdb = b·b' (kept separately because b' is infinite at t = 0 on
 * the DDPM-style path while b·b' = −a·a' stays finite).
 */
export function coefs(kind: PathKind, t: number) {
  if (kind === "rf") return { a: 1 - t, b: t, da: -1, db: 1, bdb: t };
  if (kind === "cos") {
    const h = (Math.PI / 2) * t;
    const a = Math.cos(h), b = Math.sin(h), da = -(Math.PI / 2) * b, db = (Math.PI / 2) * a;
    return { a, b, da, db, bdb: b * db };
  }
  const a = Math.exp(-0.25 * t * t * (B_MAX - B_MIN) - 0.5 * t * B_MIN);
  const da = a * (-0.5 * t * (B_MAX - B_MIN) - 0.5 * B_MIN);
  const b = Math.sqrt(Math.max(0, 1 - a * a));
  const bdb = -a * da;
  return { a, b, da, db: b > 0 ? bdb / b : Infinity, bdb };
}

/**
 * Exact marginal velocity v(x, t) = E[a'·x0 + b'·ε | x_t = x] for a Gaussian-mixture x0 and ε ~ N(0, I).
 * Per component k: x_t | k ~ N(a·mu_k, (a²s_k² + b²) I) and
 *   E[x0 | x, k] = mu_k + a s_k² / var · (x − a mu_k),   E[ε | x, k] = b / var · (x − a mu_k).
 * The components are mixed with their posterior weights p(k | x_t = x). This is what a perfectly
 * trained flow-matching network would output; no neural net is involved.
 */
export function velocity(x: Vec, t: number, kind: PathKind, modes: Mode[] = MODES): Vec {
  const { a, b, da, bdb } = coefs(kind, t);
  const logw: number[] = [];
  const vs: Vec[] = [];
  for (const m of modes) {
    const v = a * a * m.s * m.s + b * b;
    const rx = x[0] - a * m.mu[0], ry = x[1] - a * m.mu[1];
    // log N(x; a·mu, var·I) in 2D, up to a shared constant: −|r|²/(2 var) − log var
    logw.push(Math.log(m.w) - (rx * rx + ry * ry) / (2 * v) - Math.log(v));
    // b'·E[ε | x, k] = b'·b / var · r
    const cx = (a * m.s * m.s) / v, ce = bdb / v;
    vs.push([
      da * (m.mu[0] + cx * rx) + ce * rx,
      da * (m.mu[1] + cx * ry) + ce * ry,
    ]);
  }
  const mx = Math.max(...logw);
  const e = logw.map((l) => Math.exp(l - mx));
  const z = e.reduce((p, q) => p + q, 0);
  let vx = 0, vy = 0;
  for (let k = 0; k < modes.length; k++) { vx += (e[k] / z) * vs[k][0]; vy += (e[k] / z) * vs[k][1]; }
  return [vx, vy];
}

/** Weighted mean of the data. */
export function dataMean(modes: Mode[] = MODES): Vec {
  const w = modes.reduce((s, m) => s + m.w, 0);
  return [modes.reduce((s, m) => s + m.w * m.mu[0], 0) / w, modes.reduce((s, m) => s + m.w * m.mu[1], 0) / w];
}

/**
 * Euler sampler from t = 1 (noise) to t = 0 (data) with n equal steps:
 *   x ← x + (t_next − t)·v(x, t) = x − (1/n)·v(x, t).
 * Returns all n + 1 points, starting with x1.
 */
export function euler(x1: Vec, n: number, kind: PathKind, modes: Mode[] = MODES): Vec[] {
  const pts: Vec[] = [x1];
  let x: Vec = x1;
  for (let i = 0; i < n; i++) {
    const t = 1 - i / n;
    const v = velocity(x, t, kind, modes);
    x = [x[0] - v[0] / n, x[1] - v[1] / n];
    pts.push(x);
  }
  return pts;
}

/** Classic RK4 with n steps from t = 1 to t = 0: an accurate "true" trajectory for comparison. */
export function rk4(x1: Vec, n: number, kind: PathKind, modes: Mode[] = MODES): Vec[] {
  const pts: Vec[] = [x1];
  let x: Vec = x1;
  const h = -1 / n;
  const add = (p: Vec, q: Vec, c: number): Vec => [p[0] + c * q[0], p[1] + c * q[1]];
  for (let i = 0; i < n; i++) {
    const t = 1 - i / n;
    const k1 = velocity(x, t, kind, modes);
    const k2 = velocity(add(x, k1, h / 2), t + h / 2, kind, modes);
    const k3 = velocity(add(x, k2, h / 2), t + h / 2, kind, modes);
    const k4 = velocity(add(x, k3, h), t + h, kind, modes);
    x = [x[0] + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), x[1] + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])];
    pts.push(x);
  }
  return pts;
}

export const dist = (p: Vec, q: Vec) => Math.hypot(p[0] - q[0], p[1] - q[1]);

/** Path length divided by the straight-line distance between the ends. 1 = perfectly straight. */
export function curvature(pts: Vec[]): number {
  let len = 0;
  for (let i = 1; i < pts.length; i++) len += dist(pts[i - 1], pts[i]);
  const chord = dist(pts[0], pts[pts.length - 1]);
  return chord > 0 ? len / chord : 1;
}

/** Deterministic standard-normal 2D samples (mulberry32 + Box–Muller). */
export function noiseSamples(n: number, seed = 7): Vec[] {
  let s = seed >>> 0;
  const rnd = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let r = Math.imul(s ^ (s >>> 15), 1 | s);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
  const out: Vec[] = [];
  for (let i = 0; i < n; i++) {
    const u = Math.max(rnd(), 1e-12), v = rnd();
    const r = Math.sqrt(-2 * Math.log(u));
    out.push([r * Math.cos(2 * Math.PI * v), r * Math.sin(2 * Math.PI * v)]);
  }
  return out;
}

export type PathStats = {
  /** fine reference trajectories (RK4) */
  ref: Vec[][];
  /** Euler trajectories with the chosen number of steps */
  eul: Vec[][];
  /** mean distance between the Euler end point and the reference end point */
  err: number;
  /** mean path length / chord of the reference trajectories */
  curv: number;
};

export const REF_STEPS = 400;

/**
 * Idealised reflow: retrain on (noise, end point) pairs of the first flow. In the ideal case each
 * pair is joined by a straight line with constant velocity x1 − x0, so Euler with any number of
 * steps lands exactly on the end point. Returns the n + 1 Euler points along that line.
 */
export function reflowLine(x1: Vec, end: Vec, n: number): Vec[] {
  return Array.from({ length: n + 1 }, (_, i) => {
    const f = i / n;
    return [x1[0] + f * (end[0] - x1[0]), x1[1] + f * (end[1] - x1[1])] as Vec;
  });
}

export function pathStats(starts: Vec[], n: number, kind: PathKind, modes: Mode[] = MODES, ref?: Vec[][]): PathStats {
  const r = ref ?? starts.map((x) => rk4(x, REF_STEPS, kind, modes));
  const e = starts.map((x) => euler(x, n, kind, modes));
  const err = e.reduce((s, p, i) => s + dist(p[p.length - 1], r[i][r[i].length - 1]), 0) / starts.length;
  const curv = r.reduce((s, p) => s + curvature(p), 0) / r.length;
  return { ref: r, eul: e, err, curv };
}

// ---------------------------------------------------------------------------------------------
// Token count calculator.

export type TokenSettings = {
  /** frame width and height in pixels */
  width: number;
  height: number;
  /** number of frames; 1 = an image */
  frames: number;
  /** VAE downsampling per side (8 for SD / SD3 / FLUX / most video VAEs, 32 for LTX-Video) */
  vaeS: number;
  /** VAE downsampling in time (1 = none, 4 for most open video VAEs, 8 for LTX-Video) */
  vaeT: number;
  /** transformer patch size per side, and in time */
  patchS: number;
  patchT: number;
};

/**
 * Tokens per sample. Video VAEs here are "causal": the first frame is encoded alone and every
 * vaeT later frames become one latent frame, so latent frames = 1 + (frames − 1) / vaeT.
 * Sizes that do not divide evenly are rounded down (real pipelines crop or pad).
 */
export function tokenCount(s: TokenSettings) {
  const latT = s.frames <= 1 || s.vaeT <= 1 ? s.frames : 1 + Math.floor((s.frames - 1) / s.vaeT);
  const latH = Math.floor(s.height / s.vaeS), latW = Math.floor(s.width / s.vaeS);
  const gT = Math.max(1, Math.floor(latT / s.patchT)), gH = Math.floor(latH / s.patchS), gW = Math.floor(latW / s.patchS);
  const tokens = gT * gH * gW;
  const exact =
    (s.frames <= 1 || s.vaeT <= 1 || (s.frames - 1) % s.vaeT === 0) &&
    s.height % s.vaeS === 0 && s.width % s.vaeS === 0 &&
    latH % s.patchS === 0 && latW % s.patchS === 0 && (latT % s.patchT === 0 || latT === 1);
  return { latT, latH, latW, gT, gH, gW, perFrame: gH * gW, tokens, exact };
}

/** Baseline: a 512 × 512 image, VAE ×8, patch 2 → 32 × 32 = 1,024 tokens. */
export const BASELINE: TokenSettings = { width: 512, height: 512, frames: 1, vaeS: 8, vaeT: 1, patchS: 2, patchT: 1 };
export const BASELINE_TOKENS = 1024;

/** Attention FLOPs per layer for one sample: QKᵀ (2·N²·d) plus attention × V (2·N²·d). */
export const attnFlops = (n: number, d: number) => 4 * n * n * d;
/** Rough FLOPs of the linear layers for one forward pass: 2 × parameters × tokens. */
export const linearFlops = (params: number, n: number) => 2 * params * n;

/**
 * Presets with values checked against papers, model cards and configs:
 *  - DiT-XL/2: 256² image → 32 × 32 × 4 latent (VAE ×8), patch 2 (Peebles & Xie).
 *  - SD3 / FLUX.1 at 1024²: VAE ×8 with 16 channels, 2 × 2 patches (SD3 paper; FLUX packs 2 × 2 latent pixels).
 *  - CogVideoX-5B: 720 × 480, 49 frames, VAE 4 × 8 × 8, patch 2 (model card and config).
 *  - Wan 2.1: 1280 × 720, 81 frames, VAE 4 × 8 × 8, patch (1, 2, 2) (paper and config).
 *  - HunyuanVideo: 1280 × 720, 129 frames, VAE 4 × 8 × 8, patch (1, 2, 2) (paper and config).
 *  - LTX-Video: 768 × 512, 121 frames, VAE 8 × 32 × 32, patch 1 (paper).
 */
export const PRESETS: Record<string, TokenSettings> = {
  dit: { width: 256, height: 256, frames: 1, vaeS: 8, vaeT: 1, patchS: 2, patchT: 1 },
  base: BASELINE,
  sd3: { width: 1024, height: 1024, frames: 1, vaeS: 8, vaeT: 1, patchS: 2, patchT: 1 },
  cog: { width: 720, height: 480, frames: 49, vaeS: 8, vaeT: 4, patchS: 2, patchT: 1 },
  wan: { width: 1280, height: 720, frames: 81, vaeS: 8, vaeT: 4, patchS: 2, patchT: 1 },
  hunyuan: { width: 1280, height: 720, frames: 129, vaeS: 8, vaeT: 4, patchS: 2, patchT: 1 },
  ltx: { width: 768, height: 512, frames: 121, vaeS: 32, vaeT: 8, patchS: 1, patchT: 1 },
};
