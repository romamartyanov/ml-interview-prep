// Pure maths for the diffusion visualisations: noise schedules (linear, cosine, scaled linear),
// the forward process, and reverse sampling (DDPM / DDIM, classifier-free guidance) on a 2D toy
// data set. The data is a mixture of Gaussians, so the best possible noise predictor has a closed
// form and no neural network is needed.
//
// Indexing: timesteps are 0-based in code (t = 0 … T−1). The text on the page counts t = 1 … T,
// so "t = 500" on the page is index 499 here.

// ---------------------------------------------------------------------------------------------
// Noise schedules

export type ScheduleName = "linear" | "cosine" | "scaled";

/** Evenly spaced values from a to b, n of them (like np.linspace). */
export function linspace(a: number, b: number, n: number): number[] {
  if (n === 1) return [a];
  return Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
}

/** ᾱ_t = Π_{s ≤ t} (1 − β_s): the running product of how much signal each step keeps. */
export function alphaBarsFromBetas(betas: number[]): number[] {
  const out: number[] = [];
  let p = 1;
  for (const b of betas) {
    p *= 1 - b;
    out.push(p);
  }
  return out;
}

/** DDPM (Ho et al., 2020): β grows linearly from 1e-4 to 0.02 over T = 1000 steps. */
export function linearBetas(T = 1000, b0 = 1e-4, b1 = 0.02): number[] {
  return linspace(b0, b1, T);
}

/** Stable Diffusion's "scaled linear": linear in √β, from 0.00085 to 0.012. */
export function scaledLinearBetas(T = 1000, b0 = 0.00085, b1 = 0.012): number[] {
  return linspace(Math.sqrt(b0), Math.sqrt(b1), T).map((v) => v * v);
}

/**
 * Improved DDPM (Nichol & Dhariwal, 2021) cosine schedule:
 * ᾱ(t) = f(t) / f(0), f(t) = cos²(((t/T) + s) / (1 + s) · π/2), s = 0.008; β clipped at 0.999.
 */
export function cosineBetas(T = 1000, s = 0.008): number[] {
  const f = (t: number) => Math.cos(((t / T + s) / (1 + s)) * (Math.PI / 2)) ** 2;
  const betas: number[] = [];
  for (let t = 0; t < T; t++) betas.push(Math.min(0.999, Math.max(0, 1 - f(t + 1) / f(t))));
  return betas;
}

export function schedule(name: ScheduleName, T = 1000): number[] {
  const betas = name === "linear" ? linearBetas(T) : name === "cosine" ? cosineBetas(T) : scaledLinearBetas(T);
  return alphaBarsFromBetas(betas);
}

/** Signal-to-noise ratio: signal power ᾱ over noise power 1 − ᾱ. */
export const snr = (ab: number) => ab / (1 - ab);

// ---------------------------------------------------------------------------------------------
// Forward process and the three prediction targets (per coordinate)

/** x_t = √ᾱ · x₀ + √(1 − ᾱ) · ε */
export const qSample = (x0: number, ab: number, eps: number) => Math.sqrt(ab) * x0 + Math.sqrt(1 - ab) * eps;

/** Invert the forward formula: x̂₀ = (x_t − √(1 − ᾱ) · ε̂) / √ᾱ */
export const predictX0 = (xt: number, eps: number, ab: number) => (xt - Math.sqrt(1 - ab) * eps) / Math.sqrt(ab);

/** v = √ᾱ · ε − √(1 − ᾱ) · x₀ (Salimans & Ho, 2022) */
export const vTarget = (x0: number, eps: number, ab: number) => Math.sqrt(ab) * eps - Math.sqrt(1 - ab) * x0;

/** From v back to x₀: x₀ = √ᾱ · x_t − √(1 − ᾱ) · v */
export const x0FromV = (xt: number, v: number, ab: number) => Math.sqrt(ab) * xt - Math.sqrt(1 - ab) * v;

// ---------------------------------------------------------------------------------------------
// Toy data: a mixture of isotropic 2D Gaussians

export type Pt = [number, number];
export type Mixture = { means: Pt[]; std: number; weights: number[]; cls: number[] };

/** 8 blobs on a circle of radius 1. Even blobs are class A (0), odd blobs class B (1). */
export function ringMixture(k = 8, radius = 1, std = 0.08): Mixture {
  const means: Pt[] = [];
  for (let i = 0; i < k; i++) {
    const a = (2 * Math.PI * i) / k + Math.PI / 2;
    means.push([radius * Math.cos(a), radius * Math.sin(a)]);
  }
  return { means, std, weights: Array(k).fill(1 / k), cls: means.map((_, i) => i % 2) };
}

/** Only the blobs of one class, weights renormalised. cls = null keeps all (unconditional). */
export function restrict(m: Mixture, cls: number | null): Mixture {
  if (cls == null) return m;
  const idx = m.cls.map((c, i) => (c === cls ? i : -1)).filter((i) => i >= 0);
  const w = idx.reduce((s, i) => s + m.weights[i], 0);
  return { means: idx.map((i) => m.means[i]), std: m.std, weights: idx.map((i) => m.weights[i] / w), cls: idx.map((i) => m.cls[i]) };
}

/**
 * The exact (best possible) noise prediction ε̂(x_t, t) for mixture data.
 * Noised data is again a mixture: blob k has mean √ᾱ·μ_k and variance v = ᾱσ² + (1 − ᾱ).
 * Score ∇log p_t(x) = Σ_k r_k(x) · (√ᾱ·μ_k − x) / v, with r_k the posterior share of blob k.
 * The ideal noise predictor is ε̂ = −√(1 − ᾱ) · score.
 */
export function epsExact(x: Pt, ab: number, m: Mixture): Pt {
  const sa = Math.sqrt(ab);
  const v = ab * m.std * m.std + (1 - ab);
  const logs = m.means.map((mu, k) => {
    const dx = x[0] - sa * mu[0], dy = x[1] - sa * mu[1];
    return Math.log(m.weights[k]) - (dx * dx + dy * dy) / (2 * v);
  });
  const mx = Math.max(...logs);
  const r = logs.map((l) => Math.exp(l - mx));
  const z = r.reduce((a, b) => a + b, 0);
  let sx = 0, sy = 0;
  m.means.forEach((mu, k) => {
    sx += (r[k] / z) * (sa * mu[0] - x[0]);
    sy += (r[k] / z) * (sa * mu[1] - x[1]);
  });
  const c = -Math.sqrt(1 - ab) / v;
  return [c * sx, c * sy];
}

/** Classifier-free guidance: ε = ε_uncond + w · (ε_cond − ε_uncond). w = 1 is plain conditional. */
export function cfg(epsUncond: Pt, epsCond: Pt, w: number): Pt {
  return [epsUncond[0] + w * (epsCond[0] - epsUncond[0]), epsUncond[1] + w * (epsCond[1] - epsUncond[1])];
}

// ---------------------------------------------------------------------------------------------
// Samplers

/**
 * One generalised DDIM step from ᾱ_t to ᾱ_prev, given the predicted noise ε̂ and fresh noise z.
 * η = 0: deterministic DDIM. η = 1: DDPM-like (ancestral) step with the posterior variance.
 * x_prev = √ᾱ_prev · x̂₀ + √(1 − ᾱ_prev − σ²) · ε̂ + σ · z,
 * σ = η · √((1 − ᾱ_prev) / (1 − ᾱ_t)) · √(1 − ᾱ_t / ᾱ_prev)
 */
export function ddimStep(x: number, eps: number, ab: number, abPrev: number, eta = 0, z = 0): number {
  const x0 = predictX0(x, eps, ab);
  const sigma = eta * Math.sqrt((1 - abPrev) / (1 - ab)) * Math.sqrt(Math.max(0, 1 - ab / abPrev));
  return Math.sqrt(abPrev) * x0 + Math.sqrt(Math.max(0, 1 - abPrev - sigma * sigma)) * eps + sigma * z;
}

/** S timesteps spread evenly over 0 … T−1, from the noisiest down. S = T gives every step. */
export function timesteps(T: number, S: number): number[] {
  const out: number[] = [];
  for (let i = S; i >= 1; i--) out.push(Math.round((i * T) / S) - 1);
  return out;
}

/** Seeded PRNG (mulberry32) and a standard normal from it (Box–Muller). */
export function rng(seed: number) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare: number | null = null;
  const normal = () => {
    if (spare != null) { const s = spare; spare = null; return s; }
    let r = 0, th = 0;
    do { r = u(); } while (r <= 1e-12);
    th = 2 * Math.PI * u();
    const m = Math.sqrt(-2 * Math.log(r));
    spare = m * Math.sin(th);
    return m * Math.cos(th);
  };
  return { u, normal };
}

/** n points from the data mixture (the "training set"). */
export function sampleData(m: Mixture, n: number, seed: number): Pt[] {
  const R = rng(seed);
  const cum: number[] = [];
  m.weights.reduce((s, w, i) => (cum[i] = s + w), 0);
  return Array.from({ length: n }, () => {
    const u = R.u();
    let k = cum.findIndex((c) => u < c);
    if (k < 0) k = m.means.length - 1;
    return [m.means[k][0] + m.std * R.normal(), m.means[k][1] + m.std * R.normal()] as Pt;
  });
}

/** n fixed standard-normal 2D noise vectors. */
export function noise(n: number, seed: number): Pt[] {
  const R = rng(seed);
  return Array.from({ length: n }, () => [R.normal(), R.normal()] as Pt);
}

export type SampleOpts = {
  steps: number;   // number of sampler steps S (network calls per point, ×2 with guidance)
  eta: number;     // 0 = DDIM, 1 = DDPM-like
  cls: number | null; // condition (class) or null = unconditional
  w: number;       // guidance scale; used only when cls is set
};

export type Frame = { t: number; ab: number; x: Pt[]; x0: Pt[] };

/**
 * Run the reverse process from pure noise. Returns frames: frame 0 is the starting noise, frame i
 * is after i steps. Each frame also stores x̂₀, the model's current guess of the clean point.
 */
export function sample(m: Mixture, abs: number[], x0Noise: Pt[], opts: SampleOpts, seed = 7): Frame[] {
  const T = abs.length;
  const ts = timesteps(T, opts.steps);
  const R = rng(seed);
  const cond = opts.cls == null ? null : restrict(m, opts.cls);
  const eps = (x: Pt, ab: number): Pt => {
    const u = epsExact(x, ab, m);
    return cond ? cfg(u, epsExact(x, ab, cond), opts.w) : u;
  };
  let x: Pt[] = x0Noise.map((p) => [p[0], p[1]]);
  const frames: Frame[] = [];
  const ab0 = abs[ts[0]];
  frames.push({ t: ts[0], ab: ab0, x, x0: x.map((p) => { const e = eps(p, ab0); return [predictX0(p[0], e[0], ab0), predictX0(p[1], e[1], ab0)]; }) });
  for (let i = 0; i < ts.length; i++) {
    const ab = abs[ts[i]];
    const abPrev = i + 1 < ts.length ? abs[ts[i + 1]] : 1;
    const x0s: Pt[] = [];
    x = x.map((p) => {
      const e = eps(p, ab);
      x0s.push([predictX0(p[0], e[0], ab), predictX0(p[1], e[1], ab)]);
      const z1 = opts.eta > 0 ? R.normal() : 0, z2 = opts.eta > 0 ? R.normal() : 0;
      return [ddimStep(p[0], e[0], ab, abPrev, opts.eta, z1), ddimStep(p[1], e[1], ab, abPrev, opts.eta, z2)];
    });
    // x̂₀ for the next frame is the guess made at the step that produced it
    frames.push({ t: i + 1 < ts.length ? ts[i + 1] : -1, ab: abPrev, x, x0: x0s });
  }
  return frames;
}

/** Quality stats of a point set against the mixture: mean distance to the nearest blob centre, share
 *  of points within 3σ of a blob of the wanted class (or any blob when cls is null), and spread
 *  (mean distance to own nearest centre, divided by the data's own value σ·√(π/2)). */
export function quality(points: Pt[], m: Mixture, cls: number | null = null) {
  let dist = 0, near = 0;
  for (const p of points) {
    let best = Infinity, bestCls = -1;
    m.means.forEach((mu, k) => {
      const d = Math.hypot(p[0] - mu[0], p[1] - mu[1]);
      if (d < best) { best = d; bestCls = m.cls[k]; }
    });
    dist += best;
    if (best < 3 * m.std && (cls == null || bestCls === cls)) near++;
  }
  const n = Math.max(1, points.length);
  return { meanDist: dist / n, onData: near / n, spread: dist / n / (m.std * Math.sqrt(Math.PI / 2)) };
}

// ---------------------------------------------------------------------------------------------
// Tiny procedural image for the schedule plot: 16 × 16 values in [−1, 1]

export function tinyImage(n = 16): number[][] {
  const img: number[][] = [];
  for (let y = 0; y < n; y++) {
    const row: number[] = [];
    for (let x = 0; x < n; x++) {
      const cx = x - (n - 1) / 2, cy = y - (n - 1) / 2;
      const r = Math.hypot(cx, cy);
      let v = -0.9; // dark background
      if (r < n * 0.42) v = 0.85; // bright disc (a face)
      const eye = (ex: number) => Math.hypot(cx - ex, cy + n * 0.12) < n * 0.07;
      if (eye(-n * 0.15) || eye(n * 0.15)) v = -0.9;
      if (r > n * 0.17 && r < n * 0.27 && cy > n * 0.05) v = -0.9; // smile
      row.push(v);
    }
    img.push(row);
  }
  return img;
}

/** Noise an image at ᾱ with a fixed noise image of the same size. */
export function noiseImage(img: number[][], ab: number, eps: number[][]): number[][] {
  return img.map((row, y) => row.map((v, x) => qSample(v, ab, eps[y][x])));
}
