// Maths for the video-generation visualisations (TemporalLab, LongVideoPlanner). Pure functions, tested in logic.test.ts.

// ---------- random numbers ----------
/** mulberry32: a small seeded generator in [0, 1). */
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
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// =====================================================================================
// 1. Temporal consistency lab: a toy "video" of a disk that moves 1 pixel per frame.
//    This is NOT a diffusion model. It only shows why per-frame metrics miss temporal errors.
// =====================================================================================

/** Frame size, number of frames, disk radius, start centre and speed (pixels per frame, along x). */
export const LAB = { W: 48, H: 24, T: 24, R: 4, X0: 12.5, Y0: 12.5, V: 1 } as const;
/** Noise samples are clipped to ±CLIP so the disk never touches the frame border (keeps every metric exact). */
export const CLIP = 2.5;
export const SIGMA_MAX = 2;

export type Disk = { x: number; y: number; r: number };
export type Mode = "true" | "independent" | "coupled" | "frozen";

/** The real motion: x = X0 + V·t, fixed y and radius. */
export function truePath(T: number = LAB.T): Disk[] {
  return Array.from({ length: T }, (_, t) => ({ x: LAB.X0 + LAB.V * t, y: LAB.Y0, r: LAB.R }));
}

/** Per-frame standard-normal errors for x, y and the radius, clipped to ±CLIP. Same seed → same numbers. */
export function frameErrors(seed: number, T: number = LAB.T) {
  const r = rng(seed);
  const c = (z: number) => Math.max(-CLIP, Math.min(CLIP, z));
  return Array.from({ length: T }, () => ({ ex: c(gauss(r)), ey: c(gauss(r)), er: c(gauss(r)) }));
}
export type FrameError = ReturnType<typeof frameErrors>[number];

/**
 * "Temporal coupling" stand-in: keep exactly the same per-frame errors, but put them in an order where each frame's
 * error is close to the previous one (a greedy nearest-neighbour path, starting from the smallest x error).
 * Returns the permutation: coupled frame t uses the errors of independent frame order[t].
 */
export function coupledOrder(errs: FrameError[]): number[] {
  const n = errs.length;
  if (n === 0) return [];
  const left = new Set(Array.from({ length: n }, (_, i) => i));
  let cur = 0;
  for (let i = 1; i < n; i++) if (errs[i].ex < errs[cur].ex) cur = i;
  const order = [cur];
  left.delete(cur);
  while (left.size) {
    let best = -1, bd = Infinity;
    for (const j of left) {
      const a = errs[cur], b = errs[j];
      const d = (a.ex - b.ex) ** 2 + (a.ey - b.ey) ** 2 + (a.er - b.er) ** 2;
      if (d < bd || (d === bd && j < best)) { bd = d; best = j; }
    }
    order.push(best);
    left.delete(best);
    cur = best;
  }
  return order;
}

/** Error sizes for a noise level σ: x moves by σ·ex px, y by 0.5·σ·ey px, the radius by 0.25·σ·er px. */
export const errScale = (sigma: number) => ({ x: sigma, y: 0.5 * sigma, r: 0.25 * sigma });

/** The disks of one toy video. */
export function makeVideo(mode: Mode, sigma: number, seed: number, T: number = LAB.T): Disk[] {
  const base = truePath(T);
  if (mode === "true") return base;
  if (mode === "frozen") return base.map(() => ({ ...base[0] }));
  const errs = frameErrors(seed, T);
  const order = mode === "coupled" ? coupledOrder(errs) : errs.map((_, i) => i);
  const s = errScale(sigma);
  return base.map((d, t) => {
    const e = errs[order[t]];
    return { x: d.x + s.x * e.ex, y: d.y + s.y * e.ey, r: d.r + s.r * e.er };
  });
}

/** Anti-aliased disk: pixel (i, j) has centre (j + 0.5, i + 0.5); value = clamp(r − distance + 0.5, 0, 1). Row-major H × W. */
export function render(d: Disk, W: number = LAB.W, H: number = LAB.H): Float64Array {
  const f = new Float64Array(W * H);
  for (let i = 0; i < H; i++)
    for (let j = 0; j < W; j++) {
      const dist = Math.hypot(j + 0.5 - d.x, i + 0.5 - d.y);
      f[i * W + j] = Math.max(0, Math.min(1, d.r - dist + 0.5));
    }
  return f;
}
export const renderVideo = (ds: Disk[]) => ds.map((d) => render(d));

/** Radius estimated from one frame only: sqrt(sum of intensities / π). */
export const radiusFromFrame = (f: Float64Array) => Math.sqrt(f.reduce((a, b) => a + b, 0) / Math.PI);
const REF_R = radiusFromFrame(render({ x: LAB.X0, y: LAB.Y0, r: LAB.R }));

/**
 * A per-frame image metric: "is this one frame a disk of the right size?" 100 = like a real frame.
 * It looks at one frame at a time, so it cannot see how frames relate to each other.
 */
export function frameScore(f: Float64Array) {
  return 100 * Math.max(0, 1 - Math.abs(radiusFromFrame(f) - REF_R) / REF_R);
}
export const meanFrameScore = (fs: Float64Array[]) => fs.reduce((a, f) => a + frameScore(f), 0) / fs.length;

/** Raw frame difference: mean over frame pairs of Σ |f(t+1) − f(t)| ("pixels' worth" of change per frame). */
export function flicker(fs: Float64Array[]) {
  if (fs.length < 2) return 0;
  let s = 0;
  for (let t = 0; t + 1 < fs.length; t++) for (let k = 0; k < fs[t].length; k++) s += Math.abs(fs[t + 1][k] - fs[t][k]);
  return s / (fs.length - 1);
}

/**
 * Warp error against the known motion: move frame t right by `dx` whole pixels and compare with frame t + 1.
 * Only the columns that exist in both (j ≥ dx) are compared. Mean over frame pairs of Σ |difference|.
 * The real video scores exactly 0. (Real evaluations estimate the motion with optical flow instead.)
 */
export function warpError(fs: Float64Array[], dx: number = LAB.V, W: number = LAB.W, H: number = LAB.H) {
  if (fs.length < 2) return 0;
  let s = 0;
  for (let t = 0; t + 1 < fs.length; t++)
    for (let i = 0; i < H; i++)
      for (let j = dx; j < W; j++) s += Math.abs(fs[t + 1][i * W + j] - fs[t][i * W + j - dx]);
  return s / (fs.length - 1);
}

/** Centre of brightness (x) of one frame. */
export function centroidX(f: Float64Array, W: number = LAB.W) {
  let m = 0, sx = 0;
  for (let k = 0; k < f.length; k++) { m += f[k]; sx += f[k] * ((k % W) + 0.5); }
  return m > 0 ? sx / m : 0;
}
/** Amount of motion: mean |Δ centre| per frame, in pixels (a rough "dynamic degree"). Real video: 1. */
export function motion(fs: Float64Array[]) {
  if (fs.length < 2) return 0;
  let s = 0;
  for (let t = 0; t + 1 < fs.length; t++) s += Math.abs(centroidX(fs[t + 1]) - centroidX(fs[t]));
  return s / (fs.length - 1);
}

/** All the numbers the lab shows for one video. */
export function labMetrics(mode: Mode, sigma: number, seed: number) {
  const disks = makeVideo(mode, sigma, seed);
  const frames = renderVideo(disks);
  return { disks, frames, frame: meanFrameScore(frames), flicker: flicker(frames), warp: warpError(frames), motion: motion(frames) };
}

/** x–t slice: the pixel row through the true centre line, one row per frame (T × W values). */
export function xtSlice(fs: Float64Array[], W: number = LAB.W) {
  const row = Math.floor(LAB.Y0);
  return fs.map((f) => Array.from(f.subarray(row * W, row * W + W)));
}

// =====================================================================================
// 2. Long-video and cost planner.
// =====================================================================================

export type Vae = { t: number; s: number };
/** 4 × 8 × 8 (HunyuanVideo, Wan, CogVideoX) and 8 × 32 × 32 (LTX-Video). */
export const VAES: Record<"std" | "ltx", Vae> = { std: { t: 4, s: 8 }, ltx: { t: 8, s: 32 } };
export type Patch = { t: number; h: number; w: number };
export const PATCHES: Record<"p122" | "p111", Patch> = { p122: { t: 1, h: 2, w: 2 }, p111: { t: 1, h: 1, w: 1 } };

/** Causal video VAE: the first frame alone, then every `t` frames → one latent frame: 1 + (F − 1)/t. */
export function latentFrames(frames: number, t: number): number {
  if (!Number.isInteger(frames) || frames < 1) throw new Error(`frames must be a positive integer, got ${frames}`);
  if (t <= 1) return frames;
  if ((frames - 1) % t !== 0) throw new Error(`${frames} frames do not fit a causal VAE with ${t}× time compression (need 1 + ${t}k)`);
  return 1 + (frames - 1) / t;
}

/** Frame count of the form 1 + t·k closest to seconds × fps (at least 1 + t). Wan: 5 s × 16 fps → 81. */
export function framesFor(seconds: number, fps: number, t: number) {
  const k = Math.max(1, Math.round((seconds * fps) / t));
  return 1 + t * k;
}

/** Tokens per latent frame. Sides that do not divide evenly are rounded down (real pipelines crop or pad). */
export function tokensPerLatentFrame(width: number, height: number, vae: Vae, p: Patch) {
  const gh = Math.floor(height / vae.s / p.h), gw = Math.floor(width / vae.s / p.w);
  const exact = height % (vae.s * p.h) === 0 && width % (vae.s * p.w) === 0;
  return { gh, gw, n: gh * gw, exact };
}

/** Tokens for a whole clip (patch t = 1 only, as in the presets). */
export function clipTokens(width: number, height: number, frames: number, vae: Vae, p: Patch) {
  const T = latentFrames(frames, vae.t);
  const pf = tokensPerLatentFrame(width, height, vae, p);
  return { T, ...pf, tokens: (T / p.t) * pf.n };
}

export type Model = { id: string; params: number; layers: number; width: number };
/**
 * Model presets from the released configs: Wan 2.1 1.3B (30 layers, width 1536) and 14B (40, 5120),
 * LTX-Video 1.9B (28 layers, 32 heads × 64 = 2048), HunyuanVideo ~13B (20 + 40 = 60 blocks, 24 heads × 128 = 3072).
 */
export const MODELS: Model[] = [
  { id: "wan13", params: 1.3e9, layers: 30, width: 1536 },
  { id: "ltx", params: 1.9e9, layers: 28, width: 2048 },
  { id: "hunyuan", params: 13e9, layers: 60, width: 3072 },
  { id: "wan14", params: 14e9, layers: 40, width: 5120 },
];

/**
 * FLOPs of one network call where nq tokens are computed and each of them attends to nk tokens:
 * linear layers 2·P·nq (an upper bound) + self-attention L · 4 · nq · nk · d (QKᵀ and attention × V).
 * Text tokens, cross-attention and the VAE are ignored.
 */
export function callFlops(nq: number, nk: number, m: Model) {
  const linear = 2 * m.params * nq, attn = m.layers * 4 * nq * nk * m.width;
  return { linear, attn, total: linear + attn };
}

/** One window of autoregressive generation, in latent frames: context [start, genStart), new frames [genStart, end). */
export type Window = { start: number; genStart: number; end: number };
/**
 * Chunked (autoregressive) schedule: generate `chunk` new latent frames at a time; each chunk sees up to `context`
 * earlier frames through the KV cache. The last chunk may be shorter.
 * Example: total 10, chunk 4, context 2 → [0,0,4), [2,4,8), [6,8,10).
 */
export function chunkSchedule(total: number, chunk: number, context: number): Window[] {
  if (!Number.isInteger(chunk) || chunk < 1) throw new Error("chunk must be a positive integer");
  if (!Number.isInteger(context) || context < 0) throw new Error("context must be a non-negative integer");
  const out: Window[] = [];
  for (let g = 0; g < total; g += chunk) out.push({ start: Math.max(0, g - context), genStart: g, end: Math.min(total, g + chunk) });
  return out;
}

/** Attention score entries in latent-frame units (multiply by tokens per frame²): full = T², chunked = Σ new × seen. */
export const attnUnitsFull = (T: number) => T * T;
export function attnUnitsChunked(T: number, chunk: number, context: number) {
  return chunkSchedule(T, chunk, context).reduce((a, w) => a + (w.end - w.genStart) * (w.end - w.start), 0);
}

export type PlanCfg = {
  width: number; height: number; fps: number; seconds: number;
  vae: Vae; patch: Patch; model: Model; steps: number; cfg: boolean;
  chunk: number; context: number; tflops: number; // effective TFLOP/s per GPU (an assumption)
};

/** Calls per denoising run: steps × (2 with classifier-free guidance, else 1). */
export const callsPerRun = (steps: number, cfg: boolean) => steps * (cfg ? 2 : 1);

/** Whole-clip cost estimates: one shot (full attention) vs chunked with a KV cache. */
export function plan(c: PlanCfg) {
  const frames = framesFor(c.seconds, c.fps, c.vae.t);
  const ct = clipTokens(c.width, c.height, frames, c.vae, c.patch);
  const nf = ct.n, T = ct.T;
  const calls = callsPerRun(c.steps, c.cfg);
  const outSeconds = frames / c.fps;
  const one = callFlops(T * nf, T * nf, c.model);
  const oneTotal = calls * one.total;
  // Chunked: every chunk runs all denoising calls, plus one pass at t = 0 to write its keys and values to the cache
  // (as in CausVid's inference algorithm). Context tokens are read from the cache, not recomputed.
  let chLin = 0, chAttn = 0;
  for (const w of chunkSchedule(T, c.chunk, c.context)) {
    const f = callFlops((w.end - w.genStart) * nf, (w.end - w.start) * nf, c.model);
    chLin += f.linear; chAttn += f.attn;
  }
  const chTotal = (calls + 1) * (chLin + chAttn);
  const thr = c.tflops * 1e12;
  const kvPerToken = 2 * c.model.layers * c.model.width * 2; // K and V, bf16
  return {
    frames, T, nf, tokens: ct.tokens, exact: ct.exact, outSeconds, calls,
    one: { perCall: one.total, attnShare: one.attn / one.total, flops: oneTotal, gpuSec: oneTotal / thr, perOutSec: oneTotal / thr / outSeconds },
    chunked: {
      flops: chTotal, attnShare: chAttn / (chLin + chAttn), gpuSec: chTotal / thr, perOutSec: chTotal / thr / outSeconds,
      windows: chunkSchedule(T, c.chunk, c.context).length,
      kvBytes: Math.min(c.context, Math.max(0, T - 1)) * nf * kvPerToken,
    },
    attnRatio: attnUnitsFull(T) / attnUnitsChunked(T, c.chunk, c.context),
    kvPerToken,
  };
}

/** GPU-seconds for a sweep of durations (for the chart). */
export function sweep(c: PlanCfg, seconds: number[]) {
  return seconds.map((s) => {
    const p = plan({ ...c, seconds: s });
    return { s: p.outSeconds, one: p.one.gpuSec, chunked: p.chunked.gpuSec };
  });
}
