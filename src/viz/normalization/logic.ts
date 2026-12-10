// Pure maths for the normalization visualisations. No React here; unit-tested in logic.test.ts.

// ---------------------------------------------------------------- which cells share one mean and variance

export type Norm = "batch" | "layer" | "instance" | "group" | "rms";
export type Layout = "cnn" | "seq";
export const NORMS: Norm[] = ["batch", "layer", "instance", "group", "rms"];

/** Size of the drawn tensor. S is H·W (cnn) or T (seq). C is split into GROUPS groups for GroupNorm. */
export const DIMS = { N: 4, C: 6, S: 5 } as const;
export const GROUPS = 3;

/**
 * Key of the statistics group that cell (n, c, s) belongs to: cells with the same key share one mean and one variance.
 * cnn tensor (N, C, H·W):  batch → per c over (N, H·W) · layer/rms → per n over (C, H·W) · instance → per (n, c) over H·W
 *                          group → per (n, channel group) over (group channels, H·W)
 * seq tensor (N, T, C):    batch → per c over (N, T) · layer/rms → per (n, t) over C (each token on its own)
 *                          instance/group follow the PyTorch definition with T as the spatial axis.
 */
export function groupOf(norm: Norm, layout: Layout, n: number, c: number, s: number, d = DIMS, groups = GROUPS): number {
  switch (norm) {
    case "batch":
      return c;
    case "layer":
    case "rms":
      return layout === "cnn" ? n : n * d.S + s;
    case "instance":
      return n * d.C + c;
    case "group":
      return n * groups + Math.floor(c / (d.C / groups));
  }
}

/** Number of separate (mean, variance) pairs and how many values each one averages over. */
export function groupStats(norm: Norm, layout: Layout, d = DIMS, groups = GROUPS): { count: number; size: number } {
  const { N, C, S } = d;
  switch (norm) {
    case "batch":
      return { count: C, size: N * S };
    case "layer":
    case "rms":
      return layout === "cnn" ? { count: N, size: C * S } : { count: N * S, size: C };
    case "instance":
      return { count: N * C, size: S };
    case "group":
      return { count: N * groups, size: (C / groups) * S };
  }
}

/** A group that is easy to see on the drawn cube (it touches the front, top or right face). */
export function defaultGroup(norm: Norm, layout: Layout, d = DIMS, groups = GROUPS): number {
  if (norm === "batch") return d.C - 1;
  if (norm === "layer" || norm === "rms") return layout === "cnn" ? 0 : 1; // seq: token t = 1 of sample 0
  if (norm === "instance") return d.C - 1;
  return groups - 1;
}

/** Statistics keys in order, for a "next group" button. */
export function groupKeys(norm: Norm, layout: Layout, d = DIMS, groups = GROUPS): number[] {
  const keys = new Set<number>();
  for (let n = 0; n < d.N; n++) for (let c = 0; c < d.C; c++) for (let s = 0; s < d.S; s++) keys.add(groupOf(norm, layout, n, c, s, d, groups));
  return [...keys].sort((a, b) => a - b);
}

// ---------------------------------------------------------------- BatchNorm train vs eval simulation

/** Small seeded PRNG (mulberry32), so the simulation is the same on every render. */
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

/** Mean, biased variance (÷ n, used to normalise) and unbiased variance (÷ (n − 1), used for the running stat). */
export function batchStats(xs: number[]) {
  const n = xs.length;
  const mean = xs.reduce((a, b) => a + b, 0) / n;
  const ss = xs.reduce((a, x) => a + (x - mean) ** 2, 0);
  return { mean, varBiased: ss / n, varUnbiased: n > 1 ? ss / (n - 1) : NaN };
}

/** PyTorch convention: running = (1 − momentum) · running + momentum · batch. */
export const updateRunning = (running: number, batch: number, momentum: number) => (1 - momentum) * running + momentum * batch;

export interface SimOpts {
  batch: number;
  momentum: number;
  steps: number;
  mu: number; // true mean of the activation (one channel)
  sigma: number; // true std
  seed?: number;
}
export interface SimStep {
  bMean: number;
  bVar: number; // biased: what train mode divides by
  rMean: number; // running stats AFTER this step's update
  rVar: number;
}

/** One channel of BatchNorm during training. Running stats start at PyTorch's init: mean 0, var 1. */
export function simulate(o: SimOpts): SimStep[] {
  const r = rng(o.seed ?? 7);
  let rMean = 0, rVar = 1;
  const out: SimStep[] = [];
  for (let k = 0; k < o.steps; k++) {
    const xs = Array.from({ length: o.batch }, () => o.mu + o.sigma * gauss(r));
    const s = batchStats(xs);
    rMean = updateRunning(rMean, s.mean, o.momentum);
    rVar = updateRunning(rVar, s.varUnbiased, o.momentum);
    out.push({ bMean: s.mean, bVar: s.varBiased, rMean, rVar });
  }
  return out;
}

export const EPS = 1e-5;
/** Train mode: normalise with this batch's own statistics. */
export const trainOut = (x: number, s: SimStep, eps = EPS) => (x - s.bMean) / Math.sqrt(s.bVar + eps);
/** Eval mode: normalise with the running statistics (the same for every input). */
export const evalOut = (x: number, s: Pick<SimStep, "rMean" | "rVar">, eps = EPS) => (x - s.rMean) / Math.sqrt(s.rVar + eps);

/** Share of the initial running value that is still left after k updates: (1 − m)^k. */
export const leftover = (momentum: number, k: number) => (1 - momentum) ** k;

/** Jitter and gap over the last `win` steps up to step k (1-based): how much train-mode output moves, and how far it is from eval mode. */
export function windowStats(sim: SimStep[], k: number, x: number, win = 50) {
  const part = sim.slice(Math.max(0, k - win), k);
  const tr = part.map((s) => trainOut(x, s));
  const m = tr.reduce((a, b) => a + b, 0) / tr.length;
  const sd = Math.sqrt(tr.reduce((a, v) => a + (v - m) ** 2, 0) / tr.length);
  const gap = part.reduce((a, s) => a + Math.abs(trainOut(x, s) - evalOut(x, s)), 0) / part.length;
  return { trainMean: m, trainStd: sd, gap };
}
