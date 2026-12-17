// Maths for the optimizer visualisations. Pure functions, tested in logic.test.ts.
// Update rules follow PyTorch's conventions (torch.optim.SGD / RMSprop / Adam / AdamW).

export type Vec = [number, number];
export type OptId = "sgd" | "momentum" | "rmsprop" | "adam" | "adamw";
export type SurfaceId = "ravine" | "rosenbrock" | "saddle";

export const OPTS: OptId[] = ["sgd", "momentum", "rmsprop", "adam", "adamw"];
export const SURFACES: SurfaceId[] = ["ravine", "rosenbrock", "saddle"];

/** Hyperparameters shared by every surface (PyTorch defaults, except AdamW's decay, set larger so the effect is visible). */
export const HP = { momentum: 0.9, alpha: 0.99, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 0.1 };

export interface Surface {
  id: SurfaceId;
  f: (x: number, y: number) => number;
  grad: (x: number, y: number) => Vec;
  start: Vec;
  minima: Vec[];
  fmin: number;
  xr: [number, number];
  yr: [number, number];
  /** learning rate of each optimizer at multiplier ×1 */
  base: Record<OptId, number>;
  /** "reached the minimum" when f − fmin < tol */
  tol: number;
  /** contour levels, as f − fmin */
  levels: number[];
}

const geom = (lo: number, hi: number, n: number) =>
  Array.from({ length: n }, (_, i) => lo * Math.pow(hi / lo, i / (n - 1)));

export const SURFACE: Record<SurfaceId, Surface> = {
  // An elongated bowl: 200× steeper across (y) than along (x).
  ravine: {
    id: "ravine",
    f: (x, y) => 0.01 * (x - 2.5) ** 2 + 2 * (y - 0.8) ** 2,
    grad: (x, y) => [0.02 * (x - 2.5), 4 * (y - 0.8)],
    start: [-5.5, 2.2],
    minima: [[2.5, 0.8]],
    fmin: 0,
    xr: [-6.5, 5],
    yr: [-1.2, 2.8],
    base: { sgd: 0.45, momentum: 0.2, rmsprop: 0.05, adam: 0.3, adamw: 0.3 },
    tol: 1e-4,
    levels: geom(0.005, 6, 9),
  },
  // Rosenbrock's curved valley (b = 10 instead of the classic 100, so all optimizers make progress in a few hundred steps).
  rosenbrock: {
    id: "rosenbrock",
    f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)],
    start: [-1.6, 2.2],
    minima: [[1, 1]],
    fmin: 0,
    xr: [-2.2, 2.2],
    yr: [-1, 3.2],
    base: { sgd: 0.012, momentum: 0.0015, rmsprop: 0.01, adam: 0.05, adamw: 0.05 },
    tol: 1e-3,
    levels: geom(0.01, 60, 10),
  },
  // A saddle at (0, 0) with two minima at (0, ±1). The start sits almost exactly on the ridge line y = 0.
  saddle: {
    id: "saddle",
    f: (x, y) => 0.5 * x * x + 0.25 * y ** 4 - 0.5 * y * y,
    grad: (x, y) => [x, y ** 3 - y],
    start: [1.8, 0.001],
    minima: [[0, 1], [0, -1]],
    fmin: -0.25,
    xr: [-2.2, 2.2],
    yr: [-1.6, 1.6],
    base: { sgd: 0.1, momentum: 0.02, rmsprop: 0.02, adam: 0.05, adamw: 0.05 },
    tol: 1e-4,
    levels: geom(0.01, 1.8, 9),
  },
};

export interface OptState { w: Vec; m: Vec; v: Vec; t: number }

export const initState = (w: Vec): OptState => ({ w: [w[0], w[1]], m: [0, 0], v: [0, 0], t: 0 });

/** One optimizer step. Returns a new state; the input is not changed. */
export function step(opt: OptId, s: OptState, g: Vec, lr: number): OptState {
  const { momentum, alpha, beta1, beta2, eps, wd } = HP;
  const w: Vec = [s.w[0], s.w[1]], m: Vec = [s.m[0], s.m[1]], v: Vec = [s.v[0], s.v[1]];
  const t = s.t + 1;
  for (let i = 0; i < 2; i++) {
    if (opt === "sgd") {
      w[i] -= lr * g[i];
    } else if (opt === "momentum") {
      m[i] = momentum * m[i] + g[i]; // PyTorch: buf = μ·buf + g (no 1 − μ factor)
      w[i] -= lr * m[i];
    } else if (opt === "rmsprop") {
      v[i] = alpha * v[i] + (1 - alpha) * g[i] * g[i];
      w[i] -= (lr * g[i]) / (Math.sqrt(v[i]) + eps);
    } else {
      if (opt === "adamw") w[i] *= 1 - lr * wd; // decoupled decay, applied to the weight itself
      m[i] = beta1 * m[i] + (1 - beta1) * g[i];
      v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
      const mh = m[i] / (1 - beta1 ** t), vh = v[i] / (1 - beta2 ** t);
      w[i] -= (lr * mh) / (Math.sqrt(vh) + eps);
    }
  }
  return { w, m, v, t };
}

export interface Run {
  path: Vec[]; // path[k] = position after k steps (path[0] = start); stops early if the run diverges
  gap: number[]; // f − fmin at each point of path
  reachedAt: number | null; // first k with gap < tol
  divergedAt: number | null; // first step whose position left the safe box or went non-finite
}

const LIMIT = 1e3;

export function run(sf: Surface, opt: OptId, lr: number, steps: number): Run {
  let s = initState(sf.start);
  const path: Vec[] = [[s.w[0], s.w[1]]];
  const gap = [sf.f(s.w[0], s.w[1]) - sf.fmin];
  let reachedAt: number | null = gap[0] < sf.tol ? 0 : null;
  let divergedAt: number | null = null;
  for (let k = 1; k <= steps; k++) {
    s = step(opt, s, sf.grad(s.w[0], s.w[1]), lr);
    const [x, y] = s.w;
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > LIMIT || Math.abs(y) > LIMIT) { divergedAt = k; break; }
    path.push([x, y]);
    const d = sf.f(x, y) - sf.fmin;
    gap.push(d);
    if (reachedAt === null && d < sf.tol) reachedAt = k;
  }
  return { path, gap, reachedAt, divergedAt };
}

/**
 * Marching squares: line segments of the level set f(x, y) = level on an nx × ny grid.
 * Returns segments [x1, y1, x2, y2] in data coordinates.
 */
export function contour(f: (x: number, y: number) => number, xr: [number, number], yr: [number, number], nx: number, ny: number, level: number): number[][] {
  const dx = (xr[1] - xr[0]) / nx, dy = (yr[1] - yr[0]) / ny;
  const val: number[][] = [];
  for (let j = 0; j <= ny; j++) {
    const row: number[] = [];
    for (let i = 0; i <= nx; i++) row.push(f(xr[0] + i * dx, yr[0] + j * dy) - level);
    val.push(row);
  }
  const segs: number[][] = [];
  const lerp = (a: number, b: number) => (a === b ? 0.5 : a / (a - b));
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x0 = xr[0] + i * dx, y0 = yr[0] + j * dy;
    const a = val[j][i], b = val[j][i + 1], c = val[j + 1][i + 1], d = val[j + 1][i]; // corners: bl, br, tr, tl
    // crossing points on the four edges, if the sign changes there
    const pts: Record<string, [number, number]> = {};
    if ((a < 0) !== (b < 0)) pts.s = [x0 + lerp(a, b) * dx, y0];
    if ((b < 0) !== (c < 0)) pts.e = [x0 + dx, y0 + lerp(b, c) * dy];
    if ((d < 0) !== (c < 0)) pts.n = [x0 + lerp(d, c) * dx, y0 + dy];
    if ((a < 0) !== (d < 0)) pts.w = [x0, y0 + lerp(a, d) * dy];
    const ks = Object.keys(pts);
    if (ks.length === 2) segs.push([...pts[ks[0]], ...pts[ks[1]]]);
    else if (ks.length === 4) { // ambiguous cell: pair edges by the sign at the centre
      const centre = (a + b + c + d) / 4;
      if ((centre < 0) === (a < 0)) { segs.push([...pts.s, ...pts.e], [...pts.n, ...pts.w]); }
      else { segs.push([...pts.s, ...pts.w], [...pts.n, ...pts.e]); }
    }
  }
  return segs;
}

// ---------------- learning-rate schedules ----------------

export type Decay = "cosine" | "linear" | "step" | "wsd";
export const DECAYS: Decay[] = ["cosine", "linear", "step", "wsd"];

export interface Sched { peak: number; warmup: number; total: number; decay: Decay; minRatio: number }

/** Fraction of the post-warmup steps that WSD spends decaying (the rest is the stable phase). */
export const WSD_DECAY = 0.2;
/** Step decay: × 0.1 after 1/3 and after 2/3 of the post-warmup steps (the classic ResNet recipe: 30, 60 of 90 epochs). */
export const STEP_AT = [1 / 3, 2 / 3];

/** Learning rate at a given step (0 … total). Linear warmup from 0, then the chosen decay down to peak · minRatio. */
export function lrAt(stepNo: number, s: Sched): number {
  const { peak, warmup, total, decay, minRatio } = s;
  if (stepNo < warmup) return (peak * stepNo) / warmup;
  const lo = peak * minRatio;
  const span = Math.max(1, total - warmup);
  const p = Math.min(1, Math.max(0, (stepNo - warmup) / span));
  switch (decay) {
    case "cosine": return lo + (peak - lo) * 0.5 * (1 + Math.cos(Math.PI * p));
    case "linear": return peak - (peak - lo) * p;
    case "step": return Math.max(lo, peak * Math.pow(0.1, STEP_AT.filter((q) => p >= q).length));
    case "wsd": return p < 1 - WSD_DECAY ? peak : peak - ((peak - lo) * (p - (1 - WSD_DECAY))) / WSD_DECAY;
  }
}

export const schedule = (s: Sched) => Array.from({ length: s.total + 1 }, (_, k) => lrAt(k, s));

/*
 * Toy loss for the warmup demo (clearly a toy, not a real network). Two weights x and y:
 *   L(x, y) = (c/2)·x² + (A/k²)·(cosh(k·x) − 1)  +  (c2/2)·y²,   start (1, 1), minimum (0, 0).
 * The x part has curvature c + A·cosh(k·x): large at the start, smaller near the minimum.
 * So a big learning rate is unstable at the start but fine later — the situation warmup is meant for.
 * The y part is a flat direction (small curvature c2): it keeps the loss falling slowly over the whole run.
 */
export const TOY = { c: 33, A: 300, k: 3.5, c2: 1.7, x0: 1, y0: 1, limit: 3 };
const toyX = (x: number) => (TOY.c / 2) * x * x + (TOY.A / (TOY.k * TOY.k)) * (Math.cosh(TOY.k * x) - 1);
export const toyLoss = (x: number, y: number) => toyX(x) + (TOY.c2 / 2) * y * y;
/** d L / d x (the y part's gradient is simply c2·y) */
export const toyGrad = (x: number) => TOY.c * x + (TOY.A / TOY.k) * Math.sinh(TOY.k * x);
/** Largest stable learning rate near the minimum: 2 / L_xx(0). */
export const toyLrMax = 2 / (TOY.c + TOY.A);

export interface ToyRun { loss: number[]; divergedAt: number | null }

/** Plain gradient descent on the toy loss with the given learning rate per step. */
export function toyRun(lrs: number[]): ToyRun {
  let x = TOY.x0, y = TOY.y0;
  const loss = [toyLoss(x, y)];
  for (let k = 0; k < lrs.length - 1; k++) {
    x -= lrs[k] * toyGrad(x);
    y -= lrs[k] * TOY.c2 * y;
    if (!Number.isFinite(x) || Math.abs(x) > TOY.limit) return { loss, divergedAt: k + 1 };
    loss.push(toyLoss(x, y));
  }
  return { loss, divergedAt: null };
}
