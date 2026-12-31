// Pure maths behind the regularisation visualisations (OverfitLab, DoubleDescent).
// Deterministic: all randomness comes from the seeded PRNG below, so the same controls always give the same numbers.
//
// OverfitLab: a real training run in the browser. A 1 → 16 → 16 → 1 tanh MLP (321 parameters) is trained full-batch with Adam on a
// few noisy points from y = sin(πx). Regularisers: decoupled weight decay (AdamW style, weights only, not biases),
// inverted dropout on both hidden layers, Gaussian noise added to the inputs (augmentation), and early stopping
// with patience. Nothing is drawn by hand: every point on the charts comes from the simulation.
// DoubleDescent: n = 40 noisy points in 5 dimensions; p fixed random ReLU features φ_k(x) = max(0, w_k·x + b_k)/√p.
// Only the output weights are fitted: by least squares (the minimum-norm solution when p ≥ n) and by ridge with λ
// picked on a validation set. A toy linear-in-the-features model in the spirit of Belkin et al. (2019).
// Test error is a geometric mean over 8 seeds.

/** Small seeded PRNG (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal draws (Box–Muller) from a uniform PRNG. */
export function gauss(r: () => number): () => number {
  return () => {
    const u = Math.max(r(), 1e-12), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

export const truth = (x: number) => Math.sin(Math.PI * x);
export const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

// =====================================================================================================
// Small building blocks (also tested on their own)
// =====================================================================================================

/** Inverted dropout: zero each entry with probability p, scale the kept ones by 1/(1 − p). Returns output and mask. */
export function dropout(x: number[], p: number, r: () => number, train = true): { out: number[]; mask: number[] } {
  if (!train || p === 0) return { out: x.slice(), mask: x.map(() => 1) };
  const keep = 1 - p;
  const mask = x.map(() => (r() < keep ? 1 / keep : 0));
  return { out: x.map((v, i) => v * mask[i]), mask };
}

/** One SGD step on loss + (λ/2)‖w‖²: the L2 gradient λw is added to the data gradient. */
export const sgdL2Step = (w: number[], g: number[], lr: number, lam: number) => w.map((v, i) => v - lr * (g[i] + lam * v));
/** One SGD step with decoupled weight decay: shrink by (1 − lr·λ), then the plain gradient step. */
export const sgdDecoupledStep = (w: number[], g: number[], lr: number, lam: number) => w.map((v, i) => (1 - lr * lam) * v - lr * g[i]);

/**
 * Early stopping with patience. Returns the best epoch (first minimum: a tie is not an improvement) and the epoch where
 * training stops: the first epoch that is `patience` epochs after the last improvement, or the last epoch if that never happens.
 */
export function earlyStop(val: number[], patience: number): { best: number; stop: number } {
  let best = 0;
  for (let e = 1; e < val.length; e++) {
    if (val[e] < val[best]) best = e;
    else if (e - best >= patience) return { best, stop: e };
  }
  return { best, stop: val.length - 1 };
}

// =====================================================================================================
// 1. OverfitLab: train a small MLP
// =====================================================================================================

export const HIDDEN = 16;
export const EPOCHS = 3000; // full-batch steps
export const EVAL_EVERY = 10;
export const LR = 0.01;
export const N_POOL = 80; // the training set is the first n points of a fixed pool, so "more data" only adds points
export const N_VAL = 200;
export const N_SIZES = [10, 20, 40, 80] as const;
export const NOISES = [0.1, 0.2, 0.3] as const; // label noise σ; the validation loss cannot go below σ²
export const WDS = [0, 0.1, 0.3, 1, 3] as const; // AdamW-style: each step multiplies the weights by (1 − LR·λ)
export const DROPS = [0, 0.1, 0.2, 0.3, 0.5] as const;
export const AUGS = [0, 0.03, 0.05, 0.1, 0.15] as const; // std of Gaussian noise added to x at every step
export const PATIENCES = [100, 300, 1000] as const; // in epochs; checked every EVAL_EVERY epochs
const DATA_SEED = 11, VAL_SEED = 202, INIT_SEED = 5, NOISE_SEED = 77;

export interface Cfg { n: number; noise: number; wd: number; drop: number; aug: number; es: boolean; patience: number }
export const BASE: Cfg = { n: 20, noise: 0.3, wd: 0, drop: 0, aug: 0, es: false, patience: 300 };

export interface Data { x: number[]; y: number[] }

/** The first n points of a fixed pool of N_POOL noisy points; x uniform on [−1, 1]. */
export function trainData(n: number, noise: number): Data {
  const r = rng(DATA_SEED), g = gauss(r);
  const x: number[] = [], z: number[] = [];
  for (let i = 0; i < N_POOL; i++) { x.push(2 * r() - 1); z.push(g()); }
  return { x: x.slice(0, n), y: x.slice(0, n).map((v, i) => truth(v) + noise * z[i]) };
}

/** Held-out validation set from the same source, same noise. */
export function valData(noise: number): Data {
  const r = rng(VAL_SEED), g = gauss(r);
  const x: number[] = [], y: number[] = [];
  for (let i = 0; i < N_VAL; i++) { const v = 2 * r() - 1; x.push(v); y.push(truth(v) + noise * g()); }
  return { x, y };
}

export interface Net { W1: number[]; b1: number[]; W2: number[][]; b2: number[]; W3: number[]; b3: number }

export function initNet(seed = INIT_SEED, H = HIDDEN): Net {
  const g = gauss(rng(seed));
  return {
    W1: Array.from({ length: H }, () => 1.5 * g()), // a wide first layer: the units bend at different places on [−1, 1]
    b1: Array.from({ length: H }, () => g()),
    W2: Array.from({ length: H }, () => Array.from({ length: H }, () => g() / Math.sqrt(H))),
    b2: new Array(H).fill(0),
    W3: Array.from({ length: H }, () => g() / Math.sqrt(H)),
    b3: 0,
  };
}

const cloneNet = (p: Net): Net => ({ W1: p.W1.slice(), b1: p.b1.slice(), W2: p.W2.map((r) => r.slice()), b2: p.b2.slice(), W3: p.W3.slice(), b3: p.b3 });
const zeroNet = (H: number): Net => ({
  W1: new Array(H).fill(0), b1: new Array(H).fill(0), W2: Array.from({ length: H }, () => new Array(H).fill(0)),
  b2: new Array(H).fill(0), W3: new Array(H).fill(0), b3: 0,
});

/** Forward pass for one input. m1, m2 are dropout masks (already scaled by 1/(1 − p)); null = no dropout. */
export function forward(p: Net, x: number, m1: number[] | null = null, m2: number[] | null = null) {
  const H = p.b1.length;
  const h1 = new Array(H), h2 = new Array(H);
  for (let j = 0; j < H; j++) h1[j] = Math.tanh(p.W1[j] * x + p.b1[j]) * (m1 ? m1[j] : 1);
  for (let k = 0; k < H; k++) {
    let s = p.b2[k];
    for (let j = 0; j < H; j++) s += p.W2[j][k] * h1[j];
    h2[k] = Math.tanh(s) * (m2 ? m2[k] : 1);
  }
  let out = p.b3;
  for (let k = 0; k < H; k++) out += p.W3[k] * h2[k];
  return { h1, h2, out };
}

export const predict = (p: Net, x: number) => forward(p, x).out;
export const mse = (p: Net, d: Data) => mean(d.x.map((x, i) => (predict(p, x) - d.y[i]) ** 2));

/** Mean squared error over the batch and its gradient (backprop by hand). Masks and inputs are given explicitly. */
export function lossGrad(p: Net, xs: number[], ys: number[], masks: [number[], number[]][] | null = null): { loss: number; g: Net } {
  const H = p.b1.length, n = xs.length;
  const g = zeroNet(H);
  let loss = 0;
  for (let i = 0; i < n; i++) {
    const m1 = masks ? masks[i][0] : null, m2 = masks ? masks[i][1] : null;
    const { h1, h2, out } = forward(p, xs[i], m1, m2);
    const err = out - ys[i];
    loss += err * err;
    const dout = (2 * err) / n;
    g.b3 += dout;
    const dh2 = new Array(H);
    for (let k = 0; k < H; k++) {
      g.W3[k] += dout * h2[k];
      // h2 = tanh(s) * m2  →  d s = dh2 * m2 * (1 − tanh²); tanh(s) = h2 / m2 when m2 ≠ 0
      const mk = m2 ? m2[k] : 1;
      const th = mk === 0 ? 0 : h2[k] / mk;
      dh2[k] = dout * p.W3[k] * mk * (1 - th * th);
    }
    for (let k = 0; k < H; k++) g.b2[k] += dh2[k];
    for (let j = 0; j < H; j++) {
      let d = 0;
      for (let k = 0; k < H; k++) { g.W2[j][k] += dh2[k] * h1[j]; d += p.W2[j][k] * dh2[k]; }
      const mj = m1 ? m1[j] : 1;
      const th = mj === 0 ? 0 : h1[j] / mj;
      const ds = d * mj * (1 - th * th);
      g.W1[j] += ds * xs[i];
      g.b1[j] += ds;
    }
  }
  return { loss: loss / n, g };
}

export interface Run {
  epochs: number[]; // eval epochs: 0, 10, 20, …
  train: number[]; // clean training MSE (no dropout, no input noise), measured at each eval epoch
  val: number[];
  best: number; // index into epochs of the lowest validation loss among the evals run
  stop: number; // index of the last eval run (early stop or the end)
  stopped: boolean; // true if early stopping ended the run
  net: Net; // final weights: the best checkpoint if early stopping is on, else the last
  wNorm: number; // ‖weights‖₂ of the final net (biases excluded)
}

/** Incremental trainer, so the UI can run a few hundred epochs per frame. */
export class Trainer {
  readonly cfg: Cfg;
  readonly data: Data;
  readonly val: Data;
  epoch = 0;
  done = false;
  private p: Net;
  private m: Net;
  private v: Net;
  private bestNet: Net;
  private r: () => number;
  private g: () => number;
  private es: { best: number; bad: number; stopped: boolean };
  readonly epochs: number[] = [];
  readonly train: number[] = [];
  readonly valLoss: number[] = [];

  constructor(cfg: Cfg) {
    this.cfg = cfg;
    this.data = trainData(cfg.n, cfg.noise);
    this.val = valData(cfg.noise);
    this.p = initNet();
    this.m = zeroNet(HIDDEN);
    this.v = zeroNet(HIDDEN);
    this.bestNet = cloneNet(this.p);
    this.r = rng(NOISE_SEED);
    this.g = gauss(rng(NOISE_SEED + 1));
    this.es = { best: Infinity, bad: 0, stopped: false };
    this.evaluate();
  }

  private evaluate() {
    const tr = mse(this.p, this.data), va = mse(this.p, this.val);
    this.epochs.push(this.epoch);
    this.train.push(tr);
    this.valLoss.push(va);
    // the same rule as earlyStop(), counted in evals
    if (va < this.es.best) { this.es.best = va; this.es.bad = 0; this.bestNet = cloneNet(this.p); }
    else this.es.bad++;
    if (this.cfg.es && this.es.bad * EVAL_EVERY >= this.cfg.patience) { this.es.stopped = true; this.done = true; }
    if (this.epoch >= EPOCHS) this.done = true;
  }

  /** One full-batch Adam step with the configured regularisers. */
  private step() {
    const { drop, aug, wd } = this.cfg, H = HIDDEN, n = this.data.x.length;
    const xs = aug > 0 ? this.data.x.map((x) => x + aug * this.g()) : this.data.x;
    const masks = drop > 0
      ? Array.from({ length: n }, () => [dropout(new Array(H).fill(1), drop, this.r).mask, dropout(new Array(H).fill(1), drop, this.r).mask] as [number[], number[]])
      : null;
    const { g } = lossGrad(this.p, xs, this.data.y, masks);
    const t = this.epoch + 1, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
    const upd = (w: number, gi: number, mi: number, vi: number, decay: boolean): [number, number, number] => {
      const m = b1 * mi + (1 - b1) * gi, v = b2 * vi + (1 - b2) * gi * gi;
      let nw = w - (LR * (m / c1)) / (Math.sqrt(v / c2) + eps);
      if (decay) nw -= LR * wd * w; // decoupled weight decay (AdamW), weights only
      return [nw, m, v];
    };
    const vec = (pw: number[], gw: number[], mw: number[], vw: number[], decay: boolean) => {
      for (let i = 0; i < pw.length; i++) [pw[i], mw[i], vw[i]] = upd(pw[i], gw[i], mw[i], vw[i], decay);
    };
    vec(this.p.W1, g.W1, this.m.W1, this.v.W1, true);
    vec(this.p.b1, g.b1, this.m.b1, this.v.b1, false);
    for (let j = 0; j < H; j++) vec(this.p.W2[j], g.W2[j], this.m.W2[j], this.v.W2[j], true);
    vec(this.p.b2, g.b2, this.m.b2, this.v.b2, false);
    vec(this.p.W3, g.W3, this.m.W3, this.v.W3, true);
    [this.p.b3, this.m.b3, this.v.b3] = upd(this.p.b3, g.b3, this.m.b3, this.v.b3, false);
    this.epoch++;
  }

  /** Runs up to `k` epochs (stops early if finished). */
  advance(k: number) {
    for (let i = 0; i < k && !this.done; i++) {
      this.step();
      if (this.epoch % EVAL_EVERY === 0) this.evaluate();
    }
  }

  current(): Net { return this.p; }

  result(): Run {
    const best = this.valLoss.indexOf(Math.min(...this.valLoss));
    const net = this.cfg.es ? this.bestNet : this.p;
    return {
      epochs: this.epochs.slice(), train: this.train.slice(), val: this.valLoss.slice(), best, stop: this.epochs.length - 1,
      stopped: this.es.stopped, net, wNorm: weightNorm(net),
    };
  }
}

export function weightNorm(p: Net): number {
  let s = 0;
  for (const w of p.W1) s += w * w;
  for (const row of p.W2) for (const w of row) s += w * w;
  for (const w of p.W3) s += w * w;
  return Math.sqrt(s);
}

/** Runs a whole training in one go (tests, captions). */
export function train(cfg: Cfg): Run {
  const tr = new Trainer(cfg);
  while (!tr.done) tr.advance(500);
  return tr.result();
}

export interface Summary { train: number; val: number; gap: number; bestEpoch: number; bestVal: number; stopEpoch: number }
/** Final numbers for the stat row: the reported model is the best checkpoint with early stopping, the last one without. */
export function summary(run: Run, es: boolean): Summary {
  const i = es ? run.best : run.stop;
  return {
    train: run.train[i], val: run.val[i], gap: run.val[i] - run.train[i],
    bestEpoch: run.epochs[run.best], bestVal: run.val[run.best], stopEpoch: run.epochs[run.stop],
  };
}

export const PRESETS: { key: string; cfg: Cfg }[] = [
  { key: "overfit", cfg: { ...BASE } },
  { key: "wd", cfg: { ...BASE, wd: 1 } },
  { key: "dropout", cfg: { ...BASE, drop: 0.1 } },
  { key: "noise", cfg: { ...BASE, aug: 0.05 } },
  { key: "es", cfg: { ...BASE, es: true } },
  { key: "data", cfg: { ...BASE, n: 80 } },
  { key: "combo", cfg: { ...BASE, n: 80, es: true } },
];

// =====================================================================================================
// 2. DoubleDescent: random ReLU features, min-norm least squares vs tuned ridge
// =====================================================================================================

export const DD_N = 40; // training points
export const DD_DIM = 5; // input dimension
export const DD_NOISE = 0.2;
export const DD_NOISES = [0, 0.1, 0.2, 0.4] as const;
export const DD_TEST = 400;
export const DD_VAL = 200;
export const DD_SEEDS = 8;
export const DD_PS = [
  1, 2, 4, 6, 8, 10, 14, 18, 22, 26, 30, 33, 36, 38, 39, 40, 41, 42, 44, 47, 50, 55, 60, 70, 80, 100, 120, 140, 160, 180, 200,
];
export const RIDGE_LAMS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3];
const TINY = 1e-12; // relative jitter for the "min-norm" solve: keeps Cholesky stable, far too small to regularise

/** Solves A x = b for a symmetric positive-definite A by Cholesky. */
export function cholSolve(A: number[][], b: number[]): number[] {
  const n = A.length, L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-300)) : s / L[j][j];
    }
  }
  const y = new Array(n).fill(0);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
  return x;
}

export interface Feats { W: number[][]; b: number[] }
/** p random ReLU features φ_k(x) = max(0, w_k·x + b_k)/√p, with w_k ~ N(0, I/d) and b_k ~ N(0, 1). Fixed, never trained. */
export function makeFeats(p: number, seed: number, d = DD_DIM): Feats {
  const g = gauss(rng(seed));
  const W: number[][] = [], b: number[] = [];
  for (let k = 0; k < p; k++) { W.push(Array.from({ length: d }, () => g() / Math.sqrt(d))); b.push(g()); }
  return { W, b };
}
export const featRow = (f: Feats, x: number[]) =>
  f.W.map((w, k) => Math.max(0, w.reduce((s, v, j) => s + v * x[j], f.b[k])) / Math.sqrt(f.W.length));

const BETA = [0.9, -0.6, 0.5, 0.3, -0.2, 0.4, -0.3, 0.2, 0.1, -0.1, 0.3, -0.2];
const unit = (d: number) => { const b = Array.from({ length: d }, (_, j) => BETA[j % BETA.length]); const nb = Math.hypot(...b); return b.map((v) => v / nb); };
/** The target: a smooth nonlinear function of one fixed unit direction u of x (u·x ~ N(0, 1)). */
export const ddTruth = (x: number[]) => { const u = unit(x.length); return Math.sin(x.reduce((s, v, j) => s + v * u[j], 0)); };
export interface DData { x: number[][]; y: number[] }
export function ddData(n: number, seed: number, noise = DD_NOISE, d = DD_DIM): DData {
  const g = gauss(rng(seed));
  const x: number[][] = [], y: number[] = [];
  for (let i = 0; i < n; i++) { const v = Array.from({ length: d }, () => g()); x.push(v); y.push(ddTruth(v) + noise * g()); }
  return { x, y };
}

/**
 * Ridge fit of the feature weights: minimise ‖Φa − y‖² + λ‖a‖². λ = 0 gives least squares for p < n and the
 * minimum-norm interpolating solution for p ≥ n (both through the smaller of the two systems, with a tiny jitter).
 */
export function fitFeatures(Phi: number[][], y: number[], lam: number): number[] {
  const n = Phi.length, p = Phi[0].length;
  if (p < n) {
    const A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => Phi.reduce((s, row) => s + row[i] * row[j], 0)));
    const tr = A.reduce((s, row, i) => s + row[i], 0) / p;
    for (let i = 0; i < p; i++) A[i][i] += lam + TINY * tr;
    const b = Array.from({ length: p }, (_, i) => Phi.reduce((s, row, k) => s + row[i] * y[k], 0));
    return cholSolve(A, b);
  }
  // a = Φᵀ (ΦΦᵀ + λI)⁻¹ y: the same ridge solution, through the n × n system
  const K = Phi.map((ri) => Phi.map((rj) => ri.reduce((s, v, k) => s + v * rj[k], 0)));
  const tr = K.reduce((s, row, i) => s + row[i], 0) / n;
  for (let i = 0; i < n; i++) K[i][i] += lam + TINY * tr;
  const alpha = cholSolve(K, y);
  return Array.from({ length: p }, (_, k) => Phi.reduce((s, row, i) => s + row[k] * alpha[i], 0));
}

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);

export interface DDPoint { p: number; minNorm: number; ridge: number; trainMinNorm: number; normMinNorm: number; lam: number }

/** Errors for one seed and one p. Test error is on fresh noisy points; ridge λ is picked on a separate validation set. */
export function ddOne(p: number, seed: number, n = DD_N, noise = DD_NOISE) {
  const f = makeFeats(p, 1000 + seed);
  const tr = ddData(n, 3000 + seed, noise), va = ddData(DD_VAL, 5000 + seed, noise), te = ddData(DD_TEST, 7000 + seed, noise);
  const Phi = tr.x.map((x) => featRow(f, x));
  const PhiVa = va.x.map((x) => featRow(f, x)), PhiTe = te.x.map((x) => featRow(f, x));
  const err = (a: number[], P: number[][], d: DData) => mean(P.map((row, i) => (dot(row, a) - d.y[i]) ** 2));
  const a0 = fitFeatures(Phi, tr.y, 0);
  let bestLam = RIDGE_LAMS[0], bestVal = Infinity, bestA = a0;
  for (const lam of RIDGE_LAMS) {
    const a = fitFeatures(Phi, tr.y, lam), v = err(a, PhiVa, va);
    if (v < bestVal) { bestVal = v; bestLam = lam; bestA = a; }
  }
  return {
    minNorm: err(a0, PhiTe, te), ridge: err(bestA, PhiTe, te), trainMinNorm: err(a0, Phi, tr),
    normMinNorm: Math.sqrt(dot(a0, a0)), lam: bestLam,
  };
}

/** The curve averaged over DD_SEEDS seeds (geometric mean of test errors, which tames the huge values at the peak). */
export function ddCurve(n = DD_N, noise = DD_NOISE, seeds = DD_SEEDS): DDPoint[] {
  return DD_PS.map((p) => {
    const rs = Array.from({ length: seeds }, (_, s) => ddOne(p, s, n, noise));
    const gm = (k: "minNorm" | "ridge" | "normMinNorm" | "lam") => Math.exp(mean(rs.map((r) => Math.log(r[k]))));
    return { p, minNorm: gm("minNorm"), ridge: gm("ridge"), trainMinNorm: mean(rs.map((r) => r.trainMinNorm)), normMinNorm: gm("normMinNorm"), lam: gm("lam") };
  });
}
