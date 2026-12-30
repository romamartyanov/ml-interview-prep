// Pure maths behind the debugging-training visualisations (LossDoctor, HealthMonitor).
// Deterministic: all randomness comes from the seeded PRNG below, so the same controls always give the same numbers.
//
// LossDoctor: a real (tiny) training run. A 2 → 32 → 4 ReLU MLP is trained with mini-batch SGD + momentum on a
// seeded 2D toy set with 4 imbalanced classes. Each "fault" injects one real bug into the loop. Nothing is drawn
// by hand: every point on the chart is a loss computed by the simulation.
// HealthMonitor: one forward and one backward pass through a deep random MLP. Per layer: activation std,
// weight-gradient norm, and the share of dead ReLU units (or saturated tanh units).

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

/** Entropy in nats of a probability vector. */
export const entropy = (p: number[]) => -p.reduce((s, q) => (q > 0 ? s + q * Math.log(q) : s), 0);

/** Stable log-softmax of one row. */
export function logSoftmax(z: number[]): number[] {
  const m = Math.max(...z);
  const lse = m + Math.log(z.reduce((s, v) => s + Math.exp(v - m), 0));
  return z.map((v) => v - lse);
}
export const softmax = (z: number[]) => logSoftmax(z).map(Math.exp);

// =====================================================================================================
// 1. LossDoctor: train a tiny MLP with one injected bug
// =====================================================================================================

export const C = 4; // classes
export const PRIOR = [0.55, 0.25, 0.12, 0.08]; // imbalanced label prior
export const LN_C = Math.log(C); // loss of a uniform guess: ln 4 ≈ 1.386
export const PRIOR_H = entropy(PRIOR); // loss of always predicting the prior: ≈ 1.132
/** Lowest loss reachable with "softmax, then CrossEntropyLoss": the probabilities in [0, 1] become logits. */
export const DOUBLE_SOFTMAX_FLOOR = Math.log(Math.E + C - 1) - 1; // ≈ 0.744 for C = 4

export const FAULTS = ["healthy", "lr_high", "lr_low", "shuffled", "no_zero_grad", "double_softmax", "nan", "overfit"] as const;
export type Fault = (typeof FAULTS)[number];

export const STEPS = 300;
export const EVAL_EVERY = 5;
export const BATCH = 32;
export const HIDDEN = 32;
export const LR = 0.02;
export const MOMENTUM = 0.9;
export const NAN_STEP = 150; // the step whose batch holds the corrupted sample (fault "nan")
export const LR_HIGH = 1.5;
export const LR_LOW = 0.0002;
export const LR_OVERFIT = 0.05; // fault "overfit": full-batch steps on the tiny set
export const N_TRAIN = 2000;
export const N_TRAIN_SMALL = 24; // fault "overfit": a tiny training set (one full batch)
export const NOISE_SMALL = 0.25; // share of wrong labels in the small training set (fault "overfit")
export const HIDDEN_BIG = 128; // fault "overfit": a wider model
export const N_VAL = 600;

export interface Sample { x: [number, number]; y: number }

const CENTERS: [number, number][] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const SPREAD = 0.45;

/** Draws n samples: the class from PRIOR, then a point from that class's Gaussian blob. */
export function makeData(n: number, seed: number): Sample[] {
  const r = rng(seed), g = gauss(r);
  const out: Sample[] = [];
  for (let i = 0; i < n; i++) {
    let u = r(), y = 0;
    while (y < C - 1 && u >= PRIOR[y]) { u -= PRIOR[y]; y++; }
    out.push({ x: [CENTERS[y][0] + SPREAD * g(), CENTERS[y][1] + SPREAD * g()], y });
  }
  return out;
}

interface Params { W1: number[][]; b1: number[]; W2: number[][]; b2: number[] } // W1: 2×H, W2: H×C

function initParams(hidden: number, seed: number): Params {
  const g = gauss(rng(seed));
  return {
    W1: [0, 1].map(() => Array.from({ length: hidden }, () => g() * Math.sqrt(2 / 2))), // He: std √(2 / fan_in)
    b1: new Array(hidden).fill(0),
    W2: Array.from({ length: hidden }, () => Array.from({ length: C }, () => g() * 0.01)), // small last layer
    b2: new Array(C).fill(0),
  };
}

const zerosLike = (p: Params): Params => ({
  W1: p.W1.map((r) => r.map(() => 0)), b1: p.b1.map(() => 0), W2: p.W2.map((r) => r.map(() => 0)), b2: p.b2.map(() => 0),
});
const flat = (p: Params) => [...p.W1.flat(), ...p.b1, ...p.W2.flat(), ...p.b2];

function forwardOne(p: Params, x: [number, number]) {
  const H = p.b1.length;
  const pre = new Array(H), h = new Array(H);
  for (let j = 0; j < H; j++) {
    pre[j] = x[0] * p.W1[0][j] + x[1] * p.W1[1][j] + p.b1[j];
    h[j] = pre[j] > 0 ? pre[j] : 0;
  }
  const z = new Array(C).fill(0);
  for (let k = 0; k < C; k++) {
    let s = p.b2[k];
    for (let j = 0; j < H; j++) s += h[j] * p.W2[j][k];
    z[k] = s;
  }
  return { pre, h, z };
}

/** float32 rounding, to copy what a GPU does with `log(softmax(z))` in fp32. */
const f32 = Math.fround;

/**
 * Loss of one sample and dL/dz (the gradient with respect to the logits).
 * - "ce": stable cross-entropy on logits (what F.cross_entropy does).
 * - "double": softmax first, then cross-entropy on the probabilities (the bug).
 * - "naive32": -log(softmax(z)[y]) computed in two steps in float32. If the probability rounds to 0,
 *   the loss is +inf and backward produces NaN (−1/p · ∂p/∂z = −∞ · 0).
 */
function lossAndGrad(z: number[], y: number, mode: "ce" | "double" | "naive32"): { loss: number; dz: number[] } {
  if (mode === "ce") {
    const ls = logSoftmax(z), p = ls.map(Math.exp);
    return { loss: -ls[y], dz: p.map((v, k) => v - (k === y ? 1 : 0)) };
  }
  if (mode === "double") {
    const p = softmax(z); // the model's "output layer"
    const ls = logSoftmax(p), q = ls.map(Math.exp); // CrossEntropyLoss applies log-softmax again
    const dp = q.map((v, k) => v - (k === y ? 1 : 0));
    const dot = dp.reduce((s, v, k) => s + v * p[k], 0);
    return { loss: -ls[y], dz: p.map((pk, k) => pk * (dp[k] - dot)) }; // softmax Jacobian
  }
  const m = Math.max(...z);
  const e = z.map((v) => f32(Math.exp(f32(v - m))));
  const s = f32(e.reduce((a, b) => f32(a + b), 0));
  const py = f32(e[y] / s);
  if (py === 0) return { loss: Infinity, dz: z.map(() => NaN) };
  const p = e.map((v) => f32(v / s));
  return { loss: -Math.log(py), dz: p.map((v, k) => v - (k === y ? 1 : 0)) };
}

/** Mean loss and gradient over a batch. */
function batchGrad(p: Params, batch: Sample[], mode: "ce" | "double" | "naive32") {
  const g = zerosLike(p), H = p.b1.length, n = batch.length;
  let loss = 0;
  for (const s of batch) {
    const f = forwardOne(p, s.x);
    const { loss: l, dz } = lossAndGrad(f.z, s.y, mode);
    loss += l / n;
    for (let k = 0; k < C; k++) g.b2[k] += dz[k] / n;
    for (let j = 0; j < H; j++) {
      let dh = 0;
      for (let k = 0; k < C; k++) { g.W2[j][k] += (f.h[j] * dz[k]) / n; dh += p.W2[j][k] * dz[k]; }
      const dpre = f.pre[j] > 0 ? dh : 0;
      g.b1[j] += dpre / n;
      g.W1[0][j] += (s.x[0] * dpre) / n;
      g.W1[1][j] += (s.x[1] * dpre) / n;
    }
  }
  return { loss, g };
}

function meanLoss(p: Params, data: Sample[], mode: "ce" | "double" | "naive32") {
  let s = 0;
  for (const d of data) {
    const { loss } = lossAndGrad(forwardOne(p, d.x).z, d.y, mode === "naive32" ? "ce" : mode);
    s += loss;
  }
  return s / data.length;
}

/** Gradient of the mean loss over `data` with respect to all parameters, flattened (for tests). */
export function gradOf(fault: Fault, data: Sample[], seed = 1): { loss: number; grad: number[] } {
  const p = initParams(fault === "overfit" ? HIDDEN_BIG : HIDDEN, seed + 7);
  const { loss, g } = batchGrad(p, data, fault === "double_softmax" ? "double" : "ce");
  return { loss, grad: flat(g) };
}

/** Mean loss over `data` at θ0 + s·dir (θ0 = the initial parameters used by gradOf), for finite-difference tests. */
export function lossWithShift(fault: Fault, data: Sample[], dir: number[], s: number, seed = 1): number {
  const p = initParams(fault === "overfit" ? HIDDEN_BIG : HIDDEN, seed + 7);
  let k = 0;
  const shift = (v: number) => v + s * dir[k++];
  p.W1 = p.W1.map((r) => r.map(shift)); p.b1 = p.b1.map(shift); p.W2 = p.W2.map((r) => r.map(shift)); p.b2 = p.b2.map(shift);
  return batchGrad(p, data, fault === "double_softmax" ? "double" : "ce").loss;
}

export interface Run {
  fault: Fault;
  train: number[]; // mini-batch loss at each step (NaN after the run broke)
  valSteps: number[]; // steps at which the validation loss was measured
  val: number[];
  stepNorm: number[]; // ‖Δθ‖ of each update
  gradNorm: number[]; // ‖g‖ of the gradient used in each update
  nanAt: number; // first step with a non-finite loss, or -1
  initLoss: number; // validation loss before the first step
  trainSize: number;
}

const memo = new Map<string, Run>();

/** Trains the toy model for STEPS steps with the given fault. Deterministic for (fault, seed). */
export function simulate(fault: Fault, seed = 1): Run {
  const key = `${fault}:${seed}`;
  const hit = memo.get(key);
  if (hit) return hit;

  const small = fault === "overfit";
  let train = makeData(small ? N_TRAIN_SMALL : N_TRAIN, 1000 + seed);
  const val = makeData(N_VAL, 5000 + seed);
  const r = rng(77 + seed);
  if (small) {
    // label noise: some labels are wrong, as in a small, messy real dataset
    train = train.map((s) => (r() < NOISE_SMALL ? { x: s.x, y: (s.y + 1 + Math.floor(r() * (C - 1))) % C } : s));
  }
  if (fault === "shuffled") {
    // the bug: labels shuffled relative to the inputs (e.g. two lists sorted differently)
    const ys = train.map((s) => s.y);
    for (let i = ys.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [ys[i], ys[j]] = [ys[j], ys[i]]; }
    train = train.map((s, i) => ({ x: s.x, y: ys[i] }));
  }
  const mode = fault === "double_softmax" ? "double" : fault === "nan" ? "naive32" : "ce";
  const lr = fault === "lr_high" ? LR_HIGH : fault === "lr_low" ? LR_LOW : small ? LR_OVERFIT : LR;

  const p = initParams(small ? HIDDEN_BIG : HIDDEN, seed + 7);
  let vel = zerosLike(p), acc = zerosLike(p); // momentum buffer; .grad buffer (only kept for "no_zero_grad")
  const out: Run = { fault, train: [], valSteps: [], val: [], stepNorm: [], gradNorm: [], nanAt: -1, initLoss: 0, trainSize: train.length };
  out.initLoss = meanLoss(p, val, mode);
  out.valSteps.push(0); out.val.push(out.initLoss);

  let order: number[] = [], pos = 0;
  const nextBatch = () => {
    const b: Sample[] = [];
    const size = Math.min(BATCH, train.length);
    while (b.length < size) {
      if (pos >= order.length) { // new epoch: reshuffle
        order = train.map((_, i) => i);
        for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
        pos = 0;
      }
      b.push(train[order[pos++]]);
    }
    return b;
  };

  for (let step = 1; step <= STEPS; step++) {
    let batch = nextBatch();
    if (fault === "nan" && step === NAN_STEP) {
      // one corrupted record: features 1,000× too large (not normalised) and a label that disagrees with them
      const s = batch[0];
      const big: [number, number] = [s.x[0] * 1000, s.x[1] * 1000];
      const z = forwardOne(p, big).z;
      const worst = z.indexOf(Math.min(...z));
      batch = [{ x: big, y: worst }, ...batch.slice(1)];
    }
    const { loss, g } = batchGrad(p, batch, mode);
    out.train.push(loss);
    if (!Number.isFinite(loss) && out.nanAt < 0) out.nanAt = step;

    // optimizer.zero_grad() missing: backward() adds into .grad, so the gradient used is the sum of all so far
    const use = fault === "no_zero_grad" ? addInto(acc, g) : g;
    const gv = flat(use);
    out.gradNorm.push(Math.hypot(...gv));
    // SGD with momentum (PyTorch form): v ← μ v + g;  θ ← θ − lr · v
    let sq = 0;
    applyAll(p, vel, use, (theta, v, gr) => {
      const nv = MOMENTUM * v + gr;
      const d = lr * nv;
      sq += d * d;
      return [theta - d, nv];
    });
    out.stepNorm.push(Math.sqrt(sq));

    if (step % EVAL_EVERY === 0) {
      out.valSteps.push(step);
      out.val.push(meanLoss(p, val, mode));
    }
  }
  if (out.nanAt < 0) {
    const i = out.val.findIndex((v) => !Number.isFinite(v));
    if (i >= 0) out.nanAt = out.valSteps[i];
  }
  memo.set(key, out);
  return out;

  function addInto(a: Params, g: Params): Params {
    a.W1.forEach((row, i) => row.forEach((_, j) => (row[j] += g.W1[i][j])));
    a.b1.forEach((_, j) => (a.b1[j] += g.b1[j]));
    a.W2.forEach((row, i) => row.forEach((_, j) => (row[j] += g.W2[i][j])));
    a.b2.forEach((_, j) => (a.b2[j] += g.b2[j]));
    return a;
  }
}

/** Applies fn(param, velocity, grad) → [param', velocity'] to every entry. */
function applyAll(p: Params, v: Params, g: Params, fn: (t: number, v: number, g: number) => [number, number]) {
  for (let i = 0; i < p.W1.length; i++) for (let j = 0; j < p.W1[i].length; j++) [p.W1[i][j], v.W1[i][j]] = fn(p.W1[i][j], v.W1[i][j], g.W1[i][j]);
  for (let j = 0; j < p.b1.length; j++) [p.b1[j], v.b1[j]] = fn(p.b1[j], v.b1[j], g.b1[j]);
  for (let i = 0; i < p.W2.length; i++) for (let j = 0; j < p.W2[i].length; j++) [p.W2[i][j], v.W2[i][j]] = fn(p.W2[i][j], v.W2[i][j], g.W2[i][j]);
  for (let j = 0; j < p.b2.length; j++) [p.b2[j], v.b2[j]] = fn(p.b2[j], v.b2[j], g.b2[j]);
}

/** Exponential moving average with bias correction, skipping non-finite values (they stay NaN). */
export function smooth(v: number[], beta = 0.9): number[] {
  let m = 0, n = 0;
  return v.map((x) => {
    if (!Number.isFinite(x)) return NaN;
    m = beta * m + (1 - beta) * x; n++;
    return m / (1 - beta ** n);
  });
}

/** Numbers the captions quote, all read off the run. */
export function runSummary(run: Run) {
  const finiteVal = run.val.map((v, i) => [v, run.valSteps[i]] as const).filter(([v]) => Number.isFinite(v));
  const minV = finiteVal.reduce((b, c) => (c[0] < b[0] ? c : b), finiteVal[0]);
  const lastFinite = finiteVal[finiteVal.length - 1];
  const sm = smooth(run.train);
  const lastTrain = [...sm].reverse().find((x) => Number.isFinite(x)) ?? NaN;
  const maxTrain = Math.max(...run.train.filter(Number.isFinite));
  return {
    init: run.initLoss,
    valMin: minV[0], valMinStep: minV[1],
    valEnd: lastFinite[0], valEndStep: lastFinite[1],
    trainEnd: lastTrain, trainMax: maxTrain,
    nanAt: run.nanAt,
    stepGrowth: run.stepNorm[Math.min(run.stepNorm.length - 1, 199)] / run.stepNorm[9], // ‖Δθ‖ at step 200 vs step 10
  };
}

/** Quiz: a fault and 4 answer options (the right one included), deterministic for a round number. */
export function quizRound(round: number): { fault: Fault; options: Fault[] } {
  // every block of 8 rounds shows each fault once, in a shuffled order
  const block = Math.floor(round / FAULTS.length);
  const order = [...FAULTS];
  const rb = rng(4242 + block * 17);
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rb() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  const fault = order[round % FAULTS.length];
  const r = rng(9001 + round * 31);
  const others = FAULTS.filter((f) => f !== fault);
  for (let i = others.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [others[i], others[j]] = [others[j], others[i]]; }
  const options = [fault, ...others.slice(0, 3)];
  for (let i = options.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [options[i], options[j]] = [options[j], options[i]]; }
  return { fault, options };
}

// =====================================================================================================
// 2. HealthMonitor: activations and gradients through a deep random MLP
// =====================================================================================================

export type Init = "small" | "xavier" | "he" | "large";
export type Act = "tanh" | "relu";
export const INITS: Init[] = ["small", "xavier", "he", "large"];
export const WIDTH = 64;
export const HBATCH = 64;
export const DEPTH_MIN = 4;
export const DEPTH_MAX = 30;
/** Weight std for each init choice, fan_in = fan_out = WIDTH = 64. */
export const INIT_STD: Record<Init, number> = {
  small: 0.01, // N(0, 0.01²): a classic "small random numbers" init
  xavier: Math.sqrt(1 / WIDTH), // Glorot: Var = 2 / (fan_in + fan_out) = 1/64 here → std 0.125
  he: Math.sqrt(2 / WIDTH), // Kaiming / He for ReLU: Var = 2 / fan_in → std ≈ 0.177
  large: 1, // N(0, 1): torch.randn without any scaling
};
export interface HealthCfg { depth: number; init: Init; act: Act; residual: boolean; norm: boolean; seed?: number }

export interface Health {
  actStd: number[]; // std of the layer's output h_l over batch × units, l = 1..depth
  gradW: number[]; // Frobenius norm of ∂L/∂W_l
  gradH: number[]; // ‖∂L/∂h_{l−1}‖: the backward signal that leaves layer l toward the input (mean over the batch)
  dead: number[]; // ReLU: share of units whose pre-activation is ≤ 0 for EVERY sample in the batch
  saturated: number[]; // tanh: share of (sample, unit) entries with |tanh| > 0.99
  loss: number;
}

const EPS_LN = 1e-5;

function makeNet(cfg: HealthCfg) {
  const g = gauss(rng(cfg.seed ?? 3));
  const std = INIT_STD[cfg.init];
  const Ws = Array.from({ length: cfg.depth }, () => Array.from({ length: WIDTH }, () => Array.from({ length: WIDTH }, () => g() * std)));
  const x = Array.from({ length: HBATCH }, () => Array.from({ length: WIDTH }, () => g()));
  const r = Array.from({ length: HBATCH }, () => Array.from({ length: WIDTH }, () => g() / Math.sqrt(WIDTH)));
  return { Ws, x, r };
}

/** LayerNorm of one row, without learnable gain and bias. */
function ln(v: number[]) {
  const n = v.length, mu = v.reduce((a, b) => a + b, 0) / n;
  const varr = v.reduce((a, b) => a + (b - mu) ** 2, 0) / n;
  const s = Math.sqrt(varr + EPS_LN);
  return { y: v.map((e) => (e - mu) / s), s };
}
/** Backward of ln: dx = (dy − mean(dy) − y · mean(dy · y)) / s. */
function lnBack(dy: number[], y: number[], s: number) {
  const n = dy.length;
  const m1 = dy.reduce((a, b) => a + b, 0) / n;
  const m2 = dy.reduce((a, b, i) => a + b * y[i], 0) / n;
  return dy.map((d, i) => (d - m1 - y[i] * m2) / s);
}
const rowNorm = (m: number[][]) => m.reduce((s, row) => s + Math.hypot(...row), 0) / m.length;

/**
 * One forward and one backward pass.
 * Forward, layer l: u = norm ? LN(h) : h;  z = u W_l;  a = act(z);  h_next = residual ? h + a : a.
 * Loss: L = (1/B) Σ_b r_b · h_L,b with a fixed random r, so ∂L/∂h_L = r / B.
 * `Ws` replaces the initial weights (finite-difference tests); `keep` returns the full ∂L/∂W of that layer.
 */
export function health(cfg: HealthCfg, Ws?: number[][][], keep = -1): Health & { dW?: number[][] } {
  const net = makeNet(cfg);
  const W_ = Ws ?? net.Ws;
  const f = cfg.act === "relu" ? (v: number) => (v > 0 ? v : 0) : Math.tanh;
  const df = cfg.act === "relu" ? (z: number) => (z > 0 ? 1 : 0) : (_z: number, a: number) => 1 - a * a;
  let h = net.x;
  const cache: { u: number[][]; s: number[]; z: number[][]; a: number[][] }[] = [];
  const actStd: number[] = [], dead: number[] = [], saturated: number[] = [];
  for (let l = 0; l < cfg.depth; l++) {
    const W = W_[l];
    const normed = h.map((row) => (cfg.norm ? ln(row) : { y: row, s: 1 }));
    const u = normed.map((o) => o.y);
    const z = u.map((row) => {
      const out = new Array(WIDTH).fill(0);
      for (let i = 0; i < WIDTH; i++) { const ui = row[i]; if (ui === 0) continue; const wr = W[i]; for (let j = 0; j < WIDTH; j++) out[j] += ui * wr[j]; }
      return out;
    });
    const a = z.map((row) => row.map(f));
    cache.push({ u, s: normed.map((o) => o.s), z, a });
    const prev = h;
    h = a.map((row, b) => (cfg.residual ? row.map((v, j) => v + prev[b][j]) : row));
    const all = h.flat();
    const mu = all.reduce((p, q) => p + q, 0) / all.length;
    actStd.push(Math.sqrt(all.reduce((p, q) => p + (q - mu) ** 2, 0) / all.length));
    let d = 0;
    for (let j = 0; j < WIDTH; j++) if (z.every((row) => row[j] <= 0)) d++;
    dead.push(d / WIDTH);
    saturated.push(a.flat().filter((v) => Math.abs(v) > 0.99).length / (HBATCH * WIDTH));
  }
  const loss = h.reduce((s, row, b) => s + row.reduce((t, v, j) => t + v * net.r[b][j], 0), 0) / HBATCH;
  let gh = net.r.map((row) => row.map((v) => v / HBATCH));
  const gradW = new Array(cfg.depth).fill(0), gradH = new Array(cfg.depth).fill(0);
  let dWkeep: number[][] | undefined;
  for (let l = cfg.depth - 1; l >= 0; l--) {
    const { u, s, z, a } = cache[l];
    const dz = gh.map((row, b) => row.map((g, j) => g * df(z[b][j], a[b][j])));
    const dW = Array.from({ length: WIDTH }, () => new Array(WIDTH).fill(0)); // Σ_b u_bᵀ dz_b
    for (let b = 0; b < HBATCH; b++) {
      const ub = u[b], db = dz[b];
      for (let i = 0; i < WIDTH; i++) { const ui = ub[i]; if (ui === 0) continue; const row = dW[i]; for (let j = 0; j < WIDTH; j++) row[j] += ui * db[j]; }
    }
    gradW[l] = Math.sqrt(dW.reduce((acc, row) => acc + row.reduce((t, v) => t + v * v, 0), 0));
    if (l === keep) dWkeep = dW;
    const W = W_[l];
    const du = dz.map((row) => W.map((wr) => wr.reduce((t, w, j) => t + w * row[j], 0)));
    const dhIn = cfg.norm ? du.map((row, b) => lnBack(row, u[b], s[b])) : du;
    gh = cfg.residual ? dhIn.map((row, b) => row.map((v, j) => v + gh[b][j])) : dhIn;
    gradH[l] = rowNorm(gh);
  }
  return { actStd, gradW, gradH, dead, saturated, loss, dW: dWkeep };
}

/** The initial weights of a config (deep copy), for finite-difference tests. */
export const weightsOf = (cfg: HealthCfg) => makeNet(cfg).Ws;

/** Geometric-mean factor between neighbouring layers: v[last] / v[0] = factor^(n − 1). */
export function perLayerFactor(v: number[]): number {
  return Math.pow(v[v.length - 1] / v[0], 1 / (v.length - 1));
}

/** max / min over the layers: 1 = perfectly even. */
export const spread = (v: number[]) => Math.max(...v) / Math.min(...v);
