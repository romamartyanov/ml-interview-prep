// Maths for the distillation visualisations. Pure functions, no DOM.
// Deterministic: all randomness comes from the seeded PRNG below, so the same controls always give the same numbers.
//
// Part A (SoftTargetLab, temperature): softmax with T, entropy, KL, the soft-term gradient (p_S − p_T)/T and its T² scaling.
// Part B (SoftTargetLab, toy run): a 2-D, 3-class spiral task. A teacher MLP learns from 600 noisy points; small student
//   MLPs learn from 60 noisy labelled points with hard labels, the teacher's hard decisions, the teacher's soft labels,
//   or the teacher's soft labels on 60 + 500 unlabelled transfer points.
// KlFit: fit a one-mode discretised Gaussian student to a multi-mode teacher over 60 token ids by forward or reverse KL.

// ---------------------------------------------------------------- basics

/** Small seeded PRNG (mulberry32). Returns floats in [0, 1). */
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

/** Standard normal samples from a uniform PRNG (Box–Muller). */
export function gauss(r: () => number): () => number {
  return () => {
    const u = Math.max(r(), 1e-12), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

/** Softmax of z / T, computed stably (subtract the max first). */
export function softmaxT(z: readonly number[], T = 1): number[] {
  if (!(T > 0)) throw new Error("T must be > 0");
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp((v - m) / T));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Entropy in nats. Terms with p = 0 contribute 0. */
export const entropy = (p: readonly number[]) => -p.reduce((s, v) => (v > 0 ? s + v * Math.log(v) : s), 0);

/** Probabilities are clipped to at least EPS inside logarithms, so KL stays finite. */
export const EPS = 1e-12;

/** KL(p ‖ q) = Σ p log(p / q), in nats. Terms with p = 0 contribute 0; q is clipped at EPS. */
export function kl(p: readonly number[], q: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * (Math.log(p[i]) - Math.log(Math.max(q[i], EPS)));
  return s;
}

/** The soft term of the Hinton loss for one example: T² · KL(p_T^(T) ‖ p_S^(T)). */
export function softLoss(zs: readonly number[], zt: readonly number[], T: number): number {
  return T * T * kl(softmaxT(zt, T), softmaxT(zs, T));
}

/** Gradient of KL(p_T^(T) ‖ p_S^(T)) with respect to the student logits: (p_S − p_T) / T. Multiply by T² for the scaled term. */
export function softGrad(zs: readonly number[], zt: readonly number[], T: number): number[] {
  const ps = softmaxT(zs, T), pt = softmaxT(zt, T);
  return ps.map((v, i) => (v - pt[i]) / T);
}

/** Full Hinton loss on this page: α · CE(y, p_S at T = 1) + (1 − α) · T² · KL(p_T^(T) ‖ p_S^(T)). */
export function kdLoss(zs: readonly number[], zt: readonly number[], y: number, T: number, alpha: number): number {
  const ce = -Math.log(Math.max(softmaxT(zs, 1)[y], EPS));
  return alpha * ce + (1 - alpha) * softLoss(zs, zt, T);
}

/** Gradient of kdLoss with respect to the student logits: α (p_S − onehot) + (1 − α) T (p_S^(T) − p_T^(T)). */
export function kdGrad(zs: readonly number[], zt: readonly number[], y: number, T: number, alpha: number): number[] {
  const p1 = softmaxT(zs, 1), g = softGrad(zs, zt, T);
  return p1.map((v, i) => alpha * (v - (i === y ? 1 : 0)) + (1 - alpha) * T * T * g[i]);
}

export const l1 = (v: readonly number[]) => v.reduce((s, x) => s + Math.abs(x), 0);

// ---------------------------------------------------------------- Part A presets

export const CLASSES = ["cat", "dog", "fox", "rabbit", "car", "truck", "plane", "ship"] as const;

/** Teacher logits over the 8 classes. Toy numbers chosen to look like a real classifier's output. */
export const TEACHERS: Record<string, number[]> = {
  cat: [7, 4.5, 4, 2, -1, -2.5, -1.5, -2],
  truck: [-2, -1.5, -2.5, -3, 5, 7.5, 1, 2],
  unsure: [3.2, 3, 1.5, 0.5, -1, -1.5, -2, -2.5],
};
export const TEACHER_LABEL: Record<string, number> = { cat: 0, truck: 5, unsure: 0 };

/** Student logit presets for the same 8 classes. */
export const STUDENTS: Record<string, number[]> = {
  untrained: [0, 0, 0, 0, 0, 0, 0, 0],
  hard: [6, 0, 0, 0, 0, 0, 0, 0], // learned only "it is a cat": every wrong class looks equally unlikely
  close: [6, 4, 3.5, 2, -0.5, -2, -1, -1.5],
  wrongRank: [6, 0, 0, 0, 4, 3, 0, 0], // right top class, but thinks car and truck are the runner-up
};

export const T_GRID = [1, 1.5, 2, 3, 4, 5, 6, 8, 10];

/** Sum of |gradient| of the soft term over T, with and without the T² factor. */
export function gradVsT(zs: readonly number[], zt: readonly number[], Ts: readonly number[] = T_GRID) {
  return Ts.map((T) => {
    const g = l1(softGrad(zs, zt, T));
    return { T, raw: g, scaled: T * T * g };
  });
}

// ---------------------------------------------------------------- Part B: the toy experiment

export const K = 3; // classes
export const TOY = {
  nTeacher: 600, // the teacher's own labelled set
  nLabelled: 60, // the student's labelled set
  nTransfer: 500, // unlabelled points the teacher labels
  nTest: 2000, // clean test points
  turn: 5, // radians the arms turn from the centre to the edge
  noise: 0.2, // share of training labels replaced by a random class (test labels are clean)
  teacherSizes: [2, 32, 32, K],
  studentSizes: [2, 8, K],
  teacherSteps: 600,
  studentSteps: 800,
  lr: 0.01,
  teacherWd: 0.003, // L2 added to the gradient (Adam + L2) so the teacher does not memorise the label noise
};
export const SEEDS = [1, 2, 3, 4, 5, 6] as const;
export const TOY_TS = [1, 2, 4] as const;

export interface Data { X: Float64Array; y: Int32Array; clean: Int32Array; n: number } // y may be noisy; clean is the true arm

/** Three interleaved spiral arms in 2-D. A share `noise` of the labels is replaced by a uniformly random class. */
export function spiral(n: number, r: () => number, noise: number): Data {
  const g = gauss(r);
  const X = new Float64Array(2 * n), y = new Int32Array(n), clean = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const c = Math.floor(r() * K);
    clean[i] = c;
    const t = 0.15 + 0.85 * r();
    const ang = t * TOY.turn + (c * 2 * Math.PI) / K;
    X[2 * i] = 2 * (t * Math.cos(ang) + 0.07 * g());
    X[2 * i + 1] = 2 * (t * Math.sin(ang) + 0.07 * g());
    y[i] = r() < noise ? Math.floor(r() * K) : c;
  }
  return { X, y, clean, n };
}

export interface Layer { W: Float64Array; b: Float64Array; nin: number; nout: number }
export type Net = Layer[];

/** He-style init: N(0, 2 / fan_in), zero biases. */
export function initNet(sizes: readonly number[], r: () => number): Net {
  const g = gauss(r);
  const net: Net = [];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nin = sizes[l], nout = sizes[l + 1], s = Math.sqrt(2 / nin);
    const W = new Float64Array(nin * nout);
    for (let i = 0; i < W.length; i++) W[i] = s * g();
    net.push({ W, b: new Float64Array(nout), nin, nout });
  }
  return net;
}

export const cloneNet = (net: Net): Net => net.map((L) => ({ W: L.W.slice(), b: L.b.slice(), nin: L.nin, nout: L.nout }));

/** Forward pass: tanh hidden layers, linear output. Returns the activations of every layer (index 0 = input). */
export function forward(net: Net, X: Float64Array, n: number): Float64Array[] {
  const acts: Float64Array[] = [X];
  let h = X;
  for (let l = 0; l < net.length; l++) {
    const { W, b, nin, nout } = net[l];
    const z = new Float64Array(n * nout);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < nout; j++) {
        let s = b[j];
        for (let k = 0; k < nin; k++) s += h[i * nin + k] * W[k * nout + j];
        z[i * nout + j] = l < net.length - 1 ? Math.tanh(s) : s;
      }
    }
    acts.push(z);
    h = z;
  }
  return acts;
}

/** Logits for n points. */
export const logits = (net: Net, X: Float64Array, n: number) => forward(net, X, n)[net.length];

/** Row-wise softmax of (n, K) logits at temperature T. */
export function softRows(z: Float64Array, n: number, T: number): Float64Array {
  const p = new Float64Array(n * K);
  for (let i = 0; i < n; i++) {
    const row = Array.from(z.subarray(i * K, i * K + K));
    softmaxT(row, T).forEach((v, j) => (p[i * K + j] = v));
  }
  return p;
}

export function oneHot(y: Int32Array): Float64Array {
  const q = new Float64Array(y.length * K);
  y.forEach((c, i) => (q[i * K + c] = 1));
  return q;
}

export function argmaxRows(z: Float64Array, n: number): Int32Array {
  const y = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let j = 1; j < K; j++) if (z[i * K + j] > z[i * K + best]) best = j;
    y[i] = best;
  }
  return y;
}

export function accuracy(net: Net, d: Data): number {
  const yh = argmaxRows(logits(net, d.X, d.n), d.n);
  let ok = 0;
  for (let i = 0; i < d.n; i++) if (yh[i] === d.y[i]) ok++;
  return ok / d.n;
}

/**
 * A full-batch Adam trainer on targets Q (n, K) at temperature T. Loss = T² · CE(Q, softmax(z / T)), averaged over the
 * n points, so its gradient with respect to the logits is T · (softmax(z / T) − Q) / n. T = 1 with one-hot Q is plain
 * cross-entropy. `wd` adds wd · W to the weight gradients (L2, not decoupled). Call step(k) repeatedly to train in chunks.
 */
export function makeTrainer(net: Net, X: Float64Array, Q: Float64Array, n: number, T: number, lr: number, wd = 0) {
  const m = net.map((L) => ({ W: new Float64Array(L.W.length), b: new Float64Array(L.b.length) }));
  const v = net.map((L) => ({ W: new Float64Array(L.W.length), b: new Float64Array(L.b.length) }));
  let t = 0;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  function one() {
    t++;
    const acts = forward(net, X, n);
    const z = acts[net.length];
    const p = softRows(z, n, T);
    let g = new Float64Array(n * K);
    for (let i = 0; i < g.length; i++) g[i] = (T * (p[i] - Q[i])) / n;
    for (let l = net.length - 1; l >= 0; l--) {
      const L = net[l], h = acts[l], { nin, nout } = L;
      const gW = new Float64Array(nin * nout), gb = new Float64Array(nout);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < nout; j++) {
          const gij = g[i * nout + j];
          if (gij === 0) continue;
          gb[j] += gij;
          for (let k = 0; k < nin; k++) gW[k * nout + j] += h[i * nin + k] * gij;
        }
      if (wd) for (let i = 0; i < gW.length; i++) gW[i] += wd * L.W[i];
      if (l > 0) {
        const gh = new Float64Array(n * nin);
        for (let i = 0; i < n; i++)
          for (let k = 0; k < nin; k++) {
            let s = 0;
            for (let j = 0; j < nout; j++) s += g[i * nout + j] * L.W[k * nout + j];
            const a = h[i * nin + k];
            gh[i * nin + k] = s * (1 - a * a); // tanh'
          }
        g = gh;
      }
      const c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
      const upd = (w: Float64Array, gr: Float64Array, mm: Float64Array, vv: Float64Array) => {
        for (let i = 0; i < w.length; i++) {
          mm[i] = b1 * mm[i] + (1 - b1) * gr[i];
          vv[i] = b2 * vv[i] + (1 - b2) * gr[i] * gr[i];
          w[i] -= (lr * (mm[i] / c1)) / (Math.sqrt(vv[i] / c2) + eps);
        }
      };
      upd(L.W, gW, m[l].W, v[l].W);
      upd(L.b, gb, m[l].b, v[l].b);
    }
  }
  return {
    step(k = 1) { for (let i = 0; i < k; i++) one(); return t; },
    get steps() { return t; },
  };
}

export type StudentKey = "hard" | "teacherHard" | "soft" | "softTransfer";
export const STUDENT_KEYS: StudentKey[] = ["hard", "teacherHard", "soft", "softTransfer"];

export interface ToyData { teacherSet: Data; labelled: Data; transfer: Data; test: Data; both: Data }

/** All data sets for one seed. The order of draws is fixed, so a seed always gives the same points. */
export function toyData(seed: number): ToyData {
  const r = rng(seed * 7919 + 17);
  const labelled = spiral(TOY.nLabelled, r, TOY.noise);
  const transfer = spiral(TOY.nTransfer, r, TOY.noise); // its labels are never used
  const test = spiral(TOY.nTest, r, 0);
  const teacherSet = spiral(TOY.nTeacher, r, TOY.noise);
  const n = labelled.n + transfer.n;
  const X = new Float64Array(2 * n);
  X.set(labelled.X, 0);
  X.set(transfer.X, 2 * labelled.n);
  return { teacherSet, labelled, transfer, test, both: { X, y: new Int32Array(n), clean: new Int32Array(n), n } };
}

/** A fresh teacher trainer for a seed (train it with .step in chunks). */
export function teacherTrainer(seed: number, d: ToyData) {
  const net = initNet(TOY.teacherSizes, rng(seed * 104729 + 3));
  const tr = makeTrainer(net, d.teacherSet.X, oneHot(d.teacherSet.y), d.teacherSet.n, 1, TOY.lr, TOY.teacherWd);
  return { net, tr };
}

/** One student's training setup, given a trained teacher. All students start from the same initial weights. */
export function studentSetup(key: StudentKey, seed: number, d: ToyData, teacher: Net, T: number) {
  const net = initNet(TOY.studentSizes, rng(seed * 15485863 + 5));
  if (key === "hard") return { net, tr: makeTrainer(net, d.labelled.X, oneHot(d.labelled.y), d.labelled.n, 1, TOY.lr) };
  if (key === "teacherHard") {
    const yt = argmaxRows(logits(teacher, d.labelled.X, d.labelled.n), d.labelled.n);
    return { net, tr: makeTrainer(net, d.labelled.X, oneHot(yt), d.labelled.n, 1, TOY.lr) };
  }
  const set = key === "soft" ? d.labelled : d.both;
  const Q = softRows(logits(teacher, set.X, set.n), set.n, T);
  return { net, tr: makeTrainer(net, set.X, Q, set.n, T, TOY.lr) };
}

export interface ToyResult { teacher: Net; students: Record<StudentKey, Net>; acc: Record<StudentKey | "teacher", number>; labelNoise: number; teacherFixes: number }

/** The whole experiment in one call (used by the tests; the component runs the same steps in chunks). */
export function runToy(seed: number, T: number, d = toyData(seed)): ToyResult {
  const t = teacherTrainer(seed, d);
  t.tr.step(TOY.teacherSteps);
  const students = {} as Record<StudentKey, Net>;
  const acc = { teacher: accuracy(t.net, d.test) } as Record<StudentKey | "teacher", number>;
  for (const k of STUDENT_KEYS) {
    const s = studentSetup(k, seed, d, t.net, T);
    s.tr.step(TOY.studentSteps);
    students[k] = s.net;
    acc[k] = accuracy(s.net, d.test);
  }
  return { teacher: t.net, students, acc, ...labelStats(d, t.net) };
}

/** How many of the 60 labels are wrong, and how many of those the teacher's arg-max fixes. */
export function labelStats(d: ToyData, teacher: Net) {
  const clean = d.labelled.clean;
  const yt = argmaxRows(logits(teacher, d.labelled.X, d.labelled.n), d.labelled.n);
  let wrong = 0, fixed = 0;
  for (let i = 0; i < d.labelled.n; i++) {
    if (d.labelled.y[i] !== clean[i]) {
      wrong++;
      if (yt[i] === clean[i]) fixed++;
    }
  }
  return { labelNoise: wrong, teacherFixes: fixed };
}

/** Class probabilities of a net on a regular grid over [-lim, lim]², row-major from the top-left. */
export function gridProbs(net: Net, cells: number, lim = 2.3): Float64Array {
  const n = cells * cells, X = new Float64Array(2 * n);
  for (let r = 0; r < cells; r++)
    for (let c = 0; c < cells; c++) {
      const i = r * cells + c;
      X[2 * i] = -lim + ((c + 0.5) / cells) * 2 * lim;
      X[2 * i + 1] = lim - ((r + 0.5) / cells) * 2 * lim;
    }
  return softRows(logits(net, X, n), n, 1);
}

// ---------------------------------------------------------------- KlFit: forward vs reverse KL

export const V = 60; // token ids 0..59
export const TEACHER_FLOOR = 1e-6; // added to every teacher entry before normalising, so reverse KL stays finite

export interface Mode { mu: number; sigma: number; w: number }
export const KL_PRESETS: Record<string, Mode[]> = {
  apart: [{ mu: 19, sigma: 2.5, w: 0.55 }, { mu: 40, sigma: 3, w: 0.45 }],
  close: [{ mu: 26, sigma: 3, w: 0.5 }, { mu: 34, sigma: 3, w: 0.5 }],
  three: [{ mu: 14, sigma: 2, w: 0.5 }, { mu: 30, sigma: 2, w: 0.3 }, { mu: 46, sigma: 2, w: 0.2 }],
};

/** A discretised Gaussian over ids 0..V-1, normalised to sum 1. */
export function discGauss(mu: number, sigma: number, n = V): number[] {
  const q = Array.from({ length: n }, (_, i) => Math.exp(-((i - mu) ** 2) / (2 * sigma * sigma)));
  const s = q.reduce((a, b) => a + b, 0);
  return q.map((v) => v / s);
}

/** The teacher: a mixture of discretised Gaussians plus a tiny floor, normalised. */
export function mixture(modes: readonly Mode[], n = V): number[] {
  const p = new Array(n).fill(TEACHER_FLOOR);
  for (const m of modes) discGauss(m.mu, m.sigma, n).forEach((v, i) => (p[i] += m.w * v));
  const s = p.reduce((a, b) => a + b, 0);
  return p.map((v) => v / s);
}

export const forwardKL = (p: readonly number[], q: readonly number[]) => kl(p, q); // KL(teacher ‖ student)
export const reverseKL = (p: readonly number[], q: readonly number[]) => kl(q, p); // KL(student ‖ teacher)

export const MU_GRID = Array.from({ length: 4 * (V - 1) + 1 }, (_, i) => i * 0.25); // 0 … V − 1
export const SIGMA_GRID = Array.from({ length: 246 }, (_, i) => 0.5 + i * 0.1); // 0.5 … 25

export interface Fit { mu: number; sigma: number; value: number }

/** Grid search over the Gaussian family for the smallest forward or reverse KL. */
export function fitKL(p: readonly number[], dir: "forward" | "reverse", mus: readonly number[] = MU_GRID, sigmas: readonly number[] = SIGMA_GRID): Fit {
  let best: Fit = { mu: 0, sigma: 1, value: Infinity };
  for (const mu of mus)
    for (const sigma of sigmas) {
      const q = discGauss(mu, sigma, p.length);
      const v = dir === "forward" ? forwardKL(p, q) : reverseKL(p, q);
      if (v < best.value) best = { mu, sigma, value: v };
    }
  return best;
}

/** Mean and standard deviation of a distribution over ids 0..n-1. */
export function moments(p: readonly number[]): { mean: number; std: number } {
  const mean = p.reduce((s, v, i) => s + v * i, 0);
  const vari = p.reduce((s, v, i) => s + v * (i - mean) ** 2, 0);
  return { mean, std: Math.sqrt(vari) };
}

/** Teacher mass the student puts in the "valley": ids where the teacher has less than `thr` probability. */
export function massWhereTeacherLow(p: readonly number[], q: readonly number[], thr = 0.005): number {
  return q.reduce((s, v, i) => (p[i] < thr ? s + v : s), 0);
}

/** Share of the teacher's mass that lies within ±2σ of the student's mean. */
export function teacherMassCovered(p: readonly number[], fit: Fit): number {
  return p.reduce((s, v, i) => (Math.abs(i - fit.mu) <= 2 * fit.sigma ? s + v : s), 0);
}
