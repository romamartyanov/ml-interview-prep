// Maths behind the classic-ml visualisations: a bias–variance playground (polynomial ridge fits on
// resampled training sets) and a decision-boundary lab (logistic regression, SVM via SMO, k-NN).
// Everything is deterministic: the same seed gives the same data.

// ---------------------------------------------------------------- random numbers

/** Seeded PRNG (mulberry32), uniform in [0, 1). Same seed → same numbers. */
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

/** Standard normal sample from a uniform PRNG (Box–Muller). */
export function randn(r: () => number): number {
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------------------------------------------------------- small linear algebra

/** Solve A x = b by Gaussian elimination with partial pivoting (A square, copied). */
export function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const piv = M[c][c];
    if (Math.abs(piv) < 1e-300) throw new Error("singular matrix");
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / piv;
      if (f !== 0) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

/** Least squares min ‖A x − b‖² by Householder QR (A is m × n with m ≥ n and full column rank). */
export function lstsq(A: number[][], b: number[]): number[] {
  const m = A.length, n = A[0].length;
  const R = A.map((r) => [...r]);
  const y = [...b];
  for (let k = 0; k < n; k++) {
    let norm = 0;
    for (let i = k; i < m; i++) norm += R[i][k] * R[i][k];
    norm = Math.sqrt(norm);
    if (norm === 0) continue;
    const alpha = R[k][k] > 0 ? -norm : norm;
    const v = new Array(m).fill(0);
    v[k] = R[k][k] - alpha;
    for (let i = k + 1; i < m; i++) v[i] = R[i][k];
    let vv = 0;
    for (let i = k; i < m; i++) vv += v[i] * v[i];
    if (vv === 0) continue;
    for (let j = k; j < n; j++) {
      let s = 0;
      for (let i = k; i < m; i++) s += v[i] * R[i][j];
      const f = (2 * s) / vv;
      for (let i = k; i < m; i++) R[i][j] -= f * v[i];
    }
    let s = 0;
    for (let i = k; i < m; i++) s += v[i] * y[i];
    const f = (2 * s) / vv;
    for (let i = k; i < m; i++) y[i] -= f * v[i];
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = y[r];
    for (let k = r + 1; k < n; k++) s -= R[r][k] * x[k];
    x[r] = s / R[r][r];
  }
  return x;
}

// ---------------------------------------------------------------- bias–variance playground

/** The true function the toy data comes from, on x ∈ [0, 1]. */
export const truth = (x: number) => Math.sin(2 * Math.PI * x);
/** Standard deviation of the label noise; the irreducible error is its square. */
export const NOISE_SD = 0.3;
export const N_TRAIN = 15;
export const N_SETS = 30;
export const MAX_DEGREE = 12;
/** Ridge strengths offered by the slider (index 0 = no penalty). */
export const LAMBDAS = [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10];

/**
 * Polynomial features of degree d. We use Legendre polynomials of t = 2x − 1: they span exactly the
 * same polynomials as 1, x, x², …, but the least-squares problem stays well conditioned at degree 12.
 */
export function polyFeatures(x: number, d: number): number[] {
  const t = 2 * x - 1;
  const p = [1];
  if (d >= 1) p.push(t);
  for (let k = 1; k < d; k++) p.push(((2 * k + 1) * t * p[k] - k * p[k - 1]) / (k + 1));
  return p;
}

/**
 * Ridge fit of a degree-d polynomial: minimise Σ (y − φ(x)·c)² + λ Σ_{k≥1} c_k².
 * The constant term c_0 is not penalised. Solved as one least-squares problem on the stacked
 * matrix [Φ; √λ·I without the first row], which is the same as (ΦᵀΦ + λD) c = Φᵀy.
 */
export function fitPoly(xs: number[], ys: number[], d: number, lam: number): number[] {
  const A = xs.map((x) => polyFeatures(x, d));
  const b = [...ys];
  if (lam > 0) {
    const s = Math.sqrt(lam);
    for (let k = 1; k <= d; k++) {
      const row = new Array(d + 1).fill(0);
      row[k] = s;
      A.push(row);
      b.push(0);
    }
  }
  return lstsq(A, b);
}

export function evalPoly(c: number[], x: number): number {
  const f = polyFeatures(x, c.length - 1);
  let s = 0;
  for (let k = 0; k < c.length; k++) s += c[k] * f[k];
  return s;
}

export type DataSet = { x: number[]; y: number[] };

/**
 * R training sets of n points each, y = truth(x) + Gaussian noise. x is spread over [0, 1]:
 * one random point in each of n equal slices, so no set leaves a big gap.
 */
export function makeSets(seed: number, R = N_SETS, n = N_TRAIN): DataSet[] {
  const r = rng(seed);
  return Array.from({ length: R }, () => {
    const x = Array.from({ length: n }, (_, i) => (i + r()) / n);
    const y = x.map((v) => truth(v) + NOISE_SD * randn(r));
    return { x, y };
  });
}

/** Evaluation grid for the expected test error: test inputs x are uniform on [0, 1]. */
export const GRID = Array.from({ length: 101 }, (_, i) => i / 100);

export type BV = {
  /** fits[s][g]: prediction of the model trained on set s at GRID[g] */
  fits: number[][];
  mean: number[];
  bias2: number;
  variance: number;
  noise: number;
  /** expected squared error on a fresh test point = bias² + variance + noise */
  test: number;
  /** mean squared error on the training points, averaged over the sets */
  train: number;
};

/**
 * Bias–variance decomposition over the training sets, averaged over x on GRID.
 * At each x: mean fit m(x) = average over sets; bias²(x) = (m(x) − f(x))²; variance(x) = average of (fit − m(x))².
 */
export function biasVariance(sets: DataSet[], d: number, lam: number, grid = GRID): BV {
  const coefs = sets.map((s) => fitPoly(s.x, s.y, d, lam));
  const fits = coefs.map((c) => grid.map((x) => evalPoly(c, x)));
  const R = sets.length, G = grid.length;
  const mean = grid.map((_, g) => fits.reduce((a, f) => a + f[g], 0) / R);
  let bias2 = 0, variance = 0;
  for (let g = 0; g < G; g++) {
    bias2 += (mean[g] - truth(grid[g])) ** 2;
    let v = 0;
    for (let s = 0; s < R; s++) v += (fits[s][g] - mean[g]) ** 2;
    variance += v / R;
  }
  bias2 /= G;
  variance /= G;
  let train = 0;
  sets.forEach((s, i) => {
    let e = 0;
    s.x.forEach((x, j) => (e += (evalPoly(coefs[i], x) - s.y[j]) ** 2));
    train += e / s.x.length;
  });
  train /= R;
  const noise = NOISE_SD * NOISE_SD;
  return { fits, mean, bias2, variance, noise, test: bias2 + variance + noise, train };
}

/** The same numbers for every degree 0…maxDegree at one λ (for the error-vs-degree chart). */
export function degreeCurve(sets: DataSet[], lam: number, maxDegree = MAX_DEGREE) {
  return Array.from({ length: maxDegree + 1 }, (_, d) => {
    const r = biasVariance(sets, d, lam);
    return { d, bias2: r.bias2, variance: r.variance, test: r.test, train: r.train };
  });
}

// ---------------------------------------------------------------- decision-boundary lab

export type Kind = "blobs" | "xor" | "circles";
/** A labelled 2D point; label 1 or 0. */
export type Pt = { x: number; y: number; c: 0 | 1 };

/** Toy 2D datasets, roughly inside [−1.8, 1.8]². Half the points in each class. */
export function makeDataset(kind: Kind, seed: number, n: number): Pt[] {
  const r = rng(seed);
  const pts: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const c = (i % 2) as 0 | 1;
    if (kind === "blobs") {
      const s = 0.45;
      pts.push({ x: (c ? 0.6 : -0.6) + s * randn(r), y: (c ? 0.35 : -0.35) + s * randn(r), c });
    } else if (kind === "xor") {
      // four clusters at (±0.7, ±0.7); class 1 where x and y have the same sign
      const sx = r() < 0.5 ? -1 : 1;
      const sy = c ? sx : -sx;
      pts.push({ x: 0.7 * sx + 0.3 * randn(r), y: 0.7 * sy + 0.3 * randn(r), c });
    } else {
      // class 1: inner disc (radius < 0.6); class 0: ring at radius ≈ 1.15
      const a = 2 * Math.PI * r();
      const rad = c ? 0.6 * Math.sqrt(r()) : 1.15 + 0.12 * randn(r);
      pts.push({ x: rad * Math.cos(a) + 0.08 * randn(r), y: rad * Math.sin(a) + 0.08 * randn(r), c });
    }
  }
  return pts;
}

/** Optional feature map for logistic regression: add x², y² and x·y (a linear model in these is quadratic in x, y). */
export function features(p: { x: number; y: number }, quad: boolean): number[] {
  return quad ? [p.x, p.y, p.x * p.x, p.y * p.y, p.x * p.y] : [p.x, p.y];
}

const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
export { sigmoid };

/**
 * Logistic regression by full-batch gradient descent on
 *   J(w, b) = mean log-loss + (λ/2)‖w‖²   (the bias b is not penalised).
 * The gradient is the famous (p − y)·x, averaged: ∇_w = Xᵀ(p − y)/n + λw, ∂_b = mean(p − y).
 */
export function fitLogReg(X: number[][], y: number[], lam = 1e-3, lr = 0.5, steps = 3000) {
  const n = X.length, d = X[0].length;
  const w = new Array(d).fill(0);
  let b = 0;
  for (let it = 0; it < steps; it++) {
    const gw = new Array(d).fill(0);
    let gb = 0;
    for (let i = 0; i < n; i++) {
      let z = b;
      for (let k = 0; k < d; k++) z += w[k] * X[i][k];
      const e = sigmoid(z) - y[i];
      for (let k = 0; k < d; k++) gw[k] += e * X[i][k];
      gb += e;
    }
    for (let k = 0; k < d; k++) w[k] -= lr * (gw[k] / n + lam * w[k]);
    b -= lr * (gb / n);
  }
  return { w, b };
}

/** The regularised mean log-loss J(w, b) used by fitLogReg (for tests and the stat row). */
export function logRegObjective(X: number[][], y: number[], w: number[], b: number, lam: number): number {
  let s = 0;
  for (let i = 0; i < X.length; i++) {
    let z = b;
    for (let k = 0; k < w.length; k++) z += w[k] * X[i][k];
    // stable −[y log σ(z) + (1 − y) log(1 − σ(z))] = max(z, 0) − z·y + log(1 + e^{−|z|})
    s += Math.max(z, 0) - z * y[i] + Math.log1p(Math.exp(-Math.abs(z)));
  }
  return s / X.length + (lam / 2) * w.reduce((a, v) => a + v * v, 0);
}

export type Kernel = { type: "linear" } | { type: "rbf"; gamma: number };

export function kernel(k: Kernel, a: number[], b: number[]): number {
  if (k.type === "linear") return a.reduce((s, v, i) => s + v * b[i], 0);
  let d2 = 0;
  for (let i = 0; i < a.length; i++) d2 += (a[i] - b[i]) ** 2;
  return Math.exp(-k.gamma * d2);
}

export type Svm = { alpha: number[]; b: number; X: number[][]; y: number[]; k: Kernel; iters: number };

/**
 * Soft-margin SVM: solve the dual
 *   min ½ Σ_ij α_i α_j y_i y_j K(x_i, x_j) − Σ α_i   s.t. 0 ≤ α_i ≤ C, Σ α_i y_i = 0
 * with SMO: each step picks the pair that violates the optimality conditions the most
 * ("maximal violating pair", as in LIBSVM) and solves the 2-variable problem exactly.
 * Labels y must be ±1. Stops when the violation gap is below eps.
 */
export function fitSvm(X: number[][], y: number[], C: number, k: Kernel, eps = 1e-3, maxIter = 100000): Svm {
  const n = X.length;
  const K = X.map((a) => X.map((b) => kernel(k, a, b)));
  const alpha = new Array(n).fill(0);
  const G = new Array(n).fill(-1); // gradient of the dual objective: (Qα)_t − 1, starts at −1
  let iters = 0;
  const up = (t: number) => (y[t] > 0 ? alpha[t] < C : alpha[t] > 0);
  const low = (t: number) => (y[t] > 0 ? alpha[t] > 0 : alpha[t] < C);
  for (; iters < maxIter; iters++) {
    let i = -1, j = -1, gmax = -Infinity, gmin = Infinity;
    for (let t = 0; t < n; t++) {
      const v = -y[t] * G[t];
      if (up(t) && v > gmax) { gmax = v; i = t; }
      if (low(t) && v < gmin) { gmin = v; j = t; }
    }
    if (i < 0 || j < 0 || gmax - gmin < eps) break;
    // move along d (d_i = y_i, d_j = −y_j); this keeps Σ α y fixed
    const a = Math.max(K[i][i] + K[j][j] - 2 * K[i][j], 1e-12);
    let step = (gmax - gmin) / a;
    step = Math.min(step, y[i] > 0 ? C - alpha[i] : alpha[i], y[j] > 0 ? alpha[j] : C - alpha[j]);
    const di = step * y[i], dj = -step * y[j];
    alpha[i] += di;
    alpha[j] += dj;
    for (let t = 0; t < n; t++) G[t] += y[t] * (y[i] * K[t][i] * di + y[j] * K[t][j] * dj);
  }
  // bias from the free support vectors (0 < α < C): there y_t f(x_t) = 1 exactly, so b = −y_t G_t
  let bs = 0, nf = 0, hi = -Infinity, lo = Infinity;
  for (let t = 0; t < n; t++) {
    const v = -y[t] * G[t];
    if (alpha[t] > 1e-9 && alpha[t] < C - 1e-9) { bs += v; nf++; }
    if (up(t)) hi = Math.max(hi, v);
    if (low(t)) lo = Math.min(lo, v);
  }
  const b = nf > 0 ? bs / nf : (hi + lo) / 2;
  return { alpha, b, X, y, k, iters };
}

/** SVM score f(x) = Σ α_i y_i K(x_i, x) + b. Its sign is the class; it is not a probability. */
export function svmScore(m: Svm, x: number[]): number {
  let s = m.b;
  for (let i = 0; i < m.X.length; i++) if (m.alpha[i] > 1e-9) s += m.alpha[i] * m.y[i] * kernel(m.k, m.X[i], x);
  return s;
}

/** Indices of the support vectors (α > 0). */
export const supportVectors = (m: Svm) => m.alpha.flatMap((a, i) => (a > 1e-9 ? [i] : []));

/** Primal objective ½‖w‖² + C Σ hinge for a linear SVM (w = Σ α y x), and the dual objective. Equal at the optimum. */
export function svmObjectives(m: Svm, C: number) {
  const d = m.X[0].length;
  const w = new Array(d).fill(0);
  m.alpha.forEach((a, i) => { for (let k = 0; k < d; k++) w[k] += a * m.y[i] * m.X[i][k]; });
  let hinge = 0;
  m.X.forEach((x, i) => (hinge += Math.max(0, 1 - m.y[i] * svmScore(m, x))));
  const primal = 0.5 * w.reduce((s, v) => s + v * v, 0) + C * hinge;
  let q = 0;
  for (let i = 0; i < m.X.length; i++) for (let j = 0; j < m.X.length; j++) q += m.alpha[i] * m.alpha[j] * m.y[i] * m.y[j] * kernel(m.k, m.X[i], m.X[j]);
  const dual = m.alpha.reduce((s, a) => s + a, 0) - 0.5 * q;
  return { primal, dual, w };
}

/** k-NN: share of class-1 points among the k nearest training points (Euclidean distance). */
export function knnShare(train: Pt[], k: number, x: number, y: number): number {
  const d = train.map((p, i) => ({ d: (p.x - x) ** 2 + (p.y - y) ** 2, i }));
  d.sort((a, b) => a.d - b.d || a.i - b.i);
  let s = 0;
  for (let i = 0; i < k; i++) s += train[d[i].i].c;
  return s / k;
}

// ---------------------------------------------------------------- contour lines

export type Seg = [number, number, number, number];

/**
 * Marching squares: line segments where a function sampled on a regular grid crosses `level`.
 * v[j][i] is the value at (xs[i], ys[j]). Linear interpolation along cell edges.
 */
export function contour(v: number[][], xs: number[], ys: number[], level = 0): Seg[] {
  const out: Seg[] = [];
  const lerp = (a: number, b: number, fa: number, fb: number) => a + ((level - fa) / (fb - fa)) * (b - a);
  for (let j = 0; j + 1 < ys.length; j++) {
    for (let i = 0; i + 1 < xs.length; i++) {
      const f = [v[j][i], v[j][i + 1], v[j + 1][i + 1], v[j + 1][i]]; // corners: bl, br, tr, tl
      const P = [[xs[i], ys[j]], [xs[i + 1], ys[j]], [xs[i + 1], ys[j + 1]], [xs[i], ys[j + 1]]];
      const pts: [number, number][] = [];
      for (let e = 0; e < 4; e++) {
        const a = e, b = (e + 1) % 4;
        const above = f[a] >= level, bAbove = f[b] >= level;
        if (above !== bAbove) pts.push([lerp(P[a][0], P[b][0], f[a], f[b]), lerp(P[a][1], P[b][1], f[a], f[b])]);
      }
      if (pts.length === 2) out.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
      else if (pts.length === 4) {
        // saddle: the cell centre decides which pair of opposite corners is connected.
        // pts[e] lies on edge e: 0 bottom, 1 right, 2 top, 3 left.
        const centre = (f[0] + f[1] + f[2] + f[3]) / 4 >= level;
        const bl = f[0] >= level;
        if (centre === bl) out.push([...pts[0], ...pts[1]] as Seg, [...pts[2], ...pts[3]] as Seg); // cut off br and tl
        else out.push([...pts[3], ...pts[0]] as Seg, [...pts[1], ...pts[2]] as Seg); // cut off bl and tr
      }
    }
  }
  return out;
}

/** Accuracy of a 0/1 classifier given as a score function and a threshold. */
export function accuracy(pts: Pt[], score: (p: Pt) => number, thr: number): number {
  let ok = 0;
  for (const p of pts) if ((score(p) >= thr ? 1 : 0) === p.c) ok++;
  return ok / pts.length;
}
