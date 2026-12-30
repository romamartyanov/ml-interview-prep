// Maths behind the gradient-boosting visualisations:
//  1. a tree split explorer (CART classification tree on 2D toy data, Gini or entropy),
//  2. a gradient-boosting step-through on 1D toy data (squared error, or log-loss with y − p).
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

export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

// ================================================================ 1. classification tree

export type Crit = "gini" | "entropy";
export type Pt = { x: number; y: number; c: 0 | 1 };

/** Impurity of a node with n0 points of class 0 and n1 of class 1. Gini = 1 − Σp²; entropy = −Σ p log₂ p. */
export function impurity(n0: number, n1: number, crit: Crit): number {
  const n = n0 + n1;
  if (n === 0) return 0;
  const p0 = n0 / n, p1 = n1 / n;
  if (crit === "gini") return 1 - p0 * p0 - p1 * p1;
  const h = (p: number) => (p > 0 ? -p * Math.log2(p) : 0);
  return h(p0) + h(p1);
}

export type Split = { feature: 0 | 1; thr: number; gain: number };

/**
 * Best axis-aligned split by impurity decrease: parent impurity − weighted child impurity.
 * Candidate thresholds are midpoints between consecutive distinct values; a point goes left when value ≤ thr.
 * Ties keep the first one found (feature 0 before 1, smaller threshold first). Returns null if no split has gain > 0.
 */
export function bestSplit(points: Pt[], crit: Crit, minLeaf = 1): Split | null {
  const n = points.length;
  const n1 = points.reduce((s, p) => s + p.c, 0);
  const parent = impurity(n - n1, n1, crit);
  let best: Split | null = null;
  for (const feature of [0, 1] as const) {
    const key = (p: Pt) => (feature === 0 ? p.x : p.y);
    const s = [...points].sort((a, b) => key(a) - key(b));
    let l1 = 0;
    for (let i = 0; i < n - 1; i++) {
      l1 += s[i].c;
      const a = key(s[i]), b = key(s[i + 1]);
      if (a === b) continue;
      const nl = i + 1, nr = n - nl;
      if (nl < minLeaf || nr < minLeaf) continue;
      const child = (nl / n) * impurity(nl - l1, l1, crit) + (nr / n) * impurity(nr - (n1 - l1), n1 - l1, crit);
      const gain = parent - child;
      if (gain > 1e-12 && (!best || gain > best.gain + 1e-12)) best = { feature, thr: (a + b) / 2, gain };
    }
  }
  return best;
}

export type Box = [number, number, number, number]; // x0, x1, y0, y1
export type TNode = {
  id: string; // "" root, then "L"/"R" path
  depth: number;
  n0: number;
  n1: number;
  imp: number;
  pred: 0 | 1;
  box: Box;
  split?: Split;
  left?: TNode;
  right?: TNode;
};

/** Grow a CART tree greedily to maxDepth. A pure node, or one with no positive-gain split, becomes a leaf. */
export function growTree(points: Pt[], maxDepth: number, crit: Crit, minLeaf = 1, box: Box = [0, 1, 0, 1], depth = 0, id = ""): TNode {
  const n1 = points.reduce((s, p) => s + p.c, 0), n0 = points.length - n1;
  const node: TNode = { id, depth, n0, n1, imp: impurity(n0, n1, crit), pred: n1 > n0 ? 1 : 0, box };
  if (depth >= maxDepth || n0 === 0 || n1 === 0) return node;
  const sp = bestSplit(points, crit, minLeaf);
  if (!sp) return node;
  const v = (p: Pt) => (sp.feature === 0 ? p.x : p.y);
  const L = points.filter((p) => v(p) <= sp.thr), R = points.filter((p) => v(p) > sp.thr);
  const [x0, x1, y0, y1] = box;
  const bl: Box = sp.feature === 0 ? [x0, sp.thr, y0, y1] : [x0, x1, y0, sp.thr];
  const br: Box = sp.feature === 0 ? [sp.thr, x1, y0, y1] : [x0, x1, sp.thr, y1];
  node.split = sp;
  node.left = growTree(L, maxDepth, crit, minLeaf, bl, depth + 1, id + "L");
  node.right = growTree(R, maxDepth, crit, minLeaf, br, depth + 1, id + "R");
  return node;
}

export function predictTree(node: TNode, x: number, y: number): 0 | 1 {
  let t = node;
  while (t.split) t = (t.split.feature === 0 ? x : y) <= t.split.thr ? t.left! : t.right!;
  return t.pred;
}

export function allNodes(node: TNode): TNode[] {
  return [node, ...(node.left ? allNodes(node.left) : []), ...(node.right ? allNodes(node.right) : [])];
}
export const leaves = (node: TNode) => allNodes(node).filter((t) => !t.split);

export function treeAccuracy(node: TNode, pts: Pt[]): number {
  return pts.reduce((s, p) => s + (predictTree(node, p.x, p.y) === p.c ? 1 : 0), 0) / pts.length;
}

/** Probability of class 1 under the true rule: a wavy boundary, with 10% label noise. */
export function trueP1(x: number, y: number): number {
  return y > 0.22 + 0.5 * x + 0.12 * Math.sin(3 * Math.PI * x) ? 0.9 : 0.1;
}

export const CLS_TRAIN = 120, CLS_TEST = 1000, CLS_SEED = 4, MAX_TREE_DEPTH = 10;

/** n points uniform in the unit square, labels drawn from trueP1. */
export function makeClsData(seed: number, n: number): Pt[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => {
    const x = r(), y = r();
    return { x, y, c: r() < trueP1(x, y) ? 1 : 0 } as Pt;
  });
}

/** Train and test accuracy for every max depth 0…maxDepth. */
export function depthCurve(train: Pt[], test: Pt[], crit: Crit, maxDepth = MAX_TREE_DEPTH) {
  return Array.from({ length: maxDepth + 1 }, (_, d) => {
    const t = growTree(train, d, crit);
    return { d, train: treeAccuracy(t, train), test: treeAccuracy(t, test), leaves: leaves(t).length };
  });
}

// ================================================================ 2. gradient boosting in 1D

/** A regression tree on one feature: leaves hold a constant value. */
export type RNode = { value: number; thr?: number; left?: RNode; right?: RNode; n: number };

const sse = (s: number, s2: number, n: number) => (n === 0 ? 0 : s2 - (s * s) / n);

/**
 * Best threshold on one feature for squared error. Gain = SSE(parent) − SSE(left) − SSE(right).
 * Midpoints between consecutive distinct x; left means x ≤ thr; first (smallest) threshold wins ties.
 */
export function bestSplit1D(xs: number[], rs: number[], minLeaf = 1): { thr: number; gain: number } | null {
  const idx = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const n = idx.length;
  let S = 0, S2 = 0;
  for (const i of idx) { S += rs[i]; S2 += rs[i] * rs[i]; }
  const parent = sse(S, S2, n);
  let best: { thr: number; gain: number } | null = null;
  let ls = 0, ls2 = 0;
  for (let k = 0; k < n - 1; k++) {
    const i = idx[k];
    ls += rs[i]; ls2 += rs[i] * rs[i];
    const a = xs[i], b = xs[idx[k + 1]];
    if (a === b) continue;
    const nl = k + 1, nr = n - nl;
    if (nl < minLeaf || nr < minLeaf) continue;
    const gain = parent - sse(ls, ls2, nl) - sse(S - ls, S2 - ls2, nr);
    if (!best || gain > best.gain + 1e-12) best = { thr: (a + b) / 2, gain };
  }
  return best;
}

/** Fit a regression tree of the given depth to targets rs (leaf value = mean of the targets in the leaf). */
export function fitRegTree(xs: number[], rs: number[], depth: number, minLeaf = 1): RNode {
  const n = xs.length;
  const value = n ? rs.reduce((a, b) => a + b, 0) / n : 0;
  const node: RNode = { value, n };
  if (depth <= 0 || n < 2) return node;
  const sp = bestSplit1D(xs, rs, minLeaf);
  if (!sp || sp.gain <= 1e-12) return node;
  const L = xs.map((_, i) => i).filter((i) => xs[i] <= sp.thr), R = xs.map((_, i) => i).filter((i) => xs[i] > sp.thr);
  node.thr = sp.thr;
  node.left = fitRegTree(L.map((i) => xs[i]), L.map((i) => rs[i]), depth - 1, minLeaf);
  node.right = fitRegTree(R.map((i) => xs[i]), R.map((i) => rs[i]), depth - 1, minLeaf);
  return node;
}

export function predictReg(t: RNode, x: number): number {
  while (t.thr !== undefined) t = x <= t.thr ? t.left! : t.right!;
  return t.value;
}

/** Leaves of a 1D tree in x order. */
export function regLeaves(t: RNode): RNode[] {
  return t.thr === undefined ? [t] : [...regLeaves(t.left!), ...regLeaves(t.right!)];
}

/**
 * Replace every leaf value with one Newton step for log-loss: Σ(y − p) / (Σ p(1 − p) + λ) over the leaf's points.
 * λ = 0 is the plain Newton step; λ > 0 is the L2 penalty on leaf values used by XGBoost (default 1).
 * (The tree's shape was found by fitting the pseudo-residuals y − p with squared error.)
 */
export function newtonLeaves(t: RNode, xs: number[], g: number[], h: number[], lambda = 0): RNode {
  if (t.thr === undefined) {
    let G = 0, H = 0;
    xs.forEach((_, i) => { G += g[i]; H += h[i]; });
    return { ...t, value: H + lambda > 0 ? G / (H + lambda) : 0 };
  }
  const L = xs.map((_, i) => i).filter((i) => xs[i] <= t.thr!), R = xs.map((_, i) => i).filter((i) => xs[i] > t.thr!);
  return {
    ...t,
    left: newtonLeaves(t.left!, L.map((i) => xs[i]), L.map((i) => g[i]), L.map((i) => h[i]), lambda),
    right: newtonLeaves(t.right!, R.map((i) => xs[i]), R.map((i) => g[i]), R.map((i) => h[i]), lambda),
  };
}

export type Mode = "reg" | "cls";

export type BoostRun = {
  mode: Mode;
  f0: number; // starting constant: mean(y), or log-odds of the base rate
  /** trees[m] is tree m + 1 as it is added (leaf values already final, before the learning rate). */
  trees: RNode[];
  /** fitTrees[m]: the same tree with leaf values = mean of the (pseudo-)residuals, i.e. what it fitted. */
  fitTrees: RNode[];
  lr: number;
};

/**
 * Gradient boosting on 1D data.
 *  reg: squared error ½(y − F)²; pseudo-residual = y − F; leaf value = mean residual.
 *  cls: log-loss on logit F, p = σ(F); pseudo-residual = y − p; leaf value = Newton step Σ(y − p)/(Σ p(1 − p) + λ).
 */
export function boost(xs: number[], ys: number[], nTrees: number, lr: number, depth: number, mode: Mode, minLeaf = 1, lambda = CLS_LAMBDA): BoostRun {
  const n = xs.length;
  const ybar = ys.reduce((a, b) => a + b, 0) / n;
  const f0 = mode === "reg" ? ybar : Math.log(ybar / (1 - ybar));
  const F = new Array(n).fill(f0);
  const trees: RNode[] = [], fitTrees: RNode[] = [];
  for (let m = 0; m < nTrees; m++) {
    const r = residuals(ys, F, mode);
    const fit = fitRegTree(xs, r, depth, minLeaf);
    const t = mode === "reg" ? fit : newtonLeaves(fit, xs, r, F.map((f) => { const p = sigmoid(f); return p * (1 - p); }), lambda);
    fitTrees.push(fit);
    trees.push(t);
    for (let i = 0; i < n; i++) F[i] += lr * predictReg(t, xs[i]);
  }
  return { mode, f0, trees, fitTrees, lr };
}

/** Raw score F_m(x) after the first m trees (logit in cls mode). */
export function scoreAt(run: BoostRun, m: number, x: number): number {
  let f = run.f0;
  for (let k = 0; k < m; k++) f += run.lr * predictReg(run.trees[k], x);
  return f;
}

/** Pseudo-residuals: the negative gradient of the loss with respect to F. */
export function residuals(ys: number[], F: number[], mode: Mode): number[] {
  return ys.map((y, i) => (mode === "reg" ? y - F[i] : y - sigmoid(F[i])));
}

export function mse(ys: number[], preds: number[]): number {
  return ys.reduce((s, y, i) => s + (y - preds[i]) ** 2, 0) / ys.length;
}

/** Mean log-loss from logits, computed stably. */
export function logLoss(ys: number[], logits: number[]): number {
  return ys.reduce((s, y, i) => {
    const z = logits[i];
    return s + Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z)));
  }, 0) / ys.length;
}

/** Train and test loss after m = 0…M trees (MSE for reg, log-loss for cls). */
export function lossCurve(run: BoostRun, tr: { x: number[]; y: number[] }, te: { x: number[]; y: number[] }) {
  const Ftr = tr.x.map(() => run.f0), Fte = te.x.map(() => run.f0);
  const loss = run.mode === "reg" ? mse : logLoss;
  const out = [{ m: 0, train: loss(tr.y, Ftr), test: loss(te.y, Fte) }];
  run.trees.forEach((t, k) => {
    tr.x.forEach((x, i) => { Ftr[i] += run.lr * predictReg(t, x); });
    te.x.forEach((x, i) => { Fte[i] += run.lr * predictReg(t, x); });
    out.push({ m: k + 1, train: loss(tr.y, Ftr), test: loss(te.y, Fte) });
  });
  return out;
}

// ---------------------------------------------------------------- toy data for the stepper

export const REG_TRAIN = 40, REG_TEST = 400, REG_NOISE = 0.3, REG_SEED = 3;
export const CLS1_TRAIN = 60, CLS1_TEST = 600, CLS1_SEED = 5;
export const MAX_TREES = 200;
/** L2 penalty on leaf values in classification mode (XGBoost's default λ = 1); without it, pure leaves get huge steps. */
export const CLS_LAMBDA = 1;
export const LRS = [0.05, 0.1, 0.3, 0.5, 1];
export const DEPTHS = [1, 2, 3];

export const regTruth = (x: number) => Math.sin(2 * Math.PI * x) + 0.5 * x;
export const clsTruth = (x: number) => sigmoid(4 * Math.sin(2 * Math.PI * x));

/** 1D data: x uniform in [0, 1] (sorted); regression y = truth + N(0, σ²); classification y ~ Bernoulli(clsTruth). */
export function make1D(mode: Mode, seed: number, n: number): { x: number[]; y: number[] } {
  const r = rng(seed);
  const x = Array.from({ length: n }, () => r()).sort((a, b) => a - b);
  const y = x.map((v) => (mode === "reg" ? regTruth(v) + REG_NOISE * randn(r) : r() < clsTruth(v) ? 1 : 0));
  return { x, y };
}
