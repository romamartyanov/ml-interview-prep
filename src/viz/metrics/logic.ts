// Pure maths behind the metrics visualisations (ThresholdLab, CalibrationLab, RankingMetrics).

// ---------------------------------------------------------------- threshold lab
// Binormal toy model: negative scores ~ N(0, 1), positive scores ~ N(d, 1).

/** Standard normal CDF via erf (Abramowitz–Stegun 7.1.26, abs. error < 1.5e-7). */
export function phi(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return x >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

export const normPdf = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);

export interface OpPoint {
  tpr: number; fpr: number; precision: number; recall: number; specificity: number; f1: number; accuracy: number;
}

/** Population-level metrics at threshold t (score ≥ t means "positive"), separation d, prevalence prev. */
export function operatingPoint(t: number, d: number, prev: number): OpPoint {
  const tpr = 1 - phi(t - d);
  const fpr = 1 - phi(t);
  const tp = prev * tpr, fp = (1 - prev) * fpr, fn = prev * (1 - tpr), tn = (1 - prev) * (1 - fpr);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const f1 = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : 0;
  return { tpr, fpr, precision, recall: tpr, specificity: 1 - fpr, f1, accuracy: tp + tn };
}

/** Expected counts on n examples, rounded; each class adds up exactly. */
export function expectedCounts(t: number, d: number, prev: number, n: number) {
  const pos = Math.round(prev * n), neg = n - pos;
  const tp = Math.round(pos * (1 - phi(t - d)));
  const fp = Math.round(neg * (1 - phi(t)));
  return { tp, fn: pos - tp, fp, tn: neg - fp };
}

/** ROC-AUC of the binormal model: P(positive score > negative score) = Φ(d / √2). */
export const binormalAuc = (d: number) => phi(d / Math.SQRT2);

/** Thresholds from high to low, so recall and FPR grow along the list. */
export function thresholds(d: number, steps = 240): number[] {
  const hi = Math.max(d, 0) + 7, lo = Math.min(d, 0) - 7;
  return Array.from({ length: steps + 1 }, (_, i) => hi - ((hi - lo) * i) / steps);
}

export function rocCurve(d: number, steps = 240): [number, number][] {
  return thresholds(d, steps).map((t) => {
    const o = operatingPoint(t, d, 0.5);
    return [o.fpr, o.tpr];
  });
}

export function prCurve(d: number, prev: number, steps = 240): [number, number][] {
  return thresholds(d, steps).map((t) => {
    const o = operatingPoint(t, d, prev);
    return [o.recall, o.precision];
  });
}

/** Trapezoid area under a curve given as [x, y] points with growing x. */
export function trapezoid(pts: [number, number][]): number {
  let s = 0;
  for (let i = 1; i < pts.length; i++) s += (pts[i][0] - pts[i - 1][0]) * (pts[i][1] + pts[i - 1][1]) / 2;
  return s;
}

/** Step-wise average precision Σ (R_n − R_{n−1}) · P_n over a fine threshold grid. */
export function stepAp(pts: [number, number][]): number {
  let s = 0;
  for (let i = 1; i < pts.length; i++) s += (pts[i][0] - pts[i - 1][0]) * pts[i][1];
  return s;
}

// ---------------------------------------------------------------- calibration lab

/** Small seeded PRNG (mulberry32), so the demo data is the same on every load. */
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

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export interface ScoredSet { logit: number[]; y: number[] }

/** Overconfidence factor of the demo model: its logits are this many times too large. */
export const OVERCONF = 2.5;

/**
 * True log-odds z ~ N(mu, sigma²); the label is drawn with P(y = 1) = sigmoid(z).
 * The model reports logit = OVERCONF · z, so it ranks perfectly well but is overconfident.
 */
export function makeSet(seed: number, n: number, mu = -0.4, sigma = 1.4): ScoredSet {
  const r = rng(seed);
  const logit: number[] = [], y: number[] = [];
  for (let i = 0; i < n; i++) {
    const u1 = Math.max(r(), 1e-12), u2 = r();
    const z = mu + sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    y.push(r() < sigmoid(z) ? 1 : 0);
    logit.push(OVERCONF * z);
  }
  return { logit, y };
}

export const withTemperature = (logit: number[], T: number) => logit.map((s) => sigmoid(s / T));

export interface Bin { lo: number; hi: number; count: number; meanP: number; fracPos: number }

/** Equal-width bins on [0, 1]; p = 1 goes into the last bin. ECE = Σ (n_b / N) · |fracPos_b − meanP_b|. */
export function reliability(y: number[], p: number[], nBins: number): { ece: number; bins: Bin[] } {
  const cnt = new Array(nBins).fill(0), sp = new Array(nBins).fill(0), sy = new Array(nBins).fill(0);
  p.forEach((v, i) => {
    const b = Math.min(Math.floor(v * nBins), nBins - 1);
    cnt[b]++; sp[b] += v; sy[b] += y[i];
  });
  let ece = 0;
  const bins: Bin[] = cnt.map((c, b) => {
    const meanP = c ? sp[b] / c : 0, fracPos = c ? sy[b] / c : 0;
    ece += (c / p.length) * Math.abs(fracPos - meanP);
    return { lo: b / nBins, hi: (b + 1) / nBins, count: c, meanP, fracPos };
  });
  return { ece, bins };
}

export const brier = (y: number[], p: number[]) => p.reduce((s, v, i) => s + (v - y[i]) ** 2, 0) / p.length;

export function logLoss(y: number[], p: number[]): number {
  const eps = 1e-12;
  return -p.reduce((s, v, i) => {
    const q = Math.min(1 - eps, Math.max(eps, v));
    return s + (y[i] ? Math.log(q) : Math.log(1 - q));
  }, 0) / p.length;
}

export const accuracyAt = (y: number[], p: number[], thr = 0.5) => p.reduce((s, v, i) => s + ((v >= thr ? 1 : 0) === y[i] ? 1 : 0), 0) / p.length;

/** Rank-based ROC-AUC (Mann–Whitney): average ranks for ties, so tied pairs count one half. */
export function rocAuc(y: number[], score: number[]): number {
  const idx = score.map((_, i) => i).sort((a, b) => score[a] - score[b]);
  const rank = new Array(score.length).fill(0);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && score[idx[j + 1]] === score[idx[i]]) j++;
    for (let k = i; k <= j; k++) rank[idx[k]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  const nPos = y.reduce((s, v) => s + v, 0), nNeg = y.length - nPos;
  if (!nPos || !nNeg) return NaN;
  const sumPos = rank.reduce((s, r, i) => s + (y[i] ? r : 0), 0);
  return (sumPos - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

/** Temperature that minimises log loss on (logit, y). NLL is convex in β = 1/T, so golden-section search on β works. */
export function fitTemperature(logit: number[], y: number[]): number {
  const nll = (beta: number) => logLoss(y, logit.map((s) => sigmoid(s * beta)));
  let a = 0.02, b = 5;
  const g = (Math.sqrt(5) - 1) / 2;
  let c = b - g * (b - a), d = a + g * (b - a), fc = nll(c), fd = nll(d);
  for (let i = 0; i < 80; i++) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = nll(c); }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = nll(d); }
  }
  return 1 / ((a + b) / 2);
}

// ---------------------------------------------------------------- ranking metrics
// rels = graded relevance (0–3) in ranked order. Binary metrics treat any grade ≥ 1 as relevant.

export const gain = (r: number) => 2 ** r - 1;
export const discount = (i: number) => 1 / Math.log2(i + 2); // i is 0-based, so rank 1 → 1/log2(2) = 1

export function dcgAtK(rels: number[], k: number): number {
  return rels.slice(0, k).reduce((s, r, i) => s + gain(r) * discount(i), 0);
}

export const idealOrder = (rels: number[]) => [...rels].sort((a, b) => b - a);

export function ndcgAtK(rels: number[], k: number): number {
  const ideal = dcgAtK(idealOrder(rels), k);
  return ideal > 0 ? dcgAtK(rels, k) / ideal : 0;
}

const hits = (rels: number[], k: number) => rels.slice(0, k).filter((r) => r > 0).length;
export const precisionAtK = (rels: number[], k: number) => hits(rels, k) / k;

export function recallAtK(rels: number[], k: number): number {
  const total = rels.filter((r) => r > 0).length;
  return total ? hits(rels, k) / total : 0;
}

export function reciprocalRank(rels: number[]): number {
  const i = rels.findIndex((r) => r > 0);
  return i < 0 ? 0 : 1 / (i + 1);
}

/** AP of one ranked list: the mean of P@rank over the ranks that hold a relevant item. */
export function averagePrecision(rels: number[]): number {
  let found = 0, s = 0;
  rels.forEach((r, i) => { if (r > 0) { found++; s += found / (i + 1); } });
  return found ? s / found : 0;
}

/** The demo list: 10 results with graded relevance. */
export const DEMO_RELS = [1, 3, 0, 2, 0, 0, 3, 1, 0, 2];
