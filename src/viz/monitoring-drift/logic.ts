// Maths behind the monitoring-drift visualisations (DriftMonitorLab, AbTestLab). Pure and deterministic (seeded PRNG).
//
// 1. Drift statistics: PSI on reference-quantile bins, the two-sample KS statistic and its asymptotic p-value.
// 2. A toy 84-day stream of one input feature with a weekly pattern and four scenarios (seasonal only, gradual covariate
//    drift, an upstream bug, pure concept drift), a threshold model, labels that arrive k days late, and daily monitors.
// 3. A/B test planning: sample size for proportions and means, CUPED shrinkage, days of traffic, the SRM chi-square test,
//    and a seeded simulation of many A/A tests that compares a fixed horizon with daily peeking.

// ---------------------------------------------------------------- random numbers and the normal distribution

/** mulberry32: small, fast, seeded PRNG returning floats in [0, 1). */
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
/** Standard normal draws from a uniform source (Box–Muller, both values used). */
export function normals(u: () => number) {
  let spare: number | null = null;
  return () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const u1 = u() || 1e-12, u2 = u();
    const r = Math.sqrt(-2 * Math.log(u1));
    spare = r * Math.sin(2 * Math.PI * u2);
    return r * Math.cos(2 * Math.PI * u2);
  };
}

/** Complementary error function (Numerical Recipes erfcc, relative error < 1.2e-7). */
export function erfc(x: number): number {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
export const normCdf = (x: number) => 0.5 * erfc(-x / Math.SQRT2);

/** Inverse of the standard normal CDF (Acklam's rational approximation plus one Halley step; error ~1e-9). */
export function normInv(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  let x: number;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - pl) {
    const q = p - 0.5, r = q * q;
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  const e = normCdf(x) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
  return x - u / (1 + (x * u) / 2);
}

// ---------------------------------------------------------------- drift statistics

const sortNum = (a: ArrayLike<number>) => Float64Array.from(a as ArrayLike<number>).sort();

/** Quantile of sorted data with linear interpolation between neighbours (numpy's default method). */
export function quantile(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length;
  if (n === 0) return NaN;
  const h = (n - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

/** Inner bin edges from the reference: quantiles at 1/B … (B−1)/B, duplicates merged (ties make fewer bins). */
export function quantileEdges(refSorted: ArrayLike<number>, bins: number): number[] {
  const out: number[] = [];
  for (let i = 1; i < bins; i++) {
    const e = quantile(refSorted, i / bins);
    if (out.length === 0 || e > out[out.length - 1]) out.push(e);
  }
  return out;
}

/** Number of sorted values strictly below x (binary search). */
function countBelow(sorted: ArrayLike<number>, x: number): number {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < x) lo = m + 1; else hi = m; }
  return lo;
}
/** Number of sorted values ≤ x. */
function countAtMost(sorted: ArrayLike<number>, x: number): number {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] <= x) lo = m + 1; else hi = m; }
  return lo;
}

/**
 * Shares of sorted values in the bins (−∞, e1), [e1, e2), …, [e_last, ∞): left-closed, open-ended outer bins,
 * the same convention as numpy's searchsorted(edges, x, side="right").
 */
export function binShares(sorted: ArrayLike<number>, edges: number[]): number[] {
  const n = sorted.length;
  const counts: number[] = [];
  let prev = 0;
  for (const e of edges) { const c = countBelow(sorted, e); counts.push(c - prev); prev = c; }
  counts.push(n - prev);
  return counts.map((c) => c / n);
}

/** PSI of two share vectors: Σ (cur − ref) · ln(cur / ref), every share floored at eps (no renormalising). */
export function psiShares(ref: number[], cur: number[], eps = 1e-4): number {
  let s = 0;
  for (let i = 0; i < ref.length; i++) {
    const r = Math.max(ref[i], eps), c = Math.max(cur[i], eps);
    s += (c - r) * Math.log(c / r);
  }
  return s;
}

/** PSI of two samples on `bins` quantile bins of the reference. Inputs must be sorted ascending. */
export function psi(refSorted: ArrayLike<number>, curSorted: ArrayLike<number>, bins: number, eps = 1e-4): number {
  const edges = quantileEdges(refSorted, bins);
  return psiShares(binShares(refSorted, edges), binShares(curSorted, edges), eps);
}

/** Rough PSI of pure sampling noise when nothing changed: (B − 1)(1/n + 1/m). A rescaled PSI is asymptotically χ²(B − 1). */
export const psiNoise = (bins: number, n: number, m: number) => (bins - 1) * (1 / n + 1 / m);

/** Two-sample KS statistic D = max |F_a − F_b| over all observed values (both inputs sorted ascending). */
export function ksStat(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length, m = b.length;
  let i = 0, j = 0, d = 0;
  while (i < n && j < m) {
    const x = Math.min(a[i], b[j]);
    while (i < n && a[i] <= x) i++;
    while (j < m && b[j] <= x) j++;
    d = Math.max(d, Math.abs(i / n - j / m));
  }
  return d;
}

/**
 * Asymptotic two-sided KS p-value: Kolmogorov limit survival function at D·√(nm/(n+m)), i.e. scipy.stats.kstwobign.sf.
 * (scipy's ks_2samp(method="asymp") is slightly different: kstwo.sf(D, round(nm/(n+m))); on this lab's streams the
 * p-values differ by < 0.01 and no alert day changes.)
 */
export function ksPValue(d: number, n: number, m: number): number {
  const t = d * Math.sqrt((n * m) / (n + m));
  if (t < 0.2) return 1;
  let s = 0;
  for (let k = 1; k <= 100; k++) {
    const term = Math.exp(-2 * k * k * t * t);
    s += (k % 2 ? 1 : -1) * term;
    if (term < 1e-16) break;
  }
  return Math.min(1, Math.max(0, 2 * s));
}

/** D at which the asymptotic KS test reaches p = alpha (bisection on ksPValue). */
export function ksCritical(alpha: number, n: number, m: number): number {
  let lo = 0, hi = 1;
  for (let k = 0; k < 60; k++) { const mid = (lo + hi) / 2; if (ksPValue(mid, n, m) > alpha) lo = mid; else hi = mid; }
  return hi;
}

// ---------------------------------------------------------------- the toy stream

export type Scenario = "seasonal" | "covariate" | "bug" | "concept";
export const SCENARIOS: Scenario[] = ["seasonal", "covariate", "bug", "concept"];

export const STREAM = {
  /** days in the stream; day 1 is a Monday */
  days: 84,
  /** rows per day */
  perDay: 1000,
  /** days 1..refDays are the reference window (four full weeks) */
  refDays: 28,
  /** weekend days (Saturday, Sunday) have a higher mean of the feature */
  weekendShift: 0.6,
  /** gradual covariate drift and concept drift start on this day */
  driftDay: 43,
  /** covariate drift: the mean rises linearly to this value on the last day */
  driftTo: 1.0,
  /** concept drift: the true decision boundary moves from 0 to this value, reached on conceptFullDay */
  conceptTo: 1.0,
  conceptFullDay: 70,
  /** upstream bug: from this day a share of rows get a constant default value */
  bugDay: 57,
  bugShare: 0.3,
  bugValue: 1.5,
  /** slope of the true P(y = 1 | x) = σ(k · (x − boundary)) */
  slope: 3,
  /** accuracy alert: rolling accuracy below the reference accuracy minus this margin */
  accMargin: 0.03,
  /** KS alert: p-value below this */
  ksAlpha: 0.01,
  /** PSI empty-bin floor */
  eps: 1e-4,
  seed: 7,
};

export const isWeekend = (day: number) => (day - 1) % 7 >= 5;
/** Day on which the scenario's change starts (null: nothing changes). */
export const eventStart = (s: Scenario): number | null =>
  s === "seasonal" ? null : s === "bug" ? STREAM.bugDay : STREAM.driftDay;

/** Mean of the real (uncorrupted) feature on a day. */
export function featureMean(s: Scenario, day: number): number {
  let m = isWeekend(day) ? STREAM.weekendShift : 0;
  if (s === "covariate" && day >= STREAM.driftDay) {
    m += (STREAM.driftTo * (day - STREAM.driftDay + 1)) / (STREAM.days - STREAM.driftDay + 1);
  }
  return m;
}
/** Where the true P(y = 1 | x) crosses 0.5 on a day. */
export function boundary(s: Scenario, day: number): number {
  if (s !== "concept" || day < STREAM.driftDay) return 0;
  const f = Math.min(1, (day - STREAM.driftDay + 1) / (STREAM.conceptFullDay - STREAM.driftDay + 1));
  return STREAM.conceptTo * f;
}

export interface Stream {
  scenario: Scenario;
  /** observed feature values per day, sorted ascending (index 0 = day 1) */
  x: Float64Array[];
  /** rows the model got right per day (model: predict 1 when the observed x > 0) */
  correct: number[];
  /** mean observed feature per day */
  mean: number[];
}

const streamCache = new Map<string, Stream>();
/**
 * One seeded stream. The same seed gives the same noise in every scenario, so scenarios differ only by their change.
 * Row: real x = mean(day) + z; label y ~ Bernoulli(σ(slope · (x − boundary(day)))); observed x = real x, except that
 * after the bug a share of rows get the constant default. The model is fixed: predict 1 when the observed x > 0.
 */
export function makeStream(s: Scenario, seed = STREAM.seed): Stream {
  const key = `${s}:${seed}`;
  const hit = streamCache.get(key);
  if (hit) return hit;
  const u = rng(seed), z = normals(rng(seed * 7919 + 17)), ub = rng(seed * 104729 + 3);
  const x: Float64Array[] = [], correct: number[] = [], mean: number[] = [];
  for (let day = 1; day <= STREAM.days; day++) {
    const mu = featureMean(s, day), c = boundary(s, day);
    const row = new Float64Array(STREAM.perDay);
    let ok = 0, sum = 0;
    for (let i = 0; i < STREAM.perDay; i++) {
      const real = mu + z();
      const pY = 1 / (1 + Math.exp(-STREAM.slope * (real - c)));
      const y = u() < pY ? 1 : 0;
      const broken = ub() < STREAM.bugShare; // drawn for every row so the streams stay aligned
      const obs = s === "bug" && day >= STREAM.bugDay && broken ? STREAM.bugValue : real;
      const pred = obs > 0 ? 1 : 0;
      if (pred === y) ok++;
      row[i] = obs;
      sum += obs;
    }
    row.sort();
    x.push(row);
    correct.push(ok);
    mean.push(sum / STREAM.perDay);
  }
  const out = { scenario: s, x, correct, mean };
  streamCache.set(key, out);
  return out;
}

export interface MonitorCfg {
  /** current window: the last `window` days */
  window: number;
  bins: number;
  /** PSI alert threshold */
  threshold: number;
  /** labels arrive this many days after the prediction */
  delay: number;
}
export interface MonitorResult {
  /** first monitored day (refDays + 1) */
  first: number;
  /** per monitored day d = first..days: index d − first */
  days: number[];
  psi: number[];
  ks: number[];
  ksP: number[];
  /** KS D that gives p = ksAlpha for this window size */
  ksCrit: number;
  /** rolling accuracy over the window (by prediction day) */
  acc: number[];
  refAcc: number;
  accLine: number;
  /** PSI of pure noise for this window and bin count, (B − 1)(1/n + 1/m) */
  noise: number;
  psiAlert: boolean[];
  ksAlert: boolean[];
  /** accuracy below the line, by prediction day */
  accLow: boolean[];
  event: number | null;
  psiDetect: number | null;
  ksDetect: number | null;
  /** day the accuracy alert is known: first low day at or after the event, plus the label delay (may exceed the stream) */
  accDetect: number | null;
  /** first low-accuracy prediction day at or after the event */
  accLowDay: number | null;
  psiFalse: number;
  ksFalse: number;
  /** false accuracy alerts that are already known by the last day */
  accFalse: number;
  /** last prediction day whose labels have arrived by the last day of the stream */
  labelledTo: number;
}

function mergeSorted(parts: Float64Array[]): Float64Array {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Float64Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.sort();
}

/** Daily monitors: PSI and KS of the last `window` days against days 1..refDays, and delayed accuracy. */
export function runMonitor(s: Scenario, cfg: MonitorCfg, seed = STREAM.seed): MonitorResult {
  const st = makeStream(s, seed);
  const R = STREAM.refDays, D = STREAM.days, W = Math.max(1, Math.min(R, cfg.window));
  const ref = mergeSorted(st.x.slice(0, R));
  const edges = quantileEdges(ref, cfg.bins);
  const refShares = binShares(ref, edges);
  let refOk = 0;
  for (let d = 0; d < R; d++) refOk += st.correct[d];
  const refAcc = refOk / (R * STREAM.perDay);
  const accLine = refAcc - STREAM.accMargin;
  const n = ref.length, m = W * STREAM.perDay;
  const res: MonitorResult = {
    first: R + 1, days: [], psi: [], ks: [], ksP: [], ksCrit: ksCritical(STREAM.ksAlpha, n, m), acc: [], refAcc, accLine,
    noise: psiNoise(cfg.bins, n, m), psiAlert: [], ksAlert: [], accLow: [], event: eventStart(s),
    psiDetect: null, ksDetect: null, accDetect: null, accLowDay: null, psiFalse: 0, ksFalse: 0, accFalse: 0, labelledTo: D - cfg.delay,
  };
  for (let day = R + 1; day <= D; day++) {
    const parts = st.x.slice(day - W, day);
    const cur = mergeSorted(parts);
    const p = psiShares(refShares, binShares(cur, edges), STREAM.eps);
    const k = ksStat(ref, cur);
    const kp = ksPValue(k, n, cur.length);
    let ok = 0;
    for (let d = day - W; d < day; d++) ok += st.correct[d];
    const acc = ok / (W * STREAM.perDay);
    res.days.push(day); res.psi.push(p); res.ks.push(k); res.ksP.push(kp); res.acc.push(acc);
    res.psiAlert.push(p > cfg.threshold); res.ksAlert.push(kp < STREAM.ksAlpha); res.accLow.push(acc < accLine);
  }
  const ev = res.event;
  res.days.forEach((day, i) => {
    const before = ev === null || day < ev;
    if (res.psiAlert[i]) { if (before) res.psiFalse++; else if (res.psiDetect === null) res.psiDetect = day; }
    if (res.ksAlert[i]) { if (before) res.ksFalse++; else if (res.ksDetect === null) res.ksDetect = day; }
    if (res.accLow[i]) {
      if (before) { if (day + cfg.delay <= D) res.accFalse++; }
      else if (res.accLowDay === null) { res.accLowDay = day; res.accDetect = day + cfg.delay; }
    }
  });
  return res;
}

/** Accuracy of the fixed model under the true P(y | x) = σ(slope (x − c)) for x ~ N(mu, 1) (numerical integration). */
export function expectedAccuracy(mu: number, c: number): number {
  let s = 0, w = 0;
  for (let k = -4000; k <= 4000; k++) {
    const z = k / 500, x = mu + z, dens = Math.exp(-0.5 * z * z);
    const p = 1 / (1 + Math.exp(-STREAM.slope * (x - c)));
    s += dens * (x > 0 ? p : 1 - p);
    w += dens;
  }
  return s / w;
}

// ---------------------------------------------------------------- A/B test planning

/** z_{1−α/2} + z_power: how many standard errors apart the two arms must be for a two-sided test to catch the effect. */
export const zSum = (alpha: number, power: number) => normInv(1 - alpha / 2) + normInv(power);

/** Users per arm to detect p → p + mde (two-sided, normal approximation, unpooled variance), not rounded. */
export function nProportions(p: number, mde: number, alpha: number, power: number): number {
  const p2 = p + mde;
  if (mde === 0 || p <= 0 || p >= 1 || p2 <= 0 || p2 >= 1) return Infinity;
  const z = zSum(alpha, power);
  return (z * z * (p * (1 - p) + p2 * (1 - p2))) / (mde * mde);
}
/** Users per arm to detect a change of the mean by mde when each user's value has standard deviation sigma. */
export function nMeans(sigma: number, mde: number, alpha: number, power: number): number {
  if (mde === 0) return Infinity;
  const z = zSum(alpha, power);
  return (2 * z * z * sigma * sigma) / (mde * mde);
}
/** CUPED keeps a share 1 − ρ² of the variance, so it needs that share of the users for the same power. */
export const cupedFactor = (rho: number) => 1 - rho * rho;
export const daysNeeded = (n: number, perDayPerArm: number) => (Number.isFinite(n) ? Math.ceil(n / perDayPerArm) : Infinity);

/** Sample-ratio mismatch: Pearson χ² with 1 degree of freedom; p = erfc(√(χ²/2)). expected = share planned for A. */
export function srm(nA: number, nB: number, expected = 0.5): { chi2: number; p: number; ratio: number } {
  const N = nA + nB;
  if (N <= 0 || expected <= 0 || expected >= 1) return { chi2: NaN, p: NaN, ratio: NaN };
  const eA = N * expected, eB = N * (1 - expected);
  const chi2 = (nA - eA) ** 2 / eA + (nB - eB) ** 2 / eB;
  return { chi2, p: erfc(Math.sqrt(chi2 / 2)), ratio: nA / N };
}

/** Default seed of the A/A simulation (its fixed-horizon rate at 14 looks, 4,000 tests, is 0.048; at 25 looks 0.0483). */
export const AA_SEED = 1;
export const AA_SIMS = 4000;
export interface AACfg { looks: number; sims: number; alpha: number; seed?: number }
export interface AAResult {
  /** share of A/A tests "significant" at the planned last look only */
  fixed: number;
  /** share stopped as "significant" at some look ≤ L when checking every look (index L − 1) */
  peek: number[];
  sims: number;
  looks: number;
}
/**
 * Many A/A tests. Each day adds the same amount of data to both arms. With the normal approximation the running z-score
 * after k equal daily batches is S_k / √k, where S_k is a sum of k independent N(0, 1) steps. So the false-positive
 * rate of peeking depends on the number of looks, not on the traffic.
 */
export function simulateAA(cfg: AACfg): AAResult {
  const L = Math.max(1, Math.round(cfg.looks));
  const zc = normInv(1 - cfg.alpha / 2);
  const z = normals(rng(cfg.seed ?? AA_SEED));
  const stopAt = new Array(L).fill(0);
  let fixed = 0;
  for (let s = 0; s < cfg.sims; s++) {
    let S = 0, stopped = false;
    for (let k = 1; k <= L; k++) {
      S += z();
      const zk = Math.abs(S) / Math.sqrt(k);
      if (!stopped && zk > zc) { stopAt[k - 1]++; stopped = true; }
      if (k === L && zk > zc) fixed++;
    }
  }
  const peek: number[] = [];
  let cum = 0;
  for (let k = 0; k < L; k++) { cum += stopAt[k]; peek.push(cum / cfg.sims); }
  return { fixed: fixed / cfg.sims, peek, sims: cfg.sims, looks: L };
}

/** p ± k standard errors of a share estimated from n trials. */
export const binomialBand = (p: number, n: number, k = 3): [number, number] => {
  const se = Math.sqrt((p * (1 - p)) / n);
  return [p - k * se, p + k * se];
};

/** Sample mean and variance (ddof = 1). */
export function meanVar(v: ArrayLike<number>): { mean: number; variance: number } {
  const n = v.length;
  let s = 0;
  for (let i = 0; i < n; i++) s += v[i];
  const mean = s / n;
  let q = 0;
  for (let i = 0; i < n; i++) q += (v[i] - mean) ** 2;
  return { mean, variance: q / (n - 1) };
}
/** CUPED: θ = cov(y, x) / var(x); adjusted y = y − θ (x − mean x). */
export function cuped(y: ArrayLike<number>, x: ArrayLike<number>): { adj: number[]; theta: number } {
  const n = y.length;
  const my = meanVar(y).mean, { mean: mx, variance: vx } = meanVar(x);
  let c = 0;
  for (let i = 0; i < n; i++) c += (y[i] - my) * (x[i] - mx);
  const theta = vx > 0 ? c / (n - 1) / vx : 0;
  const adj: number[] = [];
  for (let i = 0; i < n; i++) adj.push(y[i] - theta * (x[i] - mx));
  return { adj, theta };
}

export { sortNum };
