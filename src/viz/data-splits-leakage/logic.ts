// Pure maths behind the data-splits-leakage visualisations (LeakageLab, SplitSchemes). Deterministic: all randomness
// comes from the seeded PRNG below, so the same controls always show the same numbers.
//
// LeakageLab: a SYNTHETIC dataset of users observed month by month. The label is "the user has an event this month".
// A model is trained on one split of the development data and scored offline on the test side. The same model is
// then scored on a separate "future": later months of brand-new users, which never enters any decision. A leak makes
// the offline score higher than the future one.
// SplitSchemes: fold assignment for a 24-row toy table, and the winner's curse (the best of M equal models).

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

/** Stable small hash of a string, used to give every stream its own seed. */
export function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Fisher–Yates shuffle of 0..n-1 with a seeded PRNG. */
export function permutation(n: number, r: () => number): number[] {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ================================================================ LeakageLab: the synthetic world

export const USERS = 120; // development users
export const MONTHS = 16; // development months 0..15
export const FUT_USERS = 200; // brand-new users in the "future"
export const FUT_MONTHS = 6; // future months 16..21
export const N_DEV = USERS * MONTHS; // 1,920 rows
export const N_FUT = FUT_USERS * FUT_MONTHS; // 1,200 rows
export const TEST_FRAC = 0.25; // random and group splits hold out 25% of rows / users
export const TEST_MONTHS = 4; // a time split tests on the last 4 of the 16 months (25%)
export const GT_USER_FRAC = 0.5; // a group + time split tests on half of the users, in the last 4 months
export const N_REAL = 3; // real features x1..x3
export const N_PROFILE = 4; // per-user profile features: they identify the user, they say nothing about the label
export const K_SELECT = 50; // extra columns kept by the feature selection
export const NOISE_OPTIONS = [0, 300, 1000, 3000] as const;
export const MAX_NOISE = 3000;
export const DUP_FRAC = 0.2; // share of development rows logged a second time
export const WINDOW = 3; // months in the rolling activity window
export const KNN_K = 10;
export const POST_NOISE = 0.3; // the post-label feature = label + N(0, 0.3²)
export const SIGMA_U = 1.5; // spread of the per-user offset in the label logit
export const ACT_GAMMA = 1.5; // an event raises next month's activity by this much
export const ACT_NOISE = 0.6;
export const PROFILE_NOISE = 0.08;
const HIST = WINDOW + 1; // months of history before month 0, so every window is full
const ALL_MONTHS = MONTHS + FUT_MONTHS;
const DUP_JITTER = 0.03;

/** Slow drift: the weight of x1 falls and the weight of x2 grows over the 22 months. */
export function betas(month: number): [number, number, number] {
  const s = month / (ALL_MONTHS - 1);
  return [1.2 - 0.4 * s, 0.4 + 0.4 * s, 0.5];
}

export interface Rows {
  user: Int32Array;
  month: Int32Array;
  y: Uint8Array;
  real: Float64Array[]; // [row][N_REAL]
  profile: Float64Array[]; // [row][N_PROFILE]
}

/** Everything that does not depend on the toggles; built once per seed. */
export interface World {
  seed: number;
  signal: number;
  /** y[u][m + HIST] and act[u][m + HIST] for every user and month -HIST..ALL_MONTHS+1 */
  y: Uint8Array[];
  act: Float64Array[];
  /** dev row i = user ⌊i / MONTHS⌋, month i mod MONTHS; future row i = user USERS + ⌊i / FUT_MONTHS⌋, month MONTHS + i mod FUT_MONTHS */
  dev: Rows;
  fut: Rows;
  /** near-duplicates: a copy of dev row `src` logged under another user and month (the same record twice) */
  dup: { src: number; user: number; month: number; jitter: Float64Array }[];
  /** the post-label feature for each dev row (label + noise) */
  post: Float64Array;
}

const cacheWorld = new Map<string, World>();

export function makeWorld(seed: number, signal = 1): World {
  const key = `${seed}-${signal}`;
  const hit = cacheWorld.get(key);
  if (hit) return hit;
  const r = rng(hash(`world-${seed}-${signal}`));
  const g = gauss(r);
  const NU = USERS + FUT_USERS, NM = HIST + ALL_MONTHS + 2;
  const offset = new Float64Array(NU), profile: Float64Array[] = [];
  for (let u = 0; u < NU; u++) {
    offset[u] = signal * SIGMA_U * g();
    profile.push(Float64Array.from({ length: N_PROFILE }, () => g()));
  }
  const xs: Float64Array[][] = [], y: Uint8Array[] = [], act: Float64Array[] = [];
  for (let u = 0; u < NU; u++) {
    const yu = new Uint8Array(NM), au = new Float64Array(NM), xu: Float64Array[] = [];
    for (let k = 0; k < NM; k++) {
      const m = Math.min(Math.max(k - HIST, 0), ALL_MONTHS - 1);
      const x = Float64Array.from({ length: N_REAL }, () => g());
      const b = betas(m);
      const logit = signal * (b[0] * x[0] + b[1] * x[1] + b[2] * x[2]) + offset[u];
      yu[k] = logit + g() > 0 ? 1 : 0;
      xu.push(x);
    }
    // activity in a month reflects last month's event (an event leaves a trace afterwards)
    for (let k = 0; k < NM; k++) au[k] = (k > 0 ? ACT_GAMMA * yu[k - 1] : 0) + ACT_NOISE * g();
    y.push(yu); act.push(au); xs.push(xu);
  }
  const rows = (u0: number, nu: number, m0: number, nm: number): Rows => {
    const n = nu * nm;
    const R: Rows = { user: new Int32Array(n), month: new Int32Array(n), y: new Uint8Array(n), real: [], profile: [] };
    let i = 0;
    for (let u = u0; u < u0 + nu; u++) for (let m = m0; m < m0 + nm; m++) {
      R.user[i] = u; R.month[i] = m; R.y[i] = y[u][m + HIST];
      R.real.push(xs[u][m + HIST]);
      R.profile.push(Float64Array.from(profile[u], (c) => c + PROFILE_NOISE * g()));
      i++;
    }
    return R;
  };
  const dev = rows(0, USERS, 0, MONTHS);
  const fut = rows(USERS, FUT_USERS, MONTHS, FUT_MONTHS);
  const nDup = Math.round(DUP_FRAC * N_DEV);
  const dup = permutation(N_DEV, r).slice(0, nDup).map((src) => {
    let user = Math.floor(r() * (USERS - 1));
    if (user >= dev.user[src]) user++; // logged under another user
    const month = Math.floor(r() * MONTHS);
    return { src, user, month, jitter: Float64Array.from({ length: N_REAL + N_PROFILE + 1 }, () => DUP_JITTER * g()) };
  });
  const post = Float64Array.from({ length: N_DEV }, (_, i) => dev.y[i] + POST_NOISE * g());
  const w: World = { seed, signal, y, act, dev, fut, dup, post };
  cacheWorld.set(key, w);
  return w;
}

/** Rolling mean of activity: trailing = months m−3..m−1 (known at prediction time); centred = m−1..m+1 (peeks ahead). */
export function rolling(w: World, user: number, month: number, centred: boolean): number {
  const a = w.act[user], k = month + HIST;
  let s = 0;
  if (centred) for (let j = k - 1; j <= k + 1; j++) s += a[j];
  else for (let j = k - WINDOW; j <= k - 1; j++) s += a[j];
  return s / WINDOW;
}

// ================================================================ splits

export type Split = "random" | "group" | "time" | "group_time";
export const SPLITS: Split[] = ["random", "group", "time", "group_time"];
/** 0 train, 1 test, 2 unused (a group + time split drops the blocks that mix the two sides) */
export type Side = 0 | 1 | 2;

const cacheSides = new Map<string, Uint8Array>();
/** Side of each base development row. Random and group hold out 25%; time holds out the last 4 months. */
export function assignSides(split: Split, seed: number): Uint8Array {
  const key = `${split}-${seed}`;
  const hit = cacheSides.get(key);
  if (hit) return hit;
  const side = new Uint8Array(N_DEV);
  const r = rng(hash(`split-${seed}`));
  const users = permutation(USERS, r);
  const testUsers = new Set(users.slice(0, Math.round(TEST_FRAC * USERS)));
  const gtUsers = new Set(users.slice(0, Math.round(GT_USER_FRAC * USERS)));
  const order = permutation(N_DEV, r);
  const isTestRow = new Uint8Array(N_DEV);
  for (let i = 0; i < Math.round(TEST_FRAC * N_DEV); i++) isTestRow[order[i]] = 1;
  for (let i = 0; i < N_DEV; i++) {
    const u = Math.floor(i / MONTHS), m = i % MONTHS;
    const late = m >= MONTHS - TEST_MONTHS;
    if (split === "random") side[i] = isTestRow[i];
    else if (split === "group") side[i] = testUsers.has(u) ? 1 : 0;
    else if (split === "time") side[i] = late ? 1 : 0;
    else { const t = gtUsers.has(u); side[i] = t && late ? 1 : !t && !late ? 0 : 2; }
  }
  cacheSides.set(key, side);
  return side;
}

/** The side a duplicate lands on: it follows the user and month it was logged under. */
export const dupSide = (side: Uint8Array, user: number, month: number) => side[user * MONTHS + month];

// ================================================================ noise columns and feature selection

const SQRT3 = Math.sqrt(3);
/** Fill with uniform noise of mean 0 and variance 1 (U(−√3, √3)): pure noise, cheap to regenerate. */
function fillNoise(out: Float64Array, seed: number) {
  const r = rng(seed);
  for (let i = 0; i < out.length; i++) out[i] = (2 * r() - 1) * SQRT3;
}

/** Column j of the extra (pure noise) columns, regenerated from its own stream (never stored in bulk). */
export function noiseDev(seed: number, j: number): Float64Array {
  const out = new Float64Array(N_DEV);
  fillNoise(out, hash(`noise-dev-${seed}-${j}`));
  return out;
}
export function noiseFut(seed: number, j: number): Float64Array {
  const out = new Float64Array(N_FUT);
  fillNoise(out, hash(`noise-fut-${seed}-${j}`));
  return out;
}

/**
 * |correlation with the label| of all MAX_NOISE noise columns over every row set the lab can fit on: all development
 * rows, or the training side of each split (with or without the near-duplicates). One pass over the columns fills
 * every set, so switching splits or toggles later costs nothing. A duplicated row counts twice.
 */
const cacheCorr = new Map<string, Record<string, Float64Array>>();
export function noiseCorrSets(w: World, dups: boolean): Record<string, Float64Array> {
  const key = `${w.seed}-${w.signal}-${dups ? 1 : 0}`;
  const hit = cacheCorr.get(key);
  if (hit) return hit;
  const names = ["all", ...SPLITS];
  const weights = names.map((name) => {
    const wt = new Float64Array(N_DEV);
    const side = name === "all" ? null : assignSides(name as Split, w.seed);
    for (let i = 0; i < N_DEV; i++) if (!side || side[i] === 0) wt[i] += 1;
    if (dups) for (const d of w.dup) if (!side || dupSide(side, d.user, d.month) === 0) wt[d.src] += 1;
    return wt;
  });
  const ys = w.dev.y;
  const stats = weights.map((wt) => {
    let n = 0, sy = 0;
    for (let i = 0; i < N_DEV; i++) { n += wt[i]; sy += wt[i] * ys[i]; }
    const ym = sy / n;
    let syy = 0;
    const yc = new Float64Array(N_DEV);
    for (let i = 0; i < N_DEV; i++) { yc[i] = wt[i] * (ys[i] - ym); syy += wt[i] * (ys[i] - ym) ** 2; }
    return { n, syy, yc };
  });
  const out = names.map(() => new Float64Array(MAX_NOISE));
  const col = new Float64Array(N_DEV);
  const S = names.length, sx = new Float64Array(S), sxx = new Float64Array(S), sxy = new Float64Array(S);
  for (let j = 0; j < MAX_NOISE; j++) {
    fillNoise(col, hash(`noise-dev-${w.seed}-${j}`));
    sx.fill(0); sxx.fill(0); sxy.fill(0);
    for (let k = 0; k < S; k++) {
      const wt = weights[k], yc = stats[k].yc;
      let a = 0, b = 0, c = 0;
      for (let i = 0; i < N_DEV; i++) { const v = col[i], q = wt[i]; a += q * v; b += q * v * v; c += v * yc[i]; }
      sx[k] = a; sxx[k] = b; sxy[k] = c;
    }
    for (let k = 0; k < S; k++) {
      const { n, syy } = stats[k];
      const vx = sxx[k] - (sx[k] * sx[k]) / n;
      out[k][j] = Math.abs(sxy[k]) / Math.sqrt(Math.max(vx, 1e-12) * Math.max(syy, 1e-12));
    }
  }
  const res: Record<string, Float64Array> = {};
  names.forEach((name, k) => { res[name] = out[k]; });
  cacheCorr.set(key, res);
  return res;
}

/** Indices of the k largest values among the first `count` (ties → lower index), sorted ascending. */
export function topK(score: Float64Array, count: number, k: number): number[] {
  if (count <= k) return Array.from({ length: count }, (_, j) => j);
  const idx = Array.from({ length: count }, (_, j) => j);
  idx.sort((a, b) => score[b] - score[a] || a - b);
  return idx.slice(0, k).sort((a, b) => a - b);
}

// ================================================================ models

/** L2-regularised logistic regression fitted by Newton's method (exact and deterministic). Returns w (last = bias). */
export function fitLogistic(X: Float64Array[], y: ArrayLike<number>, lambda = 0.01, iters = 10): Float64Array {
  const n = X.length, d = X[0].length + 1;
  const w = new Float64Array(d);
  const H = new Float64Array(d * d), gr = new Float64Array(d), xi = new Float64Array(d);
  for (let it = 0; it < iters; it++) {
    H.fill(0); gr.fill(0);
    for (let i = 0; i < n; i++) {
      const row = X[i];
      let z = w[d - 1];
      for (let j = 0; j < d - 1; j++) { xi[j] = row[j]; z += w[j] * row[j]; }
      xi[d - 1] = 1;
      const p = 1 / (1 + Math.exp(-z)), e = p - y[i], s = Math.max(p * (1 - p), 1e-9);
      for (let a = 0; a < d; a++) {
        gr[a] += e * xi[a];
        const sa = s * xi[a];
        for (let b = a; b < d; b++) H[a * d + b] += sa * xi[b];
      }
    }
    for (let a = 0; a < d; a++) {
      gr[a] = gr[a] / n + (a < d - 1 ? lambda * w[a] : 0);
      for (let b = a; b < d; b++) {
        H[a * d + b] = H[a * d + b] / n + (a === b && a < d - 1 ? lambda : 0);
        H[b * d + a] = H[a * d + b];
      }
    }
    const step = solveSPD(H, gr, d);
    let mx = 0;
    for (let a = 0; a < d; a++) { w[a] -= step[a]; mx = Math.max(mx, Math.abs(step[a])); }
    if (mx < 1e-7) break;
  }
  return w;
}

/** Solve A x = b for a symmetric positive definite d×d matrix (Cholesky). */
function solveSPD(A: Float64Array, b: Float64Array, d: number): Float64Array {
  const L = new Float64Array(d * d);
  for (let i = 0; i < d; i++) for (let j = 0; j <= i; j++) {
    let s = A[i * d + j];
    for (let k = 0; k < j; k++) s -= L[i * d + k] * L[j * d + k];
    L[i * d + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * d + j];
  }
  const z = new Float64Array(d), x = new Float64Array(d);
  for (let i = 0; i < d; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * d + k] * z[k]; z[i] = s / L[i * d + i]; }
  for (let i = d - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < d; k++) s -= L[k * d + i] * x[k]; x[i] = s / L[i * d + i]; }
  return x;
}

export function predictLogistic(w: Float64Array, x: Float64Array): number {
  let z = w[w.length - 1];
  for (let j = 0; j < x.length; j++) z += w[j] * x[j];
  return z > 0 ? 1 : 0;
}

/**
 * k nearest neighbours (Euclidean) over a flat copy of the training matrix. Votes are weighted by 1 / (distance + 0.05),
 * so an almost exact copy of the query dominates the vote.
 */
export function makeKnn(train: Float64Array[], ty: ArrayLike<number>, k = KNN_K): (x: Float64Array) => number {
  const n = train.length, d = n ? train[0].length : 0;
  const flat = new Float64Array(n * d);
  for (let i = 0; i < n; i++) flat.set(train[i], i * d);
  const labels = Uint8Array.from(ty as ArrayLike<number>);
  const bestD = new Float64Array(k), bestY = new Uint8Array(k);
  return (x) => {
    bestD.fill(Infinity);
    for (let i = 0, off = 0; i < n; i++, off += d) {
      const lim = bestD[k - 1];
      let s = 0;
      for (let j = 0; j < d; j++) { const t = flat[off + j] - x[j]; s += t * t; if (s >= lim) break; }
      if (s >= lim) continue;
      let p = k - 1;
      while (p > 0 && bestD[p - 1] > s) { bestD[p] = bestD[p - 1]; bestY[p] = bestY[p - 1]; p--; }
      bestD[p] = s; bestY[p] = labels[i];
    }
    let v1 = 0, v0 = 0;
    for (let j = 0; j < k; j++) { const wgt = 1 / (Math.sqrt(bestD[j]) + 0.05); if (bestY[j]) v1 += wgt; else v0 += wgt; }
    return v1 > v0 ? 1 : 0;
  };
}

// ================================================================ clustered test sets

/** One-way ANOVA estimate of the intra-class correlation (ICC) of a label grouped by user. */
export function iccOf(ys: ArrayLike<number>, groups: ArrayLike<number>): { icc: number; m: number; k: number } {
  const by = new Map<number, number[]>();
  for (let i = 0; i < ys.length; i++) { const a = by.get(groups[i]); if (a) a.push(ys[i]); else by.set(groups[i], [ys[i]]); }
  const k = by.size, n = ys.length;
  if (k < 2 || n <= k) return { icc: 0, m: n / Math.max(1, k), k };
  let mean = 0;
  for (let i = 0; i < n; i++) mean += ys[i];
  mean /= n;
  let ssb = 0, ssw = 0, sumSq = 0;
  for (const a of by.values()) {
    const ma = a.reduce((s, v) => s + v, 0) / a.length;
    ssb += a.length * (ma - mean) ** 2;
    for (const v of a) ssw += (v - ma) ** 2;
    sumSq += a.length * a.length;
  }
  const msb = ssb / (k - 1), msw = ssw / (n - k);
  const m0 = (n - sumSq / n) / (k - 1); // average group size, corrected for unequal sizes
  const den = msb + (m0 - 1) * msw;
  return { icc: den > 0 ? Math.max(0, (msb - msw) / den) : 0, m: n / k, k };
}

/** Design effect for clustered rows: 1 + (m − 1)·ICC, with m rows per group. */
export const designEffect = (m: number, icc: number) => 1 + (m - 1) * icc;
/** Binomial standard error of an accuracy p measured on n independent rows. */
export const seAcc = (p: number, n: number) => Math.sqrt(Math.max(0, p * (1 - p)) / n);

// ================================================================ the lab run

export type Model = "knn" | "logistic";
export const MODELS: Model[] = ["knn", "logistic"];

export interface LabCfg {
  seed: number;
  split: Split;
  model: Model;
  /** fit scaling + feature selection on ALL development rows (the leak) instead of the training rows */
  prepAll: boolean;
  dups: boolean;
  postLabel: boolean;
  centred: boolean;
  nNoise: number;
  /** 1 = the world described above; 0 = every label is a coin flip (used by the tests) */
  signal?: number;
  /** caption helper: fit only the scaling on all rows, keep the selection inside the training rows */
  scaleOnlyAll?: boolean;
}

export interface LabResult {
  offline: number; // accuracy on the offline test side
  future: number; // accuracy on the future (later months, new users)
  gap: number; // offline − future
  nTrain: number;
  nTest: number;
  nUnused: number;
  trainUsers: number;
  testUsers: number;
  sharedUsers: number; // users with rows on both sides
  dupRows: number; // near-duplicate rows added to the development data
  dupCross: number; // near-duplicates whose original is on the other side of the split
  /** side of each base development row (index u * MONTHS + m) */
  side: Uint8Array;
  /** base dev rows that have a near-copy on the other side of the split */
  dupMark: Uint8Array;
  baseline: number; // accuracy of always predicting the training majority class, on the future
  selected: number; // noise columns that entered the model
  icc: number; // ICC of the per-row hit (right / wrong) inside the offline test, grouped by user
  rowsPerUser: number; // average test rows per test user
  designEffect: number;
  nEff: number;
  se: number; // naive binomial SE of the offline accuracy
  seEff: number; // SE with the effective sample size
  seFut: number; // SE of the future accuracy (with its own design effect)
  ms: number; // compute time, for the "< 100 ms" budget
}

const cacheRun = new Map<string, LabResult>();
const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

export function runLab(cfg: LabCfg): LabResult {
  const key = JSON.stringify([cfg.seed, cfg.split, cfg.model, cfg.prepAll, cfg.dups, cfg.postLabel, cfg.centred, cfg.nNoise, cfg.signal ?? 1, !!cfg.scaleOnlyAll]);
  const hit = cacheRun.get(key);
  if (hit) return hit;
  const t0 = now();
  const signal = cfg.signal ?? 1;
  const w = makeWorld(cfg.seed, signal);
  const side = assignSides(cfg.split, cfg.seed);
  const nNoise = Math.min(cfg.nNoise, MAX_NOISE);

  // ---- development pool: base rows + optional near-duplicates (each pool row points at the base row it copies)
  const src: number[] = [], sideP: number[] = [], userP: number[] = [], jit: (Float64Array | null)[] = [];
  for (let i = 0; i < N_DEV; i++) { src.push(i); sideP.push(side[i]); userP.push(w.dev.user[i]); jit.push(null); }
  const dupMark = new Uint8Array(N_DEV);
  let dupCross = 0;
  if (cfg.dups) for (const d of w.dup) {
    const s = dupSide(side, d.user, d.month), so = side[d.src];
    src.push(d.src); sideP.push(s); userP.push(d.user); jit.push(d.jitter);
    if (s !== 2 && so !== 2 && s !== so) { dupCross++; dupMark[d.src] = 1; }
  }
  const P = src.length;
  const yP = (i: number) => w.dev.y[src[i]];
  const trainIdx: number[] = [], testIdx: number[] = [];
  for (let i = 0; i < P; i++) { if (sideP[i] === 0) trainIdx.push(i); else if (sideP[i] === 1) testIdx.push(i); }
  const selectAll = cfg.prepAll && !cfg.scaleOnlyAll, scaleAll = cfg.prepAll || !!cfg.scaleOnlyAll;
  const allIdx = Array.from({ length: P }, (_, i) => i);

  // ---- feature selection over the noise columns: |corr| over the fit rows, keep the top K_SELECT
  let sel: number[] = [];
  if (nNoise > 0) sel = topK(noiseCorrSets(w, cfg.dups)[selectAll ? "all" : cfg.split], nNoise, K_SELECT);
  const selDev = sel.map((j) => noiseDev(cfg.seed, j)), selFut = sel.map((j) => noiseFut(cfg.seed, j));

  // ---- raw features: real x1..x3, profile p1..p4, rolling activity, [post-label], selected noise columns
  const nBase = N_REAL + N_PROFILE + 1;
  const nf = nBase + (cfg.postLabel ? 1 : 0) + sel.length;
  const raw: Float64Array[] = new Array(P);
  for (let i = 0; i < P; i++) {
    const b = src[i], jt = jit[i], v = new Float64Array(nf);
    let c = 0;
    for (let j = 0; j < N_REAL; j++) v[c++] = w.dev.real[b][j] + (jt ? jt[j] : 0);
    for (let j = 0; j < N_PROFILE; j++) v[c++] = w.dev.profile[b][j] + (jt ? jt[N_REAL + j] : 0);
    v[c++] = rolling(w, w.dev.user[b], w.dev.month[b], cfg.centred) + (jt ? jt[nBase - 1] : 0); // a copy keeps the original's values
    if (cfg.postLabel) v[c++] = w.post[b];
    for (const col of selDev) v[c++] = col[b];
    raw[i] = v;
  }
  // ---- scaling: mean / sd from the fit rows
  const fitScale = scaleAll ? allIdx : trainIdx;
  const mu = new Float64Array(nf), sd = new Float64Array(nf);
  for (const i of fitScale) for (let j = 0; j < nf; j++) mu[j] += raw[i][j];
  for (let j = 0; j < nf; j++) mu[j] /= fitScale.length;
  for (const i of fitScale) for (let j = 0; j < nf; j++) sd[j] += (raw[i][j] - mu[j]) ** 2;
  for (let j = 0; j < nf; j++) sd[j] = Math.sqrt(sd[j] / fitScale.length) || 1;
  const z = (v: Float64Array) => { for (let j = 0; j < nf; j++) v[j] = (v[j] - mu[j]) / sd[j]; return v; };
  for (let i = 0; i < P; i++) z(raw[i]);

  // ---- future rows: features as they exist at prediction time
  const futX: Float64Array[] = new Array(N_FUT);
  const postCol = nBase; // index of the post-label column when present
  for (let i = 0; i < N_FUT; i++) {
    const v = new Float64Array(nf);
    let c = 0;
    for (let j = 0; j < N_REAL; j++) v[c++] = w.fut.real[i][j];
    for (let j = 0; j < N_PROFILE; j++) v[c++] = w.fut.profile[i][j];
    v[c++] = rolling(w, w.fut.user[i], w.fut.month[i], false); // serving can only look back
    if (cfg.postLabel) v[c++] = mu[postCol]; // not recorded yet at prediction time → filled with the training mean
    for (const col of selFut) v[c++] = col[i];
    futX[i] = z(v);
  }

  // ---- train and score
  const Xtr = trainIdx.map((i) => raw[i]), ytr = trainIdx.map(yP);
  let predict: (x: Float64Array) => number;
  if (cfg.model === "logistic") {
    const wts = fitLogistic(Xtr, ytr);
    predict = (x) => predictLogistic(wts, x);
  } else predict = makeKnn(Xtr, ytr);
  // per-row hit (1 = right): accuracy is their mean, and their ICC within a user sets the design effect
  const hitsT = testIdx.map((i) => (predict(raw[i]) === yP(i) ? 1 : 0));
  const hitsF = Array.from({ length: N_FUT }, (_, i) => (predict(futX[i]) === w.fut.y[i] ? 1 : 0));
  const hitT = hitsT.reduce((s: number, v) => s + v, 0), hitF = hitsF.reduce((s: number, v) => s + v, 0);
  const offline = hitT / testIdx.length, future = hitF / N_FUT;

  const trainPos = ytr.reduce((s, v) => s + v, 0) / ytr.length;
  const futPos = w.fut.y.reduce((s, v) => s + v, 0) / N_FUT;
  const trainUsers = new Set(trainIdx.map((i) => userP[i]));
  const testUserArr = testIdx.map((i) => userP[i]);
  const testUsers = new Set(testUserArr);
  let shared = 0;
  for (const u of testUsers) if (trainUsers.has(u)) shared++;
  const ic = iccOf(hitsT, testUserArr);
  const de = designEffect(ic.m, ic.icc);
  const fc = iccOf(hitsF, w.fut.user);
  const n = testIdx.length;
  const res: LabResult = {
    offline, future, gap: offline - future, nTrain: trainIdx.length, nTest: n, nUnused: P - trainIdx.length - n,
    trainUsers: trainUsers.size, testUsers: testUsers.size, sharedUsers: shared, dupRows: P - N_DEV, dupCross, side, dupMark,
    baseline: trainPos >= 0.5 ? futPos : 1 - futPos, selected: sel.length,
    icc: ic.icc, rowsPerUser: ic.m, designEffect: de, nEff: n / de, se: seAcc(offline, n), seEff: seAcc(offline, n / de),
    seFut: seAcc(future, N_FUT / designEffect(fc.m, fc.icc)), ms: 0,
  };
  res.ms = now() - t0;
  cacheRun.set(key, res);
  return res;
}

/** Settings with nothing leaking (the starting point of every tour step). */
export const CLEAN: Omit<LabCfg, "seed"> = { split: "group", model: "knn", prepAll: false, dups: false, postLabel: false, centred: false, nNoise: 0 };
export const DEFAULT_SEED = 2;

/** LeakageLab guided tour: each step is a full setting of the controls. */
export const LAB_TOUR: { key: string; cfg: Omit<LabCfg, "seed"> }[] = [
  { key: "clean", cfg: { ...CLEAN } },
  { key: "random", cfg: { ...CLEAN, split: "random" } },
  { key: "dups", cfg: { ...CLEAN, dups: true } },
  { key: "prep", cfg: { ...CLEAN, model: "logistic", nNoise: 3000, prepAll: true } },
  { key: "post", cfg: { ...CLEAN, model: "logistic", postLabel: true } },
  { key: "centred", cfg: { ...CLEAN, model: "logistic", split: "group_time", centred: true } },
  { key: "honest", cfg: { ...CLEAN, model: "logistic", split: "group_time" } },
];

// ================================================================ SplitSchemes: the 24-row toy table

export const TOY_N = 24;
export const TOY_GROUP_SIZES = [6, 5, 4, 4, 3, 2]; // groups A–F
export const TOY_POS = 8; // 8 positive rows, 16 negative

export interface Toy {
  /** rows are already in time order: row i happened at time i */
  group: number[];
  y: number[];
}

/** A fixed toy table: groups interleaved in time, a third of the rows positive. */
export function toyTable(seed = 7): Toy {
  const r = rng(hash(`toy-${seed}`));
  const group = permutation(TOY_N, r).map((i) => {
    let acc = 0;
    for (let g = 0; g < TOY_GROUP_SIZES.length; g++) { acc += TOY_GROUP_SIZES[g]; if (i < acc) return g; }
    return 0;
  });
  const y = new Array(TOY_N).fill(0);
  for (const i of permutation(TOY_N, r).slice(0, TOY_POS)) y[i] = 1;
  return { group, y };
}

/** train / val (held-out fold) / test (outer test, used only to report) / gap (dropped between train and val) / none */
export type Role = "train" | "val" | "test" | "gap" | "none";

/** k-fold with shuffling: the permutation is cut into k nearly equal chunks (first n mod k chunks get one more row). */
export function kFold(rows: number[], k: number, seed: number): number[] {
  const fold = new Array(rows.length).fill(0);
  const perm = permutation(rows.length, rng(hash(`kfold-${seed}`)));
  const base = Math.floor(rows.length / k), extra = rows.length % k;
  let pos = 0;
  for (let f = 0; f < k; f++) {
    const size = base + (f < extra ? 1 : 0);
    for (let j = 0; j < size; j++) fold[perm[pos++]] = f;
  }
  return fold; // fold[i] for rows[i]
}

/** Stratified k-fold: shuffle each class, then deal its rows to the folds in turn, continuing where the last class stopped. */
export function stratifiedKFold(y: number[], k: number, seed: number): number[] {
  const fold = new Array(y.length).fill(0);
  const r = rng(hash(`strat-${seed}`));
  let next = 0;
  for (const c of [...new Set(y)].sort()) {
    const idx = y.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0);
    for (const j of permutation(idx.length, r)) { fold[idx[j]] = next; next = (next + 1) % k; }
  }
  return fold;
}

/** Group k-fold (like scikit-learn's GroupKFold): largest groups first, each into the fold with the fewest rows so far. */
export function groupKFold(groups: number[], k: number): number[] {
  const size = new Map<number, number>();
  for (const g of groups) size.set(g, (size.get(g) ?? 0) + 1);
  const order = [...size.keys()].sort((a, b) => size.get(b)! - size.get(a)! || a - b);
  const load = new Array(k).fill(0), of = new Map<number, number>();
  for (const g of order) {
    let best = 0;
    for (let f = 1; f < k; f++) if (load[f] < load[best]) best = f;
    of.set(g, best);
    load[best] += size.get(g)!;
  }
  return groups.map((g) => of.get(g)!);
}

/** Roles of every row in each split of a fold assignment: the held-out fold is "val", the rest "train". */
export const rolesFromFolds = (fold: number[], k: number): Role[][] =>
  Array.from({ length: k }, (_, f) => fold.map((v) => (v === f ? "val" : "train")));

/**
 * Time-series split (forward chaining, like scikit-learn's TimeSeriesSplit): rows in time order, test blocks of
 * ⌊n / (splits + 1)⌋ rows at the end, train = everything before the block minus `gap` rows.
 */
export function timeSeriesSplit(n: number, splits: number, gap: number): Role[][] {
  const size = Math.floor(n / (splits + 1));
  const out: Role[][] = [];
  for (let s = 0; s < splits; s++) {
    const start = n - (splits - s) * size;
    out.push(Array.from({ length: n }, (_, i): Role =>
      i >= start && i < start + size ? "val" : i < start - gap ? "train" : i < start ? "gap" : "none"));
  }
  return out;
}

/** Nested CV: the outer k-fold holds out a test fold; an inner k-fold runs on the remaining rows only. */
export function nestedCV(n: number, kOuter: number, kInner: number, seed: number): { outer: number[]; inner: Role[][][] } {
  const all = Array.from({ length: n }, (_, i) => i);
  const outer = kFold(all, kOuter, seed);
  const inner = Array.from({ length: kOuter }, (_, o) => {
    const rest = all.filter((i) => outer[i] !== o);
    const f = kFold(rest, kInner, seed * 31 + o + 1);
    return Array.from({ length: kInner }, (_, j) => all.map((i): Role => {
      if (outer[i] === o) return "test";
      return f[rest.indexOf(i)] === j ? "val" : "train";
    }));
  });
  return { outer, inner };
}

export type Scheme = "kfold" | "stratified" | "group" | "time" | "nested";
export const SCHEMES: Scheme[] = ["kfold", "stratified", "group", "time", "nested"];
export const CV_K = 4;
export const TS_SPLITS = 4;
export const NEST_INNER = 3;

export interface SchemeView {
  roles: Role[][]; // splits × rows
  /** per split: positives and rows in the held-out part */
  heldPos: number[];
  heldN: number[];
}

export function schemeView(scheme: Scheme, toy: Toy, opts: { gap: number; outer: number; seed: number }): SchemeView {
  const all = Array.from({ length: TOY_N }, (_, i) => i);
  let roles: Role[][];
  if (scheme === "kfold") roles = rolesFromFolds(kFold(all, CV_K, opts.seed), CV_K);
  else if (scheme === "stratified") roles = rolesFromFolds(stratifiedKFold(toy.y, CV_K, opts.seed), CV_K);
  else if (scheme === "group") roles = rolesFromFolds(groupKFold(toy.group, CV_K), CV_K);
  else if (scheme === "time") roles = timeSeriesSplit(TOY_N, TS_SPLITS, opts.gap);
  else roles = nestedCV(TOY_N, CV_K, NEST_INNER, opts.seed).inner[opts.outer];
  const heldPos = roles.map((r) => r.reduce((s, v, i) => s + (v === "val" ? toy.y[i] : 0), 0));
  const heldN = roles.map((r) => r.filter((v) => v === "val").length);
  return { roles, heldPos, heldN };
}

// ================================================================ winner's curse

const SQRT2PI = Math.sqrt(2 * Math.PI);
/** Standard normal CDF (Abramowitz–Stegun 7.1.26 erf, |error| < 1.5e-7). */
export function phi(x: number): number {
  const s = x < 0 ? -1 : 1, a = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return 0.5 * (1 + s * y);
}

/** E[max of M independent standard normals], by Simpson integration of x · M φ(x) Φ(x)^(M−1). */
export function expectedMaxNormal(M: number): number {
  if (M <= 1) return 0;
  const lo = -9, hi = 9, steps = 3600, h = (hi - lo) / steps;
  let s = 0;
  for (let i = 0; i <= steps; i++) {
    const x = lo + i * h;
    const f = x * M * (Math.exp(-0.5 * x * x) / SQRT2PI) * Math.pow(phi(x), M - 1);
    s += f * (i === 0 || i === steps ? 1 : i % 2 ? 4 : 2);
  }
  return (s * h) / 3;
}

/** Large-M approximation √(2 ln M). It runs high for small M (M = 20: 2.45 vs 1.87 exact). */
export const asymptoticMax = (M: number) => (M <= 1 ? 0 : Math.sqrt(2 * Math.log(M)));

/** CDF table of Binomial(n, p) counts 0..n. */
export function binomCdf(n: number, p: number): Float64Array {
  const cdf = new Float64Array(n + 1);
  // log pmf: log C(n, k) is built up by the recurrence C(n, k+1) = C(n, k) · (n−k)/(k+1); working in logs avoids overflow
  const lp = Math.log(p), lq = Math.log(1 - p);
  const logPmf = new Float64Array(n + 1);
  let lg = 0; // log C(n, k)
  for (let k = 0; k <= n; k++) {
    logPmf[k] = lg + k * lp + (n - k) * lq;
    lg += Math.log(n - k) - Math.log(k + 1);
  }
  let acc = 0;
  for (let k = 0; k <= n; k++) { acc += Math.exp(logPmf[k]); cdf[k] = acc; }
  for (let k = 0; k <= n; k++) cdf[k] /= acc;
  return cdf;
}

/** Exact expected inflation of the best of M models: E[max of M Binomial(n, p)] / n − p = Σ_k (1 − F(k)^M) / n − p. */
export function expectedBestInflation(M: number, n: number, p: number, cdf = binomCdf(n, p)): number {
  let e = 0;
  for (let k = 0; k < n; k++) e += 1 - Math.pow(cdf[k], M);
  return e / n - p;
}

export interface WinnerSim { best: number; fresh: number; bestSd: number; freshSd: number; trials: number }

/**
 * Seeded simulation: M models with the same true accuracy p are scored on one test set of n rows; the best one is
 * picked and then scored again on a fresh holdout of n rows. Returns the mean (observed − true) for both.
 */
export function simulateWinner(M: number, n: number, p: number, trials: number, seed: number, cdf = binomCdf(n, p)): WinnerSim {
  const r = rng(hash(`winner-${seed}-${M}-${n}-${p}`));
  const draw = () => {
    const u = r();
    let lo = 0, hi = n;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; }
    return lo;
  };
  let sb = 0, sb2 = 0, sf = 0, sf2 = 0;
  for (let t = 0; t < trials; t++) {
    let best = -1;
    for (let m = 0; m < M; m++) { const c = draw(); if (c > best) best = c; }
    const b = best / n - p, f = draw() / n - p;
    sb += b; sb2 += b * b; sf += f; sf2 += f * f;
  }
  const mb = sb / trials, mf = sf / trials;
  return { best: mb, fresh: mf, bestSd: Math.sqrt(Math.max(0, sb2 / trials - mb * mb)), freshSd: Math.sqrt(Math.max(0, sf2 / trials - mf * mf)), trials };
}
