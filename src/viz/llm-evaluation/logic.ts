// Pure maths behind the llm-evaluation visualisations (JudgeArena, EvalNoise). Deterministic: all randomness
// comes from the seeded PRNG below, so the same controls always show the same numbers.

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

/** Standard normal CDF via erf (Abramowitz–Stegun 7.1.26, abs. error < 1.5e-7). */
export function phi(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return x >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

export const Z95 = 1.959964; // two-sided 5% significance
export const Z80 = 0.841621; // one-sided 80% power

// ================================================================ Bradley–Terry and Elo-like ratings
// Model i has a positive strength s_i. P(i beats j) = s_i / (s_i + s_j).
// On the Elo-like scale R_i = 1000 + 400 · log10(s_i), this is P = 1 / (1 + 10^(−(R_i − R_j) / 400)).

export const ELO_BASE = 1000;
export const ELO_SCALE = 400;

/** Elo-style win probability of a model that is dR rating points above its opponent. */
export const eloWinProb = (dR: number) => 1 / (1 + 10 ** (-dR / ELO_SCALE));

/** Natural-log strength θ = ln s → rating. Mean θ = 0 maps to a mean rating of 1000. */
export const thetaToElo = (theta: number) => ELO_BASE + (ELO_SCALE * theta) / Math.LN10;
export const eloToTheta = (r: number) => ((r - ELO_BASE) * Math.LN10) / ELO_SCALE;

/**
 * Fit Bradley–Terry strengths from a win matrix W, where W[i][j] = how often i beat j (a tie adds 0.5 to both).
 * Uses Zermelo's / Hunter's MM update s_i ← wins_i / Σ_j n_ij / (s_i + s_j), with n_ij = W[i][j] + W[j][i].
 * `prior` adds that many virtual ties to every pair (prior/2 wins each way). It keeps the fit finite when a model
 * has no wins or no losses. Returns log-strengths θ with mean 0 (so the mean rating is exactly 1000).
 */
export function fitBT(W: number[][], prior = 0, maxIter = 20000, tol = 1e-11): number[] {
  const n = W.length;
  const w = W.map((row, i) => row.map((v, j) => (i === j ? 0 : v + prior / 2)));
  const wins = w.map((row) => row.reduce((a, b) => a + b, 0));
  let s = new Array(n).fill(1);
  for (let it = 0; it < maxIter; it++) {
    const next = s.map((si, i) => {
      let den = 0;
      for (let j = 0; j < n; j++) if (j !== i) den += (w[i][j] + w[j][i]) / (si + s[j]);
      return den > 0 ? wins[i] / den : si;
    });
    // Fix the scale: geometric mean of strengths = 1, i.e. mean log-strength = 0.
    const g = Math.exp(next.reduce((a, v) => a + Math.log(Math.max(v, 1e-300)), 0) / n);
    const norm = next.map((v) => v / g);
    let diff = 0;
    for (let i = 0; i < n; i++) diff = Math.max(diff, Math.abs(Math.log(Math.max(norm[i], 1e-300)) - Math.log(Math.max(s[i], 1e-300))));
    s = norm;
    if (diff < tol) break;
  }
  return s.map((v) => Math.log(Math.max(v, 1e-300)));
}

export const btRatings = (W: number[][], prior = 0) => fitBT(W, prior).map(thetaToElo);

/** One judged battle between models i and j: s = score of i (1 win, 0.5 tie, 0 loss). */
export interface Battle { i: number; j: number; s: number }

export function winMatrix(battles: Battle[], n: number): number[][] {
  const W = Array.from({ length: n }, () => new Array(n).fill(0));
  for (const b of battles) { W[b.i][b.j] += b.s; W[b.j][b.i] += 1 - b.s; }
  return W;
}

/** Win rate of row model against column model; NaN on the diagonal or for pairs with no battles. */
export function winRates(W: number[][]): number[][] {
  return W.map((row, i) => row.map((v, j) => {
    const tot = v + W[j][i];
    return i === j || tot === 0 ? NaN : v / tot;
  }));
}

/** Quantile of an already sorted array, with linear interpolation. */
export function quantile(sorted: number[], q: number): number {
  if (!sorted.length) return NaN;
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export interface Interval { lo: number; hi: number }

/** Percentile bootstrap: resample all battles with replacement B times, refit, take the 2.5% and 97.5% points. */
export function bootstrapRatings(battles: Battle[], n: number, B: number, seed: number, prior = 0): Interval[] {
  const r = rng(seed);
  const M = battles.length;
  const samples: number[][] = Array.from({ length: n }, () => []);
  for (let b = 0; b < B; b++) {
    const W = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let k = 0; k < M; k++) {
      const x = battles[Math.floor(r() * M)];
      W[x.i][x.j] += x.s; W[x.j][x.i] += 1 - x.s;
    }
    btRatings(W, prior).forEach((v, i) => samples[i].push(v));
  }
  return samples.map((xs) => {
    xs.sort((a, b) => a - b);
    return { lo: quantile(xs, 0.025), hi: quantile(xs, 0.975) };
  });
}

// ================================================================ LLM-as-a-judge with position bias
// The judge sees two answers. With no bias it picks the truly better one with the Elo probability.
// Position bias β: the chance of picking whichever answer is shown FIRST goes up by β (clamped to [0, 1]).
// So a battle where i truly wins with probability p is scored for i with p + β if i is shown first, p − β if second.

export type JudgeMode = "single" | "both";

export interface ArenaConfig {
  trueRatings: number[];
  beta: number;
  perPair: number;
  mode: JudgeMode;
  /** Model shown first in a larger share of its battles (single-order mode only), or null for 50/50. */
  favored: number | null;
  /** Share of its battles in which `favored` is shown first. */
  favoredShare: number;
  seed: number;
}

export interface ArenaResult {
  battles: Battle[];
  W: number[][];
  /** Number of judge calls (one per order shown). */
  calls: number;
  /** Battles where the two orders gave different winners (both-orders mode only). */
  flips: number;
  /** Share of its single-order battles in which each model was shown first. */
  firstShare: number[];
}

/** P(first-shown answer wins) for a judge with bias β, when the first-shown model truly wins with probability p. */
export const judgeFirstWins = (p: number, beta: number) => Math.min(1, Math.max(0, p + beta));

/**
 * Deterministic order pattern with an exact share: battle k (0-based) shows model x first when
 * floor((k + 1) · share) > floor(k · share). share = 0.5 alternates; share = 0.9 is "first in 9 of every 10".
 */
export const shownFirst = (k: number, share: number) => Math.floor((k + 1) * share + 1e-9) > Math.floor(k * share + 1e-9);

export function simulateArena(c: ArenaConfig): ArenaResult {
  const n = c.trueRatings.length;
  const r = rng(c.seed);
  const battles: Battle[] = [];
  let calls = 0, flips = 0;
  const firstCount = new Array(n).fill(0), seen = new Array(n).fill(0);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const p = eloWinProb(c.trueRatings[i] - c.trueRatings[j]); // P(i truly beats j)
    // Share of battles in which i is shown first.
    const shareI = c.favored === i ? c.favoredShare : c.favored === j ? 1 - c.favoredShare : 0.5;
    for (let k = 0; k < c.perPair; k++) {
      if (c.mode === "single") {
        const iFirst = shownFirst(k, shareI);
        const pI = iFirst ? judgeFirstWins(p, c.beta) : 1 - judgeFirstWins(1 - p, c.beta);
        battles.push({ i, j, s: r() < pI ? 1 : 0 });
        calls++;
        seen[i]++; seen[j]++;
        firstCount[iFirst ? i : j]++;
      } else {
        // One draw u per battle (the prompt) is shared by both orders: the judge has one opinion per prompt,
        // and the bias only tips the close calls. With no bias both orders agree; flips happen with prob 2β.
        const u = r();
        const v1 = u < judgeFirstWins(p, c.beta); // i shown first: did i win?
        const v2 = u < 1 - judgeFirstWins(1 - p, c.beta); // j shown first: did i win?
        calls += 2;
        if (v1 !== v2) flips++;
        battles.push({ i, j, s: v1 === v2 ? (v1 ? 1 : 0) : 0.5 });
      }
    }
  }
  return {
    battles, W: winMatrix(battles, n), calls, flips,
    firstShare: seen.map((s, i) => (s ? firstCount[i] / s : 0.5)),
  };
}

/** Expected score of i against j under the judge (no sampling noise). shareI = share of battles with i first. */
export function expectedScore(p: number, beta: number, mode: JudgeMode, shareI = 0.5): number {
  const a = judgeFirstWins(p, beta); // i first
  const b = 1 - judgeFirstWins(1 - p, beta); // j first
  if (mode === "single") return shareI * a + (1 - shareI) * b;
  return a * b + 0.5 * (a * (1 - b) + (1 - a) * b); // = (a + b) / 2: a tie when the orders disagree
}

/** Order of model indices from best to worst rating. */
export const rankOrder = (ratings: number[]) => ratings.map((_, i) => i).sort((a, b) => ratings[b] - ratings[a]);

// ================================================================ Eval noise: accuracy on N questions

/** Standard error of an accuracy p measured on N independent questions: √(p(1 − p) / N). */
export const seAccuracy = (p: number, N: number) => Math.sqrt((p * (1 - p)) / N);

/** Half-width of the 95% normal-approximation interval: 1.96 · SE. */
export const ciHalfWidth = (p: number, N: number, z = Z95) => z * seAccuracy(p, N);

/** SE of the difference of two accuracies measured on two SEPARATE question sets (unpaired). */
export const seDiffUnpaired = (pA: number, pB: number, N: number) => Math.sqrt((pA * (1 - pA) + pB * (1 - pB)) / N);

/**
 * SE of the difference on the SAME N questions (paired, McNemar-style).
 * b = questions only B gets right, c = questions only A gets right (the discordant ones).
 * SE = √((b + c) − (b − c)² / N) / N.
 */
export const seDiffPairedCounts = (b: number, c: number, N: number) => Math.sqrt(Math.max(0, b + c - ((b - c) ** 2) / N)) / N;

/** Same, from rates: d = discordance rate (b + c) / N, delta = (b − c) / N. SE = √((d − Δ²) / N). */
export const seDiffPaired = (d: number, delta: number, N: number) => Math.sqrt(Math.max(0, d - delta * delta) / N);

/** Discordant counts implied by a discordance rate d and a difference delta (accuracy B − accuracy A). */
export const discordantCounts = (d: number, delta: number, N: number) => ({ b: (N * (d + delta)) / 2, c: (N * (d - delta)) / 2 });

/** Largest discordance rate the two accuracies allow: b ≤ min(pB, 1 − pA), c ≤ min(pA, 1 − pB). */
export function maxDiscordance(pA: number, pB: number): number {
  const delta = pB - pA;
  return Math.max(Math.abs(delta), Math.min(2 * Math.min(pB, 1 - pA) - delta, 2 * Math.min(pA, 1 - pB) + delta));
}

/** Smallest true difference you would detect with 80% power at the 5% level: (1.96 + 0.84) · SE. */
export const mde = (se: number, zA = Z95, zB = Z80) => (zA + zB) * se;

/** Power of a two-sided z-test at 5% for a true difference delta with standard error se. */
export const power = (delta: number, se: number, zA = Z95) => (se > 0 ? phi(Math.abs(delta) / se - zA) + phi(-Math.abs(delta) / se - zA) : 1);

/** Questions needed for 80% power, given the per-question variance of the difference (SE² · N). */
export const nForPower = (varPerItem: number, delta: number, zA = Z95, zB = Z80) => Math.ceil(((zA + zB) ** 2 * varPerItem) / (delta * delta));

/**
 * Expected run-to-run SD of the score on a FIXED question set when only the generation is random:
 * question i is solved with probability q_i on each run, so SD = √(Σ q_i(1 − q_i)) / N.
 * It is at most √(p(1 − p) / N) and reaches it only when every q_i equals p.
 */
export const runToRunSD = (q: number[]) => Math.sqrt(q.reduce((s, v) => s + v * (1 - v), 0)) / q.length;

export interface PairedRun { a: number; b: number }

/**
 * Simulate runs of two models on fresh samples of N questions. Each question is one of four kinds:
 * only B right with prob (d + Δ)/2, only A right with prob (d − Δ)/2, both right, or both wrong.
 * Returns accuracies of A and B per run.
 */
export function simulatePairedRuns(pA: number, delta: number, d: number, N: number, runs: number, seed: number): PairedRun[] {
  const r = rng(seed);
  const onlyB = (d + delta) / 2, onlyA = (d - delta) / 2;
  const both = Math.max(0, pA - onlyA);
  const out: PairedRun[] = [];
  for (let k = 0; k < runs; k++) {
    let a = 0, b = 0;
    for (let q = 0; q < N; q++) {
      const u = r();
      if (u < onlyB) b++;
      else if (u < onlyB + onlyA) a++;
      else if (u < onlyB + onlyA + both) { a++; b++; }
    }
    out.push({ a: a / N, b: b / N });
  }
  return out;
}

export const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;
export const sd = (xs: number[]) => {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / (xs.length - 1));
};
