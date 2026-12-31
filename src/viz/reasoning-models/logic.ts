// Pure, deterministic maths behind the reasoning-models visualisations (TestTimeScaling, RlvrSignal).
// All randomness comes from the seeded PRNG below, so the same controls always give the same numbers.
//
// TOY MODEL, NOT A REAL LLM. A "problem set" is a list of P numbers q_i: the chance that one sampled answer to problem
// i is right. Wrong answers follow a simple rule: a share κ ("concentration") of them is one common mistake, and the
// rest are all different from each other (a long scatter of distinct wrong values). Everything else is exact maths on
// top of that toy:
//   • single sample: accuracy = mean q
//   • majority vote (plurality over final answers), exact: sum over the counts of right answers and common mistakes
//   • best-of-N with a perfect verifier = pass@N = 1 − (1 − q)^N
//   • best-of-N with a noisy reward model, exact by numerical integration (scores = correctness + Gaussian noise,
//     optionally a bonus for "polished" wrong answers)
//   • GRPO: chance that a group of G binary rewards is all equal, q^G + (1 − q)^G, and what that means for a batch
//   • RL "sharpening" toy: q → q^γ above a threshold, q → q·δ below it; pass@k of both policies over the set.

// ---------------------------------------------------------------- seeded randomness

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

/** Standard normal draw (Box–Muller). */
export function gauss(r: () => number): number {
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Gamma(a, 1) draw (Marsaglia–Tsang; a < 1 via the a + 1 boost). */
function gammaDraw(r: () => number, a: number): number {
  if (a < 1) return gammaDraw(r, a + 1) * Math.pow(Math.max(r(), 1e-300), 1 / a);
  const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number, v: number;
    do { x = gauss(r); v = 1 + c * x; } while (v <= 0);
    v = v * v * v;
    const u = r();
    if (u < 1 - 0.0331 * x ** 4) return d * v;
    if (Math.log(Math.max(u, 1e-300)) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Beta(a, b) draw. */
export function betaDraw(r: () => number, a: number, b: number): number {
  const x = gammaDraw(r, a), y = gammaDraw(r, b);
  return x / (x + y);
}

// ---------------------------------------------------------------- the toy problem set

export type Mix = "easy" | "mixed" | "hard";
export const MIXES: Mix[] = ["easy", "mixed", "hard"];
/** Kinds of problem: per-sample success q drawn from a Beta(a, b); "never" problems have q = 0 (no sample is ever right). */
export const KINDS = [
  { key: "easy", a: 8, b: 2 }, // mean 0.8
  { key: "medium", a: 2, b: 2.5 }, // mean ≈ 0.44
  { key: "hard", a: 0.6, b: 12 }, // mean ≈ 0.05, many problems with q below 1%
  { key: "never", a: 0, b: 0 }, // q = 0
] as const;
/** Share of each kind (easy, medium, hard, never) in each preset. */
export const MIX_SHARES: Record<Mix, readonly number[]> = {
  easy: [0.65, 0.25, 0.07, 0.03],
  mixed: [0.25, 0.35, 0.25, 0.15],
  hard: [0.03, 0.12, 0.45, 0.4],
};
export const P_PROBLEMS = 200;
const MIX_SEED: Record<Mix, number> = { easy: 11, mixed: 23, hard: 37 };

/** Counts per kind that add up to P exactly (largest remainder). */
export function kindCounts(shares: readonly number[], P: number): number[] {
  const raw = shares.map((s) => s * P);
  const out = raw.map(Math.floor);
  const order = raw.map((v, i) => [v - Math.floor(v), i] as const).sort((x, y) => y[0] - x[0]);
  for (let k = 0; out.reduce((s, v) => s + v, 0) < P; k++) out[order[k % order.length][1]]++;
  return out;
}

const setCache = new Map<string, number[]>();
/** The toy problem set: per-sample success q for each of P problems (seeded, so always the same list). */
export function problemSet(mix: Mix, P = P_PROBLEMS): number[] {
  const key = `${mix}:${P}`;
  const hit = setCache.get(key);
  if (hit) return hit;
  const r = rng(MIX_SEED[mix]);
  const counts = kindCounts(MIX_SHARES[mix], P);
  const qs: number[] = [];
  KINDS.forEach((k, i) => {
    for (let j = 0; j < counts[i]; j++) qs.push(k.key === "never" ? 0 : Math.min(1, Math.max(0, betaDraw(r, k.a, k.b))));
  });
  setCache.set(key, qs);
  return qs;
}

export const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;

// ---------------------------------------------------------------- test-time scaling

/** Numbers of samples on the x axis (roughly log-spaced, 1…64). */
export const N_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64];
export const N_MAX = 64;

/** pass@N for one problem: chance that at least one of N samples is right. */
export const passAtN = (q: number, n: number) => 1 - Math.pow(1 - q, n);

const FACT: number[] = [1];
for (let i = 1; i <= 170; i++) FACT[i] = FACT[i - 1] * i; // 170! is the largest finite double; N stays ≤ 64

/**
 * Majority vote (plurality over final answers) for one problem, exact.
 * Answers: right with prob q, the common mistake with prob a = κ(1 − q), and otherwise a wrong value that no other sample
 * shares (prob t = (1 − κ)(1 − q)). With c right answers and m common mistakes among N:
 *   c ≥ 2: right wins if c > m, ties if c = m, loses if c < m (scattered values have count 1 and cannot win);
 *   c = 1: right wins only if every answer has count 1 (m ≤ 1): then N answers tie;
 *   c = 0: lost.
 * Tie rule: a tie among j answers counts as 1/j of a correct answer (the expected value of a fair random pick).
 */
export function majorityAcc(q: number, kappa: number, n: number): number {
  if (q <= 0) return 0;
  if (n === 1) return q;
  const a = kappa * (1 - q), t = (1 - kappa) * (1 - q);
  let acc = 0;
  for (let c = 1; c <= n; c++) {
    for (let m = 0; m + c <= n; m++) {
      let credit: number;
      if (c === 1) credit = m <= 1 ? 1 / n : 0;
      else credit = c > m ? 1 : c === m ? 0.5 : 0;
      if (!credit) continue;
      const r = n - c - m;
      acc += credit * (FACT[n] / (FACT[c] * FACT[m] * FACT[r])) * Math.pow(q, c) * Math.pow(a, m) * Math.pow(t, r);
    }
  }
  return Math.min(1, acc);
}

/** True if the right answer is the single most likely answer for this problem (so voting helps as N grows): q > κ(1 − q). */
export const isPlurality = (q: number, kappa: number) => q > 0 && q > kappa * (1 - q);
/** Smallest q at which the right answer beats the common mistake: κ / (1 + κ). */
export const pluralityThreshold = (kappa: number) => kappa / (1 + kappa);

/** The reward model (toy): score = 1 + σz for a right answer, σz for a wrong one; with bias, a share of wrong answers
 *  is "polished" (long, confident) and gets an extra POLISH_BONUS. */
export interface Rm { sigma: number; bias: boolean }
export const POLISH_SHARE = 0.1;
export const POLISH_BONUS = 1.5;

const SQRT2 = Math.SQRT2;
/** erf with |error| < 1.5e-7 (Abramowitz & Stegun 7.1.26). */
function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return s * y;
}
const Phi = (x: number) => 0.5 * (1 + erf(x / SQRT2));
const phi = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);

/**
 * Best-of-N with the toy reward model for one problem, for every N in `ns`, exact up to quadrature error.
 * The pick is right when the top-scoring sample is a right one:
 *   P = ∫ N · q·f_right(s) · F(s)^(N−1) ds,
 * where f_right is the density of a right answer's score and F is the CDF of one sample's score (mixture of right,
 * plain wrong and polished wrong). Clamped to pass@N, which it can never exceed (removes ~1e-7 quadrature error).
 */
export function rmCurve(q: number, ns: number[], rm: Rm): number[] {
  if (q <= 0) return ns.map(() => 0);
  const sd = Math.max(rm.sigma, 0.02);
  const hp = rm.bias ? POLISH_SHARE : 0;
  const wPlain = (1 - q) * (1 - hp), wPol = (1 - q) * hp;
  const lo = -7 * sd, hi = (rm.bias ? Math.max(1, POLISH_BONUS) : 1) + 7 * sd;
  let M = Math.ceil((hi - lo) / (sd / 12));
  if (M % 2) M++;
  const h = (hi - lo) / M;
  const out = ns.map(() => 0);
  for (let i = 0; i <= M; i++) {
    const s = lo + i * h;
    const w = (i === 0 || i === M ? 1 : i % 2 ? 4 : 2) * (h / 3);
    const dens = (q * phi((s - 1) / sd)) / sd;
    if (dens < 1e-300) continue;
    const F = q * Phi((s - 1) / sd) + wPlain * Phi(s / sd) + (wPol ? wPol * Phi((s - POLISH_BONUS) / sd) : 0);
    for (let j = 0; j < ns.length; j++) out[j] += w * dens * ns[j] * Math.pow(F, ns[j] - 1);
  }
  return out.map((v, j) => Math.max(0, Math.min(v, passAtN(q, ns[j]))));
}

export interface TtsCfg { mix: Mix; kappa: number; rm: Rm }
export interface TtsCurves {
  ns: number[];
  single: number; // mean q: accuracy of one sample
  majority: number[];
  rm: number[];
  pass: number[];
  /** Share of problems where the right answer is the plurality (voting helps as N grows), and where q = 0. */
  pluralShare: number;
  neverShare: number;
}

// Majority depends on (set, κ); the reward-model curve on (set, σ, bias). Cached apart, so moving one slider
// only recomputes one curve.
const majCache = new Map<string, number[]>();
const rmCache = new Map<string, number[]>();
const remember = <T>(m: Map<string, T>, key: string, make: () => T): T => {
  const hit = m.get(key);
  if (hit) return hit;
  if (m.size > 200) m.clear();
  const v = make();
  m.set(key, v);
  return v;
};

/** Majority-vote accuracy over a list of problems for each N in `ns`. */
export const majorityOver = (qs: number[], kappa: number, ns: number[]) =>
  ns.map((n) => mean(qs.map((q) => majorityAcc(q, kappa, n))));

/** Accuracy over the toy problem set for each N in N_GRID: single sample, majority vote, best-of-N (RM), pass@N. Memoised. */
export function ttsCurves(cfg: TtsCfg): TtsCurves {
  const qs = problemSet(cfg.mix);
  const ns = N_GRID;
  const majority = remember(majCache, `${cfg.mix}|${cfg.kappa}`, () => majorityOver(qs, cfg.kappa, ns));
  const rm = remember(rmCache, `${cfg.mix}|${cfg.rm.sigma}|${cfg.rm.bias}`, () => {
    const sum = ns.map(() => 0);
    for (const q of qs) rmCurve(q, ns, cfg.rm).forEach((v, j) => { sum[j] += v; });
    return sum.map((v) => v / qs.length);
  });
  return {
    ns,
    single: mean(qs),
    majority,
    rm,
    pass: ns.map((n) => mean(qs.map((q) => passAtN(q, n)))),
    pluralShare: qs.filter((q) => isPlurality(q, cfg.kappa)).length / qs.length,
    neverShare: qs.filter((q) => q === 0).length / qs.length,
  };
}

/** Majority vote at N = 1 and N = n, split into problems where the right answer is the plurality and solvable ones where
 *  the common mistake is more likely. */
export function majoritySplit(mix: Mix, kappa: number, n: number) {
  const qs = problemSet(mix);
  const part = (sub: number[]) => ({
    share: sub.length / qs.length,
    acc1: sub.length ? mean(sub) : 0,
    accN: sub.length ? mean(sub.map((q) => majorityAcc(q, kappa, n))) : 0,
  });
  return { plural: part(qs.filter((q) => isPlurality(q, kappa))), mistake: part(qs.filter((q) => q > 0 && !isPlurality(q, kappa))) };
}

/** Index of the peak of a curve and its value. */
export function peak(ys: number[]): { i: number; v: number } {
  let i = 0;
  ys.forEach((v, j) => { if (v > ys[i] + 1e-12) i = j; });
  return { i, v: ys[i] };
}

// ---------------------------------------------------------------- token cost

/** A made-up price per 1M output tokens, in dollars (an adjustable assumption, not any provider's price). */
export const PRICE_PER_M = 10;
export const tokensPerQuestion = (n: number, tokensPerSample: number) => n * tokensPerSample;
export const costPerQuestion = (n: number, tokensPerSample: number, price = PRICE_PER_M) => (n * tokensPerSample * price) / 1e6;
/** Dollars spent per correctly answered question: cost per question / accuracy. Infinity if accuracy is 0. */
export const costPerCorrect = (n: number, tokensPerSample: number, acc: number, price = PRICE_PER_M) =>
  acc > 0 ? costPerQuestion(n, tokensPerSample, price) / acc : Infinity;
/** Going from n0 to n1 samples: extra dollars per extra correct answer. Infinity if accuracy does not go up. */
export function marginalCost(n0: number, acc0: number, n1: number, acc1: number, tokensPerSample: number, price = PRICE_PER_M) {
  const dAcc = acc1 - acc0;
  return dAcc > 1e-9 ? (costPerQuestion(n1, tokensPerSample, price) - costPerQuestion(n0, tokensPerSample, price)) / dAcc : Infinity;
}

// ---------------------------------------------------------------- GRPO: groups with zero signal

export const G_LIST = [2, 4, 8, 16, 32, 64];

/** Chance that all G binary rewards in a group are equal (all right or all wrong): then every GRPO advantage is 0. */
export const pZero = (q: number, G: number) => Math.pow(q, G) + Math.pow(1 - q, G);

export interface GroupStats {
  pZero: number; // mean chance of a zero-signal group over the set
  allWrong: number; // mean (1 − q)^G
  allRight: number; // mean q^G
  useful: number; // 1 − pZero
  never: number; // share of prompts with q = 0 (always all wrong)
}
export function groupStats(qs: number[], G: number): GroupStats {
  const allWrong = mean(qs.map((q) => Math.pow(1 - q, G)));
  const allRight = mean(qs.map((q) => Math.pow(q, G)));
  return { pZero: allWrong + allRight, allWrong, allRight, useful: 1 - allWrong - allRight, never: qs.filter((q) => q === 0).length / qs.length };
}

/** Dynamic sampling: expected prompts to draw to collect B useful groups, if each prompt is useful with chance 1 − p̄ (geometric). */
export const promptsForBatch = (B: number, pZeroMean: number) => (pZeroMean >= 1 ? Infinity : B / (1 - pZeroMean));

/** Histogram of q over the set: `bins` equal bins on [0, 1]; q = 0 gets its own count. */
export function qHistogram(qs: number[], bins = 20): { zero: number; counts: number[] } {
  const counts = Array.from({ length: bins }, () => 0);
  let zero = 0;
  for (const q of qs) {
    if (q === 0) { zero++; continue; }
    counts[Math.min(bins - 1, Math.floor(q * bins))]++;
  }
  return { zero, counts };
}

// ---------------------------------------------------------------- RL sharpening toy (pass@k, base vs RL)

/** Toy RL map: problems the base model solves often enough (q > τ) get q^γ (γ < 1 raises q); rarer ones get q·δ
 *  (the policy drops rare paths). q = 0 stays 0: in this toy, RL cannot find what the base model never samples. */
export interface Sharpen { gamma: number; tau: number; delta: number }
export const SHARPEN_DEFAULT: Sharpen = { gamma: 0.4, tau: 0.03, delta: 0.2 };
export const rlQ = (q: number, s: Sharpen) => (q <= 0 ? 0 : q > s.tau ? Math.pow(q, s.gamma) : q * s.delta);

export const K_MAX = 256;
/** pass@k over a set: mean over problems of 1 − (1 − q)^k. */
export const passAtKSet = (qs: number[], k: number) => mean(qs.map((q) => passAtN(q, k)));

export interface SharpenCurves {
  ks: number[];
  base: number[];
  rl: number[];
  /** Smallest k at which the base model's pass@k is at least the RL model's (after RL starts ahead), or null. */
  cross: number | null;
  /** Problems the base model can solve (q > 0) that RL pushed down (q ≤ τ, so q·δ). */
  weakened: number;
  never: number;
}
const sharpCache = new Map<string, SharpenCurves>();
export function sharpenCurves(mix: Mix, s: Sharpen): SharpenCurves {
  const key = `${mix}|${s.gamma}|${s.tau}|${s.delta}`;
  const hit = sharpCache.get(key);
  if (hit) return hit;
  const qs = problemSet(mix);
  const qr = qs.map((q) => rlQ(q, s));
  const ks = Array.from({ length: K_MAX }, (_, i) => i + 1);
  const base = ks.map((k) => passAtKSet(qs, k));
  const rl = ks.map((k) => passAtKSet(qr, k));
  let cross: number | null = null;
  if (rl[0] > base[0]) for (let i = 0; i < ks.length; i++) if (base[i] >= rl[i]) { cross = ks[i]; break; }
  const res: SharpenCurves = {
    ks, base, rl, cross,
    weakened: qs.filter((q) => q > 0 && q <= s.tau).length / qs.length,
    never: qs.filter((q) => q === 0).length / qs.length,
  };
  if (sharpCache.size > 200) sharpCache.clear();
  sharpCache.set(key, res);
  return res;
}

// ---------------------------------------------------------------- Monte Carlo (used by the tests to check the exact maths)

/** Simulate one problem: majority vote and best-of-N (toy RM) for each N in `ns` over `trials` runs. */
export function simulate(q: number, kappa: number, rm: Rm, ns: number[], trials: number, seed = 1): { majority: number[]; rm: number[]; pass: number[] } {
  const r = rng(seed);
  const nMax = Math.max(...ns);
  const maj = ns.map(() => 0), best = ns.map(() => 0), pass = ns.map(() => 0);
  for (let tr = 0; tr < trials; tr++) {
    let c = 0, m = 0, singles = 0, bestScore = -Infinity, bestRight = false;
    let j = 0;
    for (let n = 1; n <= nMax; n++) {
      const u = r();
      const z = gauss(r);
      let score: number, right = false;
      if (u < q) { c++; right = true; score = 1 + rm.sigma * z; }
      else {
        if (u < q + kappa * (1 - q)) m++;
        else singles++;
        const pol = rm.bias && r() < POLISH_SHARE;
        score = (pol ? POLISH_BONUS : 0) + rm.sigma * z;
      }
      if (score > bestScore) { bestScore = score; bestRight = right; }
      if (n === ns[j]) {
        // plurality with ties split evenly
        const top = Math.max(c, m, singles > 0 ? 1 : 0);
        if (c === top && c > 0) {
          const tied = (m === top ? 1 : 0) + 1 + (top === 1 ? singles : 0);
          maj[j] += 1 / tied;
        }
        best[j] += bestRight ? 1 : 0;
        pass[j] += c > 0 ? 1 : 0;
        j++;
      }
    }
  }
  return { majority: maj.map((v) => v / trials), rm: best.map((v) => v / trials), pass: pass.map((v) => v / trials) };
}
