// Pure maths for the decoding visualisations: the sampling pipeline (temperature, top-k, top-p, min-p)
// and speculative sampling (accept / reject rule, residual distribution, expected speed-up).

// ---------------------------------------------------------------------------------------------
// Toy next-token distribution. Made-up logits for 12 candidate tokens (a real vocabulary has
// 30k–250k tokens). Tokens are data (English words), not UI text.
export const TOY_PROMPT = "The weather today is";
// 8 sensible continuations, then 4 odd ones in the tail.
export const TOY_TOKENS = ["sunny", "nice", "cold", "warm", "perfect", "rainy", "cloudy", "not", "purple", "seven", "Tuesday", "banana"];
export const TOY_LOGITS = [4.0, 3.4, 3.1, 2.8, 2.2, 1.7, 1.5, 1.0, -0.7, -0.9, -1.1, -1.4];

/** Index of the largest value; the first one wins a tie. */
export function argmax(x: number[]): number {
  let best = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
  return best;
}

/** softmax(z / T). T ≤ 0 means greedy: all probability on the argmax. Stable for large logits. */
export function softmaxT(logits: number[], temperature = 1): number[] {
  if (temperature <= 0) {
    const a = argmax(logits);
    return logits.map((_, i) => (i === a ? 1 : 0));
  }
  const m = Math.max(...logits);
  const e = logits.map((z) => (z === -Infinity ? 0 : Math.exp((z - m) / temperature)));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Shannon entropy in bits: −Σ p log2 p (0 · log 0 = 0). */
export function entropyBits(p: number[]): number {
  const h = -p.reduce((acc, v) => (v > 0 ? acc + v * Math.log2(v) : acc), 0);
  return h > 0 ? h : 0; // no −0
}

export type Cut = null | "greedy" | "topk" | "topp" | "minp";
export type Settings = { temperature: number; topK: number; topP: number; minP: number };
export const OFF: Settings = { temperature: 1, topK: 0, topP: 1, minP: 0 };

export type Pipeline = {
  /** model's own distribution, softmax at T = 1 */
  p0: number[];
  /** after temperature, before any filter */
  pT: number[];
  /** after all filters, renormalised over the kept tokens */
  final: number[];
  /** why each token was removed (null = kept); the first filter that removed it */
  cut: Cut[];
  kept: number;
  /** share of the after-temperature probability that the filters removed */
  removedMass: number;
};

/**
 * Hugging Face transformers order: temperature → top-k → top-p → min-p (vLLM applies min-p before top-k/top-p).
 * topK ≤ 0 or ≥ vocab = off; topP ≥ 1 = off; minP ≤ 0 = off. Each filter sees only the tokens
 * the previous filters kept, renormalised. The top token is never removed.
 */
export function pipeline(logits: number[], s: Settings): Pipeline {
  const n = logits.length;
  const p0 = softmaxT(logits, 1);
  const pT = softmaxT(logits, s.temperature);
  const cut: Cut[] = Array(n).fill(null);
  if (s.temperature <= 0) {
    const a = argmax(logits);
    for (let i = 0; i < n; i++) if (i !== a) cut[i] = "greedy";
  }
  // descending by logit; ties keep the lower index first
  const order = [...Array(n).keys()].sort((a, b) => logits[b] - logits[a] || a - b);

  if (s.topK > 0 && s.topK < n) order.forEach((i, rank) => { if (rank >= s.topK && !cut[i]) cut[i] = "topk"; });

  if (s.topP < 1) {
    const alive = order.filter((i) => !cut[i]);
    const z = alive.reduce((a, i) => a + pT[i], 0);
    let cum = 0;
    alive.forEach((i, j) => {
      if (j > 0 && cum >= s.topP) cut[i] = "topp"; // already have enough mass: drop the rest
      cum += pT[i] / z;
    });
  }

  if (s.minP > 0) {
    const alive = order.filter((i) => !cut[i]);
    const top = pT[alive[0]];
    for (const i of alive) if (pT[i] < s.minP * top) cut[i] = "minp";
  }

  const z = pT.reduce((a, v, i) => (cut[i] ? a : a + v), 0);
  const final = pT.map((v, i) => (cut[i] ? 0 : v / z));
  return { p0, pT, final, cut, kept: cut.filter((c) => !c).length, removedMass: 1 - z };
}

/** Small seeded RNG (mulberry32), uniform in [0, 1). Same seed → same numbers. */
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

/** Inverse-CDF sampling: the first index whose cumulative probability passes u. */
export function sampleIndex(p: number[], u: number): number {
  let cum = 0;
  let last = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] <= 0) continue;
    last = i;
    cum += p[i];
    if (u < cum) return i;
  }
  return last; // u ≈ 1 with rounding: the last token that has probability
}

export function sampleMany(p: number[], n: number, seed: number): number[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => sampleIndex(p, r()));
}

// ---------------------------------------------------------------------------------------------
// Speculative sampling (Leviathan et al. 2023; Chen et al. 2023).
// The draft model proposes x with probability q(x). The target model accepts it with probability
// min(1, p(x) / q(x)). On rejection, it samples from the residual norm(max(0, p − q)).
// The output then has exactly the target distribution p.

/** Probability of accepting a draft token with target prob p and draft prob q (q > 0, since x was drawn from q). */
export function acceptProb(p: number, q: number): number {
  return q <= 0 ? 1 : Math.min(1, p / q);
}

/** norm(max(0, p − q)). If p = q everywhere a rejection cannot happen; return p. */
export function residual(p: number[], q: number[]): number[] {
  const r = p.map((v, i) => Math.max(0, v - q[i]));
  const s = r.reduce((a, b) => a + b, 0);
  return s <= 1e-12 ? [...p] : r.map((v) => v / s);
}

/** β = Σ min(p, q): the chance that a draft token is accepted at this position. */
export function acceptanceRate(p: number[], q: number[]): number {
  return p.reduce((a, v, i) => a + Math.min(v, q[i]), 0);
}

/**
 * P(output = x) = q(x)·min(1, p(x)/q(x)) + (1 − β)·residual(x). Both parts, per token.
 * Their sum equals p(x): min(p, q) + max(0, p − q) = p.
 */
export function outputParts(p: number[], q: number[]): { accepted: number[]; resampled: number[]; total: number[] } {
  const beta = acceptanceRate(p, q);
  const r = residual(p, q);
  const accepted = p.map((v, i) => q[i] * acceptProb(v, q[i]));
  const resampled = r.map((v) => (1 - beta) * v);
  return { accepted, resampled, total: accepted.map((a, i) => a + resampled[i]) };
}

/** One speculative sample: draw from q, accept or resample. Returns the token and whether the draft was kept. */
export function speculativeSample(p: number[], q: number[], next: () => number): { token: number; accepted: boolean } {
  const x = sampleIndex(q, next());
  if (next() < acceptProb(p[x], q[x])) return { token: x, accepted: true };
  return { token: sampleIndex(residual(p, q), next()), accepted: false };
}

/**
 * Expected tokens per target pass with k draft tokens, if each is accepted with probability α
 * (independently): 1 + α + α² + … + α^k = (1 − α^(k+1)) / (1 − α).
 */
export function expectedTokens(alpha: number, k: number): number {
  if (alpha >= 1) return k + 1;
  return (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
}

/**
 * Wall-clock speed-up vs plain decoding. c = cost of one draft step / cost of one target step.
 * One round costs k draft steps + one target pass (≈ one normal step when decode is memory-bound).
 */
export function speedup(alpha: number, k: number, c: number): number {
  return expectedTokens(alpha, k) / (k * c + 1);
}

export type SpecPos = {
  /** candidate tokens at this position (toy: 5 per position) */
  cands: string[];
  /** draft model's probabilities */
  q: number[];
  /** target model's probabilities, from the one verification pass */
  p: number[];
  /** index (in cands) of the token the draft proposed */
  pick: number;
  /** fixed uniform number used for the accept test */
  u: number;
  /** fixed uniform number used if we must resample from the residual */
  uRes: number;
};

export type SpecScenario = { context: string[]; draft: SpecPos[]; bonus: { cands: string[]; p: number[]; u: number } };

const CTX = ["The", "cat", "sat", "on", "the"];
const P1 = ["mat", "floor", "sofa", "bed", "roof"];
const P2 = [".", ",", "and", "while", "!"];
const P3 = ["It", "She", "The", "Then", "\\n"];
const P4 = ["was", "is", "slept", "purred", "looked"];
const BONUS = { cands: ["asleep", "happy", "tired", "very", "not"], p: [0.4, 0.2, 0.15, 0.15, 0.1], u: 0.3 };

/** Three toy rounds with k = 4. All numbers are made up for the illustration. */
export const SCENARIOS: Record<"typical" | "good" | "bad", SpecScenario> = {
  typical: {
    context: CTX,
    draft: [
      { cands: P1, q: [0.7, 0.1, 0.08, 0.07, 0.05], p: [0.6, 0.15, 0.1, 0.1, 0.05], pick: 0, u: 0.41, uRes: 0.5 },
      { cands: P2, q: [0.45, 0.25, 0.15, 0.1, 0.05], p: [0.5, 0.25, 0.12, 0.08, 0.05], pick: 0, u: 0.83, uRes: 0.5 },
      { cands: P3, q: [0.5, 0.1, 0.2, 0.1, 0.1], p: [0.2, 0.3, 0.3, 0.1, 0.1], pick: 0, u: 0.73, uRes: 0.35 },
      { cands: P4, q: [0.6, 0.1, 0.1, 0.1, 0.1], p: [0.5, 0.05, 0.2, 0.15, 0.1], pick: 0, u: 0.22, uRes: 0.5 },
    ],
    bonus: BONUS,
  },
  good: {
    context: CTX,
    draft: [
      { cands: P1, q: [0.7, 0.1, 0.08, 0.07, 0.05], p: [0.6, 0.15, 0.1, 0.1, 0.05], pick: 0, u: 0.41, uRes: 0.5 },
      { cands: P2, q: [0.45, 0.25, 0.15, 0.1, 0.05], p: [0.5, 0.25, 0.12, 0.08, 0.05], pick: 0, u: 0.83, uRes: 0.5 },
      { cands: P3, q: [0.5, 0.1, 0.2, 0.1, 0.1], p: [0.55, 0.1, 0.15, 0.1, 0.1], pick: 0, u: 0.73, uRes: 0.35 },
      { cands: P4, q: [0.6, 0.1, 0.1, 0.1, 0.1], p: [0.5, 0.05, 0.2, 0.15, 0.1], pick: 0, u: 0.22, uRes: 0.5 },
    ],
    bonus: BONUS,
  },
  bad: {
    context: CTX,
    draft: [
      { cands: P1, q: [0.7, 0.1, 0.08, 0.07, 0.05], p: [0.15, 0.45, 0.2, 0.15, 0.05], pick: 0, u: 0.64, uRes: 0.5 },
      { cands: P2, q: [0.45, 0.25, 0.15, 0.1, 0.05], p: [0.5, 0.25, 0.12, 0.08, 0.05], pick: 0, u: 0.83, uRes: 0.5 },
      { cands: P3, q: [0.5, 0.1, 0.2, 0.1, 0.1], p: [0.2, 0.3, 0.3, 0.1, 0.1], pick: 0, u: 0.73, uRes: 0.35 },
      { cands: P4, q: [0.6, 0.1, 0.1, 0.1, 0.1], p: [0.5, 0.05, 0.2, 0.15, 0.1], pick: 0, u: 0.22, uRes: 0.5 },
    ],
    bonus: BONUS,
  },
};

export type SpecStep =
  | { kind: "draft" }
  | { kind: "verify" }
  | { kind: "check"; pos: number; ratio: number; accept: boolean }
  | { kind: "resample"; pos: number; residual: number[]; token: number }
  | { kind: "bonus"; token: number }
  | { kind: "done" };

export type SpecRound = {
  steps: SpecStep[];
  /** number of draft tokens accepted */
  accepted: number;
  /** tokens added to the text in this round (accepted + 1 resampled or bonus) */
  output: string[];
};

/** Walk one round of speculative sampling with the scenario's fixed random numbers. */
export function specRound(s: SpecScenario): SpecRound {
  const steps: SpecStep[] = [{ kind: "draft" }, { kind: "verify" }];
  const output: string[] = [];
  let accepted = 0;
  for (let i = 0; i < s.draft.length; i++) {
    const d = s.draft[i];
    const ratio = d.p[d.pick] / d.q[d.pick];
    const accept = d.u < acceptProb(d.p[d.pick], d.q[d.pick]);
    steps.push({ kind: "check", pos: i, ratio, accept });
    if (accept) { accepted++; output.push(d.cands[d.pick]); continue; }
    const r = residual(d.p, d.q);
    const token = sampleIndex(r, d.uRes);
    steps.push({ kind: "resample", pos: i, residual: r, token });
    output.push(d.cands[token]);
    steps.push({ kind: "done" });
    return { steps, accepted, output };
  }
  const token = sampleIndex(s.bonus.p, s.bonus.u);
  steps.push({ kind: "bonus", token });
  output.push(s.bonus.cands[token]);
  steps.push({ kind: "done" });
  return { steps, accepted, output };
}
