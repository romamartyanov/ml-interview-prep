// Pure maths behind the training-eval visualisations (TrainingSignals, EarlySignal). Deterministic: all randomness
// comes from the seeded PRNG below, so the same controls always show the same numbers.
//
// TrainingSignals: ILLUSTRATIVE curves for a simulated run. Each signal is a smooth shape (exponential approach,
// hinge, logistic) plus seeded noise. The shapes follow well-known patterns; the numbers are not from a real run.
// EarlySignal: a toy 4-option multiple-choice benchmark answered by models of growing compute.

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

/** Stable small hash of a string, used to give every series its own noise stream. */
export function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

export const Z95 = 1.959964;

// ---------------------------------------------------------------- shape helpers
const dec = (x: number, tau: number) => Math.exp(-x / tau); // 1 → 0
const rise = (x: number, tau: number) => 1 - Math.exp(-x / tau); // 0 → 1
const hinge = (x: number, x0: number, p: number) => Math.max(0, x - x0) ** p; // 0 before x0, then grows
const sig = (x: number) => 1 / (1 + Math.exp(-x));

// ================================================================ TrainingSignals

export type Stage = "sft" | "dpo" | "rlvr" | "diffusion";
export const STAGES: Stage[] = ["sft", "dpo", "rlvr", "diffusion"];
export const SCENARIOS: Record<Stage, string[]> = {
  sft: ["healthy", "overfit", "forget"],
  dpo: ["healthy", "overopt"],
  rlvr: ["healthy", "hack", "collapse"],
  diffusion: ["healthy", "memo"],
};

/** What a line is, so the component can style it: train = dashed, heldout = solid accent, etc. */
export type Role = "train" | "heldout" | "aux" | "chosen" | "rejected" | "raw";
export type Unit = "loss" | "pct" | "nats" | "tokens" | "fid";
export type XUnit = "epoch" | "step" | "kstep";

export interface Series { key: string; role: Role; values: number[] }
export interface Panel {
  key: string;
  unit: Unit;
  digits: number; // decimals when the value is shown
  domain: [number, number]; // fixed y-range, the same for every scenario of a stage
  series: Series[];
  /** Shade the gap between two series and report it under `key` (DPO margin = chosen − rejected). */
  band?: { key: string; upper: string; lower: string };
}
export interface Guardrail { series: string; kind: "maxDrop" | "max"; limit: number }
export interface Run {
  stage: Stage;
  scenario: string;
  xUnit: XUnit;
  x: number[];
  panels: Panel[];
  /** The held-out metric the checkpoint is picked by. */
  goal: { series: string; better: "up" | "down" };
  guardrail?: Guardrail;
  /** Index into x of the recommended checkpoint. */
  best: number;
  /** Panel keys that reveal this scenario. */
  watch: string[];
}

type Curve = (x: number) => number;
interface SeriesDef { key: string; role: Role; f: Curve; sd: number; lo?: number; hi?: number }
interface PanelDef { key: string; unit: Unit; digits: number; domain: [number, number]; series: SeriesDef[]; band?: Panel["band"] }
interface StageDef {
  xUnit: XUnit;
  x: number[];
  goal: Run["goal"];
  guardrail?: Guardrail;
  scenarios: Record<string, { watch: string[]; panels: PanelDef[] }>;
}

const grid = (a: number, b: number, step: number) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => +(a + i * step).toFixed(6));

/** SFT guardrail: lose at most this many points on the general benchmark. An example tolerance, not a standard. */
export const SFT_GENERAL_TOL = 1.5;
/** Diffusion guardrail: at most this share (%) of samples may be near-duplicates of training images. An example limit, not a standard. */
export const DIFF_DUP_MAX = 1;

// ---- SFT, x = epoch 0..4. Win rate is judged against the starting model, so it starts at 50%.
const sftLoss = (overfit: boolean): SeriesDef[] => [
  { key: "train_loss", role: "train", sd: 0.012, f: (e) => 0.86 + 0.58 * dec(e, 0.45) - (overfit ? 0.15 : 0.025) * e },
  { key: "val_loss", role: "heldout", sd: 0.006, f: (e) => 0.97 + 0.5 * dec(e, 0.45) - 0.004 * e + (overfit ? 0.1 * hinge(e, 1.9, 1.6) : 0) },
];
const sftPanels = (o: { overfit?: boolean; win: Curve; general: Curve; rep: Curve }): PanelDef[] => [
  { key: "loss", unit: "loss", digits: 2, domain: [0.2, 1.6], series: sftLoss(!!o.overfit) },
  { key: "win", unit: "pct", digits: 0, domain: [40, 85], series: [{ key: "win_rate", role: "heldout", sd: 1, f: o.win }] },
  { key: "general", unit: "pct", digits: 1, domain: [50, 66], series: [{ key: "general", role: "heldout", sd: 0.25, f: o.general }] },
  { key: "repetition", unit: "pct", digits: 1, domain: [0, 20], series: [{ key: "repetition", role: "heldout", sd: 0.25, lo: 0, f: o.rep }] },
];
const SFT: StageDef = {
  xUnit: "epoch",
  x: grid(0, 4, 0.1),
  goal: { series: "win_rate", better: "up" },
  guardrail: { series: "general", kind: "maxDrop", limit: SFT_GENERAL_TOL },
  scenarios: {
    healthy: {
      watch: ["loss", "win"],
      panels: sftPanels({ win: (e) => 50 + 22 * rise(e, 0.8), general: (e) => 62 - 0.1 * e, rep: (e) => 2 + 0.25 * e }),
    },
    overfit: {
      watch: ["loss", "win", "repetition"],
      panels: sftPanels({
        overfit: true,
        win: (e) => 50 + 24 * rise(e, 0.8) - 6 * hinge(e, 2.4, 1.5),
        general: (e) => 62 - 0.1 * e,
        rep: (e) => 2 + 0.25 * e + 5 * hinge(e, 2, 1.4),
      }),
    },
    forget: {
      watch: ["win", "general"],
      panels: sftPanels({ win: (e) => 50 + 30 * rise(e, 0.9), general: (e) => 62 - 8 * (e / 4) ** 1.8, rep: (e) => 2 + 0.25 * e }),
    },
  },
};

// ---- DPO, x = step 0..1000. Log-probs are summed per response, as a change against the reference (SFT) model.
const dpoPanels = (o: { prefTr: Curve; prefHo: Curve; chosen: Curve; rejected: Curve; len: Curve; raw: Curve; lc: Curve }): PanelDef[] => [
  {
    key: "pref", unit: "pct", digits: 0, domain: [40, 100], series: [
      { key: "pref_train", role: "train", sd: 1.2, hi: 100, f: o.prefTr },
      { key: "pref_heldout", role: "heldout", sd: 1, f: o.prefHo },
    ],
  },
  {
    key: "logps", unit: "nats", digits: 0, domain: [-80, 5], band: { key: "margin", upper: "chosen", lower: "rejected" }, series: [
      { key: "chosen", role: "chosen", sd: 0.4, f: o.chosen },
      { key: "rejected", role: "rejected", sd: 0.6, f: o.rejected },
    ],
  },
  { key: "length", unit: "tokens", digits: 0, domain: [150, 520], series: [{ key: "length", role: "heldout", sd: 3, f: o.len }] },
  {
    key: "win", unit: "pct", digits: 0, domain: [40, 75], series: [
      { key: "win_raw", role: "aux", sd: 1, f: o.raw },
      { key: "win_lc", role: "heldout", sd: 1, f: o.lc },
    ],
  },
];
const DPO: StageDef = {
  xUnit: "step",
  x: grid(0, 1000, 20),
  goal: { series: "win_lc", better: "up" },
  scenarios: {
    healthy: {
      watch: ["pref", "logps"],
      panels: dpoPanels({
        prefTr: (s) => 50 + 28 * rise(s, 250),
        prefHo: (s) => 50 + 22 * rise(s, 250),
        chosen: (s) => -3 * rise(s, 400),
        rejected: (s) => -20 * rise(s, 350),
        len: (s) => 230 + 25 * rise(s, 400),
        raw: (s) => 50 + 17 * rise(s, 300),
        lc: (s) => 50 + 14 * rise(s, 300),
      }),
    },
    overopt: {
      watch: ["logps", "length", "win"],
      panels: dpoPanels({
        prefTr: (s) => 50 + 47 * rise(s, 220),
        prefHo: (s) => 50 + 22 * rise(s, 200) - 3 * (s / 1000) ** 2,
        chosen: (s) => -1.5 * rise(s, 300) - 30 * (s / 1000) ** 1.4,
        rejected: (s) => -22 * rise(s, 300) - 50 * (s / 1000) ** 1.3,
        len: (s) => 230 + 260 * (s / 1000) ** 1.6,
        raw: (s) => 50 + 20 * rise(s, 250) - 1.5 * (s / 1000) ** 2,
        lc: (s) => 50 + 16 * rise(s, 200) - 18 * (s / 1000) ** 1.8,
      }),
    },
  },
};

// ---- RL with verifiable rewards, x = step 0..1000. Held-out pass@1 uses a strict verifier the policy never trained on.
const rlPanels = (o: { reward: Curve; pass1: Curve; kl: Curve; ent: Curve; pass64: Curve }): PanelDef[] => [
  {
    key: "reward", unit: "pct", digits: 0, domain: [0, 100], series: [
      { key: "train_reward", role: "train", sd: 1.2, f: o.reward },
      { key: "pass1", role: "heldout", sd: 1, f: o.pass1 },
    ],
  },
  { key: "kl", unit: "nats", digits: 2, domain: [0, 0.4], series: [{ key: "kl", role: "heldout", sd: 0.002, lo: 0, f: o.kl }] },
  { key: "entropy", unit: "nats", digits: 2, domain: [0, 0.7], series: [{ key: "entropy", role: "heldout", sd: 0.008, lo: 0, f: o.ent }] },
  {
    key: "passk", unit: "pct", digits: 0, domain: [0, 100], series: [
      { key: "pass1", role: "aux", sd: 1, f: o.pass1 },
      { key: "pass64", role: "heldout", sd: 0.8, f: o.pass64 },
    ],
  },
];
const RLVR: StageDef = {
  xUnit: "step",
  x: grid(0, 1000, 20),
  goal: { series: "pass1", better: "up" },
  scenarios: {
    healthy: {
      watch: ["reward", "entropy"],
      panels: rlPanels({
        reward: (s) => 30 + 34 * rise(s, 400),
        pass1: (s) => 28 + 25 * rise(s, 450),
        kl: (s) => 0.07 * rise(s, 500),
        ent: (s) => 0.3 + 0.3 * dec(s, 700),
        pass64: (s) => 72 + 4 * rise(s, 500),
      }),
    },
    hack: {
      watch: ["reward", "kl"],
      panels: rlPanels({
        reward: (s) => 30 + 30 * rise(s, 350) + 32 * sig((s - 550) / 90),
        pass1: (s) => 28 + 22 * rise(s, 300) - 20 * sig((s - 650) / 120),
        kl: (s) => 0.04 * rise(s, 300) + 0.33 * (s / 1000) ** 2.2,
        ent: (s) => 0.25 + 0.35 * dec(s, 600),
        pass64: (s) => 72 + 3 * rise(s, 300) - 12 * sig((s - 650) / 120),
      }),
    },
    collapse: {
      watch: ["entropy", "passk"],
      panels: rlPanels({
        reward: (s) => 30 + 22 * rise(s, 120),
        pass1: (s) => 28 + 15 * rise(s, 130),
        kl: (s) => 0.12 * rise(s, 200),
        ent: (s) => 0.04 + 0.56 * dec(s, 80),
        pass64: (s) => 72 - 12 * rise(s, 250),
      }),
    },
  },
};

// ---- Diffusion, x = thousands of steps 10..200. FID and held-out loss use the same prompts, seeds and noise every eval.
const diffPanels = (o: { tr: Curve; ho: Curve; raw: Curve; ema: Curve; dup: Curve; dupSd: number }): PanelDef[] => [
  {
    key: "loss", unit: "loss", digits: 3, domain: [0.08, 0.13], series: [
      { key: "train_loss", role: "train", sd: 0.0035, f: o.tr },
      { key: "val_loss", role: "heldout", sd: 0.0012, f: o.ho },
    ],
  },
  {
    key: "fid", unit: "fid", digits: 1, domain: [0, 40], series: [
      { key: "fid_raw", role: "raw", sd: 1.3, lo: 0, f: o.raw },
      { key: "fid_ema", role: "heldout", sd: 0.35, lo: 0, f: o.ema },
    ],
  },
  { key: "dup", unit: "pct", digits: 1, domain: [0, 8], series: [{ key: "near_dup", role: "heldout", sd: o.dupSd, lo: 0, f: o.dup }] },
];
const DIFFUSION: StageDef = {
  xUnit: "kstep",
  x: grid(10, 200, 5),
  goal: { series: "fid_ema", better: "down" },
  guardrail: { series: "near_dup", kind: "max", limit: DIFF_DUP_MAX },
  scenarios: {
    healthy: {
      watch: ["fid"],
      panels: diffPanels({
        tr: (k) => 0.104 + 0.012 * dec(k, 60),
        ho: (k) => 0.106 + 0.012 * dec(k, 60),
        raw: (k) => 10 + 32 * dec(k, 35),
        ema: (k) => 8.5 + 32 * dec(k - 3, 35),
        dup: (k) => 0.15 + (0.05 * k) / 200,
        dupSd: 0.04,
      }),
    },
    memo: {
      watch: ["loss", "dup"],
      panels: diffPanels({
        tr: (k) => 0.104 + 0.012 * dec(k, 60) - (0.012 * Math.max(0, k - 70)) / 130,
        ho: (k) => 0.106 + 0.012 * dec(k, 60) + 0.014 * (Math.max(0, k - 70) / 130) ** 1.5,
        raw: (k) => 10 + 32 * dec(k, 35) - (4 * Math.max(0, k - 60)) / 140,
        ema: (k) => 8.5 + 32 * dec(k - 3, 35) - (4.5 * Math.max(0, k - 60)) / 140,
        dup: (k) => 0.15 + 6 * (Math.max(0, k - 70) / 130) ** 1.6,
        dupSd: 0.06,
      }),
    },
  },
};

const DEFS: Record<Stage, StageDef> = { sft: SFT, dpo: DPO, rlvr: RLVR, diffusion: DIFFUSION };

/** All values of one series key in a run (the first panel that has it). */
export function seriesOf(run: Pick<Run, "panels">, key: string): number[] {
  for (const p of run.panels) {
    const s = p.series.find((v) => v.key === key);
    if (s) return s.values;
    if (p.band?.key === key) {
      const up = p.series.find((v) => v.key === p.band!.upper)!.values, lo = p.series.find((v) => v.key === p.band!.lower)!.values;
      return up.map((v, i) => v - lo[i]);
    }
  }
  throw new Error(`unknown series ${key}`);
}

/** Does checkpoint i pass the guardrail? maxDrop: at most `limit` below the first checkpoint; max: at most `limit`. */
export function passesGuardrail(g: Guardrail | undefined, values: number[], i: number): boolean {
  if (!g) return true;
  return g.kind === "maxDrop" ? values[i] >= values[0] - g.limit : values[i] <= g.limit;
}

/**
 * Recommended checkpoint: the best value of the held-out goal metric (max, or min when lower is better),
 * among checkpoints that pass the guardrail. Falls back to the first checkpoint if none passes.
 */
export function bestCheckpoint(goal: number[], better: "up" | "down", ok: (i: number) => boolean = () => true): number {
  let best = -1;
  for (let i = 0; i < goal.length; i++) {
    if (!ok(i)) continue;
    if (best < 0 || (better === "up" ? goal[i] > goal[best] : goal[i] < goal[best])) best = i;
  }
  return Math.max(best, 0);
}

/** Simulate one illustrative run. Each series has its own noise stream: seed + hash(stage/scenario/key). */
export function simulateRun(stage: Stage, scenario: string, seed = 1): Run {
  const def = DEFS[stage];
  const sc = def.scenarios[scenario];
  if (!sc) throw new Error(`unknown scenario ${stage}/${scenario}`);
  const cache = new Map<string, number[]>(); // a key drawn in two panels (RLVR pass@1) gets the same values
  const panels: Panel[] = sc.panels.map((p) => ({
    key: p.key, unit: p.unit, digits: p.digits, domain: p.domain, band: p.band,
    series: p.series.map((s) => {
      let values = cache.get(s.key);
      if (!values) {
        const g = gauss(rng((seed * 7919 + hash(`${stage}/${scenario}/${s.key}`)) >>> 0));
        values = def.x.map((x) => {
          const v = s.f(x) + s.sd * g();
          return Math.min(s.hi ?? Infinity, Math.max(s.lo ?? -Infinity, v));
        });
        cache.set(s.key, values);
      }
      return { key: s.key, role: s.role, values };
    }),
  }));
  const goal = seriesOf({ panels }, def.goal.series);
  const guard = def.guardrail ? seriesOf({ panels }, def.guardrail.series) : [];
  const best = bestCheckpoint(goal, def.goal.better, (i) => passesGuardrail(def.guardrail, guard, i));
  return { stage, scenario, xUnit: def.xUnit, x: def.x, panels, goal: def.goal, guardrail: def.guardrail, best, watch: sc.watch };
}

export interface SeriesStats { first: number; last: number; max: number; maxAt: number; min: number; minAt: number }

/** first / last / max / min (and where they happen, as an index) for every series and band in a run. */
export function runStats(run: Run): Record<string, SeriesStats> {
  const out: Record<string, SeriesStats> = {};
  const keys = new Set<string>();
  for (const p of run.panels) {
    p.series.forEach((s) => keys.add(s.key));
    if (p.band) keys.add(p.band.key);
  }
  for (const k of keys) {
    const v = seriesOf(run, k);
    const maxAt = v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
    const minAt = v.reduce((b, x, i) => (x < v[b] ? i : b), 0);
    out[k] = { first: v[0], last: v[v.length - 1], max: v[maxAt], maxAt, min: v[minAt], minAt };
  }
  return out;
}

/** First index where the values drop below a threshold (−1 if never). */
export const firstBelow = (v: number[], thr: number) => v.findIndex((x) => x < thr);

// ================================================================ EarlySignal
//
// Q questions with 4 options. Each question has one tempting option (a "lure") with a fixed logit bonus L_i,
// placed on a random option, so on a quarter of the questions the lure happens to be the correct answer.
// Every option also has a small fixed bias. A model of scale m adds its skill k(m) to the correct option's
// logit, plus a little noise of its own. Option probabilities = softmax of the logits.
//
// Accuracy counts a question only when the correct option has the highest probability. While k is well below
// the lure strength, the lure still wins wherever it sits, so accuracy stays at the share of questions whose
// lure is the correct answer: about 25%. When k passes the lures, accuracy jumps. The mean log-probability of
// the correct option grows with k the whole time: a smooth, early signal. (Mean probability also grows, but
// it is bimodal across questions, near 0 or near 1, so its error bar is wide. Log-prob separates better.)

export const N_OPTIONS = 4;
export const CHANCE = 1 / N_OPTIONS;
export const Q_MAX = 2000;
/** Model scales: log10 of compute relative to the smallest model, 10 models half a decade apart. */
export const SCALES = Array.from({ length: 10 }, (_, m) => m * 0.5);

export const SKILL_MAX = 6;
export const SKILL_MID = 2.5; // log10 relative compute where skill is half of SKILL_MAX
export const SKILL_WIDTH = 0.9;
export const LURE_MEAN = 3.5, LURE_SD = 0.4, OPTION_SD = 0.4, MODEL_SD = 0.3;

/** Latent skill: logistic in log-compute, from ≈ 0.35 for the smallest model to ≈ 5.4 for the largest. */
export const skill = (logC: number) => SKILL_MAX * sig((logC - SKILL_MID) / SKILL_WIDTH);

/** SE of an accuracy p measured on Q independent questions: √(p(1 − p) / Q). */
export const seAccuracy = (p: number, Q: number) => Math.sqrt((p * (1 - p)) / Q);

export interface Question { correct: number; lure: number; bias: number[] } // bias = fixed logit offsets, lure included
export interface EarlyPoint {
  logC: number;
  k: number;
  acc: number; accLo: number; accHi: number; accSe: number; // accuracy with its 95% interval
  lp: number; lpLo: number; lpHi: number; lpSe: number; // mean log-prob (nats) of the correct option, 95% interval
  prob: number; // mean probability of the correct option (for reference)
}

/** A fixed benchmark of Q_MAX questions; taking the first Q keeps the set stable as Q grows. */
export function makeBenchmark(seed: number, n = Q_MAX): Question[] {
  const r = rng(seed);
  const g = gauss(rng((seed ^ 0x9e3779b9) >>> 0));
  return Array.from({ length: n }, () => {
    const correct = Math.floor(r() * N_OPTIONS);
    const lure = Math.floor(r() * N_OPTIONS);
    const bias = Array.from({ length: N_OPTIONS }, () => OPTION_SD * g());
    bias[lure] += LURE_MEAN + LURE_SD * g();
    return { correct, lure, bias };
  });
}

/** Softmax probabilities of the 4 options for one question, given skill k and the model's own noise. */
export function optionProbs(q: Question, k: number, noise: number[] = [0, 0, 0, 0]): number[] {
  const z = q.bias.map((b, j) => b + noise[j] + (j === q.correct ? k : 0));
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/**
 * Score every model on the first Q questions. Accuracy band: ±1.96 · √(acc(1 − acc)/Q).
 * Log-prob band: ±1.96 · SD of the per-question log-probs / √Q.
 */
export function simulateEarly(Q: number, seed = 1, scales = SCALES): EarlyPoint[] {
  const bench = makeBenchmark(seed).slice(0, Q);
  return scales.map((logC, m) => {
    const k = skill(logC);
    const g = gauss(rng((seed * 1000003 + m * 7919 + 17) >>> 0));
    let right = 0, sumP = 0, sum = 0, sum2 = 0;
    for (const q of bench) {
      const noise = Array.from({ length: N_OPTIONS }, () => MODEL_SD * g());
      const p = optionProbs(q, k, noise);
      const top = p.indexOf(Math.max(...p));
      if (top === q.correct) right++;
      const l = Math.log(p[q.correct]);
      sumP += p[q.correct];
      sum += l;
      sum2 += l * l;
    }
    const acc = right / Q;
    const lp = sum / Q;
    const sdLp = Math.sqrt(Math.max(0, sum2 / Q - lp * lp) * (Q / Math.max(1, Q - 1)));
    const accSe = seAccuracy(acc, Q), lpSe = sdLp / Math.sqrt(Q);
    return {
      logC, k, acc, accSe, lp, lpSe, prob: sumP / Q,
      accLo: Math.max(0, acc - Z95 * accSe), accHi: Math.min(1, acc + Z95 * accSe),
      lpLo: lp - Z95 * lpSe, lpHi: lp + Z95 * lpSe,
    };
  });
}

/** How many of the smallest models in a row have an accuracy interval that contains chance (25%). */
export function leadingAtChance(pts: EarlyPoint[], Q: number): number {
  const hw = Z95 * seAccuracy(CHANCE, Q);
  let n = 0;
  while (n < pts.length && Math.abs(pts[n].acc - CHANCE) <= hw) n++;
  return n;
}

/**
 * First model (index) that is measurably better than the smallest one on a metric: the gap is larger than
 * 1.96 · √(SE₀² + SEₘ²). This treats the two scores as independent, which is conservative here
 * (both models answered the same questions). −1 if none.
 */
export function firstDetectable(pts: EarlyPoint[], metric: "acc" | "lp"): number {
  const v = (p: EarlyPoint) => (metric === "acc" ? p.acc : p.lp);
  const se = (p: EarlyPoint) => (metric === "acc" ? p.accSe : p.lpSe);
  const p0 = pts[0];
  return pts.findIndex((p, i) => i > 0 && v(p) - v(p0) > Z95 * Math.sqrt(se(p) ** 2 + se(p0) ** 2));
}

/** Index m of the largest single-step accuracy jump (from model m − 1 to model m). */
export function biggestJump(pts: EarlyPoint[]): number {
  let best = 1;
  for (let m = 2; m < pts.length; m++) if (pts[m].acc - pts[m - 1].acc > pts[best].acc - pts[best - 1].acc) best = m;
  return best;
}
