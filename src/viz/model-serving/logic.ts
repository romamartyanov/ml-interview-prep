// Maths behind the model-serving visualisations (ServingLab, RolloutSim). Pure and deterministic (seeded PRNG).
//
// 1. A discrete-event simulation of one pool of model replicas: Poisson arrivals, a shared FIFO queue, dynamic batching
//    (a batch leaves when it is full or when its oldest request has waited T ms), batch time = overhead + per-item · b.
// 2. Queueing formulas as a sanity reference: M/M/1, M/M/c (Erlang C), with mean and p99 of the time in the system.
// 3. Tail at scale: P(at least one of n calls is slow) = 1 − (1 − p)^n.
// 4. A rollout model: big-bang, canary, blue-green and shadow, with a guardrail check every minute (two-proportion
//    z-test on errors and clicks, a p99 check on latency). Expected-value version: no randomness.

// ---------------------------------------------------------------- random numbers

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
const expo = (u: number) => -Math.log(1 - u);

// ---------------------------------------------------------------- the serving simulation

export type Noise = "fixed" | "lognormal" | "exp";
export interface ServeCfg {
  /** arrival rate, requests per second */
  lambda: number;
  /** replicas */
  c: number;
  /** max batch size */
  B: number;
  /** batch timeout, ms: the oldest request in a forming batch waits at most this long for the batch to fill */
  T: number;
  /** fixed cost of one batch, ms (kernel launches, weight reads, Python overhead) */
  overhead: number;
  /** extra cost per request in the batch, ms */
  perItem: number;
  /** batch time noise: none, lognormal (mean 1, σ = sigma) or exponential (mean 1, as in M/M/c) */
  noise: Noise;
  sigma?: number;
  /** number of simulated requests (the first WARM share is dropped as warm-up) */
  n?: number;
  seed?: number;
}
export const SIM_N = 40000;
export const SWEEP_N = 10000;
export const SEED = 2;
export const WARM = 0.1;
export const SIGMA = 0.3;

/** Time of one batch of b requests, ms (without noise). */
export const batchTime = (overhead: number, perItem: number, b: number) => overhead + perItem * b;
/** Most requests per second the pool can serve: every replica busy with full batches. */
export const capacity = (c: number, B: number, overhead: number, perItem: number) => (c * B * 1000) / batchTime(overhead, perItem, B);

export interface ServeResult {
  /** latencies (ms) of the measured requests, sorted ascending */
  lat: Float64Array;
  mean: number; p50: number; p95: number; p99: number;
  /** mean latency split: waiting for a free replica + waiting for the batch to fill (or time out) + compute */
  queueWait: number; batchWait: number; compute: number;
  /** requests per second finished inside the measured window */
  throughput: number;
  capacity: number;
  /** λ / capacity */
  load: number;
  stable: boolean;
  /** share of replica time spent computing */
  util: number;
  meanBatch: number;
  /** time-average number of requests in the system (waiting + in service), counted directly from the event log */
  L: number;
  /** λ · W with the nominal λ and the measured mean latency W: Little's law says this equals L */
  lambdaW: number;
}

/** Quantile of a sorted array, linear interpolation between neighbours (numpy's default). */
export function quantile(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length;
  if (n === 0) return NaN;
  const h = (n - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}
/** Share of sorted values strictly above x. */
export function shareAbove(sorted: ArrayLike<number>, x: number): number {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (sorted[m] <= x) lo = m + 1; else hi = m;
  }
  return sorted.length ? (sorted.length - lo) / sorted.length : 0;
}

/**
 * Discrete-event simulation of c replicas behind one FIFO queue with dynamic batching.
 * The next batch starts with the oldest waiting request h. It is ready at F = min(time the B-th request arrives, arrival
 * of h + T). It starts at D = max(F, time the first replica is free) and takes every waiting request up to B.
 * Arrivals and batch-time noise use separate seeded streams, so moving one slider keeps the same "random" world.
 */
export function simulate(cfg: ServeCfg): ServeResult {
  const { lambda, c, B, T, overhead, perItem, noise } = cfg;
  const sigma = cfg.sigma ?? SIGMA;
  const N = Math.max(100, Math.round(cfg.n ?? SIM_N));
  const seed = cfg.seed ?? SEED;
  const ra = rng(seed), rs = rng(seed * 7919 + 13);
  const gap = 1000 / lambda; // mean time between arrivals, ms
  const arr = new Float64Array(N);
  let t = 0;
  for (let i = 0; i < N; i++) { t += gap * expo(ra()); arr[i] = t; }
  const mult = (): number => {
    if (noise === "fixed") return 1;
    if (noise === "exp") return expo(rs());
    const u1 = rs() || 1e-12, u2 = rs();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return Math.exp(sigma * z - (sigma * sigma) / 2); // mean 1
  };

  const done = new Float64Array(N), qw = new Float64Array(N), bw = new Float64Array(N), cp = new Float64Array(N);
  const freeAt = new Float64Array(c);
  const warm = Math.floor(N * WARM);
  const t0 = arr[warm], t1 = arr[N - 1];
  let busy = 0, batches = 0, batchItems = 0;
  let h = 0;
  while (h < N) {
    let r = 0;
    for (let k = 1; k < c; k++) if (freeAt[k] < freeAt[r]) r = k;
    const R = freeAt[r];
    const full = h + B - 1 < N ? arr[h + B - 1] : Infinity;
    const F = Math.min(full, arr[h] + T);
    const D = Math.max(R, F);
    let e = h;
    while (e < N && e < h + B && arr[e] <= D) e++;
    if (e === h) e = h + 1; // cannot happen (arr[h] ≤ F ≤ D), kept as a guard against an endless loop
    const b = e - h;
    const s = batchTime(overhead, perItem, b) * mult();
    const end = D + s;
    for (let j = h; j < e; j++) {
      done[j] = end;
      const ready = Math.max(F, arr[j]);
      bw[j] = Math.max(0, F - arr[j]);
      qw[j] = D - ready;
      cp[j] = s;
    }
    freeAt[r] = end;
    // busy time inside the measured window
    busy += Math.max(0, Math.min(end, t1) - Math.max(D, t0));
    if (h >= warm) { batches++; batchItems += b; }
    h = e;
  }

  const m = N - warm;
  const lat = new Float64Array(m);
  let sumLat = 0, sumQ = 0, sumB = 0, sumC = 0;
  for (let j = warm; j < N; j++) {
    const l = done[j] - arr[j];
    lat[j - warm] = l;
    sumLat += l; sumQ += qw[j]; sumB += bw[j]; sumC += cp[j];
  }
  lat.sort();
  // Time-average number in the system over [t0, t1]: every request adds the part of its stay inside the window.
  let area = 0, finished = 0;
  for (let j = 0; j < N; j++) {
    if (arr[j] > t1) break;
    if (done[j] < t0) continue;
    area += Math.min(done[j], t1) - Math.max(arr[j], t0);
    if (done[j] >= t0 && done[j] <= t1) finished++;
  }
  const span = t1 - t0;
  const cap = capacity(c, B, overhead, perItem);
  const W = sumLat / m;
  return {
    lat, mean: W, p50: quantile(lat, 0.5), p95: quantile(lat, 0.95), p99: quantile(lat, 0.99),
    queueWait: sumQ / m, batchWait: sumB / m, compute: sumC / m,
    throughput: (finished / span) * 1000, capacity: cap, load: lambda / cap, stable: lambda < cap,
    util: busy / (c * span), meanBatch: batches ? batchItems / batches : 0,
    L: area / span, lambdaW: (lambda / 1000) * W,
  };
}

/** Cost per 1000 served requests: (price per replica-hour × replicas) / (served requests per second × 3600) × 1000. */
export const costPer1k = (pricePerHour: number, c: number, servedPerSec: number) =>
  servedPerSec > 0 ? ((pricePerHour * c) / (servedPerSec * 3600)) * 1000 : Infinity;

/** Simulated mean and p99 latency at several loads ρ = λ / capacity (same seed, so the curve is smooth). */
export const SWEEP_LOADS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95];
export function sweep(cfg: ServeCfg, loads = SWEEP_LOADS, n = SWEEP_N) {
  const cap = capacity(cfg.c, cfg.B, cfg.overhead, cfg.perItem);
  return loads.map((rho) => {
    // near saturation the queue needs longer runs to settle, so those points get twice the requests
    const r = simulate({ ...cfg, lambda: rho * cap, n: rho >= 0.8 ? 2 * n : n });
    return { rho, lambda: rho * cap, mean: r.mean, p99: r.p99, util: r.util, meanBatch: r.meanBatch };
  });
}

// ---------------------------------------------------------------- queueing formulas

/** Erlang C: probability that an arriving request has to wait, c servers, offered load a = λ/μ (needs a < c). */
export function erlangC(c: number, a: number): number {
  if (a <= 0) return 0;
  if (a >= c) return 1;
  let b = 1; // Erlang B by recursion: B(0) = 1, B(k) = a·B(k−1) / (k + a·B(k−1))
  for (let k = 1; k <= c; k++) b = (a * b) / (k + a * b);
  return (c * b) / (c - a * (1 - b));
}

/** M/M/c (c = 1 gives M/M/1). λ, μ in requests per second; returns times in ms. */
export function mmc(c: number, lambda: number, mu: number) {
  const a = lambda / mu, rho = a / c;
  if (rho >= 1) return { rho, pWait: 1, wait: Infinity, mean: Infinity, p99: Infinity, stable: false };
  const C = erlangC(c, a);
  const theta = c * mu - lambda; // rate of the waiting time, given that you wait
  const waitS = C / theta;
  const meanS = waitS + 1 / mu;
  // P(time in system > t): no wait (1 − C) → Exp(μ); wait (C) → Exp(θ) + Exp(μ).
  const tail = (t: number) => {
    const em = Math.exp(-mu * t);
    const both = Math.abs(theta - mu) < 1e-9 * mu ? em * (1 + mu * t) : (theta * em - mu * Math.exp(-theta * t)) / (theta - mu);
    return (1 - C) * em + C * both;
  };
  let lo = 0, hi = meanS;
  while (tail(hi) > 0.01) hi *= 2;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (tail(m) > 0.01) lo = m; else hi = m; }
  return { rho, pWait: C, wait: waitS * 1000, mean: meanS * 1000, p99: hi * 1000, stable: true };
}

/** M/M/1 mean time in the system as a multiple of the service time: 1 / (1 − ρ). */
export const mm1Factor = (rho: number) => 1 / (1 - rho);

// ---------------------------------------------------------------- tail at scale

/** A request fans out to n services and waits for all; each is slow with probability p. P(the request is slow). */
export const fanoutSlow = (p: number, n: number) => 1 - Math.pow(1 - p, n);

// ---------------------------------------------------------------- statistics for the guardrail

/** Inverse of the standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9 after one refinement). */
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
  // one Halley step on Φ(x) − p
  const e = 0.5 * erfc(-x / Math.SQRT2) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
  return x - u / (1 + (x * u) / 2);
}
/** Complementary error function (Numerical Recipes erfcc, relative error < 1.2e-7). */
function erfc(x: number): number {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

/** z_{α/2} + z_β: how many standard errors the difference must be for a two-sided test at α to catch it with this power. */
export const zNeeded = (alpha: number, power = POWER) => normInv(1 - alpha / 2) + normInv(power);
export const POWER = 0.8;

/** Two-proportion test, equal arms: requests per arm ≈ (z_{α/2} + z_β)² · [p1(1 − p1) + p2(1 − p2)] / (p2 − p1)². */
export function sampleSizePerArm(p1: number, p2: number, alpha: number, power = POWER): number {
  const d = p2 - p1;
  if (d === 0) return Infinity;
  const z = zNeeded(alpha, power);
  return (z * z * (p1 * (1 - p1) + p2 * (1 - p2))) / (d * d);
}

/** z of the observed difference, using the true rates as the expected outcome (unpooled standard error). */
export function zExpected(p0: number, p1: number, n0: number, n1: number): number {
  if (n0 <= 0 || n1 <= 0 || p0 === p1) return 0;
  return Math.abs(p1 - p0) / Math.sqrt((p1 * (1 - p1)) / n1 + (p0 * (1 - p0)) / n0);
}

/** New-version requests needed to catch p0 → p1 when the old version has n0 requests (unequal arms). Infinity if impossible. */
export function requiredNewN(p0: number, p1: number, n0: number, alpha: number, power = POWER): number {
  const d = p1 - p0;
  if (d === 0) return Infinity;
  const z = zNeeded(alpha, power);
  const room = (d * d) / (z * z) - (p0 * (1 - p0)) / n0;
  return room > 0 ? (p1 * (1 - p1)) / room : Infinity;
}

// ---------------------------------------------------------------- rollout model

export type Strategy = "bigbang" | "canary" | "bluegreen" | "shadow";
export const STRATEGIES: Strategy[] = ["bigbang", "canary", "bluegreen", "shadow"];
export type Reason = "errors" | "latency" | "clicks" | "smoke";
export interface Stage { share: number; minutes: number }
export interface RolloutCfg {
  /** error rates of the old and the new version */
  p0: number; p1: number;
  /** extra p99 latency of the new version, ms */
  latReg: number;
  /** relative drop of the click rate in the new version, 0..1 (a user-behaviour effect) */
  clickDrop: number;
  /** requests per minute */
  perMin: number;
  /** canary schedule; the last stage should be 100% */
  stages: Stage[];
  /** two-sided significance level of the guardrail tests */
  alpha: number;
}
/** Fixed assumptions of the toy rollout model (made up, but in a plausible range). */
export const ROLL = {
  /** the guardrail runs once a minute */
  checkEvery: 1,
  /** big-bang rollback = redeploy the old version on every server */
  redeployMin: 10,
  /** canary and blue-green rollback = move the traffic back */
  shiftMin: 1,
  /** blue-green: smoke test of the new (green) fleet before the switch */
  smokeMin: 5,
  smokeN: 200,
  /** shadow mirrors this share of traffic to the new version */
  mirror: 1,
  /** click rate of the old version */
  click0: 0.1,
  /** the p99 check fires when the new p99 is this many ms worse… */
  latTol: 20,
  /** …and the new version has served at least this many requests (a p99 from fewer is too noisy) */
  latMinN: 1000,
};

export const CANARY_PRESETS: Record<string, Stage[]> = {
  fast: [{ share: 0.05, minutes: 5 }, { share: 0.25, minutes: 5 }, { share: 1, minutes: 10 }],
  standard: [{ share: 0.01, minutes: 10 }, { share: 0.05, minutes: 10 }, { share: 0.25, minutes: 10 }, { share: 0.5, minutes: 10 }, { share: 1, minutes: 10 }],
  slow: [{ share: 0.01, minutes: 20 }, { share: 0.05, minutes: 20 }, { share: 0.25, minutes: 20 }, { share: 0.5, minutes: 20 }, { share: 1, minutes: 10 }],
};

export interface Lane {
  strategy: Strategy;
  /** user share on the new version in each minute */
  share: number[];
  /** non-user traffic on the new version in each minute (shadow mirror, blue-green smoke test), as a share */
  side: number[];
  /** cumulative user requests on the new version at the end of each minute */
  cum: number[];
  /** minute (end of) when the guardrail fired, or null */
  detect: number | null;
  reason: Reason | null;
  /** minute when all traffic is back on the old version, or null */
  back: number | null;
  /** user requests served by the new version before rollback (or within the horizon) */
  exposed: number;
  extraErrors: number;
  lostClicks: number;
  /** true for blue-green and shadow: two full fleets at some point */
  doubleCapacity: boolean;
  /** can the guardrail see user-behaviour effects (clicks)? */
  userImpact: boolean;
}

export const horizon = (stages: Stage[]) => Math.max(40, stages.reduce((sum, x) => sum + x.minutes, 0) + 10);
export const stageStarts = (stages: Stage[]) => stages.map((_, i) => stages.slice(0, i).reduce((sum, x) => sum + x.minutes, 0));

function plannedShare(strategy: Strategy, stages: Stage[], t: number): number {
  if (strategy === "bigbang") return 1;
  if (strategy === "bluegreen") return t < ROLL.smokeMin ? 0 : 1;
  if (strategy === "shadow") return 0;
  let acc = 0;
  for (const s of stages) { acc += s.minutes; if (t < acc) return s.share; }
  return stages.length ? stages[stages.length - 1].share : 1;
}

/** Which guardrail fires for these counts (null if none). nNew/nOld: requests for the test; users: can clicks be measured? */
function guardrail(cfg: RolloutCfg, nNew: number, nOld: number, users: boolean): Reason | null {
  const z = zNeeded(cfg.alpha);
  if (cfg.p1 > cfg.p0 && zExpected(cfg.p0, cfg.p1, nOld, nNew) >= z) return "errors";
  if (cfg.latReg > ROLL.latTol && nNew >= ROLL.latMinN) return "latency";
  const c0 = ROLL.click0, c1 = c0 * (1 - cfg.clickDrop);
  if (users && cfg.clickDrop > 0 && zExpected(c0, c1, nOld, nNew) >= z) return "clicks";
  return null;
}

/**
 * One strategy, minute by minute, expected values. After each minute the guardrail compares the new version with the old one:
 * canary and shadow against the old version's requests in the same minutes, big-bang and blue-green (no old version left
 * serving) against a window of the same length just before the switch. Rollback then takes redeployMin (big-bang) or
 * shiftMin (canary, blue-green) minutes, during which traffic stays where it was.
 */
export function rolloutLane(cfg: RolloutCfg, strategy: Strategy, H = horizon(cfg.stages)): Lane {
  const N = cfg.perMin;
  const share: number[] = [], side: number[] = [], cum: number[] = [];
  let nNew = 0, nOld = 0, sinceSwitch = 0, exposed = 0;
  let detect: number | null = null, reason: Reason | null = null, back: number | null = null;
  const delay = strategy === "bigbang" ? ROLL.redeployMin : ROLL.shiftMin;
  const users = strategy !== "shadow";

  // Blue-green: a smoke test with synthetic requests before any user traffic.
  if (strategy === "bluegreen") {
    const r = guardrail(cfg, ROLL.smokeN, N * ROLL.smokeMin, false);
    if (r && r !== "latency") { detect = ROLL.smokeMin; reason = "smoke"; back = ROLL.smokeMin; }
  }
  let current = 0;
  for (let t = 0; t < H; t++) {
    let s: number;
    if (back !== null && t >= back) s = 0;
    else if (detect !== null) s = current; // rolling back: traffic stays until the rollback finishes
    else s = plannedShare(strategy, cfg.stages, t);
    current = s;
    const mirror = strategy === "shadow" && back === null ? ROLL.mirror : 0;
    const smoke = strategy === "bluegreen" && t < ROLL.smokeMin ? 1 : 0;
    share.push(s);
    side.push(strategy === "shadow" ? mirror : smoke ? 1 : 0);
    exposed += N * s;
    cum.push(exposed);
    if (detect !== null) continue;
    // counts for the test
    if (strategy === "shadow") { nNew += N * mirror; nOld += N; }
    else if (strategy === "canary") { nNew += N * s; nOld += N * (1 - s); }
    else if (s > 0) { nNew += N * s; sinceSwitch += 1; nOld = N * sinceSwitch; }
    if (nNew <= 0) continue;
    const r = guardrail(cfg, nNew, nOld, users);
    if (r) { detect = t + 1; reason = r; back = t + 1 + (s > 0 ? delay : 0); if (strategy === "shadow") back = t + 1; }
  }
  return {
    strategy, share, side, cum, detect, reason, back, exposed,
    extraErrors: exposed * Math.max(0, cfg.p1 - cfg.p0),
    lostClicks: exposed * ROLL.click0 * cfg.clickDrop,
    doubleCapacity: strategy === "bluegreen" || strategy === "shadow",
    userImpact: users,
  };
}

export function rollout(cfg: RolloutCfg) {
  const H = horizon(cfg.stages);
  const lanes = Object.fromEntries(STRATEGIES.map((s) => [s, rolloutLane(cfg, s, H)])) as Record<Strategy, Lane>;
  return { H, lanes };
}

/**
 * Can one canary stage catch p0 → p1 on its own? Requests the stage collects on the new version, against what a
 * two-proportion test needs (unequal arms: the old version gets the rest of the traffic in the same minutes).
 */
export function stagePower(cfg: RolloutCfg, i: number) {
  const st = cfg.stages[i];
  const nNew = cfg.perMin * st.share * st.minutes;
  const nOld = cfg.perMin * (1 - st.share) * st.minutes;
  const need = st.share < 1 ? requiredNewN(cfg.p0, cfg.p1, nOld, cfg.alpha) : Infinity;
  // minutes at this share until the stage alone has enough
  let minutes = Infinity;
  if (cfg.p1 !== cfg.p0 && st.share > 0 && st.share < 1) {
    for (let m = 1; m <= 100000; m = m < 100 ? m + 1 : Math.ceil(m * 1.02)) {
      if (cfg.perMin * st.share * m >= requiredNewN(cfg.p0, cfg.p1, cfg.perMin * (1 - st.share) * m, cfg.alpha)) { minutes = m; break; }
    }
  }
  // new-version requests collected by then (what the canary alone needs, given the old version's share of the same minutes)
  const needN = Number.isFinite(minutes) ? cfg.perMin * st.share * minutes : Infinity;
  return { nNew, nOld, need, needN, perArm: sampleSizePerArm(cfg.p0, cfg.p1, cfg.alpha), enough: nNew >= need, minutes };
}
