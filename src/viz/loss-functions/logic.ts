// Pure maths for the LossCurves visualisation. Natural log everywhere.

const clampP = (p: number) => Math.min(1 - 1e-12, Math.max(1e-12, p));

/** Cross-entropy for the true class with predicted probability p: −ln p. */
export function ce(p: number): number {
  return -Math.log(clampP(p));
}

/** Focal loss: −α (1 − p)^γ ln p. γ = 0, α = 1 gives plain CE. */
export function focal(p: number, gamma: number, alpha = 1): number {
  return alpha * Math.pow(1 - p, gamma) * ce(p);
}

/** Smoothed target on the true class: (1 − ε) + ε/K. */
export function smoothTarget(eps: number, K: number): number {
  return 1 - eps + eps / K;
}

/**
 * Label-smoothed CE when the true class has probability p and the remaining 1 − p
 * is spread evenly over the other K − 1 classes. Target: (1 − ε) + ε/K on the true
 * class, ε/K on each other class.
 */
export function smoothedCe(p: number, eps: number, K: number): number {
  const qt = smoothTarget(eps, K);
  const qo = eps / K;
  const pOther = (1 - clampP(p)) / (K - 1);
  return -qt * Math.log(clampP(p)) - (K - 1) * qo * Math.log(pOther);
}

export const dCe = (p: number) => -1 / clampP(p);

export function dFocal(p: number, gamma: number, alpha = 1): number {
  const q = 1 - p;
  const first = gamma === 0 ? 0 : gamma * Math.pow(q, gamma - 1) * Math.log(clampP(p));
  return alpha * (first - Math.pow(q, gamma) / clampP(p));
}

export function dSmoothedCe(p: number, eps: number, K: number): number {
  const qt = smoothTarget(eps, K);
  return -qt / clampP(p) + (1 - qt) / (1 - clampP(p));
}

/** Squared error e². */
export const mse = (e: number) => e * e;
/** Absolute error |e|. */
export const mae = (e: number) => Math.abs(e);
/** Huber: ½e² for |e| ≤ δ, δ(|e| − ½δ) beyond. */
export function huber(e: number, delta: number): number {
  const a = Math.abs(e);
  return a <= delta ? 0.5 * e * e : delta * (a - 0.5 * delta);
}

export const dMse = (e: number) => 2 * e;
export const dMae = (e: number) => Math.sign(e);
export const dHuber = (e: number, delta: number) => (Math.abs(e) <= delta ? e : delta * Math.sign(e));

/** n + 1 evenly spaced points of f on [a, b]. */
export function sample(f: (x: number) => number, a: number, b: number, n = 200): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n;
    out.push([x, f(x)]);
  }
  return out;
}

/** Brute-force argmin of f on [a, b] (for tests and captions). */
export function argmin(f: (x: number) => number, a: number, b: number, n = 100000): number {
  let best = a, bv = Infinity;
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n;
    const v = f(x);
    if (v < bv) { bv = v; best = x; }
  }
  return best;
}
