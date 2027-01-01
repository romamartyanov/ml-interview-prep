// Maths for the self-supervised vision visualisations. Pure functions, no DOM.
// Deterministic: all randomness comes from the seeded PRNG below, so the same controls always give the same numbers.
//
// CollapseLab: 64 points in 8-D from 4 clusters; a linear encoder W (4×8) is trained by plain gradient descent on two noisy
//   "views" of every point with one of five objectives: positives only (invariance), + VICReg variance, + VICReg covariance,
//   SimSiam-style predictor with stop-gradient, and the same without stop-gradient. Meters: mean per-dimension std and
//   effective rank of the clean embeddings.
// DinoHeadLab: a caricature of the DINO head's feedback loop over K = 16 prototypes. No network is trained: each image is
//   just a vector of 16 logits; the student copies the teacher's sharpened, centred target in logit space (only part of
//   the image-specific signal survives, standing in for "one answer must fit several crops"); the teacher is an EMA of the
//   student; the centre is an EMA of the teacher's batch-mean logits.

// ---------------------------------------------------------------- basics

/** Small seeded PRNG (mulberry32). Returns floats in [0, 1). */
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

/** Standard normal samples from a uniform PRNG (Box–Muller). */
export function gauss(r: () => number): () => number {
  return () => {
    const u = Math.max(r(), 1e-12), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

/** Row-major matrix. */
export interface Mat { r: number; c: number; a: Float64Array }
export const mat = (r: number, c: number, a?: ArrayLike<number>): Mat => ({ r, c, a: a ? Float64Array.from(a) : new Float64Array(r * c) });
const at = (m: Mat, i: number, j: number) => m.a[i * m.c + j];

/** A · Bᵀ (A is n×k, B is m×k) → n×m. */
export function mulT(A: Mat, B: Mat): Mat {
  const out = mat(A.r, B.r);
  for (let i = 0; i < A.r; i++)
    for (let j = 0; j < B.r; j++) {
      let s = 0;
      for (let k = 0; k < A.c; k++) s += A.a[i * A.c + k] * B.a[j * B.c + k];
      out.a[i * B.r + j] = s;
    }
  return out;
}

/** Aᵀ · B (A is n×k, B is n×m) → k×m. */
export function tMul(A: Mat, B: Mat): Mat {
  const out = mat(A.c, B.c);
  for (let n = 0; n < A.r; n++)
    for (let i = 0; i < A.c; i++) {
      const v = A.a[n * A.c + i];
      if (v === 0) continue;
      for (let j = 0; j < B.c; j++) out.a[i * B.c + j] += v * B.a[n * B.c + j];
    }
  return out;
}

/** Column means. */
export function colMean(Z: Mat): number[] {
  const m = new Array(Z.c).fill(0);
  for (let i = 0; i < Z.r; i++) for (let j = 0; j < Z.c; j++) m[j] += Z.a[i * Z.c + j];
  return m.map((v) => v / Z.r);
}

/** Z minus its column means. */
export function centre(Z: Mat): Mat {
  const m = colMean(Z), out = mat(Z.r, Z.c);
  for (let i = 0; i < Z.r; i++) for (let j = 0; j < Z.c; j++) out.a[i * Z.c + j] = Z.a[i * Z.c + j] - m[j];
  return out;
}

/** Eigen-decomposition of a small symmetric matrix by cyclic Jacobi rotations. Eigenvalues sorted high → low; vectors are columns. */
export function symEig(S: Mat): { values: number[]; vectors: Mat } {
  const n = S.r, A = Float64Array.from(S.a), V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const tt = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(tt * tt + 1), s = tt * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k * n + p], vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j * n + j] - A[i * n + i]);
  const vectors = mat(n, n);
  order.forEach((src, dst) => {
    // sign convention: the largest-magnitude entry of each vector is positive (stops the 2-D view from flipping)
    let big = 0;
    for (let k = 0; k < n; k++) if (Math.abs(V[k * n + src]) > Math.abs(V[big * n + src])) big = k;
    const sg = V[big * n + src] < 0 ? -1 : 1;
    for (let k = 0; k < n; k++) vectors.a[k * n + dst] = sg * V[k * n + src];
  });
  return { values: order.map((i) => A[i * n + i]), vectors };
}

/** Singular values of an n×d matrix (d small), from the eigenvalues of ZᵀZ. */
export function singularValues(Z: Mat): number[] {
  return symEig(tMul(Z, Z)).values.map((v) => Math.sqrt(Math.max(0, v)));
}

/**
 * Effective rank (the RankMe formula, Garrido et al. 2022): exp of the entropy of the singular values normalised to sum 1,
 * p_k = σ_k / Σσ + 1e-12. Between 1 (all variance in one direction) and d (all directions equal).
 */
export function effectiveRank(Z: Mat): number {
  const s = singularValues(Z), tot = s.reduce((a, b) => a + b, 0);
  if (tot === 0) return 0;
  let h = 0;
  for (const v of s) { const p = v / tot + 1e-12; h -= p * Math.log(p); }
  return Math.exp(h);
}

/** Mean over embedding dimensions of the per-dimension standard deviation (n − 1 in the denominator). */
export function meanStd(Z: Mat): number {
  const Zc = centre(Z);
  let tot = 0;
  for (let j = 0; j < Z.c; j++) {
    let s = 0;
    for (let i = 0; i < Z.r; i++) s += at(Zc, i, j) ** 2;
    tot += Math.sqrt(s / (Z.r - 1));
  }
  return tot / Z.c;
}

// ---------------------------------------------------------------- CollapseLab

export const COL = {
  D: 8, d: 4, clusters: 4, n: 64, dataSeed: 0, steps: 800, every: 10,
  noiseLo: 0.05, noiseHi: 0.3, // augmentation noise per input dimension: linspace(lo, hi, D)
  gamma: 1, eps: 1e-4, lam: 25, mu: 25, nu: 1, // VICReg defaults from the paper
} as const;
export const COL_SEEDS = [1, 2, 3] as const;
export type CollapseMode = "pos" | "var" | "vic" | "sg" | "nosg";
export const COL_MODES: CollapseMode[] = ["pos", "var", "vic", "sg", "nosg"];
/** Loss weights (λ invariance, μ variance, ν covariance) and learning rate per mode. "sg"/"nosg" use the cosine loss. */
export const COL_CFG: Record<CollapseMode, { lam: number; mu: number; nu: number; lr: number }> = {
  pos: { lam: 1, mu: 0, nu: 0, lr: 0.6 },
  var: { lam: COL.lam, mu: COL.mu, nu: 0, lr: 0.02 },
  vic: { lam: COL.lam, mu: COL.mu, nu: COL.nu, lr: 0.02 },
  sg: { lam: 0, mu: 0, nu: 0, lr: 0.5 },
  nosg: { lam: 0, mu: 0, nu: 0, lr: 0.5 },
};

export interface ColData { X: Mat; label: number[]; sigma: number[] }

/** 4 clusters in 8-D; points centred and scaled to unit overall std. */
export function collapseData(seed: number = COL.dataSeed): ColData {
  const { D, clusters, n } = COL, g = gauss(rng(seed * 7919 + 11));
  const C = Array.from({ length: clusters }, () => Array.from({ length: D }, () => 1.6 * g()));
  for (let j = 0; j < D; j++) { const m = C.reduce((s, c) => s + c[j], 0) / clusters; C.forEach((c) => (c[j] -= m)); }
  const label = Array.from({ length: n }, (_, i) => Math.floor((i * clusters) / n));
  const X = mat(n, D);
  for (let i = 0; i < n; i++) for (let j = 0; j < D; j++) X.a[i * D + j] = C[label[i]][j] + 0.5 * g();
  const Xc = centre(X);
  let ss = 0;
  for (const v of Xc.a) ss += v * v;
  const sd = Math.sqrt(ss / Xc.a.length);
  for (let k = 0; k < Xc.a.length; k++) Xc.a[k] /= sd;
  const sigma = Array.from({ length: D }, (_, j) => COL.noiseLo + ((COL.noiseHi - COL.noiseLo) * j) / (D - 1));
  return { X: Xc, label, sigma };
}

/**
 * VICReg loss of two embedding batches and its gradients (Bardes et al. 2022):
 * ℓ = λ·s(Z, Z′) + μ·[v(Z) + v(Z′)] + ν·[c(Z) + c(Z′)],
 * s = (1/(n·d)) Σ‖z_i − z′_i‖² (the official code and the paper's pseudocode use mse_loss, a mean over all n·d entries; eq. 5 prints 1/n),
 * v = (1/d) Σ_j max(0, γ − sqrt(Var(z^j) + ε)), c = (1/d) Σ_{i≠j} C_ij², C the covariance (n − 1).
 */
export function vicreg(Za: Mat, Zb: Mat, lam: number, mu: number, nu: number, gamma: number = COL.gamma, eps: number = COL.eps) {
  const n = Za.r, d = Za.c;
  const Ga = mat(n, d), Gb = mat(n, d);
  let inv = 0;
  for (let k = 0; k < n * d; k++) {
    const diff = Za.a[k] - Zb.a[k];
    inv += diff * diff;
    Ga.a[k] = (lam * 2 * diff) / (n * d); Gb.a[k] = -Ga.a[k];
  }
  inv /= n * d;
  let vTerm = 0, cTerm = 0;
  for (const [Z, G] of [[Za, Ga], [Zb, Gb]] as const) {
    const Zc = centre(Z);
    const S: number[] = [];
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += at(Zc, i, j) ** 2;
      S.push(Math.sqrt(s / (n - 1) + eps));
    }
    for (let j = 0; j < d; j++) vTerm += Math.max(0, gamma - S[j]) / d;
    const Cm = tMul(Zc, Zc);
    for (let k = 0; k < d * d; k++) Cm.a[k] /= n - 1;
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) if (i !== j) cTerm += Cm.a[i * d + j] ** 2 / d;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < d; j++) {
        let g = 0;
        if (gamma - S[j] > 0) g += mu * (-(1 / d) / (2 * S[j])) * ((2 * at(Zc, i, j)) / (n - 1));
        let co = 0;
        for (let k = 0; k < d; k++) if (k !== j) co += at(Zc, i, k) * Cm.a[k * d + j];
        g += ((nu * 4) / (d * (n - 1))) * co;
        G.a[i * d + j] += g;
      }
  }
  const loss = lam * inv + mu * vTerm + nu * cTerm;
  return { loss, inv, variance: vTerm, covariance: cTerm, Ga, Gb };
}

/** Mean negative cosine −(1/n) Σ cos(p_i, t_i) with gradients for both p and t. */
export function negCos(P: Mat, T: Mat) {
  const n = P.r, d = P.c, gp = mat(n, d), gt = mat(n, d);
  let loss = 0;
  for (let i = 0; i < n; i++) {
    let pp = 0, tt = 0, pt = 0;
    for (let j = 0; j < d; j++) { const p = at(P, i, j), t = at(T, i, j); pp += p * p; tt += t * t; pt += p * t; }
    const pn = Math.sqrt(pp) || 1e-12, tn = Math.sqrt(tt) || 1e-12, c = pt / (pn * tn);
    loss -= c / n;
    for (let j = 0; j < d; j++) {
      const p = at(P, i, j), t = at(T, i, j);
      gp.a[i * d + j] = -(t / (pn * tn) - (c * p) / (pn * pn)) / n;
      gt.a[i * d + j] = -(p / (pn * tn) - (c * t) / (tn * tn)) / n;
    }
  }
  return { loss, gp, gt };
}

export interface ColSnap { step: number; Z: Mat; std: number; rank: number }

/** Train the linear encoder for one objective; snapshot the clean embeddings every COL.every steps. */
export function runCollapse(mode: CollapseMode, seed: number, data: ColData = collapseData(), steps: number = COL.steps): ColSnap[] {
  const { D, d, n, every } = COL, cfg = COL_CFG[mode];
  const g = gauss(rng(seed * 104729 + 7));
  const W = mat(d, D, Array.from({ length: d * D }, () => g() / Math.sqrt(D)));
  const P = mat(d, d, Array.from({ length: d * d }, (_, k) => (k % (d + 1) === 0 ? 1 : 0) + 0.1 * g()));
  const snaps: ColSnap[] = [];
  const view = () => {
    const V = mat(n, D);
    for (let i = 0; i < n; i++) for (let j = 0; j < D; j++) V.a[i * D + j] = data.X.a[i * D + j] + data.sigma[j] * g();
    return V;
  };
  for (let t = 0; t <= steps; t++) {
    if (t % every === 0) {
      const Z = mulT(data.X, W);
      snaps.push({ step: t, Z, std: meanStd(Z), rank: effectiveRank(Z) });
    }
    if (t === steps) break;
    const Xa = view(), Xb = view(), Za = mulT(Xa, W), Zb = mulT(Xb, W);
    let gZa: Mat, gZb: Mat;
    if (mode === "sg" || mode === "nosg") {
      // symmetric SimSiam loss ½·D(p_a, sg(z_b)) + ½·D(p_b, sg(z_a)), p = P z
      const pa = mulT(Za, P), pb = mulT(Zb, P);
      const l1 = negCos(pa, Zb), l2 = negCos(pb, Za);
      for (const m of [l1.gp, l1.gt, l2.gp, l2.gt]) for (let k = 0; k < m.a.length; k++) m.a[k] /= 2;
      const gP = tMul(l1.gp, Za), gP2 = tMul(l2.gp, Zb);
      gZa = mat(n, d); gZb = mat(n, d);
      // dL/dZa through the predictor: gp · P (p = Z Pᵀ)
      for (let i = 0; i < n; i++)
        for (let j = 0; j < d; j++) {
          let a = 0, b = 0;
          for (let k = 0; k < d; k++) { a += l1.gp.a[i * d + k] * P.a[k * d + j]; b += l2.gp.a[i * d + k] * P.a[k * d + j]; }
          gZa.a[i * d + j] = a; gZb.a[i * d + j] = b;
        }
      if (mode === "nosg") for (let k = 0; k < n * d; k++) { gZb.a[k] += l1.gt.a[k]; gZa.a[k] += l2.gt.a[k]; }
      for (let k = 0; k < d * d; k++) P.a[k] -= cfg.lr * (gP.a[k] + gP2.a[k]);
    } else {
      const v = vicreg(Za, Zb, cfg.lam, cfg.mu, cfg.nu);
      gZa = v.Ga; gZb = v.Gb;
    }
    const gW = tMul(gZa, Xa), gW2 = tMul(gZb, Xb);
    for (let k = 0; k < d * D; k++) W.a[k] -= cfg.lr * (gW.a[k] + gW2.a[k]);
  }
  return snaps;
}

/** The embeddings projected on their own top-2 principal axes (raw scale, not normalised): n points as [x, y]. */
export function project2(Z: Mat): [number, number][] {
  const Zc = centre(Z), { vectors } = symEig(tMul(Zc, Zc));
  const out: [number, number][] = [];
  for (let i = 0; i < Z.r; i++) {
    let x = 0, y = 0;
    for (let k = 0; k < Z.c; k++) { x += at(Zc, i, k) * vectors.a[k * Z.c]; y += at(Zc, i, k) * vectors.a[k * Z.c + 1]; }
    out.push([x, y]);
  }
  return out;
}

/** Share of variance on each principal axis (sums to 1). */
export function varianceShares(Z: Mat): number[] {
  const Zc = centre(Z), ev = symEig(tMul(Zc, Zc)).values.map((v) => Math.max(0, v));
  const s = ev.reduce((a, b) => a + b, 0) || 1;
  return ev.map((v) => v / s);
}

// ---------------------------------------------------------------- DinoHeadLab

export const DH = {
  K: 16, B: 32, steps: 300, every: 5,
  tauT: 0.04, tauS: 0.1, m: 0.9, // DINO defaults: teacher 0.04 (paper warms it up to 0.07), student 0.1, centre momentum 0.9
  lam: 0.9, // teacher EMA per toy step (real DINO: 0.996 → 1 per optimiser step)
  eta: 0.2, // how far the student moves toward its target per toy step
  rho: 0.7, // share of the image-specific part of the target the student can copy
  R: 2, // cap on the norm of each image's logit vector (DINO's head is weight-normalised, so logits are bounded)
  shared0: 0.3, per0: 0.1, // initial size of the part shared by all images and of the image-specific part
} as const;
export const DH_SEEDS = [1, 2, 3] as const;
export const DH_TAU_T = [0.01, 0.02, 0.04, 0.06, 0.07, 0.08, 0.1] as const;
export const DH_TAU_S = [0.05, 0.1, 0.2] as const;
export const DH_M = [0, 0.5, 0.9, 0.99, 0.999] as const;

/** Softmax of a vector divided by a temperature, computed stably. */
export function softmaxT(z: readonly number[], T: number): number[] {
  if (!(T > 0)) throw new Error("temperature must be > 0");
  let m = -Infinity;
  for (const v of z) if (v > m) m = v;
  const e = z.map((v) => Math.exp((v - m) / T));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Entropy in nats; p = 0 terms contribute 0. */
export const entropy = (p: readonly number[]) => -p.reduce((s, v) => (v > 0 ? s + v * Math.log(v) : s), 0);

/** Teacher output for one image: softmax((t − c) / τ_t). */
export const teacherProbs = (t: readonly number[], c: readonly number[], tauT: number) => softmaxT(t.map((v, k) => v - c[k]), tauT);

/** DINO centre update: c ← m·c + (1 − m)·(batch mean of the raw teacher logits). */
export function updateCenter(c: readonly number[], teacherLogits: readonly (readonly number[])[], m: number): number[] {
  const K = c.length, mean = new Array(K).fill(0);
  for (const row of teacherLogits) for (let k = 0; k < K; k++) mean[k] += row[k] / teacherLogits.length;
  return c.map((v, k) => m * v + (1 - m) * mean[k]);
}

export interface DinoCfg { center: boolean; sharpen: boolean; tauT: number; tauS: number; m: number; seed: number }
export const DINO_DEFAULT: DinoCfg = { center: true, sharpen: true, tauT: DH.tauT, tauS: DH.tauS, m: DH.m, seed: 1 };

export interface DinoStep { step: number; perH: number; batchH: number; maxMean: number }
export interface DinoRun { trace: DinoStep[]; frames: { step: number; P: number[][]; mean: number[] }[]; tauT: number }

/** Mean per-image entropy, entropy of the batch-mean distribution, and the largest batch-mean probability. */
export function headMeters(P: readonly (readonly number[])[]) {
  const K = P[0].length, mean = new Array(K).fill(0);
  let perH = 0;
  for (const p of P) { perH += entropy(p) / P.length; for (let k = 0; k < K; k++) mean[k] += p[k] / P.length; }
  return { perH, batchH: entropy(mean), maxMean: Math.max(...mean), mean };
}

/**
 * One run of the caricature. Per toy step:
 *   P = softmax((t − c)/τ_t)                      (no centring: c is held at 0; no sharpening: τ_t = τ_s)
 *   target = (τ_s/τ_t)(t − c), row mean removed   (the logits whose softmax at τ_s equals P)
 *   target = mean_i(target) + ρ·(target − mean_i(target))
 *   s ← (1 − η)s + η·target, then ‖s_i‖ ≤ R
 *   c ← m·c + (1 − m)·mean_i t_i,   t ← λt + (1 − λ)s
 */
export function runDino(cfg: DinoCfg): DinoRun {
  const { K, B, steps, every, lam, eta, rho, R, shared0, per0 } = DH;
  const tauT = cfg.sharpen ? cfg.tauT : cfg.tauS;
  const g = gauss(rng(cfg.seed * 7717 + 3));
  const norm = (v: number[], to: number) => { const n = Math.hypot(...v) || 1; return v.map((x) => (x * to) / n); };
  const shared = norm(Array.from({ length: K }, () => g()), shared0);
  let s = Array.from({ length: B }, () => { const u = norm(Array.from({ length: K }, () => g()), per0); return u.map((v, k) => v + shared[k]); });
  let t = s.map((r) => r.slice());
  let c = new Array(K).fill(0);
  const trace: DinoStep[] = [], frames: DinoRun["frames"] = [];
  for (let step = 0; step <= steps; step++) {
    const cc = cfg.center ? c : new Array(K).fill(0);
    const P = t.map((row) => teacherProbs(row, cc, tauT));
    const mt = headMeters(P);
    trace.push({ step, perH: mt.perH, batchH: mt.batchH, maxMean: mt.maxMean });
    if (step % every === 0) frames.push({ step, P, mean: mt.mean });
    if (step === steps) break;
    let tgt = t.map((row) => {
      const z = row.map((v, k) => (cfg.tauS / tauT) * (v - cc[k]));
      const mu = z.reduce((a, b) => a + b, 0) / K;
      return z.map((v) => v - mu);
    });
    const colM = new Array(K).fill(0);
    for (const row of tgt) for (let k = 0; k < K; k++) colM[k] += row[k] / B;
    tgt = tgt.map((row) => row.map((v, k) => colM[k] + rho * (v - colM[k])));
    s = s.map((row, i) => {
      const nx = row.map((v, k) => (1 - eta) * v + eta * tgt[i][k]);
      const n = Math.hypot(...nx);
      return n > R ? nx.map((v) => (v * R) / n) : nx;
    });
    if (cfg.center) c = updateCenter(c, t, cfg.m);
    t = t.map((row, i) => row.map((v, k) => lam * v + (1 - lam) * s[i][k]));
  }
  return { trace, frames, tauT };
}

/** Which failure (if any) the final state shows. Thresholds are for this toy only. */
export function dinoVerdict(last: DinoStep, K: number = DH.K): "ok" | "dominant" | "uniform" | "mixed" {
  const lnK = Math.log(K);
  if (last.perH > 0.9 * lnK) return "uniform";
  if (last.maxMean > 0.6 || last.batchH < 0.4 * lnK) return "dominant";
  if (last.perH < 0.5 * lnK && last.batchH > 0.8 * lnK) return "ok";
  return "mixed";
}
